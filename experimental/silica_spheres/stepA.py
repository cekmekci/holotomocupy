"""Stage A — 2-D coded holography on scan 372, MPI. Produces code.npy and prb.npy.

Launch with mpirun / mpiexec, one rank per GPU:

    mpirun -np <ngpus> ./set_affinity_gpu.sh python stepA.py config_stepA.conf

Scan 372 is a 9x9 mesh of the coded aperture with the SAMPLE IN THE BEAM at
rot = 0 -- the logbook calls it "NFP_CA" but it is not an NFP of the aperture
alone (measured 2026-11-26, see diag_scans.py). So this is a joint solve over
[obj, prb, pos, code, pos_code] with a 2-D object, and the aperture and the
probe come out of it together with a 2-D view of the sample.

code.npy and prb.npy are written at the end and are what stage B reads. Both
transfer cleanly: 372 and 368 sit at the same grid_x with the same aperture
and the same flat (367), so there is no configuration difference between the
two stages. That is the opposite of silica_spheres_tomo_no_static_ca_re2,
where a static CA1 was present in one group and not the other.

The solver jointly refines the 2-D object, the probe, the coded aperture, and
both position sets (object and code) with the Bilinear-Hessian method.

No rotation, no Radon:
the scan axis is FRAMES, each with its own object shift and code shift, and
`obj` is one shared plane. Everything else -- the cascade, the misfit, the
bin ladder, the checkpoint format -- is identical.

ONE BIN LEVEL PER INVOCATION, as in the multi-distance pipeline: the ladder
lives in polaris_run.sh, one config per rung, each reading the previous
rung's checkpoint through `start_iter` / the checkpoint directory. (The
older coded driver ran `--bins 3,2,1` inside a single process instead.)

Checkpoints go to `path_out/checkpoints`; a run resumes automatically from the
latest one if it exists.
"""

import sys

from mpi4py import MPI
import cupy as cp

from holotomocupy.rec_holo_coded_mpi import RecHoloCoded
from holotomocupy.config import parse_args_holo_coded
from holotomocupy.mpi_functions import MPIClass
from holotomocupy.reader_holo_coded import (
    HoloCodedReader, HoloCodedWriter, find_latest_checkpoint)
from holotomocupy.logger_config import logger, set_log_level

cp.cuda.set_pinned_memory_allocator(None)

# --- Parse configuration file -------------------------------------------
args = parse_args_holo_coded(sys.argv[1])
comm = MPI.COMM_WORLD
args.comm = comm
set_log_level(args.log_level)

# --- Distribute FRAMES across MPI ranks ---------------------------------
# The object is one replicated plane here, so only the frame split is used.
# nzobj is passed as the rank count: MPIClass builds subarray datatypes and
# an empty object slab is rejected by MPI (see rec_holo_coded_mpi.__init__).
cl_mpi = MPIClass(comm, comm.Get_size(), args.ntheta, 1, 'complex64')

# --- Build I/O helpers --------------------------------------------------
reader = HoloCodedReader(
    args.in_file, args.code_file, comm,
    args.nzobj, args.nobj,
    cl_mpi.st_theta, cl_mpi.end_theta, args.ntheta,
    args.nz, args.n, args.ncode, args.bin,
    obj_init_file=args.obj_init_file,
)
writer = HoloCodedWriter(
    args.path_out, comm, args.nzobj, args.nobj,
    cl_mpi.st_theta, cl_mpi.end_theta, args.ntheta,
    args.nz, args.n, args.ncode,
)

# Physics parameters live in the HDF5 file and are forwarded to the solver.
# z1_code is the exception: the distance that actually focuses the aperture
# differs from the nominal one recorded at the beamline, so it comes from the
# config (see parse_args_coded).
args.energy                  = args.energy if args.energy is not None else reader.energy
args.focustodetectordistance = reader.focustodetectordistance
args.z1                      = reader.z1
args.detector_pixelsize      = reader.detector_pixelsize

# --- Initialise the reconstruction class --------------------------------
logger.info("Create class")
cl = RecHoloCoded(args)
logger.info(f"obj {cl.nzobj} x {cl.nobj} (replicated)")
logger.info(f"frames [{cl.st_theta}:{cl.end_theta}), local "
            f"{cl.end_theta - cl.st_theta} of {cl.ntheta}")

# --- Load measurements --------------------------------------------------
# INTENSITY, not its square root: RecHoloCoded.F0 compares K|psi|^2 against d and
# the amplitude model takes its own sqrt.
logger.info("Read data")
reader.read_data(out=cl.data)

# --- Load initial variables ---------------------------------------------
logger.info("Read initial variables")
ckpt = find_latest_checkpoint(args.path_out, args.start_iter)
if ckpt:
    logger.info(f"Resuming from checkpoint: {ckpt}")
    reader.read_checkpoint(ckpt,
                           out_obj=cl.vars['obj'], out_prb=cl.vars['prb'],
                           out_pos=cl.vars['pos'], out_code=cl.vars['code'],
                           out_pos_code=cl.vars['pos_code'])
else:
    reader.read_obj(out=cl.vars['obj'])
    reader.read_prb(out=cl.vars['prb'])
    reader.read_code(out=cl.vars['code'])
    reader.read_pos(out=cl.vars['pos'])
    reader.read_pos_code(out=cl.vars['pos_code'])

# --- Run iterative reconstruction ---------------------------------------
logger.info("Run reconstruction")
vars = cl.BH(writer)

# --- Hand off to stage B -------------------------------------------------
# code.npy and prb.npy at the NATIVE grid, which is what config_stepB.conf
# points `code_file` at and what stepB3_shifts.ipynb's prb would otherwise
# only approximate from the flat. CodedReader asserts code.npy >> bin is
# exactly (ncode, ncode), so it is written UNBINNED relative to the ladder.
if comm.Get_rank() == 0:
    import os
    import numpy as np
    os.makedirs(args.path_out, exist_ok=True)
    # ALWAYS path_out/<name>.npy, never args.code_file -- that one points at
    # code_init.npy, the all-ones SEED this run started from. Writing the
    # answer back over the seed would make the next run start from this
    # run's result instead of cold, silently.
    for name, arr in (('code', vars['code']), ('prb', vars['prb'])):
        path = os.path.join(args.path_out, f'{name}.npy')
        a = cp.asnumpy(arr) if isinstance(arr, cp.ndarray) else np.asarray(arr)
        tmp = path + '.tmp.npy'
        np.save(tmp, a.astype('complex64'))
        os.replace(tmp, path)
        m = np.abs(a)
        logger.info(f'wrote {path}  {a.shape}  |{name}| in '
                    f'[{m.min():.4f}, {m.max():.4f}]')
        if name == 'code' and m.max() > 1.05:
            logger.warning(
                f'|code| reaches {m.max():.3f}. A passive absorber cannot '
                f'exceed 1, so gain has leaked into the mask -- the same '
                f'symptom stage 0 showed on scan 262 (0.635-1.551). Not '
                f'fatal, but do not treat code.npy as calibrated.')
comm.Barrier()
