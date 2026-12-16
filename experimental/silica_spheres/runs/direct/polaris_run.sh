#!/bin/bash
#PBS -A APS_IRI
#PBS -l select=10:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=2:00:00
#PBS -q prod
#PBS -N silspheres_direct
#PBS -j oe
#PBS -m be
#PBS -M cekmekci@anl.gov


# ===========================================================================
# silica_spheres -- MAX IV / 19-BM, Nov 2026, scans 366/367/368.
# STAGE B's plain bin ladder as one PBS job. No step 7, no seed rebuild.
# The local equivalent is ./run_passes.sh.
#
#     qsub polaris_run.sh
#     qsub -v RUNGS="bin1 bin0" polaris_run.sh      # bin2 already done
#     qsub -v RUNGS=bin0 polaris_run.sh             # just the finest rung
#
# Each rung ends in `|| exit $?`, so a failure stops the job instead of
# letting the next one seed itself from a checkpoint that was never written.
#
#     bin2  iter   0 -> 512      rho[pos] = 0.01 on all three
#     bin1  iter 512 -> 768
#     bin0  iter 768 -> 1024
#
# WHY THERE IS NO STEP 7. It cannot measure anything on this sample.
# `step7.py:284` is `d = project_chunked(cl, obj, nzc)` -- it forward-projects
# the checkpoint volume, so the stack it searches is self-consistent and the
# true drift is EXACTLY ZERO by construction; the advisor's own
# poly_shifts/README.md:22-41 says as much. Swept over score-radius
# 0.40/0.55/0.75/1.00 x degree 1-9 x 625/2502 angles x 128/384 slices on
# checkpoint_0512 (../../sweep_step7.py): at degree >= 2 it grabs a constant
# -3.7 unbinned px horizontal offset in EVERY configuration, which is a
# ROTATION AXIS error rather than an object translation, and pays 20% of the
# total variation for 0.02 nats of entropy. ../baseline keeps the two-pass
# machinery intact for a sample where the method does work.
#
# Positions are still refined -- rho[pos] = 0.01 finds the real drift from
# the data misfit (0.70 px rms col, 0.28 px row). That is the mechanism this
# run relies on.
#
# THIS JOB RUNS STAGE B ONLY. Stage A, the convert / preprocess / shifts
# notebooks and the Paganin seed are done on a tomo node, and their products
# are transferred to eagle (see below).
#
# -------------------------------------------------------------------------
# ONE FOLDER = ONE RUN, and that is also how the data root is set. The
# configs carry ABSOLUTE paths, so the Polaris run is a different folder
# from the tomo-node run, not a flag on it:
#
#     cp -r runs/direct runs/polaris
#     cd runs/polaris
#     python make_passes.py --data-root /eagle/APS_IRI/cekmekci/silica_spheres
#     sed -i 's/^#PBS -N .*/#PBS -N silspheres_polaris/' polaris_run.sh
#
# `--data-root` moves `path`, `path_out`, `obj_init_file` and `code_file`
# together. `raw_dir` is left pointing at /gdata and that is correct -- no
# stage in this job opens it.
#
# -------------------------------------------------------------------------
# WHAT TO TRANSFER TO EAGLE, under $DATA. Nothing here is written to by this
# job.
#
#     ht/codedHT.h5         42 GB   every rung
#     ht/obj_init.npy      134 GB   the bin-2 rung ONLY (the one rung with
#                                   start_iter=0). 2560^3 complex64, built
#                                   unbinned once; read_obj bins it down per
#                                   rung, so there is no per-bin copy. This
#                                   is the PLAIN Paganin seed -- with step 7
#                                   gone there is no corrected one.
#     holo/code_init.npy   211 MB   every rung, via code_file. The ALL-ONES
#                                   seed, deliberately -- NOT stage A's
#                                   holo/code.npy, which recovered 9% of the
#                                   real contrast at the wrong period. See
#                                   config_stepB.conf's header.
#
# holo/prb.npy is NOT needed: stepB takes the probe from /exchange/prb inside
# codedHT.h5, which stepB3_shifts.ipynb already wrote there, and no config
# here has a prb_file key.
#
#     rsync -aP --inplace /data3/cekmekci/silica_spheres/ht/codedHT.h5 \
#         /data3/cekmekci/silica_spheres/ht/obj_init.npy \
#         polaris.alcf.anl.gov:/eagle/APS_IRI/cekmekci/silica_spheres/ht/
#     rsync -aP /data3/cekmekci/silica_spheres/holo/code_init.npy \
#         polaris.alcf.anl.gov:/eagle/APS_IRI/cekmekci/silica_spheres/holo/
#
# The CODE goes over separately, with ../../../../sync_polaris.sh.
#
# -------------------------------------------------------------------------
# CREATE AND STRIPE THE OUTPUT DIRECTORY BEFORE THE FIRST RUN. eagle defaults
# to stripe_count=1 -- one OST for a 134 GB bin-0 checkpoint -- and
# `lfs setstripe` does NOT create missing parents, nor restripe files already
# present.
#
#     D=/eagle/APS_IRI/cekmekci/silica_spheres
#     mkdir -p $D/ht $D/holo $D/rec/ht
#     lfs setstripe -c 8 -S 16M $D/ht $D/rec/ht
#
# The run directory itself is created AND striped by this script, from the
# path_out it resolves out of the config -- `run` is this folder's name, so
# a copied folder writes somewhere else and nothing here may assume it.
#
# DISK. Nothing prunes checkpoints, and one is nobj^3 complex64:
#
#     bin 2   2.1 GB   checkpoint_step 16   ->   67 GB
#     bin 1  16.8 GB   checkpoint_step 32   ->  134 GB
#     bin 0   134 GB   checkpoint_step 64   ->  537 GB
#
# 738 GB for the ladder plus the 134 GB seed and 42 GB of data. Those
# checkpoint_step values are why bin 0 is 537 GB and not 2.1 TB; every
# start_iter and niter is a multiple of its rung's step, so do not change one
# without the other. `make_passes.py --show` prints the per-rung figure.
#
# -------------------------------------------------------------------------
# SIZING. select=10 is the minimum for the prod queue and comfortably above
# the memory floor. Node RAM is summed over ranks and is INDEPENDENT of the
# rank count -- MPI splits the same arrays, so more ranks buy GPU
# parallelism, not headroom:
#
#     bin 2   ~42 GB        bin 1  ~192 GB        bin 0  ~969 GB
#
# At 512 GB per Polaris node that puts the bin-0 floor at 3 nodes; 10 nodes
# hold ~97 GB each. alloc_arrays takes it all at once with no fallback, so
# going below 3 nodes is an OOM, not a slowdown.
#
# nchunk is already sized for a 40 GB A100 (64 / 16 / 8 down the ladder), so
# the configs need no Polaris-specific GPU tuning.
#
# WALLTIME is an estimate, not a measurement. The same ladder is ~10.5 h on 3
# local GPUs, bin 0 being most of it; 40 ranks should bring it under an hour.
# 2 h is the first guess -- check the per-rung timestamps in the log. If it
# runs out, resubmit with RUNGS set to what is left.
#
# RESUME IS MANUAL, per rung. find_latest_checkpoint globs
# checkpoint_*{start_iter:04}.h5, so it finds the checkpoint you NAME, not the
# newest on disk, and returns None -- a SILENT cold start -- when the named
# one is absent. After a preemption: `ls <results>/checkpoints/` -- the job
# prints the results path as "Results:" on startup -- set
# start_iter in that config by hand, and pass RUNGS. The same keying is what
# makes the bin2->bin1->bin0 handoff work, so it is not a bug to fix.
#
# NO PREFLIGHT HERE. preflight.py reads the RAW scans under raw_dir, which are
# on /gdata at the APS and are not transferred. Run it on a tomo node before
# transferring.
# ===========================================================================

# --- user configuration ---
HTC_ENV=${HTC_ENV:-"${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}/../../../polaris_env.sh"}
# Must match --data-root in the make_passes.py invocation that wrote the
# configs in this folder. Used only for the checks below; the rungs read
# their paths out of the configs.
DATA=${DATA:-/eagle/APS_IRI/cekmekci/silica_spheres}
# Which rungs to run, in order. Override with `qsub -v RUNGS="bin1 bin0"`.
RUNGS=${RUNGS:-"bin2 bin1 bin0"}
# HEALTHCHECK=0  skips the ~30 s GPU probe;  RUN_NODES=N  uses N healthy nodes.

echo "rungs: ${RUNGS}"

NNODES=$(wc -l < "$PBS_NODEFILE")
NRANKS=4          # one rank per Polaris A100
NTHREADS=4
NDEPTH=8
export NTOTRANKS=$(( NNODES * NRANKS ))

SCRIPT_DIR="${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"   # runs/<run>/
CODE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"                                 # silica_spheres/
rec_dir="$(cd "${SCRIPT_DIR}/../../.." && pwd)"                               # experimental/

cd "${CODE_DIR}" || exit 1
exec > >(tee "${SCRIPT_DIR}/pbs-${PBS_JOBID}.out") 2>&1

echo "Run dir:     ${SCRIPT_DIR}"
echo "Code dir:    ${CODE_DIR}"
echo "Data root:   ${DATA}"
echo "Jobid:       $PBS_JOBID"
echo "Host:        $(hostname)"
echo "NUM_OF_NODES=${NNODES}  TOTAL_NUM_RANKS=${NTOTRANKS}  RANKS_PER_NODE=${NRANKS}"

# --- environment -----------------------------------------------------------
[ -r "${HTC_ENV}" ] || { echo "ERROR: HTC_ENV not readable: ${HTC_ENV}"; exit 1; }
# shellcheck disable=SC1090
source "${HTC_ENV}"
echo "python: $(which python)"

# --- configs and inputs ----------------------------------------------------
# Checked up front rather than an hour in.
for r in ${RUNGS}; do
    [ -f "${SCRIPT_DIR}/config_stepB_${r}.conf" ] \
        || { echo "ERROR: no config_stepB_${r}.conf -- run make_passes.py"; exit 1; }
done
for f in "${DATA}/ht/codedHT.h5" "${DATA}/holo/code_init.npy"; do
    [ -f "$f" ] || { echo "ERROR: missing input $f -- see the transfer list above"; exit 1; }
done
case " ${RUNGS} " in
    *" bin2 "*) [ -f "${DATA}/ht/obj_init.npy" ] || {
        echo "ERROR: missing ${DATA}/ht/obj_init.npy, which the bin-2 rung seeds from."
        exit 1; } ;;
esac

# Where the results go. path_out is `%(rec)s/ht/%(run)s` in the config and
# `run` is THIS FOLDER'S NAME, so `cp -r runs/direct runs/polaris` writes to
# rec/ht/polaris and not rec/ht/direct. Resolve it with the SOLVER'S OWN
# parser rather than assuming a name here, which is the only way this can
# never disagree with where stepB.py actually writes.
ROOT="$(PYTHONPATH="${rec_dir}/../src" python -c \
    'import sys; from holotomocupy.config import parse_args_coded
print(parse_args_coded(sys.argv[1]).path_out)' \
    "${SCRIPT_DIR}/config_stepB_$(set -- ${RUNGS}; echo "$1").conf")"
[ -n "${ROOT}" ] || { echo "ERROR: could not resolve path_out"; exit 1; }
mkdir -p "${ROOT}" || { echo "ERROR: cannot create ${ROOT}"; exit 1; }
echo "Results:     ${ROOT}"
# eagle defaults to one OST. Striping is a property of the DIRECTORY and has
# to be set before the files are created, so do it here rather than relying
# on the header's instructions having been followed -- it is a no-op on a
# directory that is already striped, and harmless off Lustre.
command -v lfs >/dev/null && lfs setstripe -c 8 -S 16M "${ROOT}" 2>/dev/null

# --- node health -----------------------------------------------------------
HOSTOPT=""
if [ "${HEALTHCHECK:-1}" = "1" ]; then
    GOOD="${SCRIPT_DIR}/nodes.good.${PBS_JOBID}"
    bash "${rec_dir}/gpu_healthcheck.sh" "${GOOD}" "${NRANKS}" "${RUN_NODES:-1}" \
        || { echo "ERROR: too few healthy nodes in this allocation; aborting."; exit 1; }
    head -n "${RUN_NODES:-$(wc -l < "${GOOD}")}" "${GOOD}" > "${GOOD}.run"
    NNODES=$(wc -l < "${GOOD}.run")
    export NTOTRANKS=$(( NNODES * NRANKS ))
    HOSTOPT="--hostfile ${GOOD}.run"
    echo "Running on ${NNODES} healthy nodes  TOTAL_NUM_RANKS=${NTOTRANKS}"
fi
case " ${RUNGS} " in
    *" bin0 "*) if [ "${NNODES}" -lt 3 ]; then
        echo "ERROR: the bin-0 rung needs ~969 GB of node RAM summed over ranks,"
        echo "       i.e. at least 3 Polaris nodes. Have ${NNODES}. alloc_arrays takes"
        echo "       it all at once with no fallback, so this would OOM, not crawl."
        exit 1
    fi ;;
esac

MPI="mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} ${CODE_DIR}/set_affinity_gpu_polaris.sh python"

# THE LADDER ----------------------------------------------------------------
# bin2 is the only rung with start_iter=0 and so the only one that reads
# obj_init.npy; bin1 and bin0 inherit obj, prb, code and both position sets
# through the checkpoint. CodedReader.read_checkpoint upsamples and rescales
# them, so there is no separate upsample step.
for r in ${RUNGS}; do
    echo "=== ${r} START $(date) ==="
    ${MPI} "${CODE_DIR}/stepB.py" "${SCRIPT_DIR}/config_stepB_${r}.conf" || exit $?
done

echo "=== DONE $(date) ==="
f="${ROOT}/conv.csv"
[ -f "$f" ] && printf '  %s\n' "$(tail -1 "$f")"
echo "  columns: iter,err,time,dobj2,dobj_rel"
