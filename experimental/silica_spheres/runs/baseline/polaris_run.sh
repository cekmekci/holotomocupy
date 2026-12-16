#!/bin/bash
#PBS -A APS_IRI
#PBS -l select=10:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=3:00:00
#PBS -q prod
#PBS -N silspheres_baseline
#PBS -j oe
#PBS -m be
#PBS -M cekmekci@anl.gov


# ===========================================================================
# silica_spheres -- MAX IV / 19-BM, Nov 2026, scans 366/367/368.
# STAGE B's two-pass ladder as one PBS job. The local equivalent is
# ./run_passes.sh; this is the same four stages under mpiexec.
#
#     qsub polaris_run.sh
#     qsub -v RUN_PASS1=0,RUN_STEP7=0,RUN_SEED=0 polaris_run.sh   # pass 2 only
#
# Use the RUN_* switches rather than commenting mpiexec lines out: the
# correct_correct3D_extra.txt handling has to know whether step 7 will run,
# and a commented-out line is invisible to the shell. Within a stage every
# launch ends in `|| exit $?`, so a failure stops the job instead of letting
# the next rung seed itself from a checkpoint that was never written.
#
#     pass1   bin2 -> bin1        rho[pos] = 0, positions FROZEN
#     step7                       per-angle drift by entropy autofocus
#     seed                        Paganin+FBP rebuilt WITH that correction
#     pass2   bin2 -> bin1 -> 0   rho[pos] = 0.01
#
# THIS JOB RUNS STAGE B ONLY. Everything upstream -- stage A, the convert /
# preprocess / shifts notebooks, and the FIRST Paganin seed -- is done on a
# tomo node, and its products are transferred to eagle (see below).
#
# -------------------------------------------------------------------------
# ONE FOLDER = ONE RUN, and that is also how the data root is set. The
# configs carry ABSOLUTE paths, so the Polaris run is a different folder
# from the tomo-node run, not a flag on it:
#
#     cp -r runs/baseline runs/polaris
#     cd runs/polaris
#     python make_passes.py --data-root /eagle/APS_IRI/cekmekci/silica_spheres
#     sed -i 's/^#PBS -N .*/#PBS -N silspheres_polaris/' polaris_run.sh
#
# `--data-root` moves `path`, `path_out`, `obj_init_file` and `code_file`
# together. `raw_dir` is left pointing at /gdata and that is correct -- no
# stage in this job opens it.
#
# -------------------------------------------------------------------------
# WHAT TO TRANSFER TO EAGLE, under $DATA (default below). Nothing in this
# list is written to by this job.
#
#     ht/codedHT.h5         42 GB   every stage
#     ht/obj_init.npy      134 GB   pass 1 bin 2 ONLY (the only rung with
#                                   start_iter=0). 2560^3 complex64, built
#                                   unbinned once; read_obj bins it down per
#                                   rung, so there is no per-bin copy.
#     holo/code_init.npy   211 MB   every stage, via code_file. This is the
#                                   ALL-ONES seed, deliberately -- NOT stage
#                                   A's holo/code.npy, which recovered 9% of
#                                   the real contrast at the wrong period.
#                                   See config_stepB.conf's header.
#
# holo/prb.npy is NOT needed. stepB takes the probe from /exchange/prb inside
# codedHT.h5, which stepB3_shifts.ipynb already wrote there; no config in
# this folder has a prb_file key. (AtomiumS2_coded's stage-5 seed rebuild
# does read prb.npy, which is why its list has one. Ours rebuilds the seed
# from the notebook, which also reads /exchange/prb.)
#
#     rsync -aP --inplace /data3/cekmekci/silica_spheres/ht/codedHT.h5 \
#         /data3/cekmekci/silica_spheres/ht/obj_init.npy \
#         polaris.alcf.anl.gov:/eagle/APS_IRI/cekmekci/silica_spheres/ht/
#     rsync -aP /data3/cekmekci/silica_spheres/holo/code_init.npy \
#         polaris.alcf.anl.gov:/eagle/APS_IRI/cekmekci/silica_spheres/holo/
#
# The CODE goes over separately, with the repo's own ../../../../sync_polaris.sh.
#
# -------------------------------------------------------------------------
# CREATE AND STRIPE THE OUTPUT DIRECTORIES BEFORE THE FIRST RUN. eagle
# defaults to stripe_count=1 -- one OST for a 134 GB bin-0 checkpoint -- and
# `lfs setstripe` does NOT create missing parents, nor does it restripe files
# already present.
#
#     D=/eagle/APS_IRI/cekmekci/silica_spheres
#     mkdir -p $D/ht $D/holo $D/rec/ht/baseline/pass1 $D/rec/ht/baseline/pass2
#     lfs setstripe -c 8 -S 16M $D/ht $D/rec/ht $D/rec/ht/baseline/pass1 $D/rec/ht/baseline/pass2
#
# DISK. Nothing prunes checkpoints, and one is nobj^3 complex64:
#
#     bin 2   2.1 GB   checkpoint_step 16   ->   67 GB per rung
#     bin 1  16.8 GB   checkpoint_step 32   ->  134 GB per rung
#     bin 0   134 GB   checkpoint_step 64   ->  537 GB
#
# pass1 201 GB + pass2 738 GB + two 134 GB seeds + 42 GB of data is about
# 1.25 TB. `make_passes.py` prints the per-rung figure. Those checkpoint_step
# values are why bin 0 is 537 GB and not 2.1 TB; every start_iter and niter
# in the ladder is a multiple of its rung's step, so do not change one
# without the other.
#
# -------------------------------------------------------------------------
# SIZING. select=10 is the minimum for the prod queue, and comfortably above
# the memory floor. Node RAM is summed over ranks and is INDEPENDENT of the
# rank count -- MPI splits the same arrays, so more ranks buy GPU
# parallelism, not headroom:
#
#     bin 2   ~42 GB        bin 1  ~192 GB        bin 0  ~969 GB
#
# At 512 GB per Polaris node that puts the bin-0 floor at 3 nodes; 10 nodes
# hold ~97 GB each. The allocation happens all at once in alloc_arrays with
# no graceful fallback, so going below 3 nodes is an OOM, not a slowdown.
#
# nchunk is already sized for a 40 GB A100 (64 / 16 / 8 down the ladder,
# ~5-9.5 GiB of chunking pool), so the configs need no Polaris-specific GPU
# tuning.
#
# WALLTIME is an estimate, not a measurement. The same ladder is ~14 h on 3
# local GPUs, bin 0 being 60% of it; 40 ranks should bring the solver near an
# hour, with the single-rank seed rebuild the main thing that does not scale.
# 3 h is the first guess -- check the per-stage timestamps in the log and
# adjust. If it runs out, resubmit with the finished stages switched off.
#
# RESUME IS MANUAL, per rung. find_latest_checkpoint globs
# checkpoint_*{start_iter:04}.h5, so it finds the checkpoint you NAME, not
# the newest on disk, and returns None -- a SILENT cold start -- when the
# named one is absent. After a preemption: `ls $DATA/rec/ht/baseline/pass{1,2}/checkpoints/`,
# set start_iter in the config by hand, and switch the finished stages off.
# The same keying is what makes the bin2->bin1->bin0 handoff work, so it is
# not a bug to fix.
#
# NO PREFLIGHT HERE. preflight.py reads the RAW scans under raw_dir, which
# are on /gdata at the APS and are not transferred. Run it on a tomo node
# before transferring, not in this job.
# ===========================================================================

# --- user configuration ---
HTC_ENV=${HTC_ENV:-"${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}/../../../polaris_env.sh"}
# Must match --data-root in the make_passes.py invocation that wrote the
# configs in this folder. Used only for the sanity checks below; the stages
# themselves read the paths out of the configs.
DATA=${DATA:-/eagle/APS_IRI/cekmekci/silica_spheres}
# HEALTHCHECK=0  skips the ~30 s GPU probe;  RUN_NODES=N  uses N healthy nodes.

# which stages run
RUN_PASS1=${RUN_PASS1:-1}   # stepB p1_bin2 -> p1_bin1, positions frozen
RUN_STEP7=${RUN_STEP7:-1}   # autofocus     -> step7_out/correct_correct3D_extra.txt
RUN_SEED=${RUN_SEED:-1}     # Paganin+FBP   -> rec/ht/baseline/pass2/obj_init.npy
RUN_PASS2=${RUN_PASS2:-1}   # stepB bin2 -> bin1 -> bin0
echo "stages: PASS1=${RUN_PASS1} STEP7=${RUN_STEP7} SEED=${RUN_SEED} PASS2=${RUN_PASS2}"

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
export MPLBACKEND=Agg        # the seed script plots; there is no display here
echo "python: $(which python)"

# --- inputs ----------------------------------------------------------------
# Checked up front rather than three hours in. obj_init.npy is only read by
# the pass-1 bin-2 rung, so it is only required when RUN_PASS1=1.
for f in "${DATA}/ht/codedHT.h5" "${DATA}/holo/code_init.npy"; do
    [ -f "$f" ] || { echo "ERROR: missing input $f -- see the transfer list above"; exit 1; }
done
if [ "${RUN_PASS1}" = "1" ] && [ ! -f "${DATA}/ht/obj_init.npy" ]; then
    echo "ERROR: missing ${DATA}/ht/obj_init.npy, which pass 1 bin 2 seeds from."
    exit 1
fi

# --- step 7's correction ---------------------------------------------------
# Pass 2's configs name it via correct3d_extra_file. A MISSING file is not an
# error inside the solver -- it logs "no ..., positions unchanged" and carries
# on, so pass 2 would quietly degrade into pass 1 with pos unfrozen.
# The correction lives WITH THE RESULTS, not next to the configs, so a run
# directory is self-contained. path_out is `%(rec)s/ht/%(run)s/passN` in the
# config and configparser's BasicInterpolation expands it, so ask the
# SOLVER'S OWN parser rather than reimplementing that here -- this can then
# never disagree with where stepB.py actually writes.
ROOT="$(dirname "$(PYTHONPATH="${rec_dir}/../src" python -c \
    'import sys; from holotomocupy.config import parse_args_coded
print(parse_args_coded(sys.argv[1]).path_out)' \
    "${SCRIPT_DIR}/config_stepB_bin2.conf")")"
[ -n "${ROOT}" ] || { echo "ERROR: could not resolve path_out"; exit 1; }
echo "Results:     ${ROOT}"
OUT7="${ROOT}/step7_out"
EXTRA="${OUT7}/correct_correct3D_extra.txt"
mkdir -p "${OUT7}" || { echo "ERROR: cannot create ${OUT7}"; exit 1; }
if [ "${RUN_STEP7}" = "1" ]; then
    if [ -f "${EXTRA}" ]; then
        BAK="${EXTRA}.bak.$(date +%Y%m%d-%H%M%S)"
        mv "${EXTRA}" "${BAK}" || { echo "ERROR: could not back up ${EXTRA}"; exit 1; }
        echo "NOTE: step 7 will rewrite the correction; previous one kept as $(basename "${BAK}")"
    fi
elif { [ "${RUN_PASS2}" = "1" ] || [ "${RUN_SEED}" = "1" ]; } && [ ! -f "${EXTRA}" ]; then
    echo "ERROR: RUN_STEP7=0 but ${EXTRA} does not exist."
    echo "       The seed and pass 2 both read it, and a missing file means"
    echo "       they would run with NO drift correction at all, silently."
    exit 1
fi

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
if [ "${RUN_PASS2}" = "1" ] && [ "${NNODES}" -lt 3 ]; then
    echo "ERROR: pass 2's bin-0 rung needs ~969 GB of node RAM summed over ranks,"
    echo "       i.e. at least 3 Polaris nodes. Have ${NNODES}. alloc_arrays takes"
    echo "       it all at once with no fallback, so this would OOM, not crawl."
    exit 1
fi

MPI="mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} ${CODE_DIR}/set_affinity_gpu_polaris.sh python"

# PASS 1, POSITIONS FROZEN --------------------------------------------------
# bin 2 is the only rung with start_iter=0 and so the only one that reads
# obj_init.npy; bin 1 inherits obj, prb, code and both position sets through
# the checkpoint. rho[pos]=0 on both, which is the point: it keeps the drift
# OUT of the volume so step 7 can see it, rather than letting the volume
# absorb it.
if [ "${RUN_PASS1}" = "1" ]; then
    echo "=== pass1 bin2 START $(date) ==="
    ${MPI} "${CODE_DIR}/stepB.py" "${SCRIPT_DIR}/config_stepB_p1_bin2.conf" || exit $?
    echo "=== pass1 bin1 START $(date) ==="
    ${MPI} "${CODE_DIR}/stepB.py" "${SCRIPT_DIR}/config_stepB_p1_bin1.conf" || exit $?
else
    echo "=== pass1 SKIPPED (RUN_PASS1=0) ==="
fi

# STEP 7 --------------------------------------------------------------------
# Reads pass 1's bin-1 checkpoint and writes step7_out/correct_correct3D_extra.txt.
#
# --score-radius 0.55 IS REQUIRED, not a tuning knob. The default 1.0 scores
# two rotationally-symmetric features of the seed -- the data-edge bowl at
# r = n/nobj = 0.80 and the FBP apodisation ring at r = sqrt(mask_r) = 0.949
# -- that no per-angle drift can sharpen but a runaway one can smear flat.
# 0.55 was picked against ground truth: same recovery as 0.40 with 8x less of
# the shift-sensitive signal straddling the boundary.
#
# -n is capped at 8. A vertical shift mixes z, so every rank repeats that
# part, and the cost stops amortising past a handful of ranks.
#
# READ THE RESULT BEFORE TRUSTING IT. On THIS sample the autofocus has never
# worked: every correction it has produced lowers total variation by 25-27%
# while lowering entropy by ~1%, i.e. it buys entropy with blur, and
# test_autofocus_on_data.py recovers only 49.5% of a known injected drift
# against 96% on the stock phantom. Silica spheres are homogeneous -- sharp
# edges, flat interiors -- and entropy is a histogram measure, so blurring an
# edge concentrates the histogram more than aligning it does. Pass 2 may come
# out WORSE than pass 1. Running both and comparing is the point; if pass 2
# loses, the answer is RUN_STEP7=0 RUN_SEED=0 and let rho[pos]=0.01 find the
# drift from the data misfit, which is what it already does well.
if [ "${RUN_STEP7}" = "1" ]; then
    echo "=== step7 START $(date) ==="
    mkdir -p "${OUT7}"
    STEP7RANKS=$(( NTOTRANKS < 8 ? NTOTRANKS : 8 ))
    mpiexec ${HOSTOPT} -n ${STEP7RANKS} --ppn ${NRANKS} --depth=${NDEPTH} \
        --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} \
        "${CODE_DIR}/set_affinity_gpu_polaris.sh" python "${CODE_DIR}/step7.py" \
        "${SCRIPT_DIR}/config_stepB_p1_bin1.conf" \
        --score-radius 0.55 --nslice 128 --out "${OUT7}" || exit $?
    [ -f "${EXTRA}" ] || { echo "ERROR: step7 wrote no correction"; exit 1; }
    echo "  $(wc -l < "${EXTRA}") rows"
else
    echo "=== step7 SKIPPED (RUN_STEP7=0), reusing $(basename "${EXTRA}") ==="
fi

# REBUILD THE SEED ----------------------------------------------------------
# Patching the corrected `pos` onto pass 1's finished object does NOT work:
# that object was reconstructed consistent with the OLD positions, so a
# corrected pos and an object built for the old one disagree about the
# geometry. The seed has to be rebuilt with the correction already in it.
#
# Single process, one GPU, ~66 GB of host RAM for the in-RAM sinogram, and it
# writes a 134 GB obj_init.npy straight to a memmap. This is the stage that
# does not scale with the node count.
#
# The notebook is flattened to a plain script and run from CODE_DIR. It does
# sys.path.insert('.') and '../../src', so it only imports with that cwd --
# which `jupyter nbconvert --execute` cannot give it, because the kernel's
# cwd is the notebook's own directory. See nb2py.py.
if [ "${RUN_SEED}" = "1" ]; then
    echo "=== rebuild seed START $(date) ==="
    # Paths relative to CODE_DIR: build_nb_paganin.py writes OUT_NB relative
    # to its own directory, and bakes the config path into the notebook as a
    # literal, so both must resolve from the cwd the script will run in.
    RUNREL="runs/$(basename "${SCRIPT_DIR}")"
    FORCE=1 python "${CODE_DIR}/build_nb_paganin.py" \
        "${RUNREL}/config_stepB_bin2.conf" "${RUNREL}/seed_pass2_paganin.ipynb" || exit $?
    python "${CODE_DIR}/nb2py.py" \
        "${RUNREL}/seed_pass2_paganin.ipynb" "${RUNREL}/seed_pass2_paganin.py" || exit $?
    NB="${RUNREL}/seed_pass2_paganin"
    mpiexec ${HOSTOPT} -n 1 --ppn 1 --depth=${NDEPTH} --cpu-bind depth \
        --env OMP_NUM_THREADS=${NTHREADS} \
        "${CODE_DIR}/set_affinity_gpu_polaris.sh" python "${NB}.py" || exit $?
    SEED="$(sed -n 's/^[[:space:]]*obj_init_file[[:space:]]*=[[:space:]]*\([^#]*\).*/\1/p' \
        "${SCRIPT_DIR}/config_stepB_bin2.conf" | tr -d ' ' | head -1)"
    [ -f "${SEED}" ] || { echo "ERROR: the seed wrote no ${SEED}"; exit 1; }
    echo "  wrote ${SEED}"
else
    echo "=== rebuild seed SKIPPED (RUN_SEED=0) ==="
fi

# PASS 2, POSITIONS FREE ----------------------------------------------------
# path_out is rec/ht/baseline/pass2, a different tree from pass 1, so the two are
# comparable afterwards. bin 2 is again the only rung that reads a seed --
# the corrected one -- and the only one that applies correct3d_extra_file;
# bin 1 and bin 0 inherit everything through the checkpoint.
if [ "${RUN_PASS2}" = "1" ]; then
    echo "=== pass2 bin2 START $(date) ==="
    ${MPI} "${CODE_DIR}/stepB.py" "${SCRIPT_DIR}/config_stepB_bin2.conf" || exit $?
    echo "=== pass2 bin1 START $(date) ==="
    ${MPI} "${CODE_DIR}/stepB.py" "${SCRIPT_DIR}/config_stepB_bin1.conf" || exit $?
    echo "=== pass2 bin0 START $(date) ==="
    ${MPI} "${CODE_DIR}/stepB.py" "${SCRIPT_DIR}/config_stepB_bin0.conf" || exit $?
else
    echo "=== pass2 SKIPPED (RUN_PASS2=0) ==="
fi

echo "=== DONE $(date) ==="
for p in pass1 pass2; do
    f="${ROOT}/${p}/conv.csv"
    [ -f "$f" ] && printf '  %-6s %s\n' "$p" "$(tail -1 "$f")"
done
echo "  columns: iter,err,time,dobj2,dobj_rel"
