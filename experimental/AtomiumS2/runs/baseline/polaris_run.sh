#!/bin/bash
#PBS -A APS_IRI
#PBS -l select=10:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:eagle
#PBS -l walltime=2:00:00
#PBS -q prod
#PBS -N AtomS2md_baseline
#PBS -j oe
#PBS -m be
#PBS -M cekmekci@anl.gov


# ===========================================================================
# AtomiumS2, MULTI-DISTANCE -- four planes, no coded aperture.  ESRF ID16A,
# 33.35 keV, 1800 angles x 4 distances.
# THE RECONSTRUCTION LADDER, AS ONE JOB, TWO PASSES:
#
#     qsub polaris_run.sh
#
# This is the COMPARISON ARM for ../../../AtomiumS2_coded, which images the
# same sample with ONE distance and a moving coded aperture over 7200 angles.
# The two scans are dose-matched by construction (1800 x 4 = 7200 = 7200 x 1
# frames, 0.2 s each, same detector, same z1 for the first plane, both at
# 7.0005 nm), so everything on THIS side of the pipeline is copied from that
# folder -- the rung schedule, nchunk, lam_laplacian, rho, model, the step-7
# invocation, this job script.  See config_step6_bin2_nopos.conf for the full
# list and for what necessarily differs.
#
# To run only part of it -- resuming after a preemption, or redoing one rung
# -- set the RUN_* stage switches (see "which stages run" below), e.g.
#
#     qsub -v RUN_PASS1=0,RUN_STEP7=0 polaris_run.sh      # pass 2 only
#
# rather than commenting the mpiexec lines out: the
# correct_correct3D_extra.txt handling has to know whether step 7 will run,
# and a commented-out line is invisible to the shell.  Within a stage, each
# mpiexec still ends in `|| exit $?` so a failure stops the job instead of
# letting the next rung seed itself from a checkpoint that was never written.
#
# STEP 6 AND STEP 7 RUN HERE.  Everything upstream -- stages 1-5 of
# steps15.py -- is done on tomo5, which is the only machine with /data3
# raw-scan access, and its products are transferred to eagle before this is
# submitted.  After the slim copy described in ../../README.md:
#
#     AtomiumS2_HT_007nm.h5       ~159 GB   pdata{k}_{0,1,2}, pref{,_end}_{0,1,2},
#                                           cshifts_final, shrink, theta, geometry
#     AtomiumS2_HT_007nm_obj.h5     4.4 GB  the bin-2 Paganin+FBP seed
#
# Both are SHARED between runs and are never written to by this job.  Only the
# bin-2 rungs read the seed; bin 1 and bin 0 inherit the object through the
# checkpoint handoff, which is why step 5 only builds the bin-2 level
# (start_level_rec=2 in ../../config_steps15.conf).
#
# THERE IS NO SEED-REBUILD STAGE, unlike the coded job.  The coded stage 5
# folds pos_obj into the Paganin seed, so a corrected position set has to be
# re-seeded to stay geometrically consistent with it.  Here
# Reader.read_pos adds correct3d_extra to the positions at READ time
# (reader.py:287) and the seed is untouched, so pass 2 is an ordinary restart.
# RUN_SEED does not exist here; do not add it.
#
# ONE FOLDER = ONE RUN.  This script and its five configs define a single run,
# named by the `run=` key at the top of every config in this folder.  To make
# another run:
#
#     cp -r runs/baseline runs/<new>
#     sed -i 's/^run=.*/run=<new>/'                 runs/<new>/*.conf
#     sed -i 's/^#PBS -N .*/#PBS -N AtomS2md_<new>/' runs/<new>/polaris_run.sh
#     # then edit ONLY the parameter the run is about
#
# PASS 1, POSITIONS FROZEN (config_step6_bin{2,1}_nopos.conf, path_out
# rec/<run>/pass1).  bin 2 starts fresh from the Paganin seed; bin 1 resumes
# through the checkpoint bin 2 wrote.  rho[pos]=0 on both, so step 7 gets a
# volume whose drift has NOT been refined away -- which is the only kind it
# can honestly measure against.
#
#     step6   config_step6_bin2_nopos.conf   iter   0 -> 256   (niter=257)
#     step6   config_step6_bin1_nopos.conf   iter 256 -> 512   (niter=513)
#
# STEP 7 reads the pass-1 bin-1 checkpoint, fits the per-angle drift by
# entropy autofocus, and writes correct_correct3D_extra.txt next to the
# configs.
#
# PASS 2 (config_step6_bin{2,1,0}.conf, path_out rec/<run>/refined) -- an
# ordinary restart.  correct3d_extra=1 on all three, but only bin 2 actually
# reads the file: Reader.read_pos runs solely at start_iter=0, and bin 1 and
# bin 0 inherit the corrected positions through the checkpoint.
#
#     step6   config_step6_bin2.conf   iter   0 -> 256   (niter=257)
#     step6   config_step6_bin1.conf   iter 256 -> 512   (niter=513)
#     step6   config_step6_bin0.conf   iter 512 -> 768   (niter=769)
#
# WALLTIME IS A GUESS UNTIL MEASURED.  3 h is what the coded ladder asked for
# on 24 nodes; this arm has ~2.1x the tomography volume (3264^3 vs 2560^3) on
# 10 nodes.  Measure before committing to the full ladder:
#     qsub -v RUN_STEP7=0,RUN_PASS2=0 polaris_run.sh
# then read s/iter off rec/<run>/pass1/conv.csv and set walltime from it.
#
# MEMORY.  Host PINNED memory is the binding constraint at bin 0, not the GPU:
# ~39 GB/rank, ~157 GB/node on 10 nodes x 4 ranks, against 512 GB.  See
# config_step6_bin0.conf for the breakdown.  Fewer than ~4 nodes will not fit.
#
# RESUME IS MANUAL, per pass.  find_latest_checkpoint globs
# checkpoint_*{start_iter:04}.h5 and returns None when start_iter == 0, so it
# finds the checkpoint you NAME, not the newest on disk.  After a preemption:
# `ls {path_out}/checkpoints/`, set start_iter in the config to the highest
# checkpoint_NNNN, set the RUN_* switches to skip what finished, resubmit.
# The same keying is what makes the bin2->bin1->bin0 handoff work within each
# pass, so it is not a bug to fix.
#
# CREATE AND STRIPE BOTH OUTPUT DIRECTORIES before the first run -- eagle
# defaults to one OST and a bin-0 checkpoint is 278 GB.  lfs setstripe does
# NOT create missing parents, so mkdir first.  With R=the `rec` key and
# N=the `run` key from the configs:
#     mkdir -p $R/$N/pass1 $R/$N/refined
#     lfs setstripe -c 8 -S 16M $R/$N/pass1
#     lfs setstripe -c 8 -S 16M $R/$N/refined
# Budget ~2.8 TB of checkpoints for the full ladder; nothing prunes them.
# ===========================================================================

# --- user configuration ---
# Software environment (modules + conda env). See the Polaris setup notes.
HTC_ENV=${HTC_ENV:-"${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}/../../../polaris_env.sh"}
# HEALTHCHECK=0  skips the ~30 s GPU probe;  RUN_NODES=N  uses N healthy nodes.
# PREFLIGHT=0    skips the input check (it is seconds; leave it on).
# --------------------------

# --- which stages run.  1 = run, 0 = skip -----------------------------------
# These REPLACE commenting out the mpiexec lines, because the
# correct_correct3D_extra.txt handling below has to know whether step 7 is
# going to run: if it is, the old file is about to be overwritten and must be
# backed up; if it is not, that same file is pass 2's INPUT and must be left
# exactly where it is.  A commented-out line is invisible to the shell, so
# that distinction cannot be made by commenting.
#
#   full ladder from scratch   qsub polaris_run.sh
#   pass 1 only, to time it:   qsub -v RUN_STEP7=0,RUN_PASS2=0 polaris_run.sh
#   pass 2 only, reusing an existing correct_correct3D_extra.txt:
#                              qsub -v RUN_PASS1=0,RUN_STEP7=0 polaris_run.sh
#   redo step 7 only:          qsub -v RUN_PASS1=0,RUN_PASS2=0 polaris_run.sh
RUN_PASS1=${RUN_PASS1:-1}   # step6 bin2_nopos -> bin1_nopos, positions frozen
RUN_STEP7=${RUN_STEP7:-1}   # autofocus         -> correct_correct3D_extra.txt
RUN_PASS2=${RUN_PASS2:-1}   # step6 bin2 -> bin1 -> bin0
echo "stages: PASS1=${RUN_PASS1} STEP7=${RUN_STEP7} PASS2=${RUN_PASS2}"
# --------------------------

NNODES=$(wc -l < $PBS_NODEFILE)
NRANKS=4          # one rank per Polaris A100
NTHREADS=4
NDEPTH=8
export NTOTRANKS=$(( NNODES * NRANKS ))

# Directory the job was submitted from (PBS_O_WORKDIR when submitted via qsub;
# falls back to the script's own directory for local ./polaris_run.sh testing).
# Plain $(pwd) does NOT work: PBS starts the job in $HOME, not where you qsub'd.
# SCRIPT_DIR is THIS RUN's folder: its five configs, its
# correct_correct3D_extra.txt, its PBS log.  CODE_DIR is the shared python, two
# levels up -- step6.py and friends are not copied per run.  rec_dir holds
# gpu_healthcheck.sh and polaris_env.sh.
SCRIPT_DIR="${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"   # runs/<run>/
CODE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"                                  # AtomiumS2/
rec_dir="$(cd "${SCRIPT_DIR}/../../.." && pwd)"                                # experimental/

cd "${rec_dir}"
exec > >(tee "${SCRIPT_DIR}/pbs-${PBS_JOBID}.out") 2>&1

echo "Sample dir:  ${SCRIPT_DIR}"
echo "Rec dir:     ${rec_dir}"
echo "Jobid: $PBS_JOBID"
echo "Running on host: $(hostname)"
echo "Running on nodes: $(cat $PBS_NODEFILE)"
echo "NUM_OF_NODES=${NNODES}  TOTAL_NUM_RANKS=${NTOTRANKS}  RANKS_PER_NODE=${NRANKS}"

# Modules + conda env. polaris_env.sh loads PrgEnv-gnu, cray-mpich,
# cudatoolkit, cray-hdf5-parallel and activates the holotomocupy env; it must
# be sourced inside the job, not just at install time, or the cray-mpich-linked
# mpi4py and h5py will not find their libraries.
[ -r "${HTC_ENV}" ] || { echo "ERROR: HTC_ENV not readable: ${HTC_ENV}"; exit 1; }
source "${HTC_ENV}"
echo "python: $(which python)"

# Preflight each config right before IT runs, not all five upfront:
# bin1_nopos's checkpoint dependency (checkpoint_0512.h5) does not exist until
# bin2_nopos has actually run, so checking it before bin2_nopos even starts
# would abort a from-scratch submission at the very first checkpoint handoff,
# every time.  A paganin mismatch or a missing pdata level still costs seconds
# here instead of a node-hour, just one stage at a time.
preflight () {
    [ "${PREFLIGHT:-1}" = "1" ] || return 0
    python "${CODE_DIR}/preflight.py" "${SCRIPT_DIR}/$1" || {
        echo "ERROR: preflight failed for $1; aborting."; exit 1; }
}

# correct_correct3D_extra.txt.  Step 7 WRITES it; pass 2 READS it.
#
#   RUN_STEP7=1  step 7 is about to overwrite it, so move the old one aside
#                with a timestamp rather than losing it.  Never an error.
#   RUN_STEP7=0  the file IS the input to pass 2, so leave it alone -- but
#                fail loudly if pass 2 wants it and it is not there, instead
#                of letting Reader silently reconstruct with no correction.
EXTRA="${SCRIPT_DIR}/correct_correct3D_extra.txt"
if [ "${RUN_STEP7}" = "1" ]; then
    if [ -f "${EXTRA}" ]; then
        BAK="${EXTRA}.bak.$(date +%Y%m%d-%H%M%S)"
        mv "${EXTRA}" "${BAK}" || { echo "ERROR: could not back up ${EXTRA}"; exit 1; }
        echo "NOTE: step 7 will rewrite correct_correct3D_extra.txt; previous one kept as $(basename "${BAK}")"
    fi
elif [ "${RUN_PASS2}" = "1" ] && [ ! -f "${EXTRA}" ]; then
    echo "ERROR: RUN_STEP7=0 and RUN_PASS2=1, but ${EXTRA} does not exist."
    echo "       Pass 2's configs name it via correct3d_extra_file, and a missing"
    echo "       file means the ladder would run with NO drift correction at all."
    echo "       Either run step 7 (RUN_STEP7=1) or put the file in place first."
    exit 1
fi

# Drop nodes whose GPUs cannot take a CUDA context. PBS has no Slurm-style
# --exclude -- `-l select=` can pin a host but cannot negate one -- so a node
# that comes up with cudaErrorDevicesUnavailable can only be filtered from
# inside the job. Must run AFTER polaris_env.sh: the probe needs cupy.
HOSTOPT=""
if [ "${HEALTHCHECK:-1}" = "1" ]; then
    GOOD="${SCRIPT_DIR}/nodes.good.${PBS_JOBID}"
    bash "${rec_dir}/gpu_healthcheck.sh" "${GOOD}" "${NRANKS}" "${RUN_NODES:-1}" || { echo "ERROR: too few healthy nodes in this allocation; aborting."; exit 1; }
    head -n "${RUN_NODES:-$(wc -l < "${GOOD}")}" "${GOOD}" > "${GOOD}.run"
    NNODES=$(wc -l < "${GOOD}.run")
    export NTOTRANKS=$(( NNODES * NRANKS ))
    HOSTOPT="--hostfile ${GOOD}.run"
    echo "Running on ${NNODES} healthy nodes  TOTAL_NUM_RANKS=${NTOTRANKS}"
fi

MPI="mpiexec ${HOSTOPT} -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} ${CODE_DIR}/set_affinity_gpu_polaris.sh python"

# --- the pipeline -----------------------------------------------------------

# PASS 1, POSITIONS FROZEN -----------------------------------------------
# bin 2 is the only pass-1 rung with start_iter=0, so the only one that reads
# the Paganin seed; bin 1 inherits object, probe and positions through the
# checkpoint.  pos does not move in either (rho[pos]=0).
if [ "${RUN_PASS1}" = "1" ]; then
    preflight config_step6_bin2_nopos.conf
    echo "=== pass1 bin2 START $(date) ==="
    ${MPI} "${CODE_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin2_nopos.conf" || exit $?

    preflight config_step6_bin1_nopos.conf
    echo "=== pass1 bin1 START $(date) ==="
    ${MPI} "${CODE_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin1_nopos.conf" || exit $?
else
    echo "=== pass1 SKIPPED (RUN_PASS1=0) ==="
fi

# STEP 7 -----------------------------------------------------------------
# Fits the per-angle drift and writes correct_correct3D_extra.txt next to the
# configs -- picked up by config_step6_bin2.conf below via
# correct3d_extra_file.  Splits z slices over the ranks and allreduces the
# 256-bin histogram, so the answer does not depend on -n.  -n is capped at 8:
# a vertical shift mixes z, so every rank repeats it, and that cost does not
# amortize past a handful of ranks.
#
# --iter 512: the pass-1 bin-1 checkpoint (start_iter=256, niter=513 in
# config_step6_bin1_nopos.conf).  --bin 0: search on the native bin-1 grid.
# --ntheta 1800: ALL acquired angles, and it must equal pass 1's own angle
# count.  scan_theta picks its search angles on an even stride over the FULL
# raw scan, independent of which angles the checkpoint was built from, so a
# mismatch forward-projects the volume at angles it has no information about
# and makes the search diverge -- confirmed on the coded toy ladder.
#
# --score-radius 0.75 matches the coded job and is not a tuning knob there:
# at the default 1.0 that search ran away to 6071 px on a 1280 grid and
# returned a destroyed volume.  The volume carries rotationally-symmetric
# features near the rim -- the edge of the measured data and step 5's FBP
# apodisation at r = sqrt(mask_r) = 0.949 -- which no per-angle drift can
# sharpen but a runaway one smears flat, for far more entropy than genuinely
# focusing the sample is worth.  Here the measured data reaches only
# r = n/nobj = 2048/3264 = 0.63, so if anything 0.75 is generous; check the
# fitted amplitude against the coded arm's own correct_correct3D_extra.txt
# before trusting pass 2.
if [ "${RUN_STEP7}" = "1" ]; then
    echo "=== step7 START $(date) ==="
    STEP7RANKS=$(( NTOTRANKS < 8 ? NTOTRANKS : 8 ))
    mpiexec ${HOSTOPT} -n ${STEP7RANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} "${CODE_DIR}/set_affinity_gpu_polaris.sh" python "${CODE_DIR}/step7.py" "${SCRIPT_DIR}/config_step6_bin1_nopos.conf" --iter 512 --bin 0 --ntheta 1800 --score-radius 0.75 || exit $?
else
    echo "=== step7 SKIPPED (RUN_STEP7=0), reusing $(basename "${EXTRA}") ==="
fi

# PASS 2, REFINED -----------------------------------------------------------
if [ "${RUN_PASS2}" = "1" ]; then
    preflight config_step6_bin2.conf
    echo "=== pass2 bin2 START $(date) ==="
    ${MPI} "${CODE_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin2.conf" || exit $?

    preflight config_step6_bin1.conf
    echo "=== pass2 bin1 START $(date) ==="
    ${MPI} "${CODE_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin1.conf" || exit $?

    preflight config_step6_bin0.conf
    echo "=== pass2 bin0 START $(date) ==="
    ${MPI} "${CODE_DIR}/step6.py" "${SCRIPT_DIR}/config_step6_bin0.conf" || exit $?
else
    echo "=== pass2 SKIPPED (RUN_PASS2=0) ==="
fi

echo "=== DONE $(date) ==="
