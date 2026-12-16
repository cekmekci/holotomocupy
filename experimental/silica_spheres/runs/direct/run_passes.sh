#!/bin/bash
# The plain bin ladder, end to end. No step 7.
#
#     ./run_passes.sh                  bin2 -> bin1 -> bin0
#     ./run_passes.sh --from bin1      bin2 is already done
#     ./run_passes.sh --only bin0      just the finest rung
#     ./run_passes.sh --dry-run        print the plan and stop
#     NP=4 ./run_passes.sh             force the rank count
#
# rho[pos] = 0.01 on every rung: positions ARE refined, from the data
# misfit, which is the only mechanism on this sample that measures anything
# real (0.70 px rms col, 0.28 px row). What is gone is step 7.
#
# WHY STEP 7 IS GONE. `step7.py:284` forward-projects the checkpoint volume,
# so the stack it searches is self-consistent and the true drift is exactly
# zero by construction -- the advisor's poly_shifts/README.md:22-41 says so.
# Swept over score-radius 0.40-1.00 x degree 1-9 x 625/2502 angles x 128/384
# slices on checkpoint_0512 (../../sweep_step7.py): at degree >= 2 it grabs a
# constant -3.7 unbinned px horizontal offset every time, which is a ROTATION
# AXIS error, and pays 20% of the total variation for 0.02 nats of entropy.
# `runs/baseline` keeps the two-pass machinery for a sample where it works.
#
# Configs come from `python make_passes.py`; edit ../../config_stepB.conf and
# regenerate rather than editing them.
#
# WHAT THIS GUARDS, because it fails SILENTLY:
#
#   * find_latest_checkpoint globs checkpoint_*{start_iter:04}.h5 and returns
#     None if it is absent -- the rung then COLD-STARTS from the seed with no
#     error, throwing away the rung above it.
set -uo pipefail

cd "$(dirname "$0")" || exit 1
TOP=../..
RUNGS="bin2 bin1 bin0"
FROM=; ONLY=; DRY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --from) FROM=$2; shift 2 ;;
        --only) ONLY=$2; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        *) echo "unknown option $1"; exit 2 ;;
    esac
done
NP=${NP:-$(nvidia-smi -L | wc -l)}
MCA="-mca opal_common_ucx_opal_mem_hooks 1"
export OMPI_MCA_opal_common_ucx_opal_mem_hooks=1

die () { echo "FAIL  $*"; exit 1; }
val () { sed -n "s/^[[:space:]]*$2[[:space:]]*=[[:space:]]*\([^#]*\).*/\1/p" "$1" | tr -d ' ' | head -1; }

# path_out is `%(rec)s/ht/%(run)s` in the config, so sed cannot read it --
# configparser's BasicInterpolation expands it. Ask the SOLVER'S OWN parser
# rather than reimplementing that here, which is the only way this can never
# disagree with where stepB.py actually writes.
pathout () {
    PYTHONPATH="$TOP/../../src" python -c \
        'import sys; from holotomocupy.config import parse_args_coded
print(parse_args_coded(sys.argv[1]).path_out)' "$1"
}

rung () {   # run one config, checking the checkpoint it needs and the one it writes
    local cfg=$1 po st ni want made log
    po=$(pathout "$cfg"); st=$(val "$cfg" start_iter); ni=$(val "$cfg" niter)
    [ -n "$po" ] || die "could not resolve path_out from $cfg"
    if [ "$st" -gt 0 ]; then
        want=$(printf '%s/checkpoints/checkpoint_%04d.h5' "$po" "$st")
        [ -f "$want" ] || die "$cfg needs $(basename "$want") and it is absent -- it would COLD-START"
        echo "  ok    resumes $(basename "$want")"
    fi
    echo "  === $cfg : iterations $st -> $ni"
    # The log goes WITH THE RESULTS, not next to the config: a result
    # directory that carries its own logs can be archived or handed over on
    # its own, and the repo stays free of run output. mkdir because tee
    # opens the file before the solver creates path_out.
    mkdir -p "$po" || die "cannot create $po"
    local log="$po/log_${cfg%.conf}.txt"
    mpirun -np "$NP" $MCA "$TOP/set_affinity_gpu.sh" python "$TOP/stepB.py" "$cfg" \
        2>&1 | tee "$log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || die "$cfg exited non-zero"
    if [ "$st" -gt 0 ] && ! grep -q 'Resuming from checkpoint' "$log"; then
        die "$cfg never logged 'Resuming from checkpoint' -- it cold-started"
    fi
    made=$(printf '%s/checkpoints/checkpoint_%04d.h5' "$po" "$ni")
    [ -f "$made" ] || die "$cfg finished but did not write $(basename "$made")"
    echo "  done  -> $(basename "$made")"
}

# Pick the rungs to run. --only wins; --from drops everything before it.
if [ -n "$ONLY" ]; then
    case " $RUNGS " in *" $ONLY "*) RUNGS=$ONLY ;;
        *) die "--only must be one of: $RUNGS" ;; esac
elif [ -n "$FROM" ]; then
    case " $RUNGS " in *" $FROM "*) RUNGS=${RUNGS#*$FROM}; RUNGS="$FROM$RUNGS" ;;
        *) die "--from must be one of: $RUNGS" ;; esac
fi

for r in $RUNGS; do
    [ -f "config_stepB_$r.conf" ] || die "missing config_stepB_$r.conf -- run: python make_passes.py"
done
# The configs own the data root (make_passes.py --data-root), so read it back
# out of one of them rather than keeping a second copy here that can drift.
OUT=$(pathout config_stepB_bin2.conf)
[ -n "$OUT" ] || die "could not read path_out from config_stepB_bin2.conf"

echo "ranks $NP   rungs: $RUNGS"
echo "output $OUT"
[ "$DRY" -eq 1 ] && { echo "dry run, stopping"; exit 0; }

for r in $RUNGS; do
    rung "config_stepB_$r.conf"
done

echo
echo "=== misfit"
[ -f "$OUT/conv.csv" ] && printf '  %s\n' "$(tail -1 "$OUT/conv.csv")"
echo "  columns: iter,err,time,dobj2,dobj_rel"
echo "done"
