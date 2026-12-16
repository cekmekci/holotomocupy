#!/bin/bash
# The two-pass ladder, end to end.
#
#     ./run_passes.sh                  everything
#     ./run_passes.sh --from step7     skip pass 1, start at the drift measurement
#     ./run_passes.sh --only pass1     just pass 1
#     ./run_passes.sh --dry-run        print the plan and stop
#     NP=3 ./run_passes.sh             force the rank count
#
#     pass1   bin2 -> bin1        rho[pos] = 0, positions FROZEN
#     step7                       measure the per-angle drift
#     seed                        rebuilt WITH that correction
#     pass2   bin2 -> bin1 -> 0   rho[pos] = 0.01
#
# Configs come from `python make_passes.py`; edit ../../config_stepB.conf and
# regenerate rather than editing them.
#
# WHAT THIS GUARDS, because each one fails SILENTLY:
#
#   * find_latest_checkpoint globs checkpoint_*{start_iter:04}.h5 and returns
#     None if it is absent -- the rung then COLD-STARTS from the seed with no
#     error, throwing away the rung above it.
#   * a missing correct3d_extra_file logs "no ..., positions unchanged" and
#     carries on, so pass 2 degrades into pass 1 with pos unfrozen.
#   * the SEED and the SOLVER must apply the SAME correction, or the data
#     term rebuilds the object at its own positions -- two offset copies.
#
# EXPECTATION, not a promise. Every step7 correction measured on this sample
# lowers total variation by 25-27%, and a ground-truth test recovers only
# 49.5% of a known injected drift. Pass 2 may look WORSE than pass 1. That
# comparison is the point of running both.
set -uo pipefail

cd "$(dirname "$0")" || exit 1
TOP=../..
NB=seed_pass2_paganin.ipynb
# OUT7 and ROOT are set below, from the configs -- they live in the RESULTS
# tree now, not next to this script.
FROM=pass1; ONLY=; DRY=0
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
GPU0=${CUDA_VISIBLE_DEVICES:-0}

die () { echo "FAIL  $*"; exit 1; }
val () { sed -n "s/^[[:space:]]*$2[[:space:]]*=[[:space:]]*\([^#]*\).*/\1/p" "$1" | tr -d ' ' | head -1; }

# path_out is `%(rec)s/ht/%(run)s/passN` in the config, so sed cannot read it
# -- configparser's BasicInterpolation expands it. Ask the SOLVER'S OWN
# parser rather than reimplementing that here, which is the only way this can
# never disagree with where stepB.py actually writes.
pathout () {
    PYTHONPATH="$TOP/../../src" python -c \
        'import sys; from holotomocupy.config import parse_args_coded
print(parse_args_coded(sys.argv[1]).path_out)' "$1"
}

want () {   # should stage $1 run?
    [ -n "$ONLY" ] && { [ "$ONLY" = "$1" ] && return 0 || return 1; }
    case "$FROM" in
        pass1) return 0 ;;
        step7) [ "$1" = pass1 ] && return 1 || return 0 ;;
        seed)  case "$1" in pass1|step7) return 1 ;; *) return 0 ;; esac ;;
        pass2) [ "$1" = pass2 ] && return 0 || return 1 ;;
        *) die "--from must be pass1, step7, seed or pass2" ;;
    esac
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
    log="$po/log_${cfg%.conf}.txt"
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

for c in config_stepB_p1_bin2.conf config_stepB_p1_bin1.conf \
         config_stepB_bin2.conf config_stepB_bin1.conf config_stepB_bin0.conf; do
    [ -f "$c" ] || die "missing $c -- run: python make_passes.py"
done
# The configs own the data root (make_passes.py --data-root), so read them
# back out rather than keeping a second copy here that can drift. ROOT is the
# run's results directory, rec/ht/<run>, holding pass1/ pass2/ step7_out/.
ROOT=$(dirname "$(pathout config_stepB_bin2.conf)")
[ -n "$ROOT" ] || die "could not read path_out from config_stepB_bin2.conf"
OUT7="$ROOT/step7_out"

echo "ranks $NP   from '$FROM'${ONLY:+   only '$ONLY'}"
echo "pass1 -> $ROOT/pass1     pass2 -> $ROOT/pass2"
[ "$DRY" -eq 1 ] && { echo "dry run, stopping"; exit 0; }

if want pass1; then
    echo "=== PASS 1, positions frozen"
    rung config_stepB_p1_bin2.conf
    rung config_stepB_p1_bin1.conf
fi

if want step7; then
    echo "=== STEP7, drift from pass 1's bin-1 checkpoint"
    rm -rf "$OUT7"; mkdir -p "$OUT7"
    CUDA_VISIBLE_DEVICES=$GPU0 mpirun -np 1 $MCA python "$TOP/step7.py" \
        config_stepB_p1_bin1.conf --score-radius 0.55 --nslice 128 \
        --out "$OUT7" 2>&1 | tee "$OUT7/log_step7.txt"
    [ -f "$OUT7/correct_correct3D_extra.txt" ] || die "step7 wrote no correction"
    echo "  done  $(wc -l < "$OUT7/correct_correct3D_extra.txt") rows"
fi

if want seed; then
    echo "=== SEED for pass 2, baking in the correction"
    [ -f "$OUT7/correct_correct3D_extra.txt" ] || die "no $OUT7/correct_correct3D_extra.txt"
    # The notebook does sys.path.insert('.') and '../../src', so it only
    # imports when the cwd is experimental/silica_spheres -- which is also
    # why it is flattened to a script and not fed to `nbconvert --execute`,
    # whose kernel cwd is the notebook's own directory. See nb2py.py.
    RUN=runs/baseline
    ( cd "$TOP" \
      && FORCE=1 python build_nb_paganin.py "$RUN/config_stepB_bin2.conf" "$RUN/$NB" \
      && python nb2py.py "$RUN/$NB" "$RUN/${NB%.ipynb}.py" ) >/dev/null \
        || die "could not build $NB"
    mkdir -p "$ROOT/pass2" || die "cannot create $ROOT/pass2"
    SEEDLOG="$ROOT/pass2/log_seed.txt"
    ( cd "$TOP" && CUDA_VISIBLE_DEVICES=$GPU0 MPLBACKEND=Agg \
        python "$RUN/${NB%.ipynb}.py" ) 2>&1 | tee "$SEEDLOG"
    [ "${PIPESTATUS[0]}" -eq 0 ] || die "the seed script exited non-zero"
    [ -f "$ROOT/pass2/obj_init.npy" ] || die "the seed wrote no obj_init.npy"
    grep -q 'correct3d_extra.*applied' "$SEEDLOG" \
        || die "the seed did NOT bake in the correction: $(grep -m1 correct3d_extra "$SEEDLOG" || echo '(nothing logged)')"
    echo "  $(grep -m1 correct3d_extra "$SEEDLOG")"
fi

if want pass2; then
    echo "=== PASS 2, positions free"
    rung config_stepB_bin2.conf
    rung config_stepB_bin1.conf
    rung config_stepB_bin0.conf
fi

echo
echo "=== misfit"
for p in pass1 pass2; do
    [ -f "$ROOT/$p/conv.csv" ] && printf '  %-6s %s\n' "$p" "$(tail -1 "$ROOT/$p/conv.csv")"
done
echo "  columns: iter,err,time,dobj2,dobj_rel"
echo "done"
