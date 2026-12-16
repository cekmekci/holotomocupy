#!/bin/bash
# Move the existing results into the rec/ tree. ONE-SHOT, idempotent.
#
#     ./migrate_rec.sh            # show what would move, change nothing
#     ./migrate_rec.sh --go       # do it
#
# WHY. Until 2026-11-27 `path` and `path_out` were the same directory, so
# 176 GB of read-only input (codedHT.h5, obj_init.npy, codedholo.h5, the
# .npy seeds) sat in the same folder as checkpoints and conv.csv. Deleting
# results was therefore a per-file operation and one wrong glob cost a
# preprocessing pass. The configs now point path_out at a separate rec/
# tree, AtomiumS2_coded style:
#
#     silica_spheres/
#       ht/     codedHT.h5  obj_init.npy        READ ONLY
#       holo/   codedholo.h5  code_init.npy     READ ONLY
#       rec/
#         holo/stepA/     code.npy prb.npy checkpoints/ conv*.csv
#         ht/adhoc/       the un-named run that produced checkpoint_0512
#         ht/direct/      runs/direct
#         ht/baseline/    runs/baseline, with pass1/ pass2/ step7_out/
#
# `rec/ht/adhoc` is the run that config_stepB.conf itself wrote, before
# there were run names -- it is where checkpoint_0512 comes from, and
# config_stepB.conf's `run = adhoc` now names it so it is no longer an
# orphan sitting at the top of ht/.
#
# Everything here is `mv` WITHIN one filesystem, so it is a rename: instant
# even for the 42 GB of checkpoints, and reversible by moving it back. The
# script refuses to overwrite and refuses to touch the four input files.
set -uo pipefail

D=${D:-/data3/cekmekci/silica_spheres}
GO=0
[ "${1:-}" = "--go" ] && GO=1

# path_out = path, the old layout. These are what a run WROTE; everything
# else in ht/ and holo/ is input and must not move.
PRODUCTS="checkpoints checkpoints_tiff pos_errors pos_code_errors
          conv.csv conv_bin0.csv conv_bin1.csv conv_bin2.csv
          code.npy prb.npy"

die () { echo "FAIL  $*"; exit 1; }
[ -d "$D" ] || die "no $D"

moved=0; skipped=0
move_stage () {   # $1 = ht|holo   $2 = run name under rec/$1/
    local src="$D/$1" dst="$D/rec/$1/$2" p
    for p in $PRODUCTS; do
        [ -e "$src/$p" ] || continue
        if [ -e "$dst/$p" ]; then
            echo "  SKIP  $1/$p -- $dst/$p already exists"
            skipped=$((skipped + 1)); continue
        fi
        echo "  mv    $1/$p  ->  rec/$1/$2/$p"
        if [ "$GO" = 1 ]; then
            mkdir -p "$dst" || die "cannot create $dst"
            mv "$src/$p" "$dst/$p" || die "mv $src/$p failed"
        fi
        moved=$((moved + 1))
    done
}

echo "data root $D"
[ "$GO" = 1 ] || echo "DRY RUN -- pass --go to actually move anything"
echo
echo "stage A, holo/ -> rec/holo/stepA/   (code.npy and prb.npy are OUTPUTS)"
move_stage holo stepA
echo
echo "stage B, ht/ -> rec/ht/adhoc/       (the un-named run; checkpoint_0512)"
move_stage ht adhoc
echo

echo "left in place, READ ONLY inputs:"
for f in ht/codedHT.h5 ht/obj_init.npy holo/codedholo.h5 holo/code_init.npy; do
    [ -e "$D/$f" ] && printf '  %-24s %s\n' "$f" \
        "$(du -h --apparent-size "$D/$f" 2>/dev/null | cut -f1)"
done
echo
echo "$moved to move, $skipped skipped"
if [ "$GO" = 1 ]; then
    echo
    echo "NOW CHECK: ../../experimental/silica_spheres is the only place that"
    echo "names these paths. build_nb.py's PRB_A and build_nb_ablation.py's"
    echo "PATH_CODE point at rec/holo/stepA/ and both notebooks must be"
    echo "REBUILT before they are run again."
fi
