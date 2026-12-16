#!/usr/bin/env python
"""Emit the three rung configs of the PLAIN bin ladder -- no step 7.

    cd runs/direct
    python make_passes.py            # writes the three .conf files here
    python make_passes.py --show     # print the table and stop

    bin 2 -> bin 1 -> bin 0,  rho[pos] = 0.01 throughout,
    seeded from the UNCORRECTED Paganin seed, ht/obj_init.npy

WHY THIS RUN EXISTS, and why it is the default now rather than
`runs/baseline`'s two-pass ladder. `runs/baseline` freezes positions for a
first pass so that step 7 can measure the per-angle drift, rebuilds the seed
with that correction, and then runs the real ladder. STEP 7 CANNOT MEASURE
ANYTHING HERE, so all of that is machinery around a no-op.

`step7.py:284` is `d = project_chunked(cl, obj, nzc)`: it forward-projects
the checkpoint volume, so the stack it searches is self-consistent and the
true drift is EXACTLY ZERO by construction. The advisor's own
`poly_shifts/README.md:22-41` says so -- "it does not take measured
projections and tell you the drift of that scan... what it prints is how
much drift the method invents on this sample". No choice of objective or
knob can change that; there is no signal in a re-projection.

Measured on checkpoint_0512 across score-radius 0.40/0.55/0.75/1.00, degree
1-9, 625 and 2502 angles, 128 and 384 slices (`sweep_step7.py`): at degree
>= 2 the search grabs a CONSTANT HORIZONTAL offset of -3.7 unbinned px in
every single configuration, buying -0.02 nats of entropy for a 20% loss of
total variation. A constant horizontal shift is not a rigid object
translation -- that is dx*cos + dy*sin, which the gauge already removes --
it is a ROTATION AXIS offset, and smearing the axis concentrates the
grey-level histogram. Applying any of these corrections would add -3.7 px to
an axis measured at -55.41 by two independent methods.

POSITIONS ARE STILL REFINED, just not by step 7. rho[pos] = 0.01 finds the
drift from the DATA MISFIT, which is sample-independent and was separately
measured working: 0.70 px rms col, 0.28 px row of real per-angle motion,
plus the ~0.9 px of slow vertical drift that tracks time. That is the
mechanism this run relies on.

`runs/baseline` is KEPT as the template for a sample where step 7 does work
-- the two-pass structure, the correction handoff and the seed rebuild are
all correct, they just have nothing to carry here.

ONE FOLDER = ONE RUN, which is also how the data root is set. The configs
carry absolute paths, so a run on a different filesystem is a different
folder, not a flag on this one:

    cp -r runs/direct runs/polaris
    cd runs/polaris
    python make_passes.py --data-root /eagle/APS_IRI/cekmekci/silica_spheres

`--data-root` rewrites every occurrence of the default root, so `path`,
`path_out`, `obj_init_file` and `code_file` all move together. `raw_dir` is
left alone -- stage B never opens it, only the preprocessing notebooks do.

`../../config_stepB.conf` is the SINGLE SOURCE OF TRUTH for everything the
rungs share -- scans, keys, crop, geometry, rho[obj/prb/code/pos_code], the
Paganin knobs, rot_axis_offset. This script rewrites ONLY the keys that
differ per rung. Edit the base and re-run; edit a rung by hand and it
silently drifts from the base.
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, '..', '..', 'config_stepB.conf'))
DATA_ROOT = '/data3/cekmekci/silica_spheres'   # what config_stepB.conf says

# nchunk is sized so the GPU chunking pool (_pool_bytes_for, linear in
# nchunk) stays under 10 GiB on a 40 GB card. It MUST come down with the
# bin: 64 at bin 0 would ask for 75.9 GiB and OOM on the first chunk.
#
#   bin 2  nchunk  64 -> 4.74 GiB pool,  42 GB node RAM
#   bin 1  nchunk  16 -> 4.74 GiB pool, 192 GB
#   bin 0  nchunk   8 -> 9.48 GiB pool, 969 GB   <- check `free -g` first
#
# checkpoint_step scales with the bin too, and NOTHING PRUNES CHECKPOINTS.
# One is nobj^3 complex64, so 2.1 GB at bin 2, 16.8 GB at bin 1 and 134 GB at
# bin 0. Keeping 16 at bin 0 would write 2.1 TB for a single rung. At 64 the
# rung writes 4 of them (537 GB) and the whole two-pass ladder lands near
# 940 GB of checkpoints.
#
#   every start_iter and niter below MUST be a multiple of its rung's
#   checkpoint_step, or the rung writes nothing the next one can resume from
#   and run_passes.sh stops. 512/768/1024 are all multiples of 64.
#
# niter is CUMULATIVE: the loop is range(start_iter, niter).
#             nz   nobj  ncode  nchunk  ckpt
GRID = {2: (  512,   640,  1280,     64,   16),
        1: ( 1024,  1280,  2560,     16,   32),
        0: ( 2048,  2560,  5120,      8,   64)}

# 512 at bin 2, then 256 each. The coarse rung is cheap and the volume was
# still improving at 512 on the single-pass run, so it gets the budget;
# the finer rungs only refine what it hands them and cost 4-5x more per
# iteration.
#
# rho[pos] is 0.01 on every rung. There is no frozen first pass here --
# nothing downstream needs the drift kept out of the volume, because step 7
# is not run. See the module docstring.
#
#      name     bin  start  niter  rho_pos
RUNGS = [
    ('bin2',      2,     0,  1024,   0.01),
    ('bin1',      1,  1024,  1280,   0.01),
    ('bin0',      0,  1280,  1536,   0.01),
]
# bin 2 raised 512 -> 1024 on 2026-12-03; bin1/bin0 shifted to match, because
# niter is CUMULATIVE and each rung resumes the checkpoint the one above
# wrote. Every start_iter and niter is still a multiple of its rung's
# checkpoint_step (16 / 32 / 64), which it has to be or the next rung has
# nothing to resume from.

HEADER = """\
# ===========================================================================
# GENERATED by runs/direct/make_passes.py -- DO NOT EDIT.
#
# {title}
# Everything not listed below comes from config_stepB.conf; change it there
# and re-run `python make_passes.py`.
#
#   mpirun -np <ngpus> -mca opal_common_ucx_opal_mem_hooks 1 \\
#       ../../set_affinity_gpu.sh python ../../stepB.py {me}
#
# {resume}
# ===========================================================================

"""


def emit(name, b, start, niter, rho_pos, base, root):
    nz, nobj, ncode, nchunk, ckpt = GRID[b]
    me = f'config_stepB_{name}.conf'
    # path_out is left as the config's INTERPOLATED template, so the data
    # root lives in exactly one key (`rec`) and --data-root only has to move
    # that. The run name is this folder's name, so `cp -r runs/direct
    # runs/foo` plus a regenerate gives a run that cannot collide.
    run = os.path.basename(HERE)
    po = '%(rec)s/ht/%(run)s'
    seed = f'{root}/obj_init.npy'      # the plain Paganin seed, no correction
    # Deliberately empty. step 7 is not run here and a stale
    # correct_correct3D_extra.txt lying around must not be picked up: the
    # solver logs a missing file and carries on, but a PRESENT one is applied
    # silently, and on this sample it carries a -3.7 px rotation-axis error.
    extra = ''
    title = (f'bin={b} ({2**b}x{2**b})  --  positions FREE from the data '
             f'misfit (rho[pos]={rho_pos}), NO step-7 correction')
    resume = ('Starts from the Paganin seed. start_iter=0.' if start == 0 else
              f'Resumes checkpoint_{start:04}.h5 from the rung above.\n'
              f'# If the log does not say "Resuming from checkpoint", STOP.')

    # Move the whole tree first, so `path` and `code_file` -- which this
    # script does not otherwise touch -- follow path_out and the seed.
    body = base.replace(DATA_ROOT, os.path.dirname(root))
    rho = [v.strip() for v in
           re.search(r'^rho\s*=\s*([^#\n]*)', body, re.M).group(1).split(',')]
    rho[2] = str(rho_pos)
    for k, v in (('bin', b), ('nz', nz), ('n', nz), ('nzobj', nobj),
                 ('nobj', nobj), ('ncode', ncode), ('nchunk', nchunk),
                 ('start_iter', start), ('niter', niter),
                 ('checkpoint_step', ckpt),
                 ('rho', ', '.join(rho)), ('run', run), ('path_out', po),
                 ('obj_init_file', seed)):
        pat = re.compile(rf'^(\s*){k}(\s*)=\s*[^#\n]*', re.M)
        if not pat.search(body):
            raise SystemExit(f'config_stepB.conf: no `{k} =` line to rewrite')
        body = pat.sub(lambda m, v=v: f'{m.group(1)}{k}{m.group(2)}= {v} ',
                       body, count=1)
    # correct3d_extra_file may or may not already exist in the base
    pat = re.compile(r'^(\s*)correct3d_extra_file(\s*)=\s*[^#\n]*', re.M)
    line = f'correct3d_extra_file = {extra} '
    body = pat.sub(line, body, count=1) if pat.search(body) else body + '\n' + line + '\n'
    with open(os.path.join(HERE, me), 'w') as f:
        f.write(HEADER.format(title=title, me=me, resume=resume) + body)
    return me


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--show', action='store_true')
    p.add_argument('--resume', action='append', default=[], metavar='NAME=ITER',
                   help='override one rung\'s start_iter, e.g. --resume bin2=512, '
                        'to carry on from a checkpoint already on disk instead of '
                        'cold-starting. The LADDER SHAPE stays in RUNGS; this is '
                        'only for the sitting. find_latest_checkpoint globs '
                        'checkpoint_*{start_iter:04}.h5, so ITER must name a '
                        'checkpoint that exists or the rung silently restarts '
                        'from the seed.')
    p.add_argument('--data-root', default=DATA_ROOT,
                   help='parent of ht/ and holo/ (default %(default)s). '
                        'On Polaris: /eagle/APS_IRI/cekmekci/silica_spheres')
    a = p.parse_args()
    root = a.data_root.rstrip('/') + '/ht'
    print(f'data root  {a.data_root}')
    print(f'{"config":28} {"bin":>4} {"nz=n":>6} {"nobj":>6} '
          f'{"ncode":>6} {"nchunk":>7} {"start":>6} {"niter":>6} {"rho[pos]":>9} '
          f'{"ckpt":>5} {"ckpt GB":>8}')
    resume = dict(kv.split('=') for kv in a.resume)
    bad = set(resume) - {r[0] for r in RUNGS}
    if bad:
        raise SystemExit(f'--resume names no such rung: {sorted(bad)}')
    rungs = [(nm, bb, int(resume.get(nm, st)), ni, rp)
             for nm, bb, st, ni, rp in RUNGS]
    for nm, st in resume.items():
        print(f'resume     {nm} start_iter -> {st}')
    for name, b, st, ni, rp in rungs:
        nz, nobj, ncode, nc, ck = GRID[b]
        gb = (ni - st) / ck * nobj ** 3 * 8 / 1e9
        print(f'config_stepB_{name+".conf":15} {b:>4} {nz:>6} {nobj:>6} '
              f'{ncode:>6} {nc:>7} {st:>6} {ni:>6} {rp:>9} {ck:>5} {gb:>8.0f}')
    if a.show:
        return
    if not os.path.exists(BASE):
        raise SystemExit(f'missing {BASE}')
    base = open(BASE).read()
    print()
    for r in rungs:
        print('  wrote', emit(*r, base=base, root=root))


if __name__ == '__main__':
    sys.exit(main())
