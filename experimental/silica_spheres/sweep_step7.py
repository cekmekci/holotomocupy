#!/usr/bin/env python
"""How much drift does step 7 INVENT, as a function of its configuration?

    PYTHONPATH=../../src python sweep_step7.py config_stepB.conf --iter 512

READ THIS BEFORE READING THE TABLE. step7 searches a stack it makes itself:
`d = project_chunked(cl, obj, nzc)` in `step7.py:284` forward-projects the
checkpoint volume, so the stack is self-consistent and **the true drift is
exactly zero**. The advisor's own `poly_shifts/README.md` says so --

    "It does not take measured projections and tell you the drift of that
     scan... What it prints is therefore not the scan's drift -- it is how
     much drift the method invents on this sample."

So every number in the `invented` column below is an ERROR, and the best
configuration is the one closest to zero. This sweep cannot tell you whether
a correction helps the real reconstruction; nothing that searches a
re-projection can. It tells you which knobs keep the method honest, and how
far below the invented floor a real answer would have to sit to be audible.

WHAT IS SWEPT, and why these two knobs.

  --score-radius   The seed carries two rotationally-symmetric features no
                   per-angle drift can sharpen but a runaway one can smear
                   flat: the data-edge bowl at r = n/nobj and the FBP
                   apodisation ring at r = sqrt(mask_r). Trimming the scored
                   disc is what stops the optimiser scoring them.
  degree           Truth is zero, so every free direction is a direction to
                   invent in. `fit_drift` is a coarse-to-fine ladder from
                   degree 1 up, and each rung's answer is already in the
                   trace -- so ONE fit at --deg gives every lower degree for
                   free. That is why this is cheap enough to sweep at all.

WHAT IS REPORTED, per (radius, degree):

  entropy       what the search minimised, against no correction (negative
                means it "improved")
  invented      rms of the found drift with the rigid-object gauge removed,
                in UNBINNED object px. Truth is 0. Compare it against the
                ~0.9 px of real slow vertical drift that rho[pos] measures:
                a floor above that means the method cannot see the signal.
  dc_x          the CONSTANT horizontal part of what it found, which is the
                piece `invented` is almost entirely made of. A constant
                horizontal shift of every projection is NOT a rigid object
                translation -- that would be dx*cos(theta) + dy*sin(theta),
                a sinusoid -- it is a ROTATION AXIS offset, and it is the
                cheapest blur the optimiser can buy. Watching this column is
                how you see that the search is moving the axis rather than
                focusing anything.
  var_y, var_x  std of what is left after dc_x, i.e. the actual per-angle
                wobble it claims. This is the only column that could ever
                carry real drift.
  gauge         fraction of the found drift that is a rigid object shift,
                i.e. unobservable. `free_basis` projects the gauge out of
                the search space, so this is 0 by construction and is here
                only as an assertion that it still is.
  TV            total variation of the mid slice, relative. NEGATIVE MEANS
                BLURRED. Entropy is a histogram measure and blur concentrates
                a histogram, so a configuration can buy entropy with blur;
                this column is what catches it.
"""
import argparse
import os
import sys
import time

import numpy as np
import cupy as cp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src'))

from holotomocupy.autofocus import (Focus, ShiftFourier, fit_drift,     # noqa: E402
                                    grey_range, legendre, project_chunked,
                                    rigid_part)
from holotomocupy.config import parse_args_coded                        # noqa: E402
from holotomocupy.tomo import Tomo                                      # noqa: E402
import step7 as s7                                                      # noqa: E402


def tv(img):
    """Total variation. Falls when the picture blurs, which is the point."""
    return float(np.abs(np.diff(img, axis=0)).sum()
                 + np.abs(np.diff(img, axis=1)).sum())


def rung_bounds(rungs):
    """[(deg, lo, hi)] slices of fc.trace, one per coarse-to-fine rung."""
    out, a = [], 0
    for r in rungs:
        out.append((r['deg'], a, a + r['nfev']))
        a += r['nfev']
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('config', nargs='?', default='config_stepB.conf')
    p.add_argument('--iter', type=int, default=0,
                   help='checkpoint iteration; 0 = the newest on disk')
    p.add_argument('--bin', type=int, default=0,
                   help='extra binning of the checkpoint grid for the search')
    p.add_argument('--nslice', type=int, default=128)
    p.add_argument('--ntheta', type=int, default=None, help='default: scan/4')
    p.add_argument('--deg', type=int, default=9,
                   help='top degree; every lower one is reported for free')
    p.add_argument('--maxfev', type=int, default=400, help='per rung')
    p.add_argument('--zchunk', type=int, default=32)
    p.add_argument('--radii', default='0.40,0.55,0.75,1.00')
    p.add_argument('--degrees', default='1,3,5,7,9',
                   help='which rungs to report; must be <= --deg')
    p.add_argument('--out', default='step7_sweep')
    a = p.parse_args()

    radii = [float(v) for v in a.radii.split(',')]
    degrees = [int(v) for v in a.degrees.split(',') if int(v) <= a.deg]
    cfg = parse_args_coded(os.path.join(HERE, a.config))
    out = os.path.join(HERE, a.out)
    os.makedirs(out, exist_ok=True)

    ckpt, it = s7.latest_checkpoint(cfg.path_out, a.iter)
    nzck, nck = s7.checkpoint_shape(ckpt)[:2]
    nb = 2 ** max(0, a.bin)
    n = nck // nb
    nz = min(a.nslice, nzck // nb)
    nobj0 = cfg.nobj * 2 ** cfg.bin
    scale = nobj0 / n                      # 1 search px in unbinned object px

    import h5py
    with h5py.File(cfg.in_file, 'r') as f:
        ntheta_scan = len(f['/exchange/theta'])
    ntheta = a.ntheta or max(1, ntheta_scan // 4)
    theta_deg, theta_neg = s7.scan_theta(cfg.in_file, ntheta)
    theta = -theta_neg                     # +theta, as this pipeline reconstructs

    print(__doc__.split('WHAT IS SWEPT')[0].rstrip())
    print('=' * 78)
    print(f'checkpoint {ckpt}  (iteration {it}, {nzck} x {nck}^2)')
    print(f'search     grid {n}, {nz} slices, {ntheta} of {ntheta_scan} angles, '
          f'mask_r {cfg.mask}')
    print(f'units      1 search px = {scale:g} unbinned object px')
    print(f'sweep      radii {radii}  degrees {degrees} '
          f'(one fit to degree {a.deg} per radius, {a.maxfev} evals per rung)')
    print('=' * 78, flush=True)

    t0 = time.time()
    obj = s7.read_slab(ckpt, nb, nb, a.nslice)
    nzc = min(a.zchunk, nz)
    cl = Tomo(n, nzc, theta, cfg.mask)
    sh = ShiftFourier(nz, n)
    d = project_chunked(cl, obj, nzc)
    cp.cuda.Stream.null.synchronize()
    del obj
    print(f'projected  {tuple(d.shape)} in {time.time() - t0:.1f} s', flush=True)

    rows, mids = [], {}
    for r in radii:
        sel = s7.scored_cylinder(n, nzc, r)
        lo, hi = grey_range(cl, d, sel, nzc)
        fc = Focus(cl, sh, d, theta, sel, lo, hi, nzc)
        zero = np.zeros((ntheta, 2), 'float32')
        q0, mid0 = fc.sweep(zero, want_mid=True)
        tv0 = tv(mid0)
        mids[(r, 0)] = mid0
        print(f'\n--- score-radius {r:.2f}   entropy {q0:.5f}  TV {tv0:.1f} '
              f'at no correction   [{lo:.4g}, {hi:.4g}]', flush=True)

        t1 = time.time()
        fc.trace.clear()
        _, rungs = fit_drift(fc, a.deg, maxfev=a.maxfev)
        tr = np.array(fc.trace)
        P = legendre(ntheta, a.deg)
        for deg, i0, i1 in rung_bounds(rungs):
            if deg not in degrees:
                continue
            best = i0 + int(np.argmin(tr[i0:i1, 0]))
            s = (P @ tr[best, 2:].reshape(-1, 2)).astype('float32')
            q, mid = fc.sweep(s, want_mid=True)
            g, rest, _ = rigid_part(s, fc.G)
            rows.append(dict(
                radius=r, deg=deg, nfev=i1 - i0,
                entropy=q, dentropy=q - q0,
                invented=float(np.sqrt((rest ** 2).mean())) * scale,
                dc_x=float(rest[:, 1].mean()) * scale,
                var_y=float(rest[:, 0].std()) * scale,
                var_x=float(rest[:, 1].std()) * scale,
                ptp_y=float(np.ptp(s[:, 0])) * scale,
                ptp_x=float(np.ptp(s[:, 1])) * scale,
                gauge=float(np.linalg.norm(g) / max(np.linalg.norm(s), 1e-12)),
                dtv=tv(mid) / tv0 - 1.0))
            mids[(r, deg)] = mid
            np.savetxt(os.path.join(out, f'shifts_r{r:.2f}_deg{deg}.csv'),
                       np.column_stack([theta_deg, s * scale]), delimiter=',',
                       header='theta_deg,sy_unbinned_px,sx_unbinned_px',
                       comments='')
        print(f'    fit in {time.time() - t1:.0f} s', flush=True)
        del fc, sel

    print('\n' + '=' * 96)
    print('TRUTH IS ZERO DRIFT. `invented` is an error; closest to 0 wins.')
    print('d_TV < 0 means the "correction" BLURRED the volume.')
    print('All shift columns are UNBINNED object px.')
    print('=' * 96)
    print('radius  deg   nfev   entropy  d_entropy   invented    dc_x   var_y '
          '  var_x   gauge    d_TV')
    for w in rows:
        print(f'{w["radius"]:6.2f} {w["deg"]:4d} {w["nfev"]:6d} '
              f'{w["entropy"]:9.5f} {w["dentropy"]:+10.5f} '
              f'{w["invented"]:10.3f} {w["dc_x"]:+7.2f} {w["var_y"]:7.3f} '
              f'{w["var_x"]:7.3f} {w["gauge"]:7.1%} {w["dtv"]:+7.1%}')

    csv = os.path.join(out, f'sweep_it{it}_n{n}_th{ntheta}_nz{nz}.csv')
    keys = list(rows[0])
    with open(csv, 'w') as f:
        f.write(','.join(keys) + '\n')
        for w in rows:
            f.write(','.join(f'{w[k]}' for k in keys) + '\n')
    print(f'\nwrote {csv}')

    # one picture: the mid slice at no correction and at each configuration
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ncol = 1 + len(degrees)
    fig, ax = plt.subplots(len(radii), ncol, figsize=(3.1 * ncol, 3.3 * len(radii)),
                           squeeze=False)
    ref = mids[(radii[0], 0)]
    vmin, vmax = np.percentile(ref, [0.5, 99.5])
    for i, r in enumerate(radii):
        for j, deg in enumerate([0] + degrees):
            m = mids.get((r, deg))
            ax[i][j].axis('off')
            if m is None:
                continue
            ax[i][j].imshow(m, cmap='gray', vmin=vmin, vmax=vmax)
            w = next((x for x in rows if x['radius'] == r and x['deg'] == deg), None)
            ax[i][j].set_title(
                f'r={r:.2f}  ' + ('no correction' if deg == 0 else
                                  f'deg {deg}\n{w["invented"]:.2f} px invented, '
                                  f'TV {w["dtv"]:+.0%}'), fontsize=8)
    fig.suptitle(f'step 7 on a RE-PROJECTION of {os.path.basename(ckpt)}: '
                 f'truth is zero drift, so every difference from column 1 is error',
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    png = csv.replace('.csv', '.png')
    fig.savefig(png, dpi=120)
    print(f'wrote {png}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
