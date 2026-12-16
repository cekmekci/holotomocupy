#!/usr/bin/env python
"""Can the entropy autofocus recover a KNOWN drift from OUR volume?

    PYTHONPATH=../../src python test_autofocus_on_data.py config_stepB.conf

`tests/find_shifts_extra/test_find_shifts.py` with the synthetic phantom
swapped for a stage-B checkpoint. Everything else -- the injection, the
Legendre fit, the gauge removal, the pass criterion -- is that test's.

WHY. On the phantom the method removes ~96% of the injected drift, so it is
not broken in general. On this data every correction it has produced lowers
total variation by 25-27% while lowering entropy by ~1%, i.e. it buys
entropy with blur. The question this answers is whether that is a property
of the OBJECT rather than of the method.

The phantom's own docstring is the hypothesis: "Smooth phantoms make an
alignment test vacuous: entropy scores the texture, so the object has to
have some." Silica spheres are homogeneous -- sharp edges, smooth interiors
-- and the volume is Paganin-seeded, so it may be exactly that case.

Read `entropy at the TRUE shifts` against `entropy at no correction`. If the
true answer does not score better than doing nothing, entropy cannot find it
here no matter how the search is tuned, and the problem is the objective.
"""
import argparse
import os
import sys
import time

import numpy as np
import cupy as cp
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src'))

from holotomocupy.autofocus import (Focus, ShiftFourier, fit_drift,      # noqa: E402
                                    grey_range, legendre, project_chunked,
                                    rigid_part)
from holotomocupy.tomo import Tomo                                       # noqa: E402
from holotomocupy.config import parse_args_coded                         # noqa: E402
import step7 as s7                                                       # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('config', nargs='?', default='config_stepB.conf')
    p.add_argument('--nslice', type=int, default=128)
    p.add_argument('--ntheta', type=int, default=625)
    p.add_argument('--deg', type=int, default=5)
    p.add_argument('--score-radius', type=float, default=0.70)
    p.add_argument('--motion-y', default='0,2.0,1.2,-1.8,0.7,-1.5')
    p.add_argument('--motion-x', default='0,2.5,1.2,-1.8,0.7,1.0')
    p.add_argument('--maxfev', type=int, default=300)
    p.add_argument('--min-removed', type=float, default=0.80)
    a = p.parse_args()

    cfg = parse_args_coded(os.path.join(HERE, a.config))
    ck, it = s7.latest_checkpoint(cfg.path_out, 0)
    obj = s7.read_slab(ck, 1, 1, a.nslice)
    nz, n = obj.shape[0], obj.shape[2]
    with h5py.File(cfg.in_file, 'r') as f:
        th_all = np.asarray(f['/exchange/theta'], 'float64')
    sel = np.linspace(0, len(th_all) - 1, a.ntheta).astype(int)
    theta = np.deg2rad(th_all[sel]).astype('float32')     # +theta, as step7
    nzc = min(32, nz)

    cy = [float(v) for v in a.motion_y.split(',') if v.strip()]
    cx = [float(v) for v in a.motion_x.split(',') if v.strip()]
    dt = max(len(cy), len(cx)) - 1
    c_true = np.zeros((dt + 1, 2))
    c_true[:len(cy), 0], c_true[:len(cx), 1] = cy, cx
    s_true = (legendre(a.ntheta, dt) @ c_true).astype('float32')

    cl = Tomo(n, nzc, theta, cfg.mask)       # the SOLVER's mask, as step7 now uses
    sh = ShiftFourier(nz, n)
    smask = s7.scored_cylinder(n, nzc, a.score_radius)

    t0 = time.time()
    d = sh(project_chunked(cl, obj, nzc), s_true)   # inject the known drift
    cp.cuda.Stream.null.synchronize()
    del obj
    lo, hi = grey_range(cl, d, smask, nzc)
    fc = Focus(cl, sh, d, theta, smask, lo, hi, nzc, s_true=s_true)
    gpart, idn, t3 = rigid_part(s_true, fc.G)
    print(f'volume     {os.path.basename(ck)}  n={n} nz={nz} '
          f'ntheta={a.ntheta} mask_r={cfg.mask} score_r={a.score_radius}')
    print(f'injected   degree {dt}, rms {s_true.std():.3f} px; rigid '
          + '/'.join(f'{v:+.2f}' for v in t3)
          + f' px z/y/x ({np.linalg.norm(gpart)/np.linalg.norm(s_true):.0%} '
            f'unidentifiable), data in {time.time()-t0:.1f} s')

    e0 = fc.err(np.zeros_like(s_true))
    q0, _ = fc.sweep(np.zeros_like(s_true), want_mid=True)
    qt, _ = fc.sweep(s_true, want_mid=True)
    print(f'entropy    {q0:.5f} at no correction, {qt:.5f} at the TRUE shifts'
          f'   -> {"TRUE scores better, usable" if qt < q0 else "TRUE scores WORSE: entropy cannot find it here"}')

    fc.trace.clear(); t0 = time.time()
    coef, _ = fit_drift(fc, a.deg, maxfev=a.maxfev)
    s = fc.s_of(np.linalg.lstsq(fc.V, coef.ravel(), rcond=None)[0])
    q1 = fc.sweep(s)[0] if isinstance(fc.sweep(s), tuple) else fc.sweep(s)
    e1 = fc.err(s)
    removed = 1 - e1 / max(e0, 1e-12)
    print(f'           {len(fc.trace)} evaluations in {time.time()-t0:.1f} s')
    print(f'result     identifiable error {e1:.4f} px, from {e0:.4f} '
          f'-- {removed:.1%} removed; entropy {float(q1):.5f}')
    ok = removed >= a.min_removed and float(q1) < q0
    print(f'{"PASS" if ok else "FAIL"}       removed {removed:.1%} '
          f'(need {a.min_removed:.0%}), entropy {float(q1)-q0:+.5f} (need < 0)')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
