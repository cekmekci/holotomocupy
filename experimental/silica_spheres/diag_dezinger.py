#!/usr/bin/env python
"""Is the dezinger removing zingers, or is it removing the coded aperture?

    python diag_dezinger.py config_stepB.conf            # 6 frames, ~1 min
    python diag_dezinger.py config_stepA.conf --nframes 4
    python diag_dezinger.py config_stepB.conf --png diag_dezinger_B.png

READ-ONLY. Opens the raw scan, crops exactly as the pipeline does, and
reports what each candidate outlier test would flag. Writes nothing except
the optional PNG. MUST RUN WHERE raw_dir IS MOUNTED -- /gdata is not visible
from tomo4/tomo5.

WHY. `build_nb.py:287-291` dezingers every data frame and logs the count.
Stage B logged 1,979,310 per frame on a 2048^2 crop and stage A 8,215,588 on
4096^2 -- 47% and 49% of all pixels replaced by their own 3x3 median. That
is a median filter on half the image, and the finest Fresnel fringes of the
coded aperture are exactly what it removes. Stage A reaches only a third of
the aperture contrast the data demands, which is consistent with the data it
is fitted to having been smoothed first.

THE THREE CANDIDATES DIFFER IN THREE WAYS, not one:

                 test                      threshold   order
    ours         |a-med| > thr * SIGMA        5.0      BEFORE dark subtraction
    advisor      |a-med| > thr * med          0.8      AFTER  (steps15.py:231-236)
    none         -                            -        -

SIGMA is ONE number for the whole frame, 1.4826*median|a - med|, so the test
is absolute. The advisor's divides by the LOCAL median, so it is relative.
The ordering matters because a dark pedestal inflates `med` and makes the
relative test much more permissive than it is after subtraction.

HOW TO READ THE OUTPUT. `flagged` alone does not settle it -- a low number
could still be eating signal, and a high number could be a genuinely noisy
detector. The decisive column is the SHAPE of what gets flagged:

    a real zinger is an ISOLATED hit, 1-3 px, round
    eating the signal flags EXTENDED structures tracing the fringes

so `%single` (flagged pixels whose 4-connected component is one pixel) and
`p95 size` separate them. A test that is working shows %single near 100 and
p95 size of 1-2. A test eating fringes shows %single collapsing and
components of tens to hundreds of pixels.

`d_relstd` and `d_hf` say what it costs. `d_hf` is the change in power above
nd/8 cycles, where the aperture speckle lives. READ IT ACROSS ROWS, NOT
AGAINST ZERO -- removing a genuine zinger also removes high-frequency power,
because a zinger is a delta spike, so even a perfect test shows a large
negative d_hf. What matters is the EXCESS of one row over the sparsest row
that still catches everything; that excess is signal rather than zingers.

`--self-test` runs the whole thing on a synthetic frame with a known number
of planted zingers and no raw data, and adds a `recall` column. Run it once
to see the calibration. Measured 2026-12-03 at n=512 with 40 zingers in
262,144 px (0.0153%):

    absolute 5.0  (ours)     16.14% flagged   57.1% single   p95 3   recall 100%
    absolute 20               0.02%          100.0%          p95 1   recall 100%
    relative 0.8  (advisor)   0.02%          100.0%          p95 1   recall 100%
    relative 3.0              0.02%          100.0%          p95 1   recall 100%

So on synthetic coded-like data our setting flags a THOUSAND times more
pixels than there are zingers, and %single collapses -- while the advisor's
test and a merely higher absolute threshold both land on the right answer.
That is worth knowing before concluding the relative test is the only fix.

MEASURED ON THE REAL SCANS, 2026-12-03, and this settled the configuration:

                              flagged  %single  p95 size     d_hf
    RETIRED abs 5.0 stage B    47.04%     3.5%        16   -4.87%
    RETIRED abs 5.0 stage A    49.00%     3.3%        15   -8.18%
    rel 0.8 w3      stage B     0.00%   100.0%         1   -0.00%
    rel 0.8 w3      stage A     0.00%    67.7%         2   -0.01%

The retired test put 96% of its flagged pixels into multi-pixel clusters
with a p95 component of 15-16 px -- a map of the fringes -- and removed
5-8% of all high-frequency power. The relative test flags almost nothing
and what it does flag is isolated, which is what a zinger is.

WINDOW 3 IS THE RIGHT ONE; 7 IS NOT BETTER. Identical on stage B
(0.00%, 100% single, p95 1 at w3/w5/w7), and on stage A %single DEGRADES
with a wider window, 67.7 -> 63.2 -> 59.6. Threshold 0.5 is worse on both
(51.3% / 46.2% single) and 1.5 and 3.0 flag nothing at all. So
dezinger_radius 3, dezinger_threshold 0.8.

THE DARK IS SAFE under the relative test, which was the open risk. The raw
dark has a ~4100 ADU pedestal (median 4099.3, min 4058), nowhere near zero,
so dividing by the local median is well conditioned and every window and
threshold flags 0.000%.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src'))

import maxiv_preprocess as mp                                     # noqa: E402
from holotomocupy.config import (parse_args_coded,                # noqa: E402
                                 parse_args_holo_coded)


def load_config(path):
    """(maxiv keys, crop_nz, crop_n). build_nb.py:45 picks the parser by
    stage -- stepA is 2-D holography, stepB is tomography -- and the crop
    lives in the main parser, not in maxiv_keys."""
    K = mp.maxiv_keys(path)
    parser = (parse_args_holo_coded if 'stepA' in os.path.basename(path)
              else parse_args_coded)
    cfg = parser(path)
    return K, cfg.crop_nz, cfg.crop_n


# --- the two tests, side by side -------------------------------------------
# Deliberately re-implemented here rather than imported, so the report shows
# the mask and not just the filtered frame. `absolute` is mp.dezinger's test
# verbatim (maxiv_preprocess.py:282-306); `relative` is the advisor's
# (AtomiumS2_coded/steps15.py:185-193).
def _median_filter(a, size):
    try:
        import cupy as cp
        import cupyx.scipy.ndimage as cnd
        g = cp.asarray(a, dtype='float32')
        return cp.asnumpy(cnd.median_filter(g, size=(size, size)))
    except Exception:
        from scipy.ndimage import median_filter
        return median_filter(a.astype('float32'), size=(size, size))


def mask_absolute(a, size, thr):
    med = _median_filter(a, size)
    r = a - med
    sig = 1.4826 * np.median(np.abs(r))
    return np.abs(r) > thr * sig, med, sig


def mask_relative(a, size, thr):
    med = _median_filter(a, size)
    return np.abs(a - med) > thr * med, med, np.nan


# --- how to tell a zinger from a fringe ------------------------------------
def component_stats(mask):
    """(%% of flagged px that are isolated, p95 component size, n components)."""
    try:
        from scipy.ndimage import label
    except ImportError:
        return np.nan, np.nan, np.nan
    lab, n = label(mask)
    if n == 0:
        return np.nan, np.nan, 0
    sizes = np.bincount(lab.ravel())[1:]
    return 100.0 * sizes[sizes == 1].sum() / sizes.sum(), np.percentile(sizes, 95), n


def hf_power(a, frac=8.0):
    """Power above nd/frac cycles -- where the aperture speckle lives."""
    F = np.abs(np.fft.rfft2(a - a.mean())) ** 2
    ny, nx = F.shape
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.rfftfreq(a.shape[1])[None, :]
    return float(F[np.sqrt(fy ** 2 + fx ** 2) > 0.5 / frac].sum() / F.sum())


def self_test(n=512, nzing=40, seed=0):
    """Calibrate the report on a frame whose zingers we planted ourselves.

    The base is a coded-aperture-like frame -- strong fine fringes at 23 and
    9 px on a Poisson pedestal -- because that is the regime where the
    absolute test misbehaves. A smooth phantom would make this vacuous.
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n]
    base = 2000 * (1 + 0.6 * np.sin(2*np.pi*x/23) * np.sin(2*np.pi*y/23)
                     + 0.3 * np.sin(2*np.pi*(x+y)/9))
    frame = rng.poisson(np.clip(base, 1, None)).astype('float32')
    truth = np.zeros((n, n), bool)
    for _ in range(nzing):
        i, j = rng.integers(2, n-2, 2)
        frame[i, j] *= 25
        truth[i, j] = True
    print(f'SELF-TEST  {nzing} isolated zingers planted in {n*n:,} px '
          f'= {truth.mean():.4%}, on a coded-aperture-like frame')
    print(f'\n{"test":26} {"flagged":>9} {"%single":>8} {"p95":>5} '
          f'{"recall":>8} {"d_hf":>8}')
    for lab, fn, thr in (('absolute 5.0  (ours)', mask_absolute, 5.0),
                         ('absolute  20', mask_absolute, 20.0),
                         ('relative 0.8  (advisor)', mask_relative, 0.8),
                         ('relative 3.0', mask_relative, 3.0)):
        m, med, _ = fn(frame, 3, thr)
        out = np.where(m, med, frame)
        s, p95, _ = component_stats(m)
        print(f'{lab:26} {m.mean():8.2%} {s:7.1f}% {p95:5.0f} '
              f'{m[truth].mean():7.0%} {hf_power(out)/hf_power(frame)-1:+7.2%}')
    print('\nrecall is the fraction of PLANTED zingers caught. A usable test has')
    print('recall 100%, %single near 100, p95 of 1. d_hf is large and negative')
    print('even when correct -- a zinger IS high-frequency power. Compare rows.')
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('config', nargs='?', default='config_stepB.conf')
    p.add_argument('--nframes', type=int, default=6, help='frames to sample')
    p.add_argument('--size', type=int, default=3, help='median window')
    p.add_argument('--png', default=None, help='also write a picture here')
    p.add_argument('--dark', action='store_true',
                   help='also sweep the RAW dark. The relative test divides '
                        'by the local median, so on a low dark pedestal it '
                        'can fire very widely -- and the dark stored in the '
                        'h5 is already filtered, so this is the ONLY place '
                        'that risk can be measured.')
    p.add_argument('--self-test', action='store_true',
                   help='calibrate on a synthetic frame; needs no raw data')
    a = p.parse_args()

    if a.self_test:
        return self_test()

    K, crop_nz, crop_n = load_config(os.path.join(HERE, a.config))
    import h5py
    fn, _ = mp.scan_files(K['raw_dir'], K['scan_data'])
    fr_key = K['frames_key']
    with h5py.File(fn, 'r') as f:
        nfr, NY, NX = f[fr_key].shape
    SL = mp.crop_box((NY, NX), crop_nz, crop_n, K['crop_dy'], K['crop_dx'])
    npx = (SL[0].stop - SL[0].start) * (SL[1].stop - SL[1].start)

    print(f'config   {a.config}   scan {K["scan_data"]}')
    print(f'detector {NY} x {NX}, {nfr} frames')
    print(f'crop     rows {SL[0].start}:{SL[0].stop}  cols {SL[1].start}:{SL[1].stop}'
          f'   = {npx:,} px per frame')
    print(f'config   dezinger_radius {K["dezinger"]}')

    # the dark, as the pipeline builds it
    fd, _ = mp.scan_files(K['raw_dir'], K['scan_dark'])
    dark, _ = mp.mean_stack(fd, fr_key, SL)
    if K['dezinger']:
        dark, _ = mp.dezinger(dark, *K['dezinger'])
    print(f'dark     mean {dark.mean():.1f} ADU   (dezingered, as reduce_dark_flat does)')

    if a.dark:
        raw_dark, _ = mp.mean_stack(fd, fr_key, SL)     # UNFILTERED
        print(f'\nRAW dark (unfiltered): mean {raw_dark.mean():.1f} ADU  '
              f'median {np.median(raw_dark):.1f}  min {raw_dark.min():.0f}  '
              f'max {raw_dark.max():.0f}  frac < 1 ADU {(raw_dark < 1).mean():.3%}')
        print(f'{"on the RAW dark":30} {"flagged":>9} {"%single":>8} {"p95":>6}')
        for w in (3, 5, 7):
            for thr in (0.5, 0.8, 1.5, 3.0):
                m, _, _ = mask_relative(raw_dark, w, thr)
                s, q, _ = component_stats(m)
                print(f'  relative {thr:4.1f}  window {w}        {m.mean():8.3%} '
                      f'{s:7.1f}% {q:6.0f}')
        print('  a dark should flag a SMALL percentage. If these are tens of')
        print('  percent, the relative test is wrong for the dark and the')
        print('  absolute one has to come back for that path only.\n')

    idx = np.linspace(0, nfr - 1, a.nframes).astype(int)
    print(f'frames   {list(idx)}\n')

    # (label, test, threshold, subtract the dark first?)
    # The pipeline now uses the relative test everywhere, post-dark, at 0.8
    # with a window of 3. This sweeps the window and the threshold around
    # that, and keeps the retired absolute test as the before/after.
    CASES = [('RETIRED abs 5.0 pre-dark  w3', mask_absolute, 5.0, False, 3),
             ('CURRENT rel 0.8 post-dark w3', mask_relative, 0.8, True, 3),
             ('        rel 0.8 post-dark w5', mask_relative, 0.8, True, 5),
             ('        rel 0.8 post-dark w7', mask_relative, 0.8, True, 7),
             ('        rel 0.5 post-dark w7', mask_relative, 0.5, True, 7),
             ('        rel 1.5 post-dark w7', mask_relative, 1.5, True, 7),
             ('        rel 3.0 post-dark w7', mask_relative, 3.0, True, 7),
             ('        rel 0.8 pre-dark  w3', mask_relative, 0.8, False, 3)]

    hdr = (f'{"configuration":26} {"flagged":>9} {"%single":>8} {"p95 size":>9} '
           f'{"d_relstd":>9} {"d_hf":>8}')
    print(hdr)
    print('-' * len(hdr))
    keep = {}
    with h5py.File(fn, 'r') as f:
        raws = [np.asarray(f[fr_key][int(k), SL[0], SL[1]], 'float32') for k in idx]

    for lab, fn_mask, thr, post, win in CASES:
        fl, sgl, p95, drs, dhf = [], [], [], [], []
        for raw in raws:
            x = raw.copy()
            if post:                       # the advisor's order
                x -= dark
                x[x < 0] = 0
            m, med, _ = fn_mask(x, win, thr)
            out = np.where(m, med, x)
            ref = x if post else x - dark
            new = out if post else out - dark
            fl.append(m.mean())
            s, q, _ = component_stats(m)
            sgl.append(s); p95.append(q)
            drs.append(new.std() / max(new.mean(), 1e-9)
                       / max(ref.std() / max(ref.mean(), 1e-9), 1e-9) - 1)
            dhf.append(hf_power(new) / max(hf_power(ref), 1e-30) - 1)
        # all-nan is the healthy case where a configuration flagged nothing
        ms = np.nan if np.all(np.isnan(sgl)) else np.nanmean(sgl)
        mp95 = np.nan if np.all(np.isnan(p95)) else np.nanmean(p95)
        keep[lab] = (np.mean(fl), ms)
        print(f'{lab:26} {np.mean(fl):8.2%} '
              + (f'{ms:7.1f}% ' if np.isfinite(ms) else f'{"none":>7}  ')
              + (f'{mp95:9.0f}' if np.isfinite(mp95) else f'{"-":>9}')
              + f' {np.mean(drs):+8.2%} {np.mean(dhf):+7.2%}')

    print(f'\n%single near 100 and p95 size 1-2 means it is finding real, isolated')
    print(f'zingers. %single collapsing with large components means it is tracing')
    print(f'the fringes, i.e. eating the aperture. d_hf is the cost in the band')
    print(f'where the aperture speckle lives.')

    if a.png:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        x = raws[0] - dark
        x[x < 0] = 0
        w = (slice(0, 400), slice(0, 400))
        ma, _, _ = mask_absolute(raws[0], a.size, 5.0)
        mr, _, _ = mask_relative(x, a.size, 0.8)
        fig, ax = plt.subplots(1, 3, figsize=(16, 5.4))
        lo, hi = np.percentile(x[w], [1, 99])
        ax[0].imshow(x[w], cmap='gray', vmin=lo, vmax=hi)
        ax[0].set_title(f'frame {idx[0]}, dark-subtracted', fontsize=10)
        ax[1].imshow(ma[w], cmap='Reds')
        ax[1].set_title(f'ours: abs 5.0 pre-dark, {ma.mean():.1%} flagged', fontsize=10)
        ax[2].imshow(mr[w], cmap='Reds')
        ax[2].set_title(f'advisor: rel 0.8 post-dark, {mr.mean():.1%} flagged', fontsize=10)
        for b in ax:
            b.axis('off')
        fig.suptitle('a zinger mask should be sparse dots, not a map of the fringes')
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, a.png), dpi=120)
        print(f'\nwrote {a.png}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
