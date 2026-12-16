#!/usr/bin/env python
"""Check a MAX IV scan group against its config, before anything expensive.

    python preflight.py config_step0.conf
    python preflight.py config_step0.conf --extra 279
    python preflight.py config_step6.conf

Read-only, CPU-only, no GPU. Reads a few row-subsampled bands rather than
whole frames, so it runs in seconds against a 12800 x 19200 detector.

It exists because every expensive mistake on this beamtime so far has been a
wrong assumption about the raw files that one cheap read would have caught:
the commanded-vs-encoder position mix-up, the I0 that is noise, a scan whose
logbook name did not match its contents. Each check below is one of those,
turned into something that fails loudly.

CHECKS

  files      every scan in the config exists, frames and companion
  titles     entry/title of each scan, so a restarted run is caught
  roles      dark / flat / data classified by MEASURED level, not by name
  degenerate the first frames are not byte-identical (detector not triggering)
  positions  which of nf_* and grid_*_position actually carries the scan
  geometry   energy against mlm_energy, and the voxel the config implies
  canvas     the crop fits, and npsi clears n + 2*max|shift| + 2*fov_margin

Exit status is 0 only if nothing FAILed. WARNs do not fail the run.
"""
import argparse
import os
import sys

import numpy as np
import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src')))

from holotomocupy.config import (parse_args_coded_step0,            # noqa: E402
                                 parse_args_coded)
import maxiv_preprocess as mp                                     # noqa: E402

RESULTS = []


def ok(msg):    RESULTS.append(('OK  ', msg)); print(f'  OK    {msg}')
def warn(msg):  RESULTS.append(('WARN', msg)); print(f'  WARN  {msg}')
def fail(msg):  RESULTS.append(('FAIL', msg)); print(f'  FAIL  {msg}')
def head(msg):  print(f'\n=== {msg}')


def band(fname, key, rstep=128, frame=0):
    """One row-subsampled full-width frame. Rows are contiguous, so this is
    ~100 small reads rather than a 491 MB chunk."""
    with h5py.File(fname, 'r') as f:
        return np.asarray(f[key][frame, ::rstep, :], 'float32')


def title_of(companion):
    with h5py.File(companion, 'r') as f:
        if 'entry/title' not in f:
            return '(no entry/title)'
        t = f['entry/title'][()]
        return t.decode('utf8', 'replace') if isinstance(t, bytes) else str(t)


def positioner(companion, name):
    with h5py.File(companion, 'r') as f:
        g = f.get('entry/instrument/start_positioners')
        if g is None or name not in g:
            return None
        return float(np.asarray(g[name][()]).ravel()[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('--extra', type=int, nargs='*', default=[],
                    help='further scan numbers to classify but not require')
    ap.add_argument('--stage0', default=None,
                    help='stage-0 config; enables the code-coverage check')
    a = ap.parse_args()

    # Stage 0 and stage 6 use different parsers. `npsi` is the stage-0 marker
    # -- it is the aperture plane, which stage 6 has no concept of.
    with open(a.config) as _f:
        STAGE0 = any(l.strip().startswith('npsi') for l in _f)
    cfg = (parse_args_coded_step0 if STAGE0 else parse_args_coded)(a.config)
    K = mp.maxiv_keys(a.config)
    # stage 6 carries the NATIVE crop as crop_nz/crop_n; nz/n are its binned
    # solve grid. preflight always checks the native crop.
    CROP_NZ = cfg.nz if STAGE0 else cfg.crop_nz
    CROP_N  = cfg.n  if STAGE0 else cfg.crop_n
    # the two parsers spell the geometry differently; normalise once
    ENERGY = cfg.energy_kev              if STAGE0 else cfg.energy
    Z1     = cfg.z1_m                    if STAGE0 else cfg.z1
    ZDET   = cfg.focusdetectordistance_m if STAGE0 else cfg.focusdetectordistance
    DETPX  = cfg.detector_pixelsize_m    if STAGE0 else cfg.detector_pixelsize
    print(f'{os.path.basename(a.config)}: '
          f'{"STAGE 0 (NFP)" if STAGE0 else "STAGE 6 (holotomo)"}, '
          f'native crop {CROP_NZ} x {CROP_N}')
    raw, FR = K['raw_dir'], K['frames_key']

    scans = {'data': K['scan_data'], 'dark': K['scan_dark'], 'flat': K['scan_flat']}
    if K['scan_flat_ca'] is not None:
        scans['flat_ca'] = K['scan_flat_ca']

    # ---------------------------------------------------------------- files
    head(f'files in {raw}')
    shapes = {}
    for role, s in list(scans.items()) + [(f'extra{s}', s) for s in a.extra]:
        fr, co = mp.scan_files(raw, s)
        if not os.path.exists(fr):
            fail(f'{role} scan {s}: {os.path.basename(fr)} missing'); continue
        if not os.path.exists(co):
            fail(f'{role} scan {s}: {os.path.basename(co)} missing'); continue
        try:
            with h5py.File(fr, 'r') as f:
                shapes[s] = (f[FR].shape, f[FR].dtype)
        except OSError as e:
            # A still-transferring file opens as truncated. That is the normal
            # state mid-beamtime, not a corrupt file.
            fail(f'{role} scan {s}: frames will not open -- {str(e)[:90]}')
            continue
        sh, dt = shapes[s]
        ok(f'{role:8s} scan {s}  {sh} {dt}  '
           f'{os.path.getsize(fr) / 2**30:.1f} GiB')

    if not shapes:
        print('\nnothing opened; stopping'); return 1
    det = {sh for sh, _ in shapes.values()}
    if len({s[-2:] for s in det}) > 1:
        fail(f'scans disagree on frame size: {sorted({s[-2:] for s in det})}')
    NY, NX = next(iter(shapes.values()))[0][-2:]

    # --------------------------------------------------------------- titles
    head('titles and the scans a restarted run might have renumbered')
    for role, s in scans.items():
        if s not in shapes:
            continue
        _, co = mp.scan_files(raw, s)
        n_fr = shapes[s][0][0]
        print(f'  {role:8s} {s}  {n_fr:5d} frames   {title_of(co)!r}')
    for role, s in scans.items():
        if s in shapes and role in ('dark', 'flat') and shapes[s][0][0] > 200:
            warn(f'{role} scan {s} has {shapes[s][0][0]} frames, which is a lot '
                 f'for a {role}; check it is not the data scan')

    # ------------------------------------------------- roles, by measurement
    head('roles, classified by MEASURED level (not by the config name)')
    sl = None
    try:
        sl = mp.crop_box((NY, NX), CROP_NZ, CROP_N, K['crop_dy'], K['crop_dx'])
        ok(f'crop {CROP_NZ} x {CROP_N} at '
           f'({sl[0].start}, {sl[1].start}) fits {NY} x {NX}')
    except ValueError as e:
        fail(str(e))

    levels = {}
    for role, s in list(scans.items()) + [(f'extra{s}', s) for s in a.extra]:
        if s not in shapes:
            continue
        fr, _ = mp.scan_files(raw, s)
        b = band(fr, FR)
        levels[s] = b
        print(f'  {role:8s} {s}  mean {b.mean():9.1f}  min {b.min():8.1f}  '
              f'max {b.max():9.1f}  rel.std {b.std() / b.mean():.4f}')

    sd, sf, sx = scans['dark'], scans['flat'], scans['data']
    if sd in levels and sf in levels and sx in levels:
        dk = levels[sd]
        fl = (levels[sf] - dk).mean()
        dt = (levels[sx] - dk).mean()
        if levels[sd].std() / levels[sd].mean() > 0.05:
            warn(f'dark scan {sd} has rel.std '
                 f'{levels[sd].std() / levels[sd].mean():.3f}; a dark should be flat')
        if fl <= 0:
            fail(f'flat {sf} minus dark {sd} is {fl:.1f}; dark and flat look swapped')
        else:
            ok(f'flat {sf} - dark {sd} = {fl:.1f} ADU above a '
               f'{dk.mean():.0f} pedestal')
            print(f'         transmission data/flat = {dt / fl:.3f}')
            if not 0.2 < dt / fl < 1.05:
                warn(f'transmission {dt / fl:.3f} is outside 0.2-1.05; check '
                     f'which scan has the aperture in')
        for s in a.extra:
            if s in levels:
                r = (levels[s] - dk).mean()
                print(f'         extra {s}: {r:+.1f} ADU above dark '
                      f'-> {"ANOTHER DARK" if abs(r) < 5 else "not a dark"}')

    # ----------------------------------------------------------- degenerate
    head('detector actually triggering')
    if sl is not None and sx in shapes:
        fr, _ = mp.scan_files(raw, sx)
        msg = mp.check_degenerate(fr, FR, sl)
        fail(msg) if msg else ok('the first frames of the data scan differ')

    # ------------------------------------------------------------ positions
    head('which motor carries the scan')
    _, co = mp.scan_files(raw, sx)
    npos_all = shapes[sx][0][0] if sx in shapes else 0
    cand = {}
    with h5py.File(co, 'r') as f:
        for nm, path in (('nf_x',   'entry/instrument/nf_x/value'),
                         ('nf_y',   'entry/instrument/nf_y/value'),
                         ('grid_x', 'entry/instrument/grid_x_position/data'),
                         ('grid_y', 'entry/instrument/grid_y_position/data')):
            if path in f:
                v = np.asarray(f[path][()], 'float64').ravel()
                if len(v) == npos_all:
                    cand[nm] = v
        has_theta = 'entry/instrument/tom_ry/value' in f
        theta = (np.asarray(f['entry/instrument/tom_ry/value'][()], 'float64').ravel()
                 if has_theta else None)
    for nm, v in cand.items():
        lag1 = np.corrcoef(v[:-1], v[1:])[0, 1] if len(v) > 2 and v.std() > 0 else np.nan
        print(f'  {nm:7s} n={len(v):5d}  ptp {np.ptp(v) * 1e3:8.2f} um  '
              f'std {v.std() * 1e3:7.2f} um  lag-1 autocorr {lag1:+.4f}')
    for ax, mot, enc in (('x', 'nf_x', 'grid_x'), ('y', 'nf_y', 'grid_y')):
        if mot in cand and enc in cand:
            c = np.corrcoef(cand[mot], cand[enc])[0, 1]
            print(f'  corr({mot}, {enc}) = {c:+.4f}')
            print(f'      readback/command ptp ratio '
                  f'{np.ptp(cand[enc]) / max(np.ptp(cand[mot]), 1e-12):.3f}'
                  f'   (262: 1.16, the raster plus the applied jitter)')

    chosen = {'x': K['posx_key'], 'y': K['posy_key']}
    for ax, key in chosen.items():
        if not key:
            warn(f'no posx/posy key for {ax}; the converter will have nothing')
            continue
        nm = key.rsplit('/', 2)[-2] if key.endswith('/value') else key.rsplit('/', 2)[-2]
        with h5py.File(co, 'r') as f:
            if key not in f:
                fail(f'config {ax} key {key} is not in {os.path.basename(co)}')
                continue
            v = np.asarray(f[key][()], 'float64').ravel()
        if len(v) != npos_all:
            fail(f'{key} has {len(v)} values but the scan has {npos_all} frames')
        else:
            lag1 = np.corrcoef(v[:-1], v[1:])[0, 1] if v.std() > 0 else np.nan
            ok(f'{ax} from {key}: {len(v)} values, '
               f'ptp {np.ptp(v) * 1e3:.2f} um, lag-1 autocorr {lag1:+.3f}')

    if theta is not None:
        mono = bool(np.all(np.diff(theta) > 0))
        (ok if mono else fail)(
            f'tom_ry {len(theta)} values, [{theta.min():.3f}, {theta.max():.3f}] deg, '
            f'monotone={mono}')
        if len(theta) != npos_all:
            fail(f'tom_ry has {len(theta)} values but the scan has {npos_all} frames')

    # ------------------------------------------------------------- geometry
    head('geometry')
    e_meas = positioner(co, 'mlm_energy')
    if e_meas is not None:
        d = abs(e_meas - ENERGY)
        (ok if d < 0.01 else fail)(
            f'energy: config {ENERGY} keV, mlm_energy {e_meas:.4f} keV '
            f'(diff {d * 1e3:.1f} eV)')
    for nm in ('nf_z', 'nf_x', 'tom_sam_x'):
        v = positioner(co, nm)
        if v is not None:
            print(f'  {nm:10s} {v:12.5f} mm')
    wav, mag, vox, dist = mp.geometry(ENERGY, Z1, ZDET, DETPX, 0)
    print(f'  lambda {wav * 1e12:.2f} pm   M {mag:.3f}   voxel {vox * 1e9:.2f} nm   '
          f'D {dist * 1e3:.3f} mm')
    warn('z1 and focusdetectordistance are NOT recorded in any HDF5 of this '
         'beamtime; the values above are nominal until the position regression '
         'or a sweep settles them')

    # ------------------------------------------------------------- cuFFTDx
    head('cuFFTDx padded grid')
    # The Propagation pads to 2*nz x 2*n and hands THAT to cuFFTDx. Sizes that
    # are not a power of two take cuFFTDx's Bluestein path, which aborts the
    # process here:
    #
    #   cufftdx::detail::bluestein_workspace<6144, complex<float>, 800>::create
    #   Assertion `cudaGetLastError() == cudaSuccess' failed.
    #
    # Measured 2026-11-26: every size ever built on this install (256, 512,
    # 1024, 4096, 8192, 16384) is a power of two; 6144 is the only one that is
    # not and the only one that fails. `_ept_fpb` has no such guard, so
    # nothing upstream catches it -- hence this check.
    #
    # Only the PADDED DETECTOR grid goes through cuFFTDx. npsi does not: the
    # failed run had npsi 6400 and the only size JIT-compiled was 6144.
    for nm, v in (('2*nz', 2 * cfg.nz), ('2*n', 2 * cfg.n)):   # BINNED solve grid
        if _pow2(v):
            ok(f'{nm} = {v} is a power of two, cuFFTDx native')
        else:
            fail(f'{nm} = {v} is NOT a power of two -> cuFFTDx Bluestein, '
                 f'which aborts. Use a power-of-two crop ({_near_pow2(cfg.n)}), '
                 f'or force the cuPy FFT fallback with MATHDX_ROOT=/nonexistent')
    if STAGE0:
        if not _smooth(cfg.npsi):
            warn(f'npsi {cfg.npsi} is not 2/3/5-smooth; the cuPy FFT will be slow')
        else:
            ok(f'npsi {cfg.npsi} is 2/3/5-smooth (cuPy FFT, not cuFFTDx)')
        if not _pow2(2 * CROP_N):
            fail(f'2*crop_n = {2*CROP_N} is not a power of two either')

    # --------------------------------------------------------------- canvas
    head('canvas')
    if not STAGE0:
        # ncode is NOT free: CodedReader asserts code.npy >> bin is exactly
        # (ncode, ncode), so it is fixed by stage 0's npsi and this bin.
        import numpy as _np
        try:
            nc_native = _np.load(K.get('code_file') or cfg.code_file,
                                 mmap_mode='r').shape[0]
        except Exception as e:
            nc_native = None
            warn(f'cannot read code.npy: {e}')
        if nc_native is not None:
            got = nc_native >> cfg.bin
            (ok if got == cfg.ncode else fail)(
                f'code.npy {nc_native} native >> bin {cfg.bin} = {got}, '
                f'config ncode {cfg.ncode}')
            try:
                import h5py as _h
                with _h.File(cfg.in_file, 'r') as _f:
                    reach = float(_np.abs(_np.asarray(
                        _f['/exchange/shifts_code'])).max())
                EX = 16 * 2 ** cfg.bin
                need = CROP_N + 2 * reach + 2 * EX
                (ok if nc_native >= need else fail)(
                    f'native ncode must clear crop_n + 2*max|pos_code| + 2*EX '
                    f'= {CROP_N} + {2*reach:.0f} + {2*EX} = {need:.0f}, '
                    f'have {nc_native}')
            except Exception as e:
                warn(f'no shifts_code yet ({type(e).__name__}); run step3 '
                     f'before trusting the ncode margin')
        print(f'  ladder: ' + '   '.join(
            f'bin{b}: n {CROP_N>>b} nobj {(CROP_N>>b)+(CROP_N>>b)//4} '
            f'ncode {(nc_native or 0)>>b}' for b in (2, 1, 0)))
    elif chosen['x'] and chosen['y']:
        try:
            idx = mp.parse_frames(K['frames'], npos_all, K['first'], K['step'], K['npos'])
            pos, px, py = mp.read_positions(
                co, chosen['x'], chosen['y'], idx, vox,
                K['pos_unit'], K['pos_sign_x'], K['pos_sign_y'], K['pos_swap'])
            reach = float(np.abs(pos).max())
            need = int(np.ceil((max(cfg.nz, cfg.n) + 2 * reach
                                + 2 * cfg.fov_margin) / 32)) * 32
            print(f'  {len(idx)} of {npos_all} frames   span '
                  f'{np.ptp(pos[:, 0]):.0f} x {np.ptp(pos[:, 1]):.0f} px   '
                  f'max|shift| {reach:.0f} px')
            print(f'  minimum npsi {need}   config {cfg.npsi}')
            (ok if cfg.npsi >= need else fail)(
                f'npsi {cfg.npsi} {"clears" if cfg.npsi >= need else "is BELOW"} '
                f'the minimum {need}')
            if not _smooth(cfg.npsi):
                warn(f'npsi {cfg.npsi} is not 2/3/5-smooth; the FFT will be slow')
        except Exception as e:
            fail(f'position conversion failed: {type(e).__name__}: {e}')

    # ------------------------------------------------------ code coverage
    if not STAGE0 and a.stage0:
        head('code coverage: does stage 6 read code that stage 0 measured?')
        # A code pixel at radius r is seen by a stage-0 frame only if that
        # frame's detector window covers it, so EVERY frame sees |r| <
        # n0/2 - max|shift0| and NO frame sees |r| > n0/2 + max|shift0|.
        # Stage 6 reads out to n6/2 + max|pos_code|. Beyond the outer limit
        # the code is still its psi = 1 start, i.e. a transparent aperture
        # the solver will believe in.
        c0 = parse_args_coded_step0(a.stage0)
        try:
            t0 = np.loadtxt(os.path.join(os.path.dirname(c0.code_out),
                                         'positions.csv'),
                            delimiter=',', skiprows=1)
            r0 = float(np.abs(t0[:, 3:5]).max())
            src = 'refined positions.csv'
        except Exception:
            r0 = None
            warn('no stage-0 positions.csv; run step0.py first')
        try:
            with h5py.File(cfg.in_file, 'r') as f:
                rc = float(np.abs(np.asarray(f['/exchange/shifts_code'])).max())
            src2 = 'measured shifts_code'
        except Exception:
            rc = None
            warn('no shifts_code yet; run step3 first')
        if r0 is not None and rc is not None:
            n0 = c0.n
            full, outer = n0/2 - r0, n0/2 + r0
            read = CROP_N/2 + rc
            print(f'  stage 0 crop {n0}, max|shift| {r0:.0f} px ({src})')
            print(f'  stage 6 crop {CROP_N}, max|pos_code| {rc:.0f} px ({src2})')
            print(f'  stage 0 measures fully to |r| < {full:.0f}, '
                  f'at all to |r| < {outer:.0f}')
            print(f'  stage 6 reads to |r| < {read:.0f}')
            need = CROP_N + 2*rc + 2*r0
            if read <= full:
                ok(f'stage 6 stays inside the fully-measured core '
                   f'({full - read:.0f} px margin)')
            elif read <= outer:
                warn(f'stage 6 reads {read - full:.0f} px into the PARTIALLY '
                     f'measured annulus; those pixels saw only some frames')
            else:
                fail(f'stage 6 reads {read - outer:.0f} px BEYOND ANY stage-0 '
                     f'measurement -- that code is still the psi=1 start, a '
                     f'transparent aperture. Need stage-0 crop >= {need:.0f} '
                     f'(power of two {1 << int(np.ceil(np.log2(need)))}), '
                     f'or stage-6 crop <= {n0 - 2*rc - 2*r0:.0f}')
            print(f'  RULE  n0 >= n6 + 2*max|pos_code| + 2*max|shift0| '
                  f'= {need:.0f}')

    # --------------------------------------------------------------- summary
    nf = sum(1 for lvl, _ in RESULTS if lvl == 'FAIL')
    nw = sum(1 for lvl, _ in RESULTS if lvl == 'WARN')
    print(f'\n{"=" * 70}\n{len(RESULTS)} checks: {nf} FAIL, {nw} WARN')
    if nf:
        print('\nFAILED:')
        for lvl, m in RESULTS:
            if lvl == 'FAIL':
                print(f'  - {m}')
    return 1 if nf else 0


def _smooth(m):
    for q in (2, 3, 5):
        while m % q == 0:
            m //= q
    return m == 1


def _pow2(m):
    return m > 0 and (m & (m - 1)) == 0


def _near_pow2(n):
    """The power-of-two crops either side of n, as advice."""
    lo = 1 << (n.bit_length() - 1)
    return f'{lo} or {lo * 2}' if lo != n else str(n)


if __name__ == '__main__':
    sys.exit(main())
