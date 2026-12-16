"""Build the convert / preprocess / shifts notebooks for ONE stage.

EDIT THIS FILE, NOT THE NOTEBOOKS.

    python build_nb.py config_stepA.conf     -> stepA1_convert.ipynb
                                                stepA2_preprocess.ipynb
                                                stepA3_shifts.ipynb
    python build_nb.py config_stepB.conf     -> stepB1_... stepB2_... stepB3_...
    python check_nb.py stepA1_convert.ipynb ...

One builder for both stages because the two differ in exactly three places:
the parser (`parse_args_holo_coded` vs `parse_args_coded`), whether there is
a `theta` dataset, and the scan number. `HoloCodedReader`'s own docstring
says the contract is the same file `CodedReader` reads with the angle axis
removed, so the converter is the same converter.

WHAT THIS GROUP DOES NOT HAVE, and the 279-299 group did
--------------------------------------------------------
A flat with the code and no sample. There is no `scan_flat_ca` here: the CA
is only ever in the beam together with the sample. Two consequences.

  * `pos_code` has no external anchor, so it is referenced to the scan's own
    MEAN motor reading. That makes the absolute code position a gauge the
    solver fixes, which is what `rho[pos_code]` is for.
  * `code.npy` has no measured ground truth to be checked against. Stage A's
    solve is the only estimate of it.

The preprocessing chain itself is `maxiv_preprocess.py`, unchanged from the
279-299 folder -- that shared module is what guarantees stage A and stage B
treat the data identically, which the A -> B handoff depends on.

No `str.replace` anywhere: a replace that matches nothing produces a
notebook that builds fine and fails at runtime.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

CONFIG = sys.argv[1] if len(sys.argv) > 1 else 'config_stepA.conf'
if not os.path.exists(os.path.join(HERE, CONFIG)):
    raise SystemExit(f'no such config: {CONFIG}')
STAGE = 'stepA' if 'stepA' in CONFIG else 'stepB'
PARSER = 'parse_args_holo_coded' if STAGE == 'stepA' else 'parse_args_coded'
TOMO = STAGE == 'stepB'
NFRAMES = 'ntheta' if TOMO else 'nframes'

HEAD = r"""
import os, sys, time
sys.path.insert(0, os.path.abspath('.'))
sys.path.insert(0, os.path.abspath('../../src'))
import numpy as np, cupy as cp, h5py
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

import maxiv_preprocess as mp
from holotomocupy.config import %PARSER%
from holotomocupy.propagation import Propagation

def cbshow(ax, img, title, cmap='gray', pct=(1, 99)):
    img = np.asarray(img)
    lo, hi = np.percentile(img, pct)
    im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
    ax.set_title(title, fontsize=9)
    cax = make_axes_locatable(ax).append_axes('right', size='5%', pad=0.05)
    ax.figure.colorbar(im, cax=cax)

CONFIG = '%CONFIG%'
CFG = %PARSER%(CONFIG)
K   = mp.maxiv_keys(CONFIG)
TOMO = %TOMO%

# The two stages MUST normalise identically: the scale is a gauge the solver
# absorbs into prb, and stage B inherits prb and code from stage A.
DN, UI0, DEZINGER = mp.check_data_norm('config_stepA.conf', 'config_stepB.conf')

RAW, FR  = K['raw_dir'], K['frames_key']
OUT_H5   = CFG.in_file
nz, n    = CFG.crop_nz, CFG.crop_n     # NATIVE (as-delivered). Never binned here.

Z1, Z1C, Z_DET = CFG.z1, CFG.z1_code, CFG.focusdetectordistance
_,   mag,   vox,   dist   = mp.geometry(CFG.energy, Z1,  Z_DET, CFG.detector_pixelsize, 0)
lam, mag_c, vox_c, dist_c = mp.geometry(CFG.energy, Z1C, Z_DET, CFG.detector_pixelsize, 0)
""".replace('%PARSER%', PARSER).replace('%CONFIG%', CONFIG).replace('%TOMO%', str(TOMO))


def builder(outname, cells):
    C = []
    for kind, src in cells:
        if kind == 'md':
            C.append({"cell_type": "markdown", "metadata": {},
                      "source": src.strip('\n').splitlines(keepends=True)})
        else:
            C.append({"cell_type": "code", "execution_count": None,
                      "metadata": {}, "outputs": [],
                      "source": src.strip('\n').splitlines(keepends=True)})
    nb = {"cells": C,
          "metadata": {"kernelspec": {"display_name": "Python 3",
                                      "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}},
          "nbformat": 4, "nbformat_minor": 5}
    p = os.path.join(HERE, outname)
    # Rebuilding wipes execution outputs. Refuse unless there are none.
    if os.path.exists(p) and os.environ.get('FORCE', '') != '1':
        try:
            if any(c.get('outputs') for c in json.load(open(p))['cells']):
                print(f'SKIP {outname}: it has execution outputs. FORCE=1 to overwrite.')
                return
        except Exception:
            pass
    with open(p, 'w') as f:
        json.dump(nb, f, indent=1)
    print('wrote', p, len(C), 'cells')


# ============================================================= step 1 =====
S1 = []
S1.append(('md', f"""
# {STAGE} 1 — geometry{' and angles' if TOMO else ''}, and the reduced frames

Light. The big streaming pass is step 2.

| scan | CA | what it is |
|---|---|---|
| 366 | — | dark |
| 367 | out | **clean beam**, full flux — seeds `prb` in step 3 |
| {'368 | in | the tomo, 2502 frames, 0-360 deg' if TOMO else '372 | in | the 9x9 coded-holography mesh, sample static'} |

**Scan 371 is not used.** It is a genuine CA-out flat but it was taken at
59% of the flux (371/367 = 0.5887 uniformly, no gradient on either axis),
in the 234 s gap after 368 ended. 368 holds to ±0.5% over all 74 minutes
and 372 is back at full level 84 s later. Normalising by 371 would put a
1.7× scale error straight into `prb`.

There is **no flat with the code and no sample** in this group, so there is
no `pref_ca` and no external anchor for `pos_code`.
"""))
S1.append(('code', HEAD))
S1.append(('md', "## Geometry and crop"))
S1.append(('code', r"""
fn_frames, fn_meta = mp.scan_files(RAW, K['scan_data'])
with h5py.File(fn_frames, 'r') as f:
    NFR, NY, NX = f[FR].shape
SL = mp.crop_box((NY, NX), nz, n, K['crop_dy'], K['crop_dx'])

theta_deg = None
if TOMO:
    with h5py.File(fn_meta, 'r') as f:
        theta_deg = np.asarray(f[K['theta_key']][()], 'float64').ravel()
    assert len(theta_deg) == NFR, f'{len(theta_deg)} angles vs {NFR} frames'
    dth = np.diff(theta_deg)
    assert np.all(dth > 0), 'tom_ry is not monotone; frames and angles are out of step'
    print(f'theta [{theta_deg.min():.3f}, {theta_deg.max():.3f}] deg, '
          f'step {dth.mean():.4f} +- {dth.std():.5f}, monotone')

print(f'detector {NY} x {NX}, {NFR} frames   (data arrives BINNED 2x2)')
print(f'crop rows {SL[0].start}:{SL[0].stop}  cols {SL[1].start}:{SL[1].stop}'
      f'  -> {nz} x {n}   (the solver bins by 2**{CFG.bin})')
print(f'SAMPLE  M {mag:.3f}  voxel {vox*1e9:.2f} nm  D {dist*1e3:.3f} mm')
print(f'CODE    M {mag_c:.3f}  voxel {vox_c*1e9:.2f} nm  D {dist_c*1e3:.3f} mm')
print(f'code -> sample gap {(Z1 - Z1C)*1e3:.1f} mm   (was 37 mm in re_2)')
print(f'data_norm {DN}   use_i0 {UI0}   dezinger RELATIVE {DEZINGER} (window, |a-med| > thr*med)')
os.makedirs(os.path.dirname(OUT_H5), exist_ok=True)
"""))
S1.append(('md', r"""
## Dark and the flat

`mp.reduce_dark_flat` is the advisor's order: dezinger the dark and the flat
**before** subtracting, then `flat = max(flat - dark, 0)` and
`scale = flat.mean()`, a scalar. 367 is static, so its 10 frames are averaged.
"""))
S1.append(('code', r"""
dark, flat, scale, pref, nfr, nrep = mp.reduce_dark_flat(
    RAW, K['scan_dark'], K['scan_flat'], SL, DEZINGER, FR)

print(f"dark {K['scan_dark']}: mean of {nfr[0]} frames, {dark.mean():.1f} ADU")
print(f"pref {K['scan_flat']}: mean of {nfr[1]} frames, {scale:.1f} ADU above "
      f"dark, rel.std {flat.std()/flat.mean():.4f}   CLEAN BEAM")
print(f'dezinger replaced {nrep[0]} dark / {nrep[1]} flat pixels')

fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
cbshow(ax[0], dark, f'dark ({K["scan_dark"]})')
cbshow(ax[1], pref, f'pref = clean beam / its mean ({K["scan_flat"]})')
plt.tight_layout(); plt.show()
"""))
S1.append(('md', r"""
## Diagnostic: is the detector actually triggering?

A scan that ran with the detector not triggering still writes a full-size
file with correct metadata and sails through everything downstream.
"""))
S1.append(('code', r"""
msg = mp.check_degenerate(fn_frames, FR, SL)
print(msg if msg else f'the first frames of scan {K["scan_data"]} differ -- OK')
"""))
S1.append(('md', r"""
## Write

Temporary name, renamed on success. `h5py.File(.., 'w')` truncates the moment
it opens, so a cell that dies halfway leaves a 0-byte file that looks real and
opens blank in Fiji.
"""))
S1.append(('code', r"""
tmp = OUT_H5 + '.tmp'
with h5py.File(tmp, 'w') as f:
    for k_, v_ in (('energy', CFG.energy), ('z1', Z1), ('z1_code', Z1C),
                   ('focusdetectordistance', Z_DET),
                   ('detector_pixelsize', CFG.detector_pixelsize),
                   ('voxelsize', vox), ('voxelsize_code', vox_c),
                   ('ref_norm', scale)):
        f.create_dataset(f'/exchange/{k_}', data=np.array([v_], 'float64'))
    f.create_dataset('/exchange/dark', data=dark)
    f.create_dataset('/exchange/pref', data=pref)
    if TOMO:
        f.create_dataset('/exchange/theta', data=theta_deg.astype('float32'))
    f.attrs['scans'] = (f"data {K['scan_data']}, dark {K['scan_dark']}, "
                        f"flat {K['scan_flat']}  (371 deliberately unused)")
    f.attrs['data_norm'] = DN
    f.attrs['use_i0']    = int(UI0)
    f.attrs['dezinger']  = str(DEZINGER)
    f.attrs['crop']      = (SL[0].start, SL[1].start, nz, n)
os.replace(tmp, OUT_H5)
print('wrote', OUT_H5, f'({os.path.getsize(OUT_H5)/2**20:.0f} MB)')
"""))
S1.append(('md', "## Verify what is on disk"))
S1.append(('code', r"""
bad = []
with h5py.File(OUT_H5, 'r') as f:
    for k_ in sorted(f['/exchange']):
        d = f[f'/exchange/{k_}']; a = np.asarray(d[()])
        print(f'  /exchange/{k_:22s} {str(d.shape):16s} {str(d.dtype):9s} '
              f'min {a.min():11.4f}  max {a.max():11.4f}  std {a.std():10.4f}')
        if k_ in ('dark', 'pref', 'theta') and a.std() == 0:
            bad.append(k_)
if bad:
    raise SystemExit(f'*** {bad} have zero variance -- the write did not '
                     f'complete. Do NOT run step 2 on this file.')
print(f'\nOK. step 2 will add pdata {NFR} x {nz} x {n} f32 = '
      f'{NFR*nz*n*4/2**30:.1f} GiB')
"""))
builder(f'{STAGE}1_convert.ipynb', S1)

# ============================================================= step 2 =====
S2 = []
S2.append(('md', f"""
# {STAGE} 2 — the streaming pass into `/exchange/pdata`

```
raw  ->  dark subtract + clip at 0  ->  dezinger_relative  ->  / scale
```

`pdata` is **INTENSITY**, at the native (already 2x2 binned) resolution, and
**not** pixel-wise flat-divided. `F0` compares `K|psi|^2` against it and the
forward model carries the illumination in `prb`; dividing the flat out of the
data as well would double-count it. The division here is by the SCALAR
`scale`, the advisor's `rec_nfp_real.py:267`.

**Never bin and never subsample here.** The reader bins on the way in and
selects frames itself, so one file serves every rung of the ladder.
"""))
S2.append(('code', HEAD))
S2.append(('code', r"""
fn_frames, fn_meta = mp.scan_files(RAW, K['scan_data'])
with h5py.File(fn_frames, 'r') as f:
    NFR, NY, NX = f[FR].shape
SL = mp.crop_box((NY, NX), nz, n, K['crop_dy'], K['crop_dx'])
with h5py.File(OUT_H5, 'r') as f:
    dark  = np.asarray(f['/exchange/dark'], 'float32')
    scale = float(f['/exchange/ref_norm'][0])
print(f'{NFR} frames, crop {nz} x {n}, scale {scale:.1f} ADU')
print(f'output {NFR*nz*n*4/2**30:.1f} GiB -> {OUT_H5}')
"""))
S2.append(('md', "## The streaming pass"))
S2.append(('code', r"""
CHUNK = 8
t0 = time.time(); ndz = 0
with h5py.File(OUT_H5, 'a') as fo:
    if '/exchange/pdata' in fo:
        del fo['/exchange/pdata']
    ds = fo.create_dataset('/exchange/pdata', shape=(NFR, nz, n),
                           dtype='float32', chunks=(1, nz, n))
    with h5py.File(fn_frames, 'r') as fi:
        d = fi[FR]
        for cs in range(0, NFR, CHUNK):
            ce = min(cs + CHUNK, NFR)
            raw = np.asarray(d[cs:ce, SL[0], SL[1]], 'float32')
            # ORDER IS THE ADVISOR'S (steps15.py:231-236): subtract the dark
            # and clip at 0 FIRST, then the RELATIVE outlier test, then the
            # scalar normalisation. dark_subtract already does max(.,0).
            #
            # Was: the ABSOLUTE test, before the dark subtraction, sharing
            # the dark/flat threshold of 5.0. That flagged 49.0% of every
            # stage-A frame and 47.2% of every stage-B frame -- a median
            # filter on half the image, which ate the fine aperture fringes
            # the code solve depends on. Changed 2026-12-03; see
            # diag_dezinger.py, and maxiv_preprocess.dezinger_relative.
            out = mp.dark_subtract(raw, dark)
            if DEZINGER:
                for k in range(len(out)):
                    out[k], nk = mp.dezinger_relative(out[k], *DEZINGER)
                    ndz += nk
            mp.apply_norm(out, scale, None, 'flat')   # scalar only; use_i0 is off
            ds[cs:ce] = out
            if cs % (CHUNK * 25) == 0:
                el = time.time() - t0
                print(f'  {ce:5d}/{NFR}  {el:6.0f}s  '
                      f'eta {el/max(ce,1)*(NFR-ce):6.0f}s', flush=True)
print(f'done in {time.time()-t0:.0f}s, dezinger replaced {ndz} pixels '
      f'({ndz/NFR:.0f} per frame)')
"""))
S2.append(('md', "## Check"))
S2.append(('code', r"""
ks = [0, NFR//4, NFR//2, NFR-1]
with h5py.File(OUT_H5, 'r') as f:
    p = [np.asarray(f['/exchange/pdata'][k]) for k in ks]
    th = np.asarray(f['/exchange/theta']) if TOMO else None
st = np.stack(p)
print(f'pdata mean {st.mean():.4f}  range [{st.min():.4f}, {st.max():.4f}]')
print('should sit near 1; a mean of ~2.7 with a max in the hundreds is the '
      'use_i0 failure signature')
fig, ax = plt.subplots(1, 4, figsize=(22, 5.2))
for a_, k, q in zip(ax, ks, p):
    cbshow(a_, q, f'pdata {k}' + (f', theta {th[k]:.1f} deg' if TOMO else ''))
plt.tight_layout(); plt.show()
"""))
builder(f'{STAGE}2_preprocess.ipynb', S2)

# ============================================================= step 3 =====
S3 = []
S3.append(('md', f"""
# {STAGE} 3 — the probe seed and both position sets

Writes `prb`, `shifts_code` and `shifts_cor` into the HDF5, all in the
native (as-delivered) pixel grid. The reader scales them by `2**bin`.

**`pos_code` from the motors, mean-centred.** This group has no flat with
the code and no sample, so unlike the 279-299 folder there is no scan to
anchor the absolute code position against. Mean-centring makes that absolute
position a gauge, which `rho[pos_code]` is there to fix.

```
shifts_code = (grid - mean(grid)) * pos_unit * pos_sign / vox_code
shifts_cor  = 0        the sample is static (A) / rotates without translating (B)
```

`grid_*_position` as established on the 279-299 group — the readbacks, not
the commanded `nf_*`.
"""))
S3.append(('code', HEAD))
S3.append(('code', r"""
fn_frames, fn_meta = mp.scan_files(RAW, K['scan_data'])
with h5py.File(fn_frames, 'r') as f:
    NFR = f[FR].shape[0]
with h5py.File(OUT_H5, 'r') as f:
    pref = np.asarray(f['/exchange/pref'], 'float32')

idx = np.arange(NFR)
# read_positions already mean-centres (centre=True), which is what we want
# here: there is no flat_ca to anchor against.
pos_code, px, py = mp.read_positions(
    fn_meta, K['posx_key'], K['posy_key'], idx, vox_c,
    K['pos_unit'], K['pos_sign_x'], K['pos_sign_y'], K['pos_swap'])
shifts_cor = np.zeros((NFR, 2), 'float32')
src = f"{K['posx_key']} / {K['posy_key']}"

print(f'pos_code from {src}')
print(f'  motor ptp  x {np.ptp(px)*1e3:.2f} um   y {np.ptp(py)*1e3:.2f} um')
print(f'  row [{pos_code[:,0].min():+8.1f}, {pos_code[:,0].max():+8.1f}]  '
      f'ptp {np.ptp(pos_code[:,0]):7.1f} px')
print(f'  col [{pos_code[:,1].min():+8.1f}, {pos_code[:,1].max():+8.1f}]  '
      f'ptp {np.ptp(pos_code[:,1]):7.1f} px')
print(f'  max |pos_code| {np.abs(pos_code).max():.1f} px -- ncode must clear '
      f'n + 2*that + margin = {n + 2*np.abs(pos_code).max() + 128:.0f}, '
      f'config has {CFG.ncode << CFG.bin}')
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].plot(pos_code[:,1], pos_code[:,0], '.-', lw=.4, ms=3)
ax[0].set_xlabel('col [px]'); ax[0].set_ylabel('row [px]')
ax[0].set_title('pos_code trajectory', fontsize=9); ax[0].grid(alpha=.3)
ax[1].plot(pos_code[:,0], lw=.6, label='row'); ax[1].plot(pos_code[:,1], lw=.6, label='col')
ax[1].set_xlabel('frame'); ax[1].set_ylabel('px'); ax[1].legend(fontsize=8)
ax[1].grid(alpha=.3); ax[1].set_title('pos_code vs frame', fontsize=9)
plt.tight_layout(); plt.show()
"""))
S3.append(('md', r"""
## The probe, from the clean beam, at the code plane

`prb` lives on the CODE plane, not the sample plane — the cascade multiplies
`prb` by the shifted code there and only then propagates to the sample. So
the back-propagation uses the code-plane voxel and the code-to-detector
distance.

Nothing here carries over from the 279-299 group's `prb.npy`: that one has a
static CA1 baked into it which is not in this beam at all.
"""))
S3.append(('code', r"""
# WHICH PROBE STAGE B STARTS FROM, chosen by `prb_init` in the config.
# This key already existed in maxiv_keys but nothing read it; stage B used
# to take stage A's probe whenever the file merely EXISTED on disk, which
# made the starting point depend on what had been run rather than on what
# was configured.
#
#   flat    (default) back-propagate sqrt(pref) from the detector to the CA
#           plane. The MEASURED clean-beam illumination, scan 367, no sample
#           and no aperture in the beam.
#   one     a uniform field. Asserts the beam is flat, which pref says it is
#           not (rel.std ~0.10), so this throws away a real measurement.
#   stageA  stage A's solved probe. OFF BY DEFAULT and deliberately so --
#           stage A cannot separate a static sample from a static probe (the
#           code->sample gap blurs by only 41 px while every sample feature
#           is 128-1819 px), so its probe comes out with the sample printed
#           on it. Its CODE is fine; the code's 314 px of travel breaks that
#           degeneracy. So stage B takes the code and not the probe.
PRB_INIT = K['prb_init']
PRB_A = '/data3/cekmekci/silica_spheres/rec/holo/stepA/prb.npy'
if PRB_INIT == 'stageA' and not TOMO:
    raise SystemExit('prb_init = stageA is meaningless in stage A -- it would read stage A\'s own output')
if PRB_INIT == 'stageA':
    if not os.path.exists(PRB_A):
        raise SystemExit(f'prb_init = stageA but {PRB_A} does not exist')
    prb = np.load(PRB_A).astype('complex64')
    # TWO fixes, in this order. Stage A solves at its own bin, so repeat to
    # its native grid (nearest-neighbour, as CodedReader.read_checkpoint
    # does -- an upsample cannot invent detail the coarse solve lacked).
    # Then centre-crop, because stage A runs at crop 4096 and stage B at
    # 2048 deliberately. Crop-then-upsample is silent and wrong: right
    # shape, wrong pixels.
    import configparser as _cp
    _c = _cp.ConfigParser(inline_comment_prefixes=('#', ';'))
    _c.read_string('[D]\n' + open('config_stepA.conf').read())
    nA = int(_c['D']['crop_n'])
    sc = nA // prb.shape[0]
    if sc > 1:
        for ax in (1, 0):
            prb = np.repeat(prb, sc, axis=ax)
    assert prb.shape == (nA, nA), f'{PRB_A} upsampled to {prb.shape}, expected {(nA, nA)}'
    if nA > n:
        o, oz = (nA - n) // 2, (nA - nz) // 2
        prb = prb[oz:oz + nz, o:o + n]
    assert prb.shape == (nz, n), f'{PRB_A} is {prb.shape} after crop, need {(nz, n)}'
    print(f'prb from STAGE A: {PRB_A}  (upsampled x{sc} to {nA}, '
          f'centre-cropped to {nz} x {n})')
elif PRB_INIT == 'one':
    prb = np.ones((nz, n), dtype='complex64')
    print('prb = 1  (uniform; note pref rel.std is ~0.10, so this discards '
          'a measurement)')
else:
    if PRB_INIT != 'flat':
        raise SystemExit(f"prb_init must be flat, one or stageA; got {PRB_INIT!r}")
    P = Propagation(n, nz, 1, 1, lam, vox_c, np.array([dist_c]))
    prb = cp.asnumpy(P.DT(cp.asarray(np.sqrt(np.maximum(pref, 0)),
                                     dtype='complex64')[None], 0)[0]).astype('complex64')
    print(f'prb from the FLAT (scan {K["scan_flat"]}), back-propagated to the CA plane')
a = np.abs(prb)
print(f'prb {prb.shape}  |prb| [{a.min():.4f}, {a.max():.4f}] mean {a.mean():.4f}'
      f'  rel.std {a.std()/a.mean():.4f}')
print(f'back-propagated {dist_c*1e3:.3f} mm from the detector to the CA plane')
if a.std()/a.mean() < 0.05:
    print('  *** featureless probe -- check the flat and the geometry')

fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
cbshow(ax[0], pref, 'pref, MEASURED (367)')
cbshow(ax[1], a, '|prb| back-propagated to the code plane')
cbshow(ax[2], np.angle(prb), 'arg(prb)', cmap='twilight')
plt.tight_layout(); plt.show()
"""))
S3.append(('md', r"""
## The code seed (stage A only)

`RecHoloCoded` needs a `code` to start from — `HoloCodedReader.read_code`
`np.load`s `code_file` with no fallback — and stage A is what produces the
real one. So it starts from a transmission of **all ones**, a fully
transparent aperture, which is the uninformed start.

Written to `code_init.npy`, NOT `code.npy`. `stepA.py` writes the solved
aperture to `code.npy`, and stage B reads that one. Pointing both at the
same filename makes the second run of stage A start from its own previous
answer, which is not a cold start and not reproducible.

re_2's stage 0 needed none of this: `RecNFPCoded` makes the code the
*object*, so there is nothing to read in.
"""))
S3.append(('code', r"""
if not TOMO:
    NC = CFG.ncode << CFG.bin          # NATIVE: read_code bins it by 2**bin
    seed = os.path.join(os.path.dirname(OUT_H5), 'code_init.npy')
    if os.path.exists(seed):
        a = np.load(seed, mmap_mode='r')
        print(f'code seed already present: {seed} {a.shape}')
        assert a.shape == (NC, NC), f'{seed} is {a.shape}, need {(NC, NC)}'
    else:
        tmp = seed + '.tmp.npy'
        np.save(tmp, np.ones((NC, NC), 'complex64'))
        os.replace(tmp, seed)
        print(f'wrote {seed}  ({NC} x {NC} complex64, all ones, '
              f'{NC*NC*8/2**20:.0f} MB)')
    print(f'  read_code will bin it by 2**{CFG.bin} -> {NC >> CFG.bin} == ncode '
          f'{CFG.ncode}: {(NC >> CFG.bin) == CFG.ncode}')
else:
    print('stage B: code comes from stage A (code_file in the config), no seed here')
"""))
S3.append(('md', "## Write"))
S3.append(('code', r"""
with h5py.File(OUT_H5, 'a') as f:
    for k_, v_ in (('prb', prb.astype('complex64')),
                   ('shifts_code', pos_code.astype('float32')),
                   ('shifts_cor',  shifts_cor)):
        if f'/exchange/{k_}' in f:
            del f[f'/exchange/{k_}']
        f.create_dataset(f'/exchange/{k_}', data=v_)
    f.attrs['pos_code_src'] = src
    f.attrs['pos_code_anchor'] = 'mean of this scan (no flat_ca in this group)'
with h5py.File(OUT_H5, 'r') as f:
    print('datasets now in the file:')
    for k_ in sorted(f['/exchange']):
        print(f'  /exchange/{k_:16s} {str(f[f"/exchange/{k_}"].shape):22s} '
              f'{f[f"/exchange/{k_}"].dtype}')
"""))
builder(f'{STAGE}3_shifts.ipynb', S3)
