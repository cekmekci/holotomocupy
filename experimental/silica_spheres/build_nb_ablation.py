"""Build stepB4_paganin_ablation.ipynb.

    python build_nb_ablation.py && python check_nb.py stepB4_paganin_ablation.ipynb

Modelled on `AtomiumS2_coded/step5_paganin_ablation.ipynb`: a diagnosis
notebook, not the production path. `BIN` and `STRIDE` shrink the data so a
pass is minutes rather than hours, and **nothing is written to disk**.

Differences from AtomiumS2's, all forced by this dataset:

  * `prb` comes from `/exchange/prb` in codedHT.h5, which stepB3_shifts
    writes from the clean beam of scan 367 back-propagated (`prb_init =
    flat`). This group has no static CA1 and no `scan_flat_ca`, so there is
    no second probe to choose between -- unlike the 279-299 group, whose
    stage-0 probe carried CA1. (An older copy of this note said "scan 297",
    which belongs to that other group; corrected 2026-12-03.)
  * `delta/beta` and `rot_axis_offset` were unknown when this was written
    and are now measured, so the hardcoded starting points below were
    refreshed on 2026-12-03 to 400 and (0.0, -55.41). They are still
    SWEPT -- that is the point of the notebook.
  * `shifts_code` comes from registration, and like AtomiumS2's it is
    integer-valued, so the sub-pixel diagnostic applies directly.

KNOBS ARE HARDCODED HERE ON PURPOSE and are NOT read from
config_stepB.conf. An ablation has to be free to try values the production
config does not hold, so coupling the two would defeat it. The cost is that
these literals go stale when the config moves; the comments say what the
config currently says, so a disagreement is visible.
"""
import json
import os

C = []
md = lambda s: C.append({"cell_type": "markdown", "metadata": {},
                         "source": s.strip('\n').splitlines(keepends=True)})
code = lambda s: C.append({"cell_type": "code", "execution_count": None,
                           "metadata": {}, "outputs": [],
                           "source": s.strip('\n').splitlines(keepends=True)})

md(r"""
# Step 4 — Paganin + FBP, ABLATION

Ablation copy, after `AtomiumS2_coded/step5_paganin_ablation.ipynb`. Per
angle the modelled flat field is `prb x code window` propagated together;
blur it and the measurement, divide, strip the rim, pad, Paganin. Then one
global background subtraction and an FBP.

**This notebook writes nothing.** `BIN` and `STRIDE` shrink the problem so a
pass is minutes. Only `BIN = 0` would be the production path.

Both knobs are hardcoded below, independently of `config_stepB.conf`, and
both are swept. The starting points are what has since been measured:

- **`delta/beta`** — 399 for SiO2 at 19.6099 keV from xraylib (delta 1.189e-6,
  beta 2.980e-9). It sets the low-frequency boost, and silica spheres are
  almost entirely low-frequency signal.
- **`rot_axis_offset`** — `(0.0, -55.41)` unbinned. Col from 180-deg mirror
  pairs (-54.5 over 126 pairs) plus the solver's own -0.91 px refinement.
  The row is pure gauge. A wrong axis gives a doubled or smeared
  reconstruction no amount of Paganin fixes.
""")

code(r"""
# ---- paths and knobs. Hardcoded, like AtomiumS2's ablation. --------------
import os, sys
sys.path.insert(0, os.path.abspath('.'))
sys.path.insert(0, os.path.abspath('../../src'))

PATH_H5   = '/data3/cekmekci/silica_spheres/ht/codedHT.h5'
PATH_CODE = '/data3/cekmekci/silica_spheres/rec/holo/stepA/code.npy'   # from STAGE A

BIN, STRIDE = 2, 10         # 2**BIN downsample; every STRIDEth of 2502 angles
#                           # STRIDE MUST DIVIDE 1250 (see the mirror-pair
#                           # cell): 1, 2, 5, 10, 25. NOT 8, which worked on
#                           # re_2's 3601/1800 but does not divide 1250.

NOBJ_FACTOR = 1.25          # object grid = detector * 1.25
DELTA_BETA  = 400.0         # xraylib, SiO2 at 19.6099 keV -> 399. SWEPT below.
MASK_R      = 0.9           # FBP circular mask. NOTE tomo.py:62 squares it
ROT_AXIS_OFFSET_PX = (0.0, -55.41)  # (row, col) UNBINNED, measured. SWEPT below
ALPHA        = 1e-2
SMOOTH_FWHM  = 17.0         # UNBINNED px, on numerator AND denominator
EDGE_CROP    = 36           # UNBINNED px stripped off each side
BG_BOX         = (0.05, 0.15, 0.05, 0.15)   # fractions of the DETECTOR
PAGANIN_BG_BOX = (0.15, 0.25, 0.15, 0.25)   # fractions of the PADDED frame
# Set by the PICKER cell below. While they are None the boxes above are used
# on ANGLE 0, which is what the pipeline does and is almost certainly wrong --
# the capillary is 2088 px in a 2048 crop, so angle 0 has no guarantee of any
# background at all. Pick a frame where you can SEE background, drag a window
# over it, and every cell after the picker uses the value you chose.
BG_PICK  = None     # pad level, in the DIVISION (replaces the BG_BOX mean)
GBG_PICK = None     # global phase offset (replaces the PAGANIN_BG_BOX mean)
FBP_FILTER   = 'shepp'
HP_CUT       = 0.008        # high-pass cutoff (cycles/px) on the 1-D profiles
                            # method A correlates. 0 disables it.
                            #
                            # THIS IS THE FIX FOR re_2's FALSE +134.8 px. A
                            # broad feature that does NOT mirror -- the
                            # illumination envelope, probe asymmetry, residual
                            # code -- captures the correlation once it
                            # dominates, and the estimator then returns THAT
                            # feature's offset instead of the axis. Verified on
                            # synthetic data: an envelope 3x the sample at +60
                            # px made the estimator report +58.6 for a true
                            # axis of 0, stably, at every amplitude. A
                            # contaminated answer is REPRODUCIBLE, so a tight
                            # MAD is not evidence. Cutoffs >= 0.008 recovered
                            # the true 0 exactly.
print(f'BIN {BIN} STRIDE {STRIDE} -> this is a DIAGNOSIS run, nothing is saved')
""")

code(r"""
import numpy as np, cupy as cp, h5py
import cupyx.scipy.ndimage as ndimage
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from holotomocupy.propagation import Propagation
from holotomocupy.tomo import Tomo

def cbshow(ax, img, title, cmap='gray', pct=(1, 99)):
    img = np.asarray(img); lo, hi = np.percentile(img, pct)
    im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
    ax.set_title(title, fontsize=8)
    cax = make_axes_locatable(ax).append_axes('right', size='4%', pad=0.04)
    ax.figure.colorbar(im, cax=cax)

def bin2(a, k):
    for _ in range(k):
        a = 0.25*(a[..., 0::2, 0::2] + a[..., 0::2, 1::2]
                  + a[..., 1::2, 0::2] + a[..., 1::2, 1::2])
    return a

nb = 2 ** BIN
with h5py.File(PATH_H5, 'r') as f:
    energy = float(f['/exchange/energy'][0]); det_px = float(f['/exchange/detector_pixelsize'][0])
    fdd = float(f['/exchange/focusdetectordistance'][0])
    z1  = float(f['/exchange/z1'][0]); z1c = float(f['/exchange/z1_code'][0])
    ntheta_full, nz_full, n_full = f['/exchange/pdata'].shape
    theta_all = f['/exchange/theta'][:].astype('float32')
    sc_all    = f['/exchange/shifts_code'][:].astype('float32')
    scor_all  = f['/exchange/shifts_cor'][:].astype('float32')
    prb_full  = np.asarray(f['/exchange/prb'], 'complex64')   # written by stepB3_shifts

sel   = np.arange(0, ntheta_full, STRIDE)
ntheta = len(sel)
theta_deg = theta_all[sel]
nz, n = nz_full // nb, n_full // nb
nobj  = int(n * NOBJ_FACTOR) // 2 * 2
nzobj = nobj * nz // n
crop  = EDGE_CROP // nb
sigma = (SMOOTH_FWHM / (2*np.sqrt(2*np.log(2)))) / nb

# geometry at this bin
det_b = det_px * nb
mag   = fdd / z1
vox   = det_b / mag
lam   = 1.24e-9 / energy
distance = z1 * (fdd - z1) / fdd
z2c = z1 - z1c
distance_code = (z1c*z2c)/(z1c+z2c) * ((z1/z1c)/(z1c/z1))**2 * (z1c/z1)**2

code_g = cp.asarray(bin2(np.load(PATH_CODE).astype('complex64'), BIN))
prb_g  = cp.asarray(bin2(prb_full, BIN))
NCODE  = code_g.shape[0]
sc     = sc_all[sel] / nb
pos_obj = (scor_all[sel] + np.array(ROT_AXIS_OFFSET_PX)) / nb

P_s = Propagation(n, nz, 1, 1, lam, vox, np.array([distance]))
P_c = Propagation(n, nz, 1, 1, lam, vox, np.array([distance_code]))

print(f'{ntheta} of {ntheta_full} angles, {nz} x {n} px, nobj {nobj}, ncode {NCODE}')
print(f'voxel {vox*1e9:.1f} nm  d_code {distance_code*1e3:.2f} mm  d {distance*1e3:.2f} mm')
print(f'sigma {sigma:.2f} px  crop {crop} px  |shifts_code| max {np.abs(sc).max():.0f} px')
print(f'shifts_code fractional part max {np.abs(sc*nb - np.round(sc*nb)).max():.3f}'
      f'  <- 0 means argmax with no sub-pixel refinement')

# Cache every selected frame, BINNED, once. 451 x 512^2 float32 is ~0.5 GB,
# and it turns each sweep step from a 7 GB disk pass into GPU-only work --
# the delta/beta and rotation-axis sweeps below are 13 passes between them.
import time
_t = time.time()
FRAMES = np.zeros((ntheta, nz, n), 'float32')
with h5py.File(PATH_H5, 'r') as f:
    for k, j in enumerate(sel):
        FRAMES[k] = bin2(np.asarray(f['/exchange/pdata'][int(j)], 'float32'), BIN)
print(f'cached {FRAMES.nbytes/2**30:.2f} GiB of frames in {time.time()-_t:.0f}s')
""")

code(r"""
def fourier_shift_2d(arr, dc, dr):
    nr, nc = arr.shape
    Fc, Fr = cp.meshgrid(cp.fft.fftfreq(nc).astype('float32'),
                         cp.fft.fftfreq(nr).astype('float32'))
    out = cp.fft.ifft2(cp.fft.fft2(arr.astype('complex64'))
                       * cp.exp(-2j*cp.pi*(Fr*dr + Fc*dc)).astype('complex64'))
    return out if arr.dtype.kind == 'c' else out.real.astype('float32')

def code_window(k, off=(0.0, 0.0), G=8):
    s = sc[k] + np.asarray(off)
    dy, dx = int(round(s[0])), int(round(s[1]))
    cr, cc = NCODE//2 - dy, NCODE//2 - dx
    w = code_g[cr-nz//2-G:cr+nz//2+G, cc-n//2-G:cc+n//2+G]
    return fourier_shift_2d(w, dc=float(s[1]-dx), dr=float(s[0]-dy))[G:-G, G:-G]

def flat_field(k, off=(0.0, 0.0)):
    return cp.abs(P_s.D(P_c.D((prb_g*code_window(k, off))[None], 0), 0)[0])**2

def ratio(k, frame=None, off=(0.0, 0.0), smooth=True):
    num = cp.asarray(FRAMES[k] if frame is None else frame)
    den = flat_field(k, off)
    if smooth and sigma > 0:
        num = ndimage.gaussian_filter(num, sigma)
        den = ndimage.gaussian_filter(den, sigma)
    return num / (den + 1e-5)
print('helpers defined')
""")

md(r"""
## Sanity: does the modelled flat field actually match the measurement?

Flat field, blurred flat field, measured frame, blurred frame, and the
division, for four angles. **Yellow** is `BG_BOX`; its mean in the division
at angle 0 is the pad level.

The division is what Paganin sees. If it still carries the CA2 lattice, the
flat field is wrong and nothing downstream will be right.
""")

code(r"""
from matplotlib.patches import Rectangle
KS = [0, ntheta//4, ntheta//2, 3*ntheta//4]
fig, ax = plt.subplots(len(KS), 5, figsize=(22, 4.2*len(KS)))
for r, k in enumerate(KS):
    fr = FRAMES[k]
    ff = flat_field(k); rt = ratio(k)
    cbshow(ax[r][0], cp.asnumpy(ff), f'flat field, angle {sel[k]}')
    cbshow(ax[r][1], cp.asnumpy(ndimage.gaussian_filter(ff, sigma)), 'flat, blurred')
    cbshow(ax[r][2], fr, f'measured, theta {theta_deg[k]:.0f} deg')
    cbshow(ax[r][3], cp.asnumpy(ndimage.gaussian_filter(cp.asarray(fr), sigma)), 'measured, blurred')
    cbshow(ax[r][4], cp.asnumpy(rt), 'DIVISION  <- Paganin sees this')
    for a_ in ax[r]:
        a_.add_patch(Rectangle((BG_BOX[2]*n, BG_BOX[0]*nz),
                               (BG_BOX[3]-BG_BOX[2])*n, (BG_BOX[1]-BG_BOX[0])*nz,
                               fill=False, ec='y', lw=1.2))
    c_ = float(np.corrcoef(fr.ravel(), cp.asnumpy(ff).ravel())[0, 1])
    print(f'angle {sel[k]:5d}: corr(measured, flat) {c_:+.3f}   '
          f'division mean {float(rt.mean()):.4f} rel.std {float(rt.std()/rt.mean()):.4f}')
plt.tight_layout(); plt.show()
""")

md(r"""
## The production loop, at this BIN and STRIDE

Division, rim stripped, padded with a linear ramp to the `BG_BOX` level in
**both** axes, reflect-padded against FFT wrap-around, Paganin, un-padded,
shifted by `-pos_obj`. Then one global background off the phase.

AtomiumS2 ramps both axes deliberately — its vertical detector edges carry
structure, and replicated rows are identical at every angle so FBP
back-projects them coherently onto the rotation axis as a bright blob.
""")

code(r"""
def multiPaganin(data, dist, wavelength, voxelsize, delta_beta, alpha):
    fx = cp.fft.fftfreq(data.shape[-1], d=voxelsize).astype('float32')
    fy = cp.fft.fftfreq(data.shape[-2], d=voxelsize).astype('float32')
    fx, fy = cp.meshgrid(fx, fy)
    t = 1 + wavelength*dist*cp.pi*delta_beta*(fx**2 + fy**2)
    ph = cp.log(cp.real(cp.fft.ifft2(t*cp.fft.fft2(data) / (t**2 + alpha))))
    return delta_beta * 0.5 * ph

def pad_taper(proj, bg):
    py0, px0 = (nzobj - proj.shape[0])//2, (nobj - proj.shape[1])//2
    return cp.pad(proj, ((py0, nzobj-proj.shape[0]-py0),
                         (px0, nobj-proj.shape[1]-px0)), 'linear_ramp', end_values=bg)

def paganin_stack(delta_beta=None, pos=None, off=(0.0, 0.0)):
    db = DELTA_BETA if delta_beta is None else delta_beta
    po = pos_obj if pos is None else pos
    pad8 = nobj // 8
    bb = (int(BG_BOX[0]*nz), int(BG_BOX[1]*nz), int(BG_BOX[2]*n), int(BG_BOX[3]*n))
    out = np.zeros((ntheta, nzobj, nobj), 'float32')
    bg = (BG_PICK if BG_PICK is not None
          else float(cp.mean(ratio(0, off=off)[bb[0]:bb[1], bb[2]:bb[3]])))
    for k in range(ntheta):
        kept = ratio(k, off=off)[crop:nz-crop, crop:n-crop]
        pr = cp.pad(pad_taper(kept, bg), pad8, 'reflect')
        ph = multiPaganin(pr, distance, lam, vox, db, ALPHA)[pad8:-pad8, pad8:-pad8]
        out[k] = cp.asnumpy(fourier_shift_2d(ph, dc=-po[k,1], dr=-po[k,0]))
    pb = (int(PAGANIN_BG_BOX[0]*nzobj), int(PAGANIN_BG_BOX[1]*nzobj),
          int(PAGANIN_BG_BOX[2]*nobj), int(PAGANIN_BG_BOX[3]*nobj))
    gbg = (GBG_PICK if GBG_PICK is not None
           else float(out[0, pb[0]:pb[1], pb[2]:pb[3]].mean()))
    return out - gbg, bg, gbg

rec_paganin, BG, GBG = paganin_stack()
print(f'pad level {BG:.5f}   global_bg {GBG:.6f}   '
      f'phase range [{rec_paganin.min():.3f}, {rec_paganin.max():.3f}]')
""")

md(r"""
## PICK THE BACKGROUND — interactive

Choose a frame where background is actually visible, drag a window onto it,
press **Use this**. Every cell below then uses the value you picked instead
of the `BG_BOX` mean on angle 0.

Angle 0 is a bad default and that is why this exists. The capillary is
2088 px wide in a 2048 crop, so it OVERFLOWS, and whether any background is
in frame depends on where the capillary has swung to at that angle. The
pipeline currently takes the pad level from angle 0 once and reuses it for
all 2502 — measured on the division, that level varies 34.6% peak-to-peak
across angles and angle 0 sits 3.1% off the mean.

Two numbers come out, and they are used at different points:

- **pad level** — the mean in the DIVISION. `pad_taper` ramps the padding to
  this, so it should match what is at the frame EDGE.
- **global offset** — the mean in the retrieved PHASE, subtracted from every
  angle. Mostly cosmetic: the FBP ramp filter has zero DC response, so a
  constant offset barely survives to the reconstruction.

Headless-safe. Without ipywidgets, or under nbconvert, it prints the numbers
for the default window and leaves `BG_PICK`/`GBG_PICK` as None, so the
notebook still runs top to bottom.
""")

code(r"""
def _pick_phase(k, r_img):
    '''The production chain for ONE angle: rim strip, pad to bg, reflect,
    Paganin, unpad. Mirrors paganin_stack so what you see is what is used.'''
    pad8 = nobj // 8          # LOCAL in paganin_stack, so re-derive it here
    bg_local = float(cp.mean(r_img[bb_def[0]:bb_def[1], bb_def[2]:bb_def[3]]))
    kept = r_img[crop:nz-crop, crop:n-crop]
    pr   = cp.pad(pad_taper(kept, bg_local), pad8, 'reflect')
    return multiPaganin(pr, distance, lam, vox, DELTA_BETA, ALPHA)[pad8:-pad8, pad8:-pad8]

bb_def = (int(BG_BOX[0]*nz), int(BG_BOX[1]*nz), int(BG_BOX[2]*n), int(BG_BOX[3]*n))

def show_pick(k=0, r0=0, r1=None, c0=0, c1=None, apply=False):
    global BG_PICK, GBG_PICK
    r1 = nz if r1 is None else r1
    c1 = n  if c1 is None else c1
    rt  = ratio(k)
    ph  = _pick_phase(k, rt)
    # the window, mapped from DETECTOR pixels onto the PADDED phase frame
    py0, px0 = (nzobj-(nz-2*crop))//2, (nobj-(n-2*crop))//2
    pr0, pr1 = py0+max(r0-crop,0), py0+max(r1-crop,0)
    pc0, pc1 = px0+max(c0-crop,0), px0+max(c1-crop,0)
    bgv  = float(cp.mean(rt[r0:r1, c0:c1]))
    gbgv = float(cp.asnumpy(ph)[pr0:pr1, pc0:pc1].mean())
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.6))
    cbshow(ax[0], cp.asnumpy(rt), f'DIVISION, frame {sel[k]}, theta {theta_deg[k]:.1f} deg')
    cbshow(ax[1], cp.asnumpy(ph), f'PAGANIN phase, delta/beta {DELTA_BETA:g}')
    ax[0].add_patch(Rectangle((c0, r0), c1-c0, r1-r0, fill=False, ec='yellow', lw=2))
    ax[1].add_patch(Rectangle((pc0, pr0), pc1-pc0, pr1-pr0, fill=False, ec='yellow', lw=2))
    p = cp.asnumpy(rt).mean(axis=0)
    ax[2].plot(p, lw=0.8); ax[2].axvspan(c0, c1, color='y', alpha=0.3)
    ax[2].set(title='column profile of the division  (flat = background)',
              xlabel='detector column'); ax[2].grid(alpha=0.3)
    plt.tight_layout(); plt.show()
    print(f'window rows {r0}-{r1}  cols {c0}-{c1}')
    print(f'  pad level     (division) {bgv:.5f}   sd in window {float(cp.std(rt[r0:r1, c0:c1])):.5f}')
    print(f'  global offset (phase)    {gbgv:.6f}')
    if apply:
        BG_PICK, GBG_PICK = bgv, gbgv
        print(f'  APPLIED -> BG_PICK {BG_PICK:.5f}   GBG_PICK {GBG_PICK:.6f}')
        print(f'  re-run the cells below; paganin_stack now uses these.')
    else:
        print('  tick "apply" to make every cell below use these.')

try:
    import ipywidgets as W
    from IPython.display import display
    _w = dict(
        k=W.IntSlider(0, 0, ntheta-1, 1, description='frame',
                      continuous_update=False, layout=W.Layout(width='70%')),
        r0=W.IntSlider(int(0.05*nz), 0, nz, 8, description='row0', continuous_update=False),
        r1=W.IntSlider(int(0.15*nz), 0, nz, 8, description='row1', continuous_update=False),
        c0=W.IntSlider(int(0.05*n),  0, n,  8, description='col0', continuous_update=False),
        c1=W.IntSlider(int(0.15*n),  0, n,  8, description='col1', continuous_update=False),
        apply=W.Checkbox(False, description='apply'))
    display(W.interactive(show_pick, **_w))
except Exception as _e:
    print(f'ipywidgets unavailable ({_e}); showing the default window only')
    show_pick()
""")

code(r"""
cl = Tomo(nobj, 8, np.deg2rad(theta_deg), mask_r=MASK_R)
def fbp_all(sino):
    v = np.zeros((nzobj, nobj, nobj), 'float32')
    for z0 in range(0, nzobj, 8):
        z1_ = min(z0+8, nzobj)
        v[z0:z1_] = cl.fbp(cp.asarray(sino[:, z0:z1_, :]), FBP_FILTER).get()
    return v
vol = fbp_all(rec_paganin)
print(f'volume {vol.shape}  range [{vol.min():.4f}, {vol.max():.4f}]  std {vol.std():.4f}')
""")

md(r"""
## Orthoslices

Axial, coronal and sagittal. The coronal and sagittal cuts are the ones that
expose padding problems — a pad blob lives in the z-margin and is invisible
axially. Red dashed lines mark the margin boundary; anything bright outside
them is padding, not sample.

**This is also where the sample becomes visible for the first time**, which
answers whether it fits the crop.
""")

code(r"""
mz, my, mx = nzobj//2, nobj//2, nobj//2
pz, pxy = (nzobj-nz)//2, (nobj-n)//2
fig, ax = plt.subplots(1, 3, figsize=(19, 6))
for a_, (img, t) in zip(ax, [(vol[mz], f'axial z={mz}'),
                             (vol[:, my, :], f'coronal y={my}'),
                             (vol[:, :, mx], f'sagittal x={mx}')]):
    cbshow(a_, img, t, pct=(0.5, 99.5))
for a_ in ax[1:]:
    a_.axhline(pz, color='r', ls='--', lw=0.8); a_.axhline(nzobj-pz, color='r', ls='--', lw=0.8)
for a_ in ax:
    a_.axvline(pxy, color='r', ls='--', lw=0.8); a_.axvline(nobj-pxy, color='r', ls='--', lw=0.8)
plt.tight_layout(); plt.show()
prof = np.abs(vol[mz]).mean(0)
print(f'axial |value| profile: centre {prof[nobj//2-20:nobj//2+20].mean():.4f}, '
      f'margin {np.r_[prof[:pxy], prof[-pxy:]].mean():.4f}')
""")

md(r"""
## Sweep: delta/beta

Unknown for silica, and it is the single most consequential knob — it sets
how hard the low frequencies are boosted, which is where this sample's whole
signal lives. Too small and the spheres stay flat; too large and the
reconstruction turns into a smooth bowl with the edges eaten.

Judge on the axial slice, not on a number.
""")

code(r"""
DBS = [50.0, 100.0, 200.0, 400.0, 800.0, 1600.0]   # brackets 400
fig, ax = plt.subplots(2, len(DBS), figsize=(3.6*len(DBS), 8))
for j, db in enumerate(DBS):
    s_, _, _ = paganin_stack(delta_beta=db)
    v_ = fbp_all(s_)
    cbshow(ax[0][j], v_[mz], f'db {db:g}, axial', pct=(0.5, 99.5))
    cbshow(ax[1][j], v_[:, my, :], f'db {db:g}, coronal', pct=(0.5, 99.5))
    c_ = v_[mz][pxy:-pxy, pxy:-pxy]
    print(f'  delta/beta {db:7g}: slice std {c_.std():.5f}  '
          f'range [{c_.min():+.4f}, {c_.max():+.4f}]')
plt.tight_layout(); plt.show()
""")

md(r"""
## Rotation axis — measured two ways, on the DATA

A sweep is the slow way, and the Paganin phase is the wrong thing to
correlate: Paganin IS a low-pass filter, so its correlation peak is broad.
Two methods instead, which fail differently, so agreement is the evidence.

**A. Mirror pairs on the UNSMOOTHED division.** With array centre `x0` and
axis at `x0 + c`,

```
p_{theta+180}(x) = p_theta(2(x0+c) - x)
flip about the ARRAY centre:  f(x) = p_theta(x + 2c)
```

so the correlation gives `-2c`. The division is the data with CA2 removed
and the propagation fringes still sharp — `smooth=False`, no Paganin.

**The fixed-pattern trap.** Residual CA2 and probe mismatch sit in the same
detector pixel at every angle and do NOT mirror, so they pull the
correlation toward `c = 0` — the same failure that broke the shift
detection. The sample rotates and the residue does not, so each projection
is divided by the **angle-mean** first. That is the step that makes this
work at all.

**B. Centre-of-mass sinusoid on the Paganin phase.** The centroid traces
`m(theta) = a + b cos + c sin`, and `a` is the axis. **A centroid is immune
to smoothing** — a low-pass does not move it — so the objection to Paganin
does not apply to this one. It does need the object fully inside the field,
which the ~39 um cluster is in a 77 um crop.

A needs sharp features and tolerates truncation. B needs no sharpness and
tolerates none. If they agree, the number is real.

**NOTE on the pairing.** 2502 frames over 360.0002 deg gives a step of
0.14394, so 180 deg falls at index 1250.50 and there are no exact mirror
pairs. `HALF = 1250` pairs at 179.928 deg, half a step short. Negligible
against the precision here, but it is an approximation re_2 did not need.

The **row** shift is reported too. Mirror partners are not flipped
vertically, so a row offset is genuine vertical drift and belongs in
`shifts_cor`, not in `rot_axis_offset`.
""")

code(r"""
# 2502 frames over 0-360.0002 deg is a step of 0.14394, so 180 deg falls at
# index 1250.50 -- there are NO exact mirror pairs in this scan, unlike
# re_2 where 1800 was exact. HALF = 1250 pairs at 179.928 deg, half a step
# short. That 0.072 deg is far below the registration precision here, but
# it is a real approximation and not the exact construction re_2 used.
HALF = 1250 // STRIDE
assert 1250 % STRIDE == 0, ('STRIDE must divide 1250 (= the nearest index to '
                            '180 deg): 1, 2, 5, 10 or 25')
NPAIR = ntheta - HALF
print(f'{HALF} index step = 180 deg; {NPAIR} mirror pairs')

# every division once, unsmoothed, rim stripped
DIV = np.zeros((ntheta, nz-2*crop, n-2*crop), 'float32')
for k in range(ntheta):
    DIV[k] = cp.asnumpy(ratio(k, smooth=False))[crop:nz-crop, crop:n-crop]
# the fixed pattern: what does NOT change with angle
FIX = np.exp(np.log(np.maximum(DIV, 1e-6)).mean(0))
ROT = np.log(np.maximum(DIV, 1e-6)) - np.log(FIX)      # the rotating part only
print(f'division rel.std {DIV.std()/DIV.mean():.4f}   '
      f'fixed part rel.std {FIX.std()/FIX.mean():.4f}   '
      f'rotating part std {ROT.std():.4f}')
print(f'  -> {100*FIX.std()/FIX.mean()/(DIV.std()/DIV.mean()):.0f}% of the '
      f'division is fixed in the detector frame; that is what would have '
      f'biased the correlation toward c = 0')

def _subpix(cc):
    i = int(np.argmax(cc))
    if 0 < i < len(cc)-1:
        a_, b_, d_ = cc[i-1], cc[i], cc[i+1]; den = a_ - 2*b_ + d_
        return i + (0.5*(a_-d_)/den if den else 0.0)
    return float(i)

# displacement of q relative to p, sub-pixel. A docstring here would end the
# builder's r-string (see the 262/264 README), hence the comment.
def _shift1d(pp, qq, hp=HP_CUT):
    pp = pp - pp.mean(); qq = qq - qq.mean()
    if hp > 0:
        f = np.fft.rfftfreq(len(pp)); w = 1 - np.exp(-(f/hp)**2)
        pp = np.fft.irfft(np.fft.rfft(pp)*w, n=len(pp))
        qq = np.fft.irfft(np.fft.rfft(qq)*w, n=len(qq))
    cc = np.fft.fftshift(np.fft.irfft(np.fft.rfft(qq)*np.conj(np.fft.rfft(pp)),
                                      n=len(pp)))
    return _subpix(cc) - len(pp)/2

ks = np.arange(NPAIR)
csA = np.array([-0.5*_shift1d(ROT[k].sum(0), ROT[k+HALF][:, ::-1].sum(0)) for k in ks])
rsA = np.array([ _shift1d(ROT[k].sum(1), ROT[k+HALF].sum(1))              for k in ks])
mad = lambda v: float(np.median(np.abs(v-np.median(v))))
cA, rA = float(np.median(csA)), float(np.median(rsA))
print(f'\nA  mirror / division : column {cA:+.2f} px (MAD {mad(csA):.2f}) '
      f'-> {cA*nb:+.1f} UNBINNED')
print(f'                       row    {rA:+.2f} px (MAD {mad(rsA):.2f}) '
      f'-> {rA*nb:+.1f} UNBINNED   (vertical drift, belongs in shifts_cor)')

# control: the same measurement WITHOUT removing the fixed pattern
csRaw = np.array([-0.5*_shift1d(np.log(np.maximum(DIV[k],1e-6)).sum(0),
                                np.log(np.maximum(DIV[k+HALF],1e-6))[:, ::-1].sum(0))
                  for k in ks[::4]])
print(f'   control, fixed pattern NOT removed: {np.median(csRaw):+.2f} px'
      f'  <- if this sits near 0 while A does not, the trap was real')
""")

code(r"""
# ---- B: centre-of-mass sinusoid on the Paganin phase --------------------
# NO angle-mean subtraction and NO abs() here. Both are right for the mirror
# method and fatal for a centroid: the angle-mean IS most of a roughly
# cylindrical object, so removing it leaves only the deviation, whose
# centroid is not the object's; and abs() on a zero-mean signal folds the
# negative lobes onto the positive ones. A first version did both and
# returned resid rms 37.8 against a fitted amplitude of 19.6 -- a fit twice
# as bad as its own signal.
#
# phi <= 0 for material (holotomocupy_coded's convention) and the global_bg
# subtraction puts vacuum at ~0, so the projected density is -phase clipped
# at 0.
ph0, _, _ = paganin_stack(pos=np.zeros((ntheta, 2), 'float32'))

x = np.arange(ph0.shape[2]) - (ph0.shape[2]-1)/2
m = np.zeros(ntheta); mass = np.zeros(ntheta)
prof = np.zeros((ntheta, ph0.shape[2]), 'float32')
for k in range(ntheta):
    w = -ph0[k].sum(0)                       # projected density, >= 0 on object
    w = w - np.median(np.r_[w[:len(w)//10], w[-len(w)//10:]])   # vacuum to 0
    w = np.maximum(w, 0)
    prof[k] = w
    mass[k] = w.sum()
    m[k] = (w*x).sum()/max(w.sum(), 1e-9)
th = np.deg2rad(theta_deg)
A_ = np.c_[np.ones(ntheta), np.cos(th), np.sin(th)]
coef, *_ = np.linalg.lstsq(A_, m, rcond=None)
cB = float(coef[0]); resid = m - A_@coef
amp = float(np.hypot(coef[1], coef[2]))
QUAL = resid.std() / max(amp, 1e-9)
print(f'B  COM sinusoid      : column {cB:+.2f} px -> {cB*nb:+.1f} UNBINNED')
print(f'   amplitude {amp:.1f} px ({amp*nb*vox*1e6:.1f} um off-axis), '
      f'resid rms {resid.std():.2f} px, resid/amp {QUAL:.2f}')
print(f'   projected mass varies {100*mass.std()/mass.mean():.1f}% over angle '
      f'(a rigid object fully in the field should be ~0)')
if QUAL > 0.5:
    print('   *** resid/amp > 0.5: the centroid does NOT trace a sinusoid, so '
          'B is not a measurement. Usual causes: the object leaves the field, '
          'or the phase has a background that moves with angle.')
else:
    print(f'   B is usable')

print(f'\nA and B differ by {abs(cA-cB)*nb:.1f} UNBINNED px')
if QUAL > 0.5:
    print('   B is unreliable (see above) -- do not weigh it against A')
elif abs(cA-cB)*nb > 5:
    print('   *** they disagree and both look usable -- find out why')
else:
    print(f'   -> rot_axis_offset = (0.0, {cA*nb:+.1f})  UNBINNED px')

# show the profiles B is working from, so a bad centroid is visible
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for k in np.linspace(0, ntheta-1, 6).astype(int):
    ax[0].plot(x, prof[k], lw=0.8, label=f'{theta_deg[k]:.0f} deg')
ax[0].set_xlabel('column [px]'); ax[0].set_ylabel('projected density')
ax[0].legend(fontsize=7); ax[0].set_title('B: the profiles the centroid is taken of')
ax[0].grid(alpha=0.3)
ax[1].plot(theta_deg, mass/mass.mean()); ax[1].set_xlabel('theta [deg]')
ax[1].set_ylabel('mass / mean'); ax[1].grid(alpha=0.3)
ax[1].set_title('projected mass vs angle (flat = object stays in the field)')
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
ax[0].plot(csA, '.', ms=3); ax[0].axhline(cA, color='r', label=f'A {cA:+.2f}')
ax[0].axhline(cB, color='g', ls='--', label=f'B {cB:+.2f}')
ax[0].set_xlabel('pair'); ax[0].set_ylabel('column [px]'); ax[0].legend()
ax[0].set_title('A: per-pair axis'); ax[0].grid(alpha=0.3)
ax[1].plot(theta_deg, m, '.', ms=3, label='COM')
ax[1].plot(theta_deg, A_@coef, 'r-', lw=1, label=f'fit, a = {cB:+.2f}')
ax[1].axhline(cB, color='g', ls='--'); ax[1].legend()
ax[1].set_xlabel('theta [deg]'); ax[1].set_title('B: centroid sinusoid')
ax[1].grid(alpha=0.3)
ax[2].hist(csA, bins=40); ax[2].axvline(cA, color='r'); ax[2].axvline(cB, color='g', ls='--')
ax[2].set_xlabel('px'); ax[2].set_title('spread of A')
plt.tight_layout(); plt.show()

# ---- B's residuals ARE the per-angle horizontal drift -------------------
# m(theta) = a + b cos + c sin + drift(theta). The constant is the axis, the
# sinusoid is the object's own eccentricity, and whatever is left over is
# per-angle motion. That residual is a legitimate estimate of shifts_cor's
# COLUMN -- and only its column: a centroid taken along columns says nothing
# about rows.
#
# NOTE you do not need the fit for the AXIS. Over a full turn sum(cos) and
# sum(sin) vanish (measured 4e-4 and 2e-8 here), so a = mean(m) exactly. The
# fit earns its keep by separating the eccentricity (amp, the trust metric)
# from the drift (resid), which is what this cell wants.
print(f'\naxis without any fit, mean(m) = {m.mean():+.2f} px   '
      f'vs fitted a = {cB:+.2f} px   (full turn, so these must agree)')

if QUAL > 0.5:
    print(f'\nresid/amp {QUAL:.2f} > 0.5 -- the residual is fit error, NOT drift.')
    print('Not writing anything. Fix the containment first: see the mass plot.')
else:
    drift_b = resid                                  # binned px, strided angles
    drift_full = np.interp(np.arange(ntheta_full), sel, drift_b) * nb   # UNBINNED
    out = np.zeros((ntheta_full, 2), 'float32')
    out[:, 1] = drift_full                           # column only; row stays 0
    np.save('shifts_cor_fromB.npy', out)
    print(f'\nper-angle COLUMN drift from B: rms {drift_full.std():.2f} '
          f'ptp {np.ptp(drift_full):.2f} UNBINNED px')
    print(f'  interpolated from {ntheta} strided angles onto all {ntheta_full}')
    print(f'  wrote shifts_cor_fromB.npy  {out.shape}  (column only, row = 0)')
    print('  to use it: add it to /exchange/shifts_cor in stepB3, NOT to')
    print('  rot_axis_offset -- that one is a single constant for the axis.')
    fig, a2 = plt.subplots(figsize=(11, 3.2))
    a2.plot(theta_deg, drift_b*nb, lw=0.8)
    a2.set_xlabel('theta [deg]'); a2.set_ylabel('column drift [UNBINNED px]')
    a2.set_title('B residual = per-angle horizontal drift'); a2.grid(alpha=0.3)
    plt.tight_layout(); plt.show()
""")

code(r"""
# ---- confirm it: FBP at 0 and at the measured axis -----------------------
for lbl, off in (('0 (as configured)', 0.0), (f'{cA*nb:+.1f} (measured)', cA*nb)):
    po = (scor_all[sel] + np.array([0.0, off])) / nb
    s_, _, _ = paganin_stack(pos=po)
    v_ = fbp_all(s_)[nzobj//2][(nobj-n)//2:-(nobj-n)//2, (nobj-n)//2:-(nobj-n)//2]
    print(f'  rot_axis_offset {lbl:22s}  slice std {v_.std():.5f}')
po = (scor_all[sel] + np.array([0.0, cA*nb])) / nb
s_, _, _ = paganin_stack(pos=po)
vfix = fbp_all(s_)
fig, ax = plt.subplots(1, 3, figsize=(18, 6))
cbshow(ax[0], vol[nzobj//2], 'axial, rot_axis_offset = 0', pct=(0.5, 99.5))
cbshow(ax[1], vfix[nzobj//2], f'axial, offset {cA*nb:+.1f} px', pct=(0.5, 99.5))
cbshow(ax[2], vfix[nzobj//2] - vol[nzobj//2], 'difference')
plt.tight_layout(); plt.show()
""")

md(r"""
## Sweep: rotation axis — CROSS-CHECK on the measurement above

The mirror pair already answered this. This sweep is kept only to confirm it
visually, since a number can be right for the wrong reason.

Judge on the pictures. Total variation is reported, but a DOUBLED image also
has high TV, so TV alone cannot pick the winner — the sharpest image can be
a TV minimum or maximum depending on the object.
""")

code(r"""
# WIDE. re_2's sweep spanned only +-24 px and so never reached the +134.8 px
# method A reported there -- its 'sharpest at +6' was an artefact of a range
# five times too narrow. Bracket whatever A says before trusting either.
OFFS = [-160.0, -80.0, -40.0, -20.0, 0.0, 20.0, 40.0, 80.0, 160.0]  # UNBINNED px, column
fig, ax = plt.subplots(1, len(OFFS), figsize=(3.4*len(OFFS), 4))
best = (None, -1)
for j, o in enumerate(OFFS):
    po = (scor_all[sel] + np.array([0.0, o])) / nb
    s_, _, _ = paganin_stack(pos=po)
    v_ = fbp_all(s_)[mz][pxy:-pxy, pxy:-pxy]
    tv = float(np.abs(np.diff(v_, axis=0)).mean() + np.abs(np.diff(v_, axis=1)).mean())
    cbshow(ax[j], v_, f'col offset {o:+.0f} px\nTV {tv:.5f}', pct=(0.5, 99.5))
    print(f'  rot_axis col {o:+7.1f} px: TV {tv:.6f}  std {v_.std():.5f}')
    if tv > best[1]: best = (o, tv)
plt.tight_layout(); plt.show()
print(f'\nsharpest (highest TV) at column offset {best[0]:+.1f} unbinned px')
print('inspect the images -- a doubled image can also raise TV, so do not '
      'take the number alone')
""")

md(r"""
## Diagnostic: is the code residue a sub-pixel `shifts_code` error?

`shifts_code` comes from a plain `argmax` of the cross-correlation with no
sub-pixel refinement, so every value is an integer and `code_window` never
exercises its `fourier_shift_2d` branch. The modelled flat field is therefore
placed on integer pixels only and sits up to ±0.5 px off the measurement,
which the division cannot cancel where the code is steepest.

Scanning a sub-pixel offset: if the high-passed residue has a clear minimum
away from (0, 0), that is the missing sub-pixel refinement and it is worth
adding to step 3.
""")

code(r"""
def hp_rms(k, off):
    r = ratio(k, off=off, smooth=False)[crop:nz-crop, crop:n-crop]
    r = r / r.mean()
    return float(cp.sqrt(cp.mean((r - ndimage.gaussian_filter(r, 2.0))**2)))

GR = np.linspace(-0.5, 0.5, 5)
KS2 = [0, ntheta//2]
for k in KS2:
    tab = np.array([[hp_rms(k, (dy, dx)) for dx in GR] for dy in GR])
    i, j = np.unravel_index(np.argmin(tab), tab.shape)
    print(f'angle {sel[k]:5d}: hp-RMS min {tab[i,j]:.5f} at '
          f'(dy {GR[i]:+.2f}, dx {GR[j]:+.2f})   at (0,0) {tab[2,2]:.5f}  '
          f'-> {100*(tab[2,2]-tab[i,j])/tab[2,2]:+.1f}% improvement')
    print('   ' + np.array2string(tab, precision=5, suppress_small=True).replace('\n','\n   '))
""")

md(r"""
## Verdict

Nothing was saved. Record here what the sweeps settled, then put those
numbers into `config_stepB.conf` and build the production step 4:

- `paganin` = ?
- `rot_axis_offset` = ?
- is the division clean, or does CA2 survive it?
- does the sample fit the crop, and where is it?
- is sub-pixel `shifts_code` worth adding to step 3?
""")

nb_ = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3",
       "language": "python", "name": "python3"},
       "language_info": {"name": "python", "version": "3.11"}},
       "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   'stepB4_paganin_ablation.ipynb')
if os.path.exists(out) and os.environ.get('FORCE', '') != '1':
    try:
        if any(c.get('outputs') for c in json.load(open(out))['cells']):
            raise SystemExit(f'SKIP {out}: it has outputs. FORCE=1 to overwrite.')
    except SystemExit:
        raise
    except Exception:
        pass
with open(out, 'w') as f:
    json.dump(nb_, f, indent=1)
print('wrote', out, len(C), 'cells')
