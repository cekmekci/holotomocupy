"""Build stepB4_paganin.ipynb -- the PRODUCTION Paganin + FBP seed.

    python build_nb_paganin.py && python check_nb.py stepB4_paganin.ipynb

The ablation (`step4_paganin_ablation.ipynb`) is where the knobs get chosen.
This one runs those knobs at full resolution and writes `obj_init.npy`, which
is the only thing step 6 reads.

Ported from `AtomiumS2_coded/steps15.py` stage 5. That script holds the
sinogram in memory and redistributes angles->z with one MPI Alltoallw; this
is single-process, so it just keeps the whole sinogram in RAM. So does
`AtomiumS2_coded/step5_rec_paganin.ipynb`.

An earlier version wrote the sinogram to a chunked HDF5 instead. Do not go
back to that: chunking for the z-slab READ makes the per-angle WRITE touch
every chunk, which came to 309 TiB of read-modify-write and simply stalled.

RUNS UNBINNED, ALWAYS. `CodedReader.read_obj` bins `obj_init.npy` down by
2**bin itself and centres it, so the seed has to be built once at
`nobj << bin` and is then reusable at any rung of the ladder. At crop 2048
and bin 2 that is 2560^3 complex64 = 134 GiB. Every angle is used, as
`steps15.py` stage 5 does -- it has no stride key and neither does this.
"""
import json
import os
import sys

# Which config to build for, and where to put the notebook.
#     python build_nb_paganin.py                          -> stepB4_paganin.ipynb
#     python build_nb_paganin.py config_stepB_pos_ref.conf
#                                      -> stepB_pos_ref_paganin.ipynb
# The seed BAKES IN rot_axis_offset and correct3d_extra_file, so every config
# that differs in either needs its own seed and therefore its own notebook.
CONFIG_FILE = sys.argv[1] if len(sys.argv) > 1 else 'config_stepB.conf'
OUT_NB = (sys.argv[2] if len(sys.argv) > 2 else
          'stepB4_paganin.ipynb' if CONFIG_FILE == 'config_stepB.conf' else
          CONFIG_FILE.replace('config_', '').replace('.conf', '') + '_paganin.ipynb')

C = []
md = lambda s: C.append({"cell_type": "markdown", "metadata": {},
                         "source": s.strip('\n').splitlines(keepends=True)})
code = lambda s: C.append({"cell_type": "code", "execution_count": None,
                           "metadata": {}, "outputs": [],
                           "source": s.strip('\n').splitlines(keepends=True)})

md(r"""
# Step 4 — Paganin + FBP seed, PRODUCTION

Writes `obj_init.npy`. Step 6 picks it up through `obj_init_file` in
`%CFG%`; without it `read_obj` warns *"no initial object;
starting from zero"* and the volume cold-starts.

Knobs come from `%CFG%` and should be whatever
`step4_paganin_ablation.ipynb` settled on. Nothing here is tuned.

**Runs unbinned.** `read_obj` bins and centres the seed itself, so it is
built once at `nobj << bin` and serves every rung.
""")

code(r"""
import os, sys, time
sys.path.insert(0, os.path.abspath('.'))
sys.path.insert(0, os.path.abspath('../../src'))
import numpy as np, cupy as cp, h5py
import cupyx.scipy.ndimage as ndimage
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import maxiv_preprocess as mp
from holotomocupy.config import parse_args_coded
from holotomocupy.propagation import Propagation
from holotomocupy.tomo import Tomo

def cbshow(ax, img, title, cmap='gray', pct=(0.5, 99.5)):
    img = np.asarray(img); lo, hi = np.percentile(img, pct)
    im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
    ax.set_title(title, fontsize=9)
    cax = make_axes_locatable(ax).append_axes('right', size='5%', pad=0.05)
    ax.figure.colorbar(im, cax=cax)

CFG = parse_args_coded('%CFG%')
K   = mp.maxiv_keys('%CFG%')
H   = CFG.in_file
OUT = CFG.obj_init_file
if not OUT:
    raise SystemExit('obj_init_file is not set in %CFG%')

nz, n  = CFG.crop_nz, CFG.crop_n          # NATIVE
nobj   = CFG.nobj  << CFG.bin             # UNBINNED object grid
nzobj  = CFG.nzobj << CFG.bin
DB     = K['paganin']; ALPHA = K['paganin_alpha']
SIGMA  = K['smooth_fwhm']/(2*np.sqrt(2*np.log(2))) if K['smooth_fwhm'] > 0 else 0.0
CROP   = K['edge_crop']
BG_BOX, PBG_BOX = K['bg_box'], K['paganin_bg_box']
FILT, MASK_R = K['fbp_filter'], K['mask_r']

with h5py.File(H, 'r') as f:
    energy = float(f['/exchange/energy'][0]); det_px = float(f['/exchange/detector_pixelsize'][0])
    fdd = float(f['/exchange/focusdetectordistance'][0])
    Z1  = float(f['/exchange/z1'][0]); Z1C = float(f['/exchange/z1_code'][0])
    NT_ALL = f['/exchange/pdata'].shape[0]
    theta_all = f['/exchange/theta'][:].astype('float32')
    sc_all    = f['/exchange/shifts_code'][:].astype('float32')
    scor_all  = f['/exchange/shifts_cor'][:].astype('float32')
    prb = np.asarray(f['/exchange/prb'], 'complex64')
sel = np.arange(NT_ALL); NT = NT_ALL          # EVERY angle, as steps15.py stage 5
theta_deg = theta_all[sel]; sc = sc_all[sel]
pos_obj = scor_all[sel] + np.array(CFG.rot_axis_offset, 'float32')

# step 7's per-angle drift, if a file is configured. THE SEED MUST APPLY THE
# SAME CORRECTION THE SOLVER DOES: CodedReader.read_pos adds it to
# shifts_cor + rot_axis_offset, so a seed built without it is registered
# against a different geometry and the data term rebuilds the object at its
# own positions -- two offset copies. Same two-column (horizontal, vertical)
# layout read_correct3d_extra reads, and NO 1/2**bin scale: the file is in
# unbinned object px and this notebook runs unbinned.
if CFG.correct3d_extra_file:
    _raw = np.loadtxt(CFG.correct3d_extra_file)
    if _raw.shape[0] < NT_ALL:
        raise SystemExit(f'{CFG.correct3d_extra_file}: {_raw.shape[0]} rows, '
                         f'need at least {NT_ALL}')
    _extra = _raw[:NT_ALL, ::-1].astype('float32')[sel]   # -> (row, col)
    pos_obj = pos_obj + _extra
    print(f'correct3d_extra {CFG.correct3d_extra_file}: applied, '
          f'row ptp {np.ptp(_extra[:,0]):.3f}  col ptp {np.ptp(_extra[:,1]):.3f} '
          f'UNBINNED px')
else:
    print('correct3d_extra: none configured -- pos_obj is '
          'shifts_cor + rot_axis_offset only')

lam = 1.24e-9/energy; mag = fdd/Z1; vox = det_px/mag
distance = Z1*(fdd-Z1)/fdd
z2c = Z1-Z1C
distance_code = (Z1C*z2c)/(Z1C+z2c) * ((Z1/Z1C)/(Z1C/Z1))**2 * (Z1C/Z1)**2

print(f'{NT} angles (all of them, as AtomiumS2 stage 5 does), '
      f'detector {nz} x {n} NATIVE')
print(f'object grid {nzobj} x {nobj}^2 UNBINNED  (step 6 bins by 2**{CFG.bin})')
print(f'delta/beta {DB}  alpha {ALPHA}  smooth_fwhm {K["smooth_fwhm"]} '
      f'(sigma {SIGMA:.2f} px)  edge_crop {CROP}  mask_r {MASK_R}  filter {FILT}')
print(f'rot_axis_offset {CFG.rot_axis_offset}')
SINO_GiB = NT*nzobj*nobj*4/2**30
AVAIL    = os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')/2**30
print(f'\nsinogram  {NT} x {nzobj} x {nobj} f32 = {SINO_GiB:.1f} GiB  IN RAM'
      f'   ({AVAIL:.0f} GiB free on {os.uname().nodename})')
print(f'output    {nzobj} x {nobj}^2 complex64 = {nzobj*nobj*nobj*8/2**30:.1f} GiB'
      f'  -> {OUT}  (memmapped, never in RAM)')
if SINO_GiB > 0.8*AVAIL:
    raise SystemExit(f'the sinogram needs {SINO_GiB:.0f} GiB and only {AVAIL:.0f} GiB '
                     f'is free. Run this on a quieter node, or raise bin.')
if DB <= 0:
    raise SystemExit('paganin (delta/beta) is 0 in the config -- set it from the ablation')
""")

md(r"""
## The per-angle chain

`flat_field = |D(D_c(prb x code_window))|^2`, blur both, divide, strip the
rim, pad with a linear ramp to the `BG_BOX` level **in both axes**, reflect
pad against FFT wrap-around, Paganin, unpad, shift by `-pos_obj`.

Ramping both axes is deliberate. AtomiumS2 documents an edge-replicated
vertical pad producing a bright blob on the rotation axis measured at 12.3
against a normal range of +-2-3 — replicated rows are identical at every
angle, so FBP backprojects them coherently.
""")

code(r"""
P_s = Propagation(n, nz, 1, 1, lam, vox, np.array([distance]))
P_c = Propagation(n, nz, 1, 1, lam, vox, np.array([distance_code]))
code_g = cp.asarray(np.load(CFG.code_file).astype('complex64'))
prb_g  = cp.asarray(prb)
NCODE  = code_g.shape[0]

def fourier_shift_2d(a, dc, dr):
    nr, nc = a.shape
    Fc, Fr = cp.meshgrid(cp.fft.fftfreq(nc).astype('float32'),
                         cp.fft.fftfreq(nr).astype('float32'))
    o = cp.fft.ifft2(cp.fft.fft2(a.astype('complex64'))
                     * cp.exp(-2j*cp.pi*(Fr*dr + Fc*dc)).astype('complex64'))
    return o if a.dtype.kind == 'c' else o.real.astype('float32')

def code_window(k, G=8):
    dy, dx = int(round(sc[k,0])), int(round(sc[k,1]))
    cr, cc = NCODE//2 - dy, NCODE//2 - dx
    w = code_g[cr-nz//2-G:cr+nz//2+G, cc-n//2-G:cc+n//2+G]
    return fourier_shift_2d(w, dc=float(sc[k,1]-dx), dr=float(sc[k,0]-dy))[G:-G, G:-G]

def ratio(k, frame):
    num = cp.asarray(frame); den = cp.abs(P_s.D(P_c.D((prb_g*code_window(k))[None],0),0)[0])**2
    if SIGMA > 0:
        num = ndimage.gaussian_filter(num, SIGMA); den = ndimage.gaussian_filter(den, SIGMA)
    return num/(den + 1e-5)

def multiPaganin(data, dist, wl, vx, db, alpha):
    fx = cp.fft.fftfreq(data.shape[-1], d=vx).astype('float32')
    fy = cp.fft.fftfreq(data.shape[-2], d=vx).astype('float32')
    fx, fy = cp.meshgrid(fx, fy)
    t = 1 + wl*dist*cp.pi*db*(fx**2 + fy**2)
    return db*0.5*cp.log(cp.real(cp.fft.ifft2(t*cp.fft.fft2(data)/(t**2 + alpha))))

def pad_taper(p, bg):
    py0, px0 = (nzobj-p.shape[0])//2, (nobj-p.shape[1])//2
    return cp.pad(p, ((py0, nzobj-p.shape[0]-py0), (px0, nobj-p.shape[1]-px0)),
                  'linear_ramp', end_values=bg)
print('helpers ready')
""")

md(r"""
## Pass 1 — Paganin, every angle, into a RAM sinogram

`steps15.py` keeps its slice of the sinogram in memory and redistributes
angles->z with an MPI Alltoallw. Single-process there is nothing to
redistribute, so the whole thing just lives in RAM.
""")

code(r"""
pad8 = nobj//8
bb = (int(BG_BOX[0]*nz), int(BG_BOX[1]*nz), int(BG_BOX[2]*n), int(BG_BOX[3]*n))
assert bb[0] >= CROP and bb[2] >= CROP and bb[1] <= nz-CROP and bb[3] <= n-CROP, \
    'bg_box overlaps the rim stripped by edge_crop'
sino = np.empty((NT, nzobj, nobj), 'float32')
t0, bg = time.time(), None
with h5py.File(H, 'r') as fi:
    for k in range(NT):
        fr = np.asarray(fi['/exchange/pdata'][int(sel[k])], 'float32')
        r = ratio(k, fr)
        if bg is None:
            bg = float(cp.mean(r[bb[0]:bb[1], bb[2]:bb[3]]))
            print(f'pad level from BG_BOX on angle {sel[0]}: {bg:.5f}')
        kept = r[CROP:nz-CROP, CROP:n-CROP]
        pr = cp.pad(pad_taper(kept, bg), pad8, 'reflect')
        ph = multiPaganin(pr, distance, lam, vox, DB, ALPHA)[pad8:-pad8, pad8:-pad8]
        sino[k] = cp.asnumpy(fourier_shift_2d(ph, dc=-pos_obj[k,1], dr=-pos_obj[k,0]))
        if k % 100 == 0:
            el = time.time()-t0
            print(f'  {k:5d}/{NT}  {el:6.0f}s  eta {el/max(k,1)*(NT-k):6.0f}s', flush=True)
# one global background off the phase, from angle 0 (AtomiumS2 :1231)
pb = (int(PBG_BOX[0]*nzobj), int(PBG_BOX[1]*nzobj),
      int(PBG_BOX[2]*nobj), int(PBG_BOX[3]*nobj))
gbg = float(sino[0, pb[0]:pb[1], pb[2]:pb[3]].mean())
sino -= gbg
print(f'pass 1 done in {time.time()-t0:.0f}s, global_bg {gbg:.6f}, '
      f'phase [{sino.min():.4f}, {sino.max():.4f}]')
""")

md(r"""
## Pass 2 — FBP, z slab by z slab, into a memmapped `obj_init.npy`

Real-first: reconstruct the real phase as float32 and set
`imag = -real / delta_beta`. AtomiumS2 found that a complex sinogram makes
`Tomo.RT` leak ~0.4% of the real channel into the imaginary one, where the
true signal is `delta_beta` times weaker — the fine vertical lines.

**THE MINUS SIGN IS REQUIRED.** With `n = 1 - delta + i*beta` the
transmission through thickness `T` is

    exp(i k (n-1) T) = exp(-i k delta T) * exp(-k beta T)

and `rec_coded_mpi.py:1506` builds it as `exp(1j * R u)`, so

    exp(1j*(u_re + i u_im)) = exp(i u_re) * exp(-u_im)

Matching term by term, `u_re = -k delta dx` (NEGATIVE, because n < 1 for
X-rays) and `u_im = +k beta dx` (POSITIVE, or the object amplifies). In
other words `u = k dx (n - 1)`, and the ratio carries a sign:

    u_im / u_re = -beta/delta = -1/(delta/beta)

`multiPaganin` returns `(delta/beta)*0.5*log(exp(-mu T)) = -k delta T`, i.e.
the phase projection, negative, so `L = fbp(...)` is `u_re` and is negative
— correct. Writing `imag = L/DB` would therefore make `u_im` negative too
and `exp(-u_im) > 1`, an object that AMPLIFIES the beam. Measured on the
2026-11-27 seed, `u_im` was -0.023 where physics wants +8.9e-05.

Corrected 2026-12-03. NOTE that `AtomiumS2_coded/steps15.py:558` has the
same `local_obj.imag = L / DELTA_BETA`, and the multi-distance engine uses
the same `exp(1j*psi)` at `rec_mpi.py:1823`, so the derivation says that one
is wrong too. Untested there — no AtomiumS2 data on this machine. Raise it
rather than assuming.

Written to a temporary name and renamed on success, so a run that dies
cannot leave a plausible-looking partial seed.
""")

code(r"""
# obj_init_file need not live beside codedHT.h5 -- a side-by-side pass
# (config_stepB_pos_ref.conf) points it at its own path_out, which may
# not exist yet. open_memmap does not create parents.
os.makedirs(os.path.dirname(OUT), exist_ok=True)
TMP = OUT + '.tmp.npy'
cl = Tomo(nobj, 8, np.deg2rad(theta_deg), MASK_R)
out = np.lib.format.open_memmap(TMP, mode='w+', dtype='complex64',
                                shape=(nzobj, nobj, nobj))
t0 = time.time()
for z0 in range(0, nzobj, 8):
    z1_ = min(z0+8, nzobj)
    L = cl.fbp(cp.asarray(sino[:, z0:z1_, :]), FILT).get()
    out[z0:z1_].real = L          # u_re = -k*delta*dx, negative
    out[z0:z1_].imag = -L/DB      # u_im = +k*beta*dx,  positive. SIGN: see above
    if z0 % 128 == 0:
        el = time.time()-t0
        print(f'  z {z0:5d}/{nzobj}  {el:6.0f}s  '
              f'eta {el/max(z0,1)*(nzobj-z0):6.0f}s', flush=True)
out.flush(); del out
del sino
os.replace(TMP, OUT)
print(f'pass 2 done in {time.time()-t0:.0f}s')
print(f'wrote {OUT}  ({os.path.getsize(OUT)/2**30:.1f} GiB)')
""")

md("## Verify, then look at it")

code(r"""
m = np.load(OUT, mmap_mode='r')
print(f'obj_init {m.shape} {m.dtype}')
assert m.shape == (nzobj, nobj, nobj), 'shape does not match nobj << bin'
mz = nzobj//2
ax_, co_, sa_ = np.asarray(m[mz].real), np.asarray(m[:, nobj//2, :].real), np.asarray(m[:, :, nobj//2].real)
pz, pxy = (nzobj-nz)//2, (nobj-n)//2
print(f'real range [{ax_.min():.4f}, {ax_.max():.4f}]  std {ax_.std():.4f}')
print(f'imag = -real / {DB}, so imag std {ax_.std()/DB:.6f}')
print(f'centre |value| {np.abs(ax_[pxy:-pxy, pxy:-pxy]).mean():.4f}   '
      f'margin {np.abs(np.r_[ax_[:pxy].ravel(), ax_[-pxy:].ravel()]).mean():.4f}'
      f'   <- margin should be well below centre, or the pad is leaking')

# --- does the seed obey the physics? -------------------------------------
# u = k*dx*(n-1) with n = 1 - delta + i*beta, so u_re < 0 (X-ray phase is
# negative) and u_im > 0 (the object must ATTENUATE, since the model is
# exp(1j*u) and |exp(1j*u)| = exp(-u_im)). Asserted rather than printed:
# the 2026-11-27 seed had u_im < 0 everywhere and nothing caught it.
_im = np.asarray(m[mz].imag)
_cen = (slice(pxy, -pxy), slice(pxy, -pxy))
assert ax_[_cen].mean() < 0, (
    f'seed phase is POSITIVE in the centre ({ax_[_cen].mean():+.4g}). For '
    f'n = 1 - delta + i*beta the phase -k*delta*T is negative; a positive '
    f'one means a sign flipped upstream in multiPaganin or in the ratio.')
assert _im[_cen].mean() > 0, (
    f'seed is AMPLIFYING: imag mean {_im[_cen].mean():+.4g} <= 0, so '
    f'|exp(1j*u)| = exp(-u_im) > 1. imag must be -real/delta_beta.')
_k = 2*np.pi/(1.24e-9/energy)
print(f'physics  u_re centre {ax_[_cen].mean():+.4e} rad/voxel  (negative, ok)')
print(f'         u_im centre {_im[_cen].mean():+.4e} rad/voxel  (positive, ok)')
print(f'         for comparison, SiO2 at {energy:.4g} keV and a {vox*1e9:.0f} nm '
      f'voxel wants u_re {-_k*1.189e-6*vox:+.2e}, u_im {+_k*2.980e-9*vox:+.2e}')
fig, a = plt.subplots(1, 3, figsize=(19, 6))
cbshow(a[0], ax_, f'axial z={mz}'); cbshow(a[1], co_, 'coronal'); cbshow(a[2], sa_, 'sagittal')
for x_ in a[1:]:
    x_.axhline(pz, color='r', ls='--', lw=.8); x_.axhline(nzobj-pz, color='r', ls='--', lw=.8)
for x_ in a:
    x_.axvline(pxy, color='r', ls='--', lw=.8); x_.axvline(nobj-pxy, color='r', ls='--', lw=.8)
plt.tight_layout(); plt.show()
print('\nstage B now reads it automatically via obj_init_file in %CFG%')
""")

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3",
      "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}
for _c in C:
    _c['source'] = [ln.replace('%CFG%', CONFIG_FILE) for ln in _c['source']]
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), OUT_NB)
if os.path.exists(p) and os.environ.get('FORCE', '') != '1':
    try:
        if any(c.get('outputs') for c in json.load(open(p))['cells']):
            raise SystemExit(f'SKIP {p}: it has outputs. FORCE=1 to overwrite.')
    except SystemExit:
        raise
    except Exception:
        pass
with open(p, 'w') as f:
    json.dump(nb, f, indent=1)
print('wrote', p, len(C), 'cells')
