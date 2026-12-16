#!/usr/bin/env python
"""Which sign does the Paganin seed need for its imaginary channel?

    PYTHONPATH=../../src python test_paganin_sign.py

A closed loop with a KNOWN object, through this repo's own operators. No
convention argument, no appeal to a comment -- build u, forward-model it,
invert it, and read the signs off the result.

    u  ->  psi = R u  ->  I = |D(exp(1j psi))|^2  ->  multiPaganin  ->  fbp  ->  u_hat

The object is built the way every synthetic object in this repository is
built (`tests/disp_study/common.py:373`, `tests/data_mask/probe_lap.py:74`,
`tests/data_mask/repro_rho_cliff.py:105`, `tests/mosaic/gen_data.ipynb`,
`tests/performance/mpi_scaling/create_h5.ipynb`):

    u = phantom * (-delta_v + 1j*beta_v)

with delta_v = k*delta*voxel and beta_v = k*beta*voxel, which is
u = k*voxel*(n - 1) for n = 1 - delta + i*beta. That is the ground truth
this test grades against.

WHAT IT DECIDES. `build_nb_paganin.py` writes `out.imag = s*L/DB` for some
sign s, where L = fbp(multiPaganin(...)) and DB = delta/beta. The test
reports the s that reproduces the true object. It also checks the two things
s depends on, separately, so a failure says WHICH link broke:

  * sign of multiPaganin's output against the true phase projection
  * sign of the true u_im against the true u_re

and it checks the forward model really does attenuate, |exp(1j psi)| < 1,
which is the physical statement the whole question reduces to.

RESULT, 2026-12-03, n=256: minus. multiPaganin returns the phase with the
right sign (ratio +0.988 against the true projection), the true u_im is
POSITIVE where u_re is negative, and u_im/(L/DB) came out NEGATIVE.

SEPARATE FINDING, read `L/u_re` in the output and do not ignore it. `fbp`
does NOT invert `R`. Measured with Paganin taken out of the loop, on a smooth
random field so no support or mask edge can bias it,

    fbp(R(u)) = (4/pi) * sqrt(n/ntheta) * (n/nd) * u

It is a PURE SCALAR -- correlation 0.99997 against the input, and flat to
0.3% in every frequency band from DC to Nyquist -- so one multiply fixes it.
`exp(1j*u)` is not scale-invariant, so the solver cannot absorb it as a
gauge.

WHERE IT COMES FROM. Two independent slips in `src/holotomocupy/tomo.py`:

  tomo.py:282   af = cp.abs(f)*4*nd
                The hard-coded 4 stands where the FBP angular measure pi
                belongs. Textbook FBP over ntheta angles spanning pi is
                (pi/ntheta)*BP; the shipped scalings compose to
                (4n/ntheta)*BP. Swapping 4 -> pi moves the leftover constant
                from 1.265 +- 0.004 to 0.996 +- 0.002.

  tomo.py:364   norm_const = sqrt(n/ntheta) * n/nd
                Over-corrects. R's own 1/(n*sqrt(n*ntheta)) and the filter
                already carry the ntheta dependence, so the correct value is
                just n/nd.

VERIFIED ONE-LINE FIX: `norm_const = (pi/4) * self.n / self.nd` gives
fbp(R(u))/u = 0.99 +- 0.002 at every (n, ntheta) tried -- n = 256..1280,
ntheta = 901..5004.

NOT APPLIED. tomo.py is shared with the advisor's code and every other
experiment, and nobody corrects for it today (`steps15.py:1315` in all eight
variants, `step5_center_sweep.py`, the demos), so every Paganin seed in the
repo carries the factor. At this sample's seed (nobj=2560, ntheta=2502) it
is 1.28. Raise the hard-coded 4 rather than patching around it.

`R` itself is fine and the scaling there is deliberate:
R_repo = R_physical/sqrt(n*ntheta), exact to 1.0000 over 15 (n, ntheta)
combinations, with R/RT a true adjoint pair to 2e-7. One consequence worth
holding on to -- `u` is NOT radians per voxel, it is
u_physical*sqrt(n*ntheta), which is 2531 at this seed's grid. Convert before
comparing any checkpoint against delta/beta physics.
"""
import os
import sys

import numpy as np
import cupy as cp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', 'src'))
from holotomocupy.propagation import Propagation                   # noqa: E402
from holotomocupy.tomo import Tomo                                 # noqa: E402

# --- geometry, the silica_spheres one, scaled down to n = 256 --------------
N, NZ, NTHETA = 256, 64, 180
ENERGY = 19.6099
WL = 1.24e-9 / ENERGY
K = 2 * np.pi / WL
VOX = 75e-9 * 8                      # bin 0 voxel, coarsened with the grid
DIST = 0.4874                        # z1*(fdd-z1)/fdd for this setup
DELTA, BETA = 1.189e-06, 2.980e-09   # xraylib, SiO2 rho=2.2 at 19.6099 keV
DB = DELTA / BETA
ALPHA = 1e-8                         # no regularisation needed on clean data


def phantom(nz, n):
    """A solid cylinder plus a denser core. Positive = material present."""
    z, y, x = np.mgrid[0:nz, 0:n, 0:n].astype('float32')
    y -= (n - 1) / 2
    x -= (n - 1) / 2
    r = np.sqrt(y ** 2 + x ** 2)
    v = (r < n * 0.28).astype('float32')
    v += 0.8 * (r < n * 0.10)
    v *= (np.abs(z - (nz - 1) / 2) < nz * 0.35)
    return v


def multiPaganin(data, dist, wl, vx, db, alpha):
    """VERBATIM from build_nb_paganin.py, so this grades the real thing."""
    fx = cp.fft.fftfreq(data.shape[-1], d=vx).astype('float32')
    fy = cp.fft.fftfreq(data.shape[-2], d=vx).astype('float32')
    fx, fy = cp.meshgrid(fx, fy)
    t = 1 + wl * dist * cp.pi * db * (fx ** 2 + fy ** 2)
    return db * 0.5 * cp.log(cp.real(cp.fft.ifft2(t * cp.fft.fft2(data) / (t ** 2 + alpha))))


def main():
    print(f'grid {NZ}x{N}^2, {NTHETA} angles, voxel {VOX*1e9:.0f} nm, '
          f'z {DIST} m, {ENERGY} keV')
    print(f'delta {DELTA:.3e}  beta {BETA:.3e}  delta/beta {DB:.0f}')

    dv, bv = K * DELTA * VOX, K * BETA * VOX
    print(f'per-voxel  k*delta*vox {dv:+.4e}   k*beta*vox {bv:+.4e}')

    # the object, exactly as every synthetic object in this repo is built
    v = phantom(NZ, N)
    u = (v * (-dv + 1j * bv)).astype('complex64')
    c, w = N // 2, N // 16
    sl = (NZ // 2, slice(c - w, c + w), slice(c - w, c + w))
    print(f'\nTRUE object, u = phantom * (-k*delta*vox + 1j*k*beta*vox)')
    print(f'  u_re centre {u[sl].real.mean():+.4e}   u_im centre {u[sl].imag.mean():+.4e}')
    s_true = np.sign(u[sl].imag.mean() / u[sl].real.mean())
    print(f'  so  u_im = {s_true:+.0f} * u_re / (delta/beta)      <- THE ANSWER')

    theta = np.linspace(0, np.pi, NTHETA, endpoint=False).astype('float32')
    cl = Tomo(N, NZ, theta, 0.9)
    pr = Propagation(N, NZ, NTHETA, 1, WL, VOX, np.array([DIST]))

    psi = cl.R(cp.asarray(u))                       # line integral, radians
    tr = cp.exp(1j * psi)                           # the repo's forward model
    print(f'\nFORWARD  |exp(1j*R u)| min {float(cp.abs(tr).min()):.5f} '
          f'max {float(cp.abs(tr).max()):.5f}')
    print(f'  {"ATTENUATES, physical" if float(cp.abs(tr).max()) <= 1.0001 else "AMPLIFIES -- the object sign is wrong"}')

    img = cp.abs(pr.D(tr, 0)) ** 2                  # the hologram, I0 = 1
    print(f'  hologram I/I0  mean {float(img.mean()):.5f} '
          f'range [{float(img.min()):.4f}, {float(img.max()):.4f}]')

    rec = multiPaganin(img, DIST, WL, VOX, DB, ALPHA)
    a = cp.asnumpy(rec[NTHETA // 2, NZ // 2])
    t_ = cp.asnumpy(psi.real[NTHETA // 2, NZ // 2])
    m = np.abs(t_) > 0.2 * np.abs(t_).max()
    print(f'\nmultiPaganin OUTPUT vs the true phase projection R(u).real')
    print(f'  true  phase proj  mean over the sample {t_[m].mean():+.4f} rad')
    print(f'  paganin output    mean over the sample {a[m].mean():+.4f} rad')
    print(f'  ratio {a[m].mean()/t_[m].mean():+.4f}   '
          f'{"SAME sign -- it returns the phase" if a[m].mean()*t_[m].mean() > 0 else "OPPOSITE sign"}')

    L = cp.asnumpy(cl.fbp(rec, 'shepp'))
    ur, ui = np.asarray(u.real), np.asarray(u.imag)
    print(f'\nFBP of that, against the true u')
    print(f'  L    centre {L[sl].mean():+.4e}')
    print(f'  u_re centre {ur[sl].mean():+.4e}    L/u_re = {L[sl].mean()/ur[sl].mean():+.4f}')
    print(f'  u_im centre {ui[sl].mean():+.4e}')
    s_fit = ui[sl].mean() / (L[sl].mean() / DB)
    print(f'\n  u_im / (L/DB) = {s_fit:+.4f}')
    print(f'  => build_nb_paganin.py must write   out.imag = '
          f'{"-" if s_fit < 0 else "+"}L/DB')
    ok = (s_fit < 0) == True
    print(f'\n{"CONFIRMED: the minus sign is required." if ok else "The PLUS sign is required -- revert the change."}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
