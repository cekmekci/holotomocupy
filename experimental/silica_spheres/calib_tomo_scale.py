"""Measure the scale constant of Tomo.R against a true line integral.

A uniform cylinder on the rotation axis has, for every angle, a sinogram whose
integral over the detector is the disc area in voxels.  That integral is the
zero-frequency sample, which the USFFT reproduces accurately, so it is a far
more robust probe of the scale than any single ray.

    rho = R_code / R_true      (dimensionless, data-independent)

Hypothesis from the normalization factors in tomo.py (phi carries
1/(n*sqrt(n*ntheta)), R applies nd/(4n)):

    rho = sqrt(pi) * nd / (n * sqrt(n * ntheta))
"""
import numpy as np
import cupy as cp

from holotomocupy.tomo import Tomo


def measure_rho(n, ntheta, nd, r_frac=0.3, nz=2):
    r = r_frac * n
    t = np.arange(n) - n / 2.0
    xx, yy = np.meshgrid(t, t)
    disc = (xx ** 2 + yy ** 2 < r ** 2).astype('float32')
    obj = cp.asarray(np.broadcast_to(disc, (nz, n, n)).copy())

    theta = np.linspace(0, np.pi, ntheta, endpoint=False).astype('float32')
    cl = Tomo(n, nz, theta, 0, nd=nd)
    sino = cl.R(obj)                      # [ntheta, nz, nd]

    # detector spans n voxels over nd bins -> bin width n/nd
    area_meas = cp.asnumpy(sino.sum(axis=-1)) * (n / nd)
    area_true = np.pi * r ** 2

    rho = area_meas / area_true
    return float(rho.mean()), float(rho.std())


print(f"{'n':>6} {'ntheta':>7} {'nd':>6} {'rho_meas':>12} {'rho_pred':>12} {'ratio':>9}")
cases = [
    (64, 180, 64),
    (64, 180, 128),
    (64, 720, 64),
    (128, 180, 128),
    (128, 360, 128),
    (256, 180, 256),
    (256, 512, 256),
]
for n, ntheta, nd in cases:
    rho, sd = measure_rho(n, ntheta, nd)
    pred = np.sqrt(np.pi) * nd / (n * np.sqrt(n * ntheta))
    print(f"{n:6d} {ntheta:7d} {nd:6d} {rho:12.6e} {pred:12.6e} {rho/pred:9.5f}"
          f"   (spread {sd/abs(rho):.1e})")
