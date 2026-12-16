#!/usr/bin/env python
"""Two summary figures for the silica_spheres scan group, and the one test
that decides what scan 372 actually is.

    python diag_scans.py

Read-only, CPU-only, no GPU. Writes diag_stepA.png and diag_stepB.png here.

THE QUESTION 372 HAS TO ANSWER. The logbook calls it "NFP_CA, 9x9, sample
rot = 0 deg", which reads like a calibration of the aperture alone. If that
is right, every structure in it is the CA and it should TRANSLATE with the
grid_* motor. If the sample is in it instead, the sample sits still while
the CA moves -- so a frame-to-frame cross-correlation has a peak at the
code's motor displacement AND a peak at zero, and the second one is the
sample. That is the test; the pictures are so it can be seen as well.
"""
import os

import numpy as np
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RAW = ('/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/maxiv/'
       'silica_spheres')
HERE = os.path.dirname(os.path.abspath(__file__))

# the sample, measured: 1993 x 4370 px centred at (3523, 4890)
CY, CX, H = 3523, 4890, 1100
BOX = (slice(CY - H, CY + H), slice(CX - H, CX + H))


def frames(scan, idx, sl=BOX):
    with h5py.File(f'{RAW}/scan-{scan:04d}.h5', 'r') as f:
        return np.stack([np.asarray(f['exchange/data'][k, sl[0], sl[1]],
                                    'float32') for k in idx])


def motors(scan, keys):
    with h5py.File(f'{RAW}/scan-{scan:04d}.h5', 'r') as f:
        m = f['entry/measurement']
        return {k: m[k][()] for k in keys if k in m}


def show(ax, img, title, pct=(1, 99), cmap='gray'):
    lo, hi = np.percentile(img, pct)
    h = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(h, ax=ax, fraction=0.046)


def xcorr_peak(a, b):
    """(dy, dx) of b relative to a, and the zero-lag score relative to peak."""
    a = a - a.mean(); b = b - b.mean()
    c = np.fft.ifft2(np.fft.fft2(b) * np.conj(np.fft.fft2(a))).real
    c = np.fft.fftshift(c) / (a.std() * b.std() * a.size)
    ny, nx = c.shape
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    return (iy - ny // 2, ix - nx // 2), float(c.max()), float(c[ny // 2, nx // 2])


dark = frames(366, range(10)).mean(0)
flat = frames(367, range(10)).mean(0) - dark
flat371 = frames(371, range(10)).mean(0) - dark

# ----------------------------------------------------------------- step A --
ks = [0, 4, 40, 76]
f372 = frames(372, ks) - dark
r372 = f372 / np.maximum(flat, 1)
m = motors(372, ('grid_x_position', 'grid_y_position',
                 'nf_x', 'nf_y'))

VOXC = 1.02e-6 / (7.161 / 0.440)            # code-plane voxel, m
print('=== scan 372: does the structure move with the motor?')
print(f'    code-plane voxel {VOXC*1e9:.1f} nm, so 1 um of motor = '
      f'{1e-6/VOXC:.0f} px on the detector\n')
print(f'{"pair":>12} {"motor dx,dy [px]":>22} {"xcorr peak [dy,dx]":>22}'
      f' {"peak":>7} {"zero-lag":>9}')
for j in range(1, len(ks)):
    dmx = (m['grid_x_position'][ks[j]] - m['grid_x_position'][ks[0]]) * 1e-3 / VOXC
    dmy = (m['grid_y_position'][ks[j]] - m['grid_y_position'][ks[0]]) * 1e-3 / VOXC
    (dy, dx), pk, zl = xcorr_peak(r372[0], r372[j])
    print(f'{ks[0]:5d}->{ks[j]:<6d} {dmx:10.1f},{dmy:10.1f} '
          f'{dy:11d},{dx:10d} {pk:7.3f} {zl:9.3f}')

fig, ax = plt.subplots(2, 4, figsize=(21, 11))
show(ax[0, 0], dark, 'scan 366  dark  (mean of 10)')
show(ax[0, 1], flat, 'scan 367  FLAT, full flux  (mean of 10)')
show(ax[0, 2], flat371, 'scan 371  flat at 59% flux  -- NOT USED')
show(ax[0, 3], flat371 / np.maximum(flat, 1), '371 / 367  -- uniform 0.589',
     pct=(2, 98))
for j, k in enumerate(ks[:3]):
    show(ax[1, j], r372[j], f'372 frame {k} / flat   (CA + sample)')
show(ax[1, 3], (frames(372, range(0, 81, 4)) - dark).mean(0)
     / np.maximum(flat, 1), '<372> over the 9x9 mesh / flat\nCA averages out, SAMPLE stays')
fig.suptitle('STAGE A -- coded holography, scans 366 / 367 / 372   '
             f'(crop {2*H} px about the sample at row {CY}, col {CX})',
             fontsize=13)
plt.tight_layout()
plt.savefig(f'{HERE}/diag_stepA.png', dpi=80)
print(f'\nwrote diag_stepA.png')

# ----------------------------------------------------------------- step B --
with h5py.File(f'{RAW}/scan-0368.h5', 'r') as f:
    th = f['entry/measurement/tom_ry'][()]
ka = [int(np.argmin(np.abs(th - a))) for a in (0, 90, 180, 270)]
r368 = (frames(368, ka) - dark) / np.maximum(flat, 1)

fig, ax = plt.subplots(2, 4, figsize=(21, 11))
for j, (k, a) in enumerate(zip(ka, (0, 90, 180, 270))):
    show(ax[0, j], r368[j], f'368 frame {k} / flat   tom_ry = {th[k]:.1f} deg')
show(ax[1, 0], r368[0] - r368[2], 'theta 0  minus  theta 180\n'
     'sample differs, fixed pattern cancels', pct=(2, 98))
show(ax[1, 1], (frames(368, range(0, 2502, 120)) - dark).mean(0)
     / np.maximum(flat, 1), '<368> over all angles / flat\nrotationally averaged')
mb = motors(368, ('grid_x_position', 'grid_y_position'))
ax[1, 2].plot(mb['grid_x_position'], lw=.6, label='grid_x')
ax[1, 2].plot(mb['grid_y_position'] + 163.4, lw=.6, label='grid_y + 163.4')
ax[1, 2].set_xlabel('frame'); ax[1, 2].set_ylabel('mm')
ax[1, 2].set_title('368 CA motor readback', fontsize=9)
ax[1, 2].legend(fontsize=7); ax[1, 2].grid(alpha=.3)
ax[1, 3].plot(th, lw=.8)
ax[1, 3].set_xlabel('frame'); ax[1, 3].set_ylabel('tom_ry [deg]')
ax[1, 3].set_title(f'368 rotation: {len(th)} frames, '
                   f'{th[0]:.2f} -> {th[-1]:.2f} deg', fontsize=9)
ax[1, 3].grid(alpha=.3)
fig.suptitle('STAGE B -- holotomography, scans 366 / 367 / 368',
             fontsize=13)
plt.tight_layout()
plt.savefig(f'{HERE}/diag_stepB.png', dpi=80)
print('wrote diag_stepB.png')
