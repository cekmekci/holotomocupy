#!/usr/bin/env python
"""
Write the transfer-sized copy of steps15's output.

    python make_slim.py config_steps15.conf [--out DIR] [--dry-run]

Step 1 writes `/exchange/data{k}` as uint16 and step 2 appends
`/exchange/pdata{k}` as float32 to the SAME file, so `<pfile>.h5` ends up
~319 GB.  Step 6 and step 7 read none of that: they want the BINNED data
(`pdata{k}_{bin}`), the binned flats, the shift and shrink tables, and the
geometry scalars -- see reader.py:185-193 (scalars + theta), :271
(cshifts_final), :336 (shrink), :396 (pdata{k}_{bin}), :412 (pref_{bin},
pref_end_{bin}).  That is ~159 GB, and it is all that has to cross Globus.

`<pfile>_obj.h5` is copied as-is; it is 4.4 GB because stage 5 only builds
the bin-2 seed (`start_level_rec=2`), which is the only level anything reads.

`_proj.h5` and `_srdata.h5` are diagnostics and are NOT copied.
"""

import argparse
import os
import shutil
import sys
import time

import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from holotomocupy.config import parse_args_steps15    # noqa: E402

# Everything Reader and step7 touch, and nothing else.  nlevels is read from
# the config so this stays right if the ladder gains or loses a rung.
SCALARS = ('energy', 'detector_pixelsize', 'focusdetectordistance', 'z1',
           'voxelsize', 'theta', 'cshifts_final', 'shrink')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('config', help='the steps15 config the data was built with')
    p.add_argument('--out', default=None,
                   help='destination directory (default: <path_out>/slim)')
    p.add_argument('--dry-run', action='store_true',
                   help='list what would be copied, with sizes, and stop')
    a = p.parse_args()

    cfg = parse_args_steps15(a.config)
    src_dir = cfg.path_out
    dst_dir = a.out or os.path.join(src_dir, 'slim')
    src = os.path.join(src_dir, f'{cfg.pfile}.h5')
    dst = os.path.join(dst_dir, f'{cfg.pfile}.h5')
    src_obj = src.replace('.h5', '_obj.h5')
    dst_obj = dst.replace('.h5', '_obj.h5')

    # ndist from the data, not assumed: a half-copied scan would otherwise
    # produce a slim file that is quietly missing a plane.
    with h5py.File(src, 'r') as f:
        ndist = sum(1 for k in f['/exchange'] if k.startswith('pdata')
                    and k.endswith('_0'))
    keep = list(SCALARS)
    keep += [f'pdata{k}_{b}' for k in range(ndist) for b in range(cfg.nlevels)]
    keep += [f'pref_{b}' for b in range(cfg.nlevels)]
    keep += [f'pref_end_{b}' for b in range(cfg.nlevels)]

    print(f'src  {src}')
    print(f'dst  {dst}')
    print(f'ndist={ndist}  nlevels={cfg.nlevels}')

    total, missing = 0, []
    with h5py.File(src, 'r') as f:
        for k in keep:
            d = f.get(f'/exchange/{k}')
            if d is None:
                missing.append(k)
            else:
                total += d.size * d.dtype.itemsize
    if missing:
        print(f'ERROR: not in {src}: {missing}')
        return 1
    print(f'{len(keep)} datasets, {total / 1e9:.1f} GB '
          f'(source file is {os.path.getsize(src) / 1e9:.1f} GB)')
    if a.dry_run:
        return 0

    os.makedirs(dst_dir, exist_ok=True)
    t0 = time.time()
    with h5py.File(src, 'r') as f, h5py.File(dst, 'w') as g:
        g.create_group('exchange')
        for i, k in enumerate(keep, 1):
            t = time.time()
            f.copy(f[f'/exchange/{k}'], g['/exchange'], name=k)
            print(f'  [{i:2d}/{len(keep)}] {k:<16} {f[f"/exchange/{k}"].shape} '
                  f'{time.time() - t:.1f} s', flush=True)
    print(f'wrote {dst}  {os.path.getsize(dst) / 1e9:.1f} GB '
          f'in {time.time() - t0:.0f} s')

    shutil.copy2(src_obj, dst_obj)
    print(f'copied {dst_obj}  {os.path.getsize(dst_obj) / 1e9:.1f} GB')
    print('\nGlobus the two files above to '
          '/eagle/APS_IRI/cekmekci/AtomiumS2_md/')
    return 0


if __name__ == '__main__':
    sys.exit(main())
