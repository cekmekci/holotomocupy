#!/usr/bin/env python
"""
Pre-flight check -- run before step 6, fails the job on a missing or
mis-shaped input.

    python preflight.py runs/baseline/config_step6_bin2_nopos.conf

The failures this exists for are the quiet ones, and this folder has more of
them than most:

  * `paganin` is part of a DATASET NAME (`obj_init_re{paganin}_{bin}`), so a
    config whose paganin disagrees with the one steps15 ran under does not
    warn, it raises a KeyError hundreds of GB into a Polaris job.
  * `model` falls back to "amplitude" when the key is absent (config.py:145),
    which is a different misfit from the one the coded arm runs, with no
    message beyond one INFO line.
  * a checkpoint handoff that cannot find the rung above it silently restarts
    from the Paganin seed -- `find_latest_checkpoint` keys on the NAME, not on
    the newest file on disk.
  * `rotation_center_shift` has to agree with what steps15 folded into the
    seed; disagree and the seed and the forward model use different rotation
    axes, which shows up as two offset copies of the object.

Everything checked is cheap: HDF5 headers only, no frames and no volumes read.
Exit 0 = go, 1 = stop.  Warnings do not fail, but they must not scroll past
unseen either.

Modelled on ../AtomiumS2_coded/preflight.py.  Deliberately NOT the one in
AtomiumS1_HT_RD300, which checks steps15's raw-scan inputs and imports
esrf_layout, a module this folder does not have.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h5py                                              # noqa: E402
from holotomocupy.config import parse_args               # noqa: E402

# Scalars and tables Reader.__init__ / read_pos / read_shrink read regardless
# of the rung (reader.py:185-193, 271, 336).
REQUIRED = ('/exchange/cshifts_final', '/exchange/theta', '/exchange/z1',
            '/exchange/energy', '/exchange/detector_pixelsize',
            '/exchange/focusdetectordistance')


def main():
    cfg = parse_args(sys.argv[1])
    errors, warnings = [], []
    f2 = 2 ** cfg.bin
    obj_file = cfg.in_file.replace('.h5', '_obj.h5')

    print(f'config  {os.path.basename(sys.argv[1])}')
    print(f'  bin {cfg.bin}  n={cfg.n} nz={cfg.nz} nobj={cfg.nobj} '
          f'nzobj={cfg.nzobj} ntheta={cfg.ntheta} ndist={cfg.ndist}')
    print(f'  iter {cfg.start_iter} -> {cfg.niter}   model={cfg.model}  '
          f'paganin={cfg.paganin}  rho={cfg.rho}')
    print(f'  in     {cfg.in_file}')
    print(f'  obj0   {obj_file}')
    print(f'  out    {cfg.path_out}')

    # --- the HDF5 -------------------------------------------------------
    if not os.path.exists(cfg.in_file):
        errors.append(f'in_file does not exist: {cfg.in_file}')
    else:
        with h5py.File(cfg.in_file, 'r') as f:
            for k in REQUIRED:
                if k not in f:
                    errors.append(f'{cfg.in_file} has no {k}')

            # The data, one dataset per distance per level (reader.py:396).
            for k in range(cfg.ndist):
                key = f'/exchange/pdata{k}_{cfg.bin}'
                if key not in f:
                    errors.append(f'{cfg.in_file} has no {key} -- step 4 '
                                  f'needs nlevels > {cfg.bin}')
                    continue
                ntheta0, nz0, n0 = f[key].shape
                if k == 0:
                    print(f'  pdata  [{ntheta0}, {nz0}, {n0}] {f[key].dtype} '
                          f'x{cfg.ndist}')
                if nz0 != cfg.nz or n0 != cfg.n:
                    errors.append(
                        f'{key} is {nz0}x{n0} px but this rung wants '
                        f'{cfg.nz}x{cfg.n} -- pdata{{k}}_{{bin}} is ALREADY '
                        f'binned, so nz/n must be the binned numbers')
                need = cfg.start_theta + cfg.ntheta
                if need > ntheta0:
                    errors.append(
                        f'{key} has {ntheta0} angles, too few for '
                        f'ntheta={cfg.ntheta} start_theta={cfg.start_theta}')

            # The flats, start and end of scan (reader.py:412).
            for key in (f'/exchange/pref_{cfg.bin}',
                        f'/exchange/pref_end_{cfg.bin}'):
                if key not in f:
                    errors.append(f'{cfg.in_file} has no {key}')
                elif f[key].shape[0] < cfg.ndist:
                    errors.append(f'{key} has {f[key].shape[0]} planes, '
                                  f'fewer than ndist={cfg.ndist}')

            if '/exchange/cshifts_final' in f:
                sh = f['/exchange/cshifts_final'].shape
                print(f'  shifts {sh}')
                if sh[0] < cfg.start_theta + cfg.ntheta:
                    errors.append(f'cshifts_final has {sh[0]} rows, too few '
                                  f'for ntheta={cfg.ntheta}')
                if len(sh) > 1 and sh[1] < cfg.ndist:
                    errors.append(f'cshifts_final covers {sh[1]} distances, '
                                  f'fewer than ndist={cfg.ndist}')
            if '/exchange/shrink' not in f:
                warnings.append('no /exchange/shrink: read_shrink falls back '
                                'to zeros. Correct for this scan (no '
                                'shrink_list.mat exists), but check that '
                                "rho's tp entry is 0.")

    # --- the object seed, and the handoff -------------------------------
    # Only the start_iter=0 rung reads obj_init (step6.py:93); the others
    # inherit the object through the checkpoint, so a missing seed matters at
    # exactly one level.
    if cfg.start_iter == 0:
        if not os.path.exists(obj_file):
            errors.append(f'{obj_file} does not exist -- step 5 writes the '
                          f'seed there (steps15.py:841)')
        else:
            with h5py.File(obj_file, 'r') as f:
                re_key = f'/exchange/obj_init_re{cfg.paganin}_{cfg.bin}'
                if re_key not in f:
                    have = sorted(k for k in f['/exchange']
                                  if k.startswith('obj_init_re'))
                    errors.append(
                        f'{obj_file} has no {re_key}. Present: {have}. '
                        f'paganin here is {cfg.paganin} and bin is {cfg.bin}; '
                        f'both are part of the name, so this is a config '
                        f'mismatch with config_steps15.conf, not a missing run.')
                else:
                    nzobj0, nobj0 = f[re_key].shape[:2]
                    print(f'  obj0   {f[re_key].shape} {f[re_key].dtype}')
                    if nobj0 < cfg.nobj * cfg.tomo_upsample:
                        errors.append(
                            f'{re_key} is {nobj0} wide, too small for '
                            f'nobj={cfg.nobj} x tomo_upsample='
                            f'{cfg.tomo_upsample}')
                    if nzobj0 < cfg.nzobj:
                        errors.append(f'{re_key} has {nzobj0} z slices, too '
                                      f'few for nzobj={cfg.nzobj}')
                # The silent one this folder was bitten by: steps15 writes
                # `obj_init_imag...`, reader.py used to look only for
                # `obj_init_im...` and filled zeros when it missed.
                im_keys = [f'/exchange/obj_init_im{cfg.paganin}_{cfg.bin}',
                           f'/exchange/obj_init_imag{cfg.paganin}_{cfg.bin}']
                if not any(k in f for k in im_keys):
                    warnings.append(
                        f'no imaginary part for bin {cfg.bin} ({im_keys}): '
                        f'the seed will start at beta=0, unlike the coded arm.')
    else:
        ckpt = os.path.join(cfg.path_out, 'checkpoints',
                            f'checkpoint_{cfg.start_iter:04}.h5')
        if not os.path.exists(ckpt):
            errors.append(
                f'start_iter={cfg.start_iter} but {ckpt} does not exist. '
                f'find_latest_checkpoint keys on the NAME, not the newest on '
                f'disk, so this rung would silently restart from the Paganin '
                f'seed. Run the rung above first, or set start_iter to a '
                f'checkpoint that is there.')
        else:
            with h5py.File(ckpt, 'r') as f:
                src_n = f['obj_re'].shape[-1]
            print(f'  resume {os.path.basename(ckpt)}  (obj {src_n} px '
                  f'-> {cfg.nobj}, x{cfg.nobj // src_n if src_n else 0})')
            if src_n and cfg.nobj % src_n:
                errors.append(f'checkpoint obj is {src_n} px and this rung is '
                              f'{cfg.nobj}: not an integer upsample')

    # --- step 7's answer -------------------------------------------------
    if cfg.correct3d_extra:
        p = cfg.correct3d_extra_file
        if not os.path.exists(p):
            if cfg.start_iter == 0:
                errors.append(
                    f'correct3d_extra=1 but {p} does not exist, and this is '
                    f'the start_iter=0 rung, the only one that reads it -- '
                    f'pass 2 would run with UNCORRECTED positions and nothing '
                    f'would say so. Run step 7 first.')
            else:
                print(f'  note   correct3d_extra=1 but {os.path.basename(p)} '
                      f'is absent; inert at start_iter>0, pos comes through '
                      f'the checkpoint')
        else:
            nrow = sum(1 for ln in open(p) if ln.strip()
                       and not ln.lstrip().startswith('#'))
            print(f'  extra  {os.path.basename(p)}  {nrow} rows')
            if nrow < cfg.start_theta + cfg.ntheta:
                errors.append(f'{p} has {nrow} rows, too few for '
                              f'ntheta={cfg.ntheta}')

    # --- the handoff checkpoint this rung is supposed to leave behind -----
    # rec_mpi's loop is `range(start_iter, niter)` (rec_mpi.py:602), EXCLUSIVE,
    # and a checkpoint lands only on `i % checkpoint_step == 0`
    # (rec_mpi.py:2082).  So the last file this rung writes is at the largest
    # multiple of checkpoint_step that is <= niter-1.  A downstream rung whose
    # start_iter is `niter` therefore finds nothing, and because
    # find_latest_checkpoint keys on the NAME it restarts from the Paganin
    # seed in silence.  niter = handoff + 1 is the fix, and is what
    # AtomiumS1_HT_RD300 does (1025 / 1281 / 1537).
    #
    # This is an rec_mpi property only.  rec_coded_mpi writes a checkpoint at
    # `niter` unconditionally after its loop (rec_coded_mpi.py:628-642), so
    # the coded folders' round niter values are correct for THAT engine and
    # must not be "fixed" to match these.
    if cfg.checkpoint_step > 0:
        last_exec = cfg.niter - 1
        if last_exec % cfg.checkpoint_step != 0:
            last_ckpt = (last_exec // cfg.checkpoint_step) * cfg.checkpoint_step
            warnings.append(
                f'niter={cfg.niter} runs to iteration {last_exec}, which is '
                f'not a multiple of checkpoint_step={cfg.checkpoint_step}: '
                f'the last checkpoint written will be {last_ckpt:04d}, not '
                f'{cfg.niter:04d}. A next rung with start_iter={cfg.niter} '
                f'will not find its input. Use niter='
                f'{last_ckpt + cfg.checkpoint_step + 1} for a handoff at '
                f'{last_ckpt + cfg.checkpoint_step}.')

    # --- config self-consistency -----------------------------------------
    if len(cfg.rho) != 4:
        errors.append(f'rho has {len(cfg.rho)} entries, expected 4 '
                      f'[obj, prb, pos, tp]')
    elif cfg.lam_laplacian > 0 and abs(cfg.rho[0] - 1.0) > 1e-12:
        warnings.append(f'lam_laplacian={cfg.lam_laplacian:g} with '
                        f'rho[obj]={cfg.rho[0]}: the Laplacian gradient is '
                        f'added without rho_sq[obj] while the data half '
                        f'carries it.')
    if cfg.model != 'intensity':
        warnings.append(f"model={cfg.model!r}, but the coded arm this run is "
                        f"compared against uses 'intensity'. err is not "
                        f"comparable across the two models.")

    # --- output dir ------------------------------------------------------
    parent = os.path.dirname(cfg.path_out.rstrip('/')) or '.'
    if not os.path.isdir(parent):
        errors.append(f'path_out parent does not exist: {parent}')

    for w in warnings:
        print(f'WARNING: {w}')
    for e in errors:
        print(f'ERROR:   {e}')
    if errors:
        print(f'\npreflight FAILED ({len(errors)} error'
              f'{"s" if len(errors) > 1 else ""})')
        return 1
    print('\npreflight OK' + (f' ({len(warnings)} warning'
                              f'{"s" if len(warnings) > 1 else ""})'
                              if warnings else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
