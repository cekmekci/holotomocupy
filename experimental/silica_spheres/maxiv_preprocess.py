"""The MAX IV / 19-BM preprocessing chain, in one place.

This is a port of the advisor's pipeline for this beamtime, which is two
scripts rather than one:

    ~VNIKITIN/maxiv/scripts/crop_real.py        crops, stores raw uint16
                                                plus MEAN dark / flat / flat_noca
    ~VNIKITIN/maxiv/scripts/rec_nfp_real.py     does the correction, :151-274

`experimental/MaxIV_XRNT_coded_holo_262_264_gnorm/build_nb_step0.py` is the
same port, inlined into a notebook builder. It lives here as a module instead
because BOTH the stage-0 (scan 283) and stage-6 (scans 296-299) converters
import it, and the stage-0 -> stage-6 handoff is only valid if the two
preprocess identically. `BoneNano_coded_holotomo` duplicates these functions
across two notebooks with a comment asking that they be kept in step; a
shared module removes the chance to get that wrong.

Every function below carries the line of his script it came from. Do not
"improve" one without checking what it does to the other stage.

NOT his, and deliberately so
----------------------------
Nothing. The one place this folder departs from him is in the CALLER, not
here: `BoneNano_coded_holotomo`'s stage 2 divides the data by the flat
PIXEL-WISE, and his chain divides by a SCALAR and keeps the flat as a
separate array that seeds `prb`. We follow him. The forward model already
carries the illumination in `prb`; dividing it out of the data as well
double-counts it.
"""
import configparser
import os

import numpy as np


# ---------------------------------------------------------------- config --
def maxiv_keys(config_file):
    """The MAX IV keys that `holotomocupy.config` has no parser for.

    Scan numbers, HDF5 dataset paths, crop offsets, the position convention
    and the normalisation choice. Read ad hoc over the same config file, as
    `_gnorm/build_nb.py` does with its `_cc` and as
    `BoneNano_coded_holotomo` does with `raw_dir` -- rather than widening
    `parse_args_coded_step0`, which every other folder shares.

    Returns a plain dict. Missing optional keys come back as the documented
    default; missing required ones raise here rather than at first use.
    """
    c = configparser.ConfigParser(inline_comment_prefixes=('#', ';'))
    with open(config_file) as fh:
        c.read_string('[D]\n' + fh.read())
    d = c['D']

    def req(k):
        if k not in d or not d[k].strip():
            raise KeyError(f'{config_file}: required key `{k}` is missing')
        return d[k].strip()

    out = {
        'raw_dir':    req('raw_nfp') if 'raw_nfp' in d else req('raw_dir'),
        # scan numbers
        'scan_data':  int(req('scan_data')),
        'scan_dark':  int(req('scan_dark')),
        'scan_flat':  int(req('scan_flat')),
        # the flat WITH the code. Absent for the stage-0 scan, which has no
        # such thing -- there the code IS the object.
        'scan_flat_ca': (int(d['scan_flat_ca']) if d.get('scan_flat_ca', '').strip()
                         else None),
        # HDF5 layout. Frames live in scan-NNNN_<det>.h5, motors and the beam
        # monitor in the companion scan-NNNN.h5.
        # No default worth having: the two layouts disagree
        # (entry/instrument/ximea/data vs exchange/data) and guessing wrong
        # gives a KeyError deep in a read loop. Required.
        'frames_key': req('frames_key'),
        'posx_key':   d.get('posx_key', '').strip(),
        'posy_key':   d.get('posy_key', '').strip(),
        'theta_key':  d.get('theta_key', '').strip(),
        'i0_key':     d.get('i0_key', 'entry/I0_bcu/data').strip(),
        # crop centre offsets from the frame centre, UNBINNED detector px
        'crop_dy':    int(d.get('crop_dy', '0')),
        'crop_dx':    int(d.get('crop_dx', '0')),
        # motors -> metres, and the sign/axis convention
        'pos_unit':   float(d.get('pos_unit', '1e-3')),
        'pos_sign_x': float(d.get('pos_sign_x', '1')),
        'pos_sign_y': float(d.get('pos_sign_y', '1')),
        'pos_swap':   d.get('pos_swap', 'false').strip().lower() in ('1', 'true', 'yes'),
        # frame selection
        'first':      int(d.get('first', '0')),
        'step':       int(d.get('step', '1')),
        'npos':       int(d.get('npos', '-1')),
        'frames':     d.get('frames', '').strip(),
        # correction
        'use_i0':     d.get('use_i0', 'false').strip().lower() in ('1', 'true', 'yes'),
        'data_norm':  d.get('data_norm', 'flat').strip(),
        # How step0.py seeds the probe. His key and his three options
        # (`rec_nfp_real.py:76, 271-274`): 'flat' back-propagates
        # sqrt(pref) from the detector to the CA plane, 'one' starts at 1.
        # 'mean' is BoneNano_coded_holotomo's variant -- the theta-mean of
        # the frames instead of a flat -- for scans that have no CA-free
        # flat. This group has one (281), so 'flat' is the default.
        'prb_init':   d.get('prb_init', 'flat').strip(),
        # WHICH frame of scan_flat_ca to use. Its frames sit at different CA2
        # positions, so they must NOT be averaged -- see `single_flat`.
        'flat_ca_frame': int(d.get('flat_ca_frame', '0')),
        # Outlier removal. `parse_args_coded_step0` exposes these but
        # `parse_args_coded` does NOT, so stage 6 has to read them here or it
        # would silently preprocess differently from stage 0.
        # step 4 (Paganin + FBP seed). Names as AtomiumS2's config_steps15.
        'paganin':        float(d.get('paganin', '0')),
        'paganin_alpha':  float(d.get('paganin_alpha', '1e-2')),
        'fbp_filter':     d.get('fbp_filter', 'shepp').strip(),
        'mask_r':         float(d.get('mask_r', '0.9')),
        'smooth_fwhm':    float(d.get('smooth_fwhm', '17.0')),
        'edge_crop':      int(d.get('edge_crop', '36')),
        'bg_box':         [float(v) for v in
                           d.get('bg_box', '0.05,0.15,0.05,0.15').split(',')],
        'paganin_bg_box': [float(v) for v in
                           d.get('paganin_bg_box', '0.15,0.25,0.15,0.25').split(',')],
        # ONE test everywhere, the advisor's RELATIVE one:
        # |a - med| > thr * med. Threshold 0.8 and window `dezinger_radius`
        # (he uses 3; 7 is worth sweeping, see diag_dezinger.py). The old
        # ABSOLUTE test is gone -- sharing its 5.0 with the data path flagged
        # 47-49% of every frame, and having two tests meant the dark and the
        # data were filtered by different criteria for no stated reason.
        'dezinger':   ((int(d.get('dezinger_radius', '0')),
                        float(d.get('dezinger_threshold', '0.8')))
                       if int(d.get('dezinger_radius', '0')) else None),
    }
    if out['data_norm'] not in ('flat', 'global'):
        raise ValueError(f"data_norm must be 'flat' or 'global', got "
                         f"{out['data_norm']!r}")
    return out


def check_data_norm(config_a, config_b):
    """Raise unless two configs agree on `data_norm` and `use_i0`.

    The normalisation is a GAUGE the solver absorbs into `prb`. Stage 6
    inherits `prb` from stage 0, so if the two stages normalise differently
    the object has to make up the ratio -- on scan 264 that was a factor
    1.70, i.e. |t| = 1.3, which a passive sample cannot do. `_gnorm` carries
    the same guard; this is it, lifted out so both builders can call it.
    """
    a, b = maxiv_keys(config_a), maxiv_keys(config_b)
    for k in ('data_norm', 'use_i0', 'dezinger'):
        if a[k] != b[k]:
            raise SystemExit(
                f'{k} mismatch: {os.path.basename(config_a)} says {a[k]!r}, '
                f'{os.path.basename(config_b)} says {b[k]!r}. The two stages '
                f'must preprocess identically or the stage-0 probe does not '
                f'match the stage-6 data.')
    return a['data_norm'], a['use_i0'], a['dezinger']


# ------------------------------------------------------------------ paths --
def scan_files(raw_dir, scan):
    """(frames file, companion file) for one scan number.

    TWO layouts exist in this beamtime and they are detected, not configured.

    SPLIT -- scans 279-299. MAX IV writes the detector into
    `scan-NNNN_ximea.h5` and everything else into `scan-NNNN.h5`.
    `crop_real.py:38-41` picks between this RAW layout and a
    distortion-corrected one; nothing here is distortion-corrected, so only
    the raw branch is carried.

    SINGLE -- scans 366-374, already binned 2x2 on the way out of the
    detector. One file per scan, frames at `exchange/data`, motors under
    `entry/measurement/`. No titles and NO GEOMETRY AT ALL -- no energy, no
    z1, no pixel size, not even an attribute. Every number in the config for
    that group comes from the logbook and cannot be cross-checked here.

    Detected on the presence of the `_ximea` file so a caller never has to
    say which it is, and so a config cannot name the wrong one.
    """
    split = os.path.join(raw_dir, f'scan-{int(scan):04d}_ximea.h5')
    companion = os.path.join(raw_dir, f'scan-{int(scan):04d}.h5')
    if not os.path.exists(companion):
        # Without this the autodetect is silently wrong rather than absent:
        # a mistyped raw_dir makes the _ximea probe fail, which looks exactly
        # like the SINGLE layout, and the caller gets a plausible pair of
        # paths to a directory that does not exist.
        raise FileNotFoundError(f'scan {scan}: {companion} does not exist '
                                f'(check raw_dir)')
    return (split, companion) if os.path.exists(split) else (companion, companion)


# ------------------------------------------------------------------- crop --
def crop_box(frame_shape, nz, n, crop_dy=0, crop_dx=0):
    """Centred (slice, slice) of size (nz, n), offset by (crop_dy, crop_dx).

    `crop_real.py:52-55`. Offsets are from the frame CENTRE, so they do not
    change when nz/n change.
    """
    ny, nx = frame_shape[-2:]
    y0 = (ny - nz) // 2 + crop_dy
    x0 = (nx - n) // 2 + crop_dx
    if not (0 <= y0 <= ny - nz and 0 <= x0 <= nx - n):
        raise ValueError(f'crop {nz}x{n} at ({y0},{x0}) leaves the {ny}x{nx} frame')
    return slice(y0, y0 + nz), slice(x0, x0 + n)


def parse_frames(spec, nall, first=0, step=1, npos=-1):
    """Frame indices. An explicit `frames` spec wins over first/step/npos.

    "39-44, 51-56" -> [39..44, 51..56]. Same syntax and same precedence as
    `crop_real.py:45-51` and `rec_nfp_real.py:120-129`.
    """
    spec = (spec or '').strip()
    if spec:
        idx = []
        for part in spec.replace(' ', '').split(','):
            lo, _, hi = part.partition('-')
            idx += list(range(int(lo), int(hi or lo) + 1))
        idx = np.asarray(idx, dtype=int)
        if idx.max() >= nall:
            raise ValueError(f'frames spec reaches {idx.max()} but the scan '
                             f'has {nall} frames')
        return idx
    idx = np.arange(first, nall, step)
    return idx[:npos] if npos > 0 else idx


# -------------------------------------------------------------- reduction --
def mean_stack(fname, key, sl, chunk=4):
    """Mean over every frame of a (n, ny, nx) dataset, cropped.

    `crop_real.py:58-64`. A MEAN, which is his choice for this beamtime --
    his APS_PXM coded package uses a median instead, but that package is not
    what he ran here and the two disagree. Accumulated in float64 so a long
    dark stack does not lose the low bits.
    """
    import h5py
    with h5py.File(fname, 'r') as f:
        d = f[key]
        acc = np.zeros((sl[0].stop - sl[0].start, sl[1].stop - sl[1].start), 'float64')
        for cs in range(0, d.shape[0], chunk):
            ce = min(cs + chunk, d.shape[0])
            acc += np.asarray(d[cs:ce, sl[0], sl[1]], 'float64').sum(0)
        return (acc / d.shape[0]).astype('float32'), int(d.shape[0])


def single_flat(raw_dir, scan, frame, dark, sl, dezinger_cfg=None, frames_key=None):
    """ONE frame of a scan used as a flat. Returns (flat, scale, flat_n).

    Use this instead of `reduce_dark_flat` when the scan's frames are at
    DIFFERENT positions, where averaging would smear the pattern being
    measured. Scan 298 is the case that forced it: its CA2 moves 18.5 um
    across its 10 frames, so the mean is a blurred aperture while one frame
    is a sharp one at a known grid_* reading -- which is also what makes it
    usable as the pos_code anchor.

    Same chain as `reduce_dark_flat` otherwise: dezinger BEFORE the dark
    subtraction, then max(raw - dark, 0) and a SCALAR mean.
    """
    import h5py
    fr, _ = scan_files(raw_dir, scan)
    key = frames_key or 'entry/instrument/ximea/data'
    with h5py.File(fr, 'r') as f:
        raw = np.asarray(f[key][int(frame), sl[0], sl[1]], 'float32')
    nrep = 0
    if dezinger_cfg:
        raw, nrep = dezinger_relative(raw, *dezinger_cfg)
    flat = np.maximum(raw - dark, 0)
    scale = float(flat.mean())
    if scale <= 0:
        raise ValueError(f'scan {scan} frame {frame} is <= dark everywhere')
    return flat, scale, (flat / scale).astype('float32'), nrep


def frame_position(raw_dir, scan, frame, posx_key, posy_key):
    """The (y, x) motor readback of ONE frame, in motor units."""
    import h5py
    _, co = scan_files(raw_dir, scan)
    with h5py.File(co, 'r') as f:
        return (float(np.asarray(f[posy_key][()]).ravel()[int(frame)]),
                float(np.asarray(f[posx_key][()]).ravel()[int(frame)]))


def bin2(a, nbin):
    """Average 2^nbin x 2^nbin blocks of the last two axes."""
    for _ in range(nbin):
        a = 0.5 * (a[..., 0::2, :] + a[..., 1::2, :])
        a = 0.5 * (a[..., :, 0::2] + a[..., :, 1::2])
    return a


def dezinger(img, size, thr):
    """SUPERSEDED 2026-12-03 and NO LONGER CALLED. Use `dezinger_relative`.

    Kept only so the history is readable. Its test is ABSOLUTE -- one global
    sigma for the whole frame -- and on frames carrying sharp coded-aperture
    fringes it fired on 49.0% of stage A and 47.2% of stage B, a median
    filter over half of every frame. The pipeline now uses the advisor's
    relative test everywhere, dark and flat included.

    Replace pixels more than `thr` ROBUST SIGMA off their local median.

    `rec_nfp_real.py:151-160`, unchanged. The sigma is global --
    1.4826 * median|a - median_filter(a)| over the whole array -- not a local
    one, so the test is absolute rather than relative.

    NOT the test in his APS_PXM `holotomocupy_coded/dataio.py:431-462`, which
    is relative (`|a - med| > 0.9 * med`). That package is the lineage of his
    synthetic tests, not of what he ran on this beamtime. Using the wrong one
    would change which pixels are touched on a dark frame, where `med` is
    near zero and the relative test fires everywhere.

    `img` is (ny, nx) or (nframes, ny, nx). Returns (filtered, n_replaced) as
    a numpy array, whatever came in.
    """
    import cupy as cp
    import cupyx.scipy.ndimage as cnd
    a = cp.asarray(img, dtype='float32')
    med = cnd.median_filter(a, size=(1,) * (a.ndim - 2) + (size, size))
    r = a - med
    sig = 1.4826 * cp.median(cp.abs(r))
    bad = cp.abs(r) > thr * sig
    return cp.asnumpy(cp.where(bad, med, a)), int(bad.sum())


def dezinger_relative(img, size, thr):
    """Replace pixels more than `thr` x their LOCAL MEDIAN off it.

    `AtomiumS2_coded/steps15.py:185-193` (`remove_outliers`), verbatim, which
    is what the advisor runs on DATA frames. He calls it at threshold 0.8 and
    AFTER the dark subtraction and clip at 0 (`steps15.py:231-236`).

    USE THIS ON DATA, AND `dezinger` ON THE DARK AND THE FLAT. They are not
    interchangeable and the difference is not cosmetic. `dezinger`'s test is
    |a - med| > thr * sigma with ONE sigma for the whole frame, so on a frame
    full of sharp coded-aperture fringes the typical residual is small while
    the fringe edges are large, and it fires nearly everywhere -- measured
    2026-12-03 at 49.0% of pixels on stage A and 47.2% on stage B, which is a
    median filter applied to half of every frame. This one divides by the
    LOCAL level instead, so legitimate structure at the local scale survives.

    NOW USED ON THE DARK AND THE FLAT TOO, by choice 2026-12-03 -- one test
    everywhere beats two tests with no stated reason for the split. THE RISK
    IS UNMEASURED: a relative test divides by the local median, so on a dark
    with a low pedestal it can fire very widely. It could not be checked here
    because /gdata is not mounted on tomo4/tomo5 and the dark stored in the
    h5 is already filtered. `diag_dezinger.py --dark` measures it on the raw
    frames; run that before trusting a dark produced by this path.

    `img` is (ny, nx) or (nframes, ny, nx). Returns (filtered, n_replaced).
    """
    import cupy as cp
    import cupyx.scipy.ndimage as cnd
    a = cp.asarray(img, dtype='float32')
    med = cnd.median_filter(a, size=(1,) * (a.ndim - 2) + (size, size))
    bad = cp.abs(a - med) > thr * med
    return cp.asnumpy(cp.where(bad, med, a)), int(bad.sum())


# --------------------------------------------------------------- the chain --
def reduce_dark_flat(raw_dir, scan_dark, scan_flat, sl, dezinger_cfg=None,
                     frames_key=None):
    """(dark, flat, scale, flat_n) -- `rec_nfp_real.py:202-210, 268`.

    Order matters and is his: dezinger the dark and the flat BEFORE
    subtracting one from the other, then `flat = max(flat_raw - dark, 0)` and
    `scale = flat.mean()`, a SCALAR. `flat_n = flat / scale` is what seeds
    the probe and what gets stored as `/exchange/pref`.

    `dezinger_cfg` is (size, threshold) or None.
    """
    fd, _ = scan_files(raw_dir, scan_dark)
    ff, _ = scan_files(raw_dir, scan_flat)
    key = frames_key or 'entry/instrument/ximea/data'
    dark, ndark = mean_stack(fd, key, sl)
    flat_raw, nflat = mean_stack(ff, key, sl)
    nrep = (0, 0)
    if dezinger_cfg:
        dark, nd = dezinger_relative(dark, *dezinger_cfg)
        flat_raw, nf = dezinger_relative(flat_raw, *dezinger_cfg)
        nrep = (nd, nf)
    flat = np.maximum(flat_raw - dark, 0)
    scale = float(flat.mean())
    if scale <= 0:
        raise ValueError('flat mean is <= 0 after dark subtraction; the dark '
                         'and flat scans are probably swapped')
    return dark, flat, scale, (flat / scale).astype('float32'), (ndark, nflat), nrep


def dark_subtract(raw, dark):
    """max(raw - dark, 0), BEFORE binning. `rec_nfp_real.py:260, 267`.

    Kept separate from `apply_norm` because the order matters: the dark is at
    full detector resolution, so it has to come off before `bin2`, while the
    normalisation is a scalar divide that commutes with binning. Doing it the
    other way round subtracts an unbinned dark from binned data, which is a
    shape error at best and a silent 4x offset at worst.
    """
    return np.maximum(np.asarray(raw, 'float32') - dark, 0)


def apply_norm(pdata, scale, i0, data_norm, gmean=None):
    """Divide dark-subtracted data to its final scale. `:259-267`.

    'flat'    pdata / scale / i0_j      scale is the SCALAR mean of the flat
    'global'  pdata / gmean             no flat, no I0

    `pdata` must ALREADY be dark-subtracted (and binned, if binning). In place.

    'global' needs the mean over every frame, so the caller computes it once
    the whole stack is built -- it is not knowable from one chunk. His
    version takes it across MPI ranks (`:261`); a single-process converter
    just uses `pdata.mean()`.
    """
    if data_norm == 'global':
        if gmean is None:
            raise ValueError("data_norm='global' needs the global mean")
        pdata /= gmean + 1e-5
    else:
        pdata /= scale
        if i0 is not None:
            pdata /= np.asarray(i0, 'float32').reshape(-1, 1, 1)
    return pdata


def read_i0(companion, i0_key, idx, use_i0):
    """Per-frame beam monitor, normalised by its own mean, or ones.

    `crop_real.py:82-84` + `rec_nfp_real.py:133, 141`. OFF by default and it
    should stay off for this beamtime -- his own README says `I0_bcu` is
    noise, and on scan 262 it held a 0.0041 reading against a mean of 1,
    which scaled a single frame up 245x.
    """
    import h5py
    if not use_i0:
        return np.ones(len(idx)), 'off'
    with h5py.File(companion, 'r') as f:
        if i0_key not in f:
            return np.ones(len(idx)), f'{i0_key} absent -> ones'
        v = np.asarray(f[i0_key][()], 'float64').ravel()[idx]
    return v / v.mean(), i0_key


def read_positions(companion, posx_key, posy_key, idx, voxelsize,
                   pos_unit=1e-3, pos_sign_x=1.0, pos_sign_y=1.0,
                   pos_swap=False, centre=True):
    """Motor readbacks -> object-grid pixels (row, col), centred.

    `rec_nfp_real.py:212-216`:

        pos = [py * unit * sign_y, px * unit * sign_x] / voxelsize
        pos -= pos.mean(0)

    `voxelsize` is the plane the shift happens on. For stage 0 that is the
    CODE plane, since the aperture is the NFP "sample".

    WHICH KEYS. On this beamtime `nf_x`/`nf_y` carry the scan and
    `grid_*_position` is white noise -- the reverse of scans 262/264. The
    caller passes the keys; `preflight.py` is what decides. There is no
    default here on purpose.
    """
    import h5py
    with h5py.File(companion, 'r') as f:
        px = np.asarray(f[posx_key][()], 'float64').ravel()[idx]
        py = np.asarray(f[posy_key][()], 'float64').ravel()[idx]
    pos = np.stack([py * pos_unit * pos_sign_y,
                    px * pos_unit * pos_sign_x], 1) / voxelsize
    if pos_swap:
        pos = pos[:, ::-1]
    if centre:
        pos = pos - pos.mean(0)
    return pos.astype('float32'), px, py


# ------------------------------------------------------------- diagnostics --
def check_degenerate(fname, key, sl, nframes=8, stride=64):
    """Return a warning string if the first `nframes` frames are identical.

    Ported from `holotomocupy_coded/dataio.py:_check_degenerate`. A scan that
    ran with the detector not actually triggering still writes a full-size
    file with correct metadata and sails through everything downstream. One
    strided comparison is cheap insurance; this is the only thing taken from
    that package, and it is a guard rather than a convention.
    """
    import h5py
    with h5py.File(fname, 'r') as f:
        d = f[key]
        k = min(nframes, d.shape[0])
        fr = [np.asarray(d[j, sl[0], sl[1]], 'float32')[::stride, ::stride]
              for j in range(k)]
    if all(np.array_equal(fr[0], x) for x in fr[1:]):
        return (f'the first {k} frames of {os.path.basename(fname)} are '
                f'byte-identical: this file has the right shape and metadata '
                f'but no image data')
    return None


def geometry(energy_kev, z1_m, fdd_m, detector_pixelsize_m, bin=0):
    """(wavelength, magnification, voxelsize, propagation distance).

    `rec_nfp_real.py:193-195` plus the single-distance Fresnel distance
    `z1*z2/(z1+z2)`. `detector_pixelsize_m` is UNBINNED; the bin factor is
    applied here, as `CodedReader.__init__` and `step0.py` both do.
    """
    det = detector_pixelsize_m * 2 ** bin
    mag = fdd_m / z1_m
    vox = det / mag
    wav = 1.24e-9 / energy_kev
    dist = z1_m * (fdd_m - z1_m) / fdd_m
    return wav, mag, vox, dist
