# Why four notebooks are gone

`step1_convert.ipynb`, `step2_preprocessing.ipynb`, `step3_find_shifts.ipynb` and
`step5_rec_paganin.ipynb` were removed on 2026-12-09. **Use `steps15.py` for stages
1, 2, 3 and 5.**

They duplicated those stages and had silently diverged from the script, so which one
you ran changed the result. Stage 5 was the worst of it:

| | the notebook | steps15.py |
|---|---|---|
| flat division | `frame / (cdata_crop * ref + 1e-6)` | `num / (den + 1e-5)`, `den = \|D(Dc(prb*code_k))\|^2` |
| FBP filter | `'shepp'` | `ramp` |
| FBP scale | `* (pi/4) * sqrt(ntheta/n)` | none |
| `Tomo` mask | `mask_r=0` | `0.9` |

The flat division is not a tuning difference. The notebook multiplied two separate
intensities, code-only times probe-only; the script multiplies the complex fields and
propagates them together, and those are not equal. The other three were deliberate
moves to the advisor's values, recorded in `config_steps15.conf` next to `fbp_filter`
and `mask_r`, that the notebook never picked up.

Stages 1, 2 and 3 agreed on everything checked -- energy, detector pixel size, dezinger
radius and threshold, the bad-pixel patch, `bpm4_ref`, `ref_norm_scalar`,
`distance_code` -- so only stage 5 was actually producing different numbers. The
notebooks were removed anyway, because the next divergence would be just as invisible.

Recover any of them with `git show <rev>:experimental/AtomiumS2_coded/<name>`.

## What was kept, and why

These have NO equivalent in `steps15.py` and must not be removed:

- `step0a_convert_nfp.ipynb`, `step0b_preprocess_nfp.ipynb` -- the only implementation
  of the NFP preprocessing. `steps15.py` begins at stage 1 and `step0.py` consumes
  `data_nfp.h5` rather than building it. The raw NFP scan
  (`/data3/vnikitin/ca/SiemensLH/code2um_nfp18x18_01`, `raw_nfp` in
  `config_step0.conf`) is no longer on disk, so these two notebooks are the only
  surviving record of how `code.npy` and `prb.npy` were derived.
- `step0_sanity.ipynb` -- NFP checks.
- `step5_paganin_ablation.ipynb`, `step5_shift_ablation.ipynb` -- the ablations the
  stage-5 knobs in `config_steps15.conf` were chosen from; that file cites the first
  by name.
- `sim_psf_mismatch.ipynb` -- PSF simulation.
