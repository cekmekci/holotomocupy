# AtomiumS2, multi-distance

Four-plane holotomography, no coded aperture. ESRF ID16A, 33.35 keV, 1800
angles x 4 distances, 2048² detector, 7.0005 nm voxels.

This is the **comparison arm** for [`AtomiumS2_coded`](../AtomiumS2_coded),
which images the same sample with one distance and a moving coded aperture
over 7200 angles. The two scans are dose-matched by construction, so
everything on the reconstruction side here is copied from that folder rather
than from any other multi-distance folder in this tree.

| | this scan | `AtomiumS2_coded` |
|---|---|---|
| frames | 1800 angles x 4 distances = **7200** | 7200 angles x 1 distance = **7200** |
| exposure | 0.2 s | 0.2 s |
| energy | 33.35 keV | 33.35 keV |
| `z1` (first plane) | 2.950 mm | 2.950 mm |
| detector pixel | 3.0375 um | 3.0375 um |
| voxel | 7.0005 nm | 7.0005 nm |
| object grid | 3264³ | 2560³ |
| drift prior | `correct_correct3D.txt` | the same file, interpolated to 7200 |

The object grids differ because the MD object has to hold the least magnified
plane's field of view: `nobj = ceil(2048 / norm_mag[-1] / 64) * 64 = 3264`
with `norm_mag = [1, 0.95888, 0.82345, 0.63667]`. Both arms are at the same
voxel size, so crop to a common region before comparing.

ESRF's own nabu output for this scan corroborates the geometry:
`IMAGE_PIXEL_SIZE_1 = 0.00700051` um, and `rotation_axis_position = 1580.754`
on a `NUM_IMAGE_1 = 3216` grid, i.e. an axis offset of `-26.75` px against the
`-27.00227` the configs use.

---

## Pipeline

| stage | file | reads | writes |
|---|---|---|---|
| 1 | `steps15.py` `config_steps15.conf` | raw EDF | `AtomiumS2_HT_007nm.h5`: `data{k}`, flats, darks, `theta`, `shifts`, geometry |
| 2 | same | the above | + `pdata{k}` |
| 3 | same | `rhapp.mat`, `correct_motion.txt`, `correct_correct3D.txt` | + `cshifts_final`, `shrink` |
| 4 | same | `pdata{k}` | + `pdata{k}_{0,1,2}`, `pref{,_end}_{0,1,2}` |
| 5 | same | all of the above | `AtomiumS2_HT_007nm_obj.h5`: `obj_init_re120_2`, `obj_init_imag120_2` |
| 6 (pass 1) | `step6.py` `runs/<run>/config_step6_bin{2,1}_nopos.conf` | the h5 + the seed | checkpoints, TIFFs, `conv.csv` |
| 7 | `step7.py` | the pass-1 bin-1 checkpoint | `correct_correct3D_extra.txt` |
| 6 (pass 2) | `step6.py` `runs/<run>/config_step6_bin{2,1,0}.conf` | + that correction | checkpoints, TIFFs, `conv.csv` |

Stages 1-5 are one batch script gated by `start_step` (`start_step > N` skips
stage N). They run on **tomo5 only** — they need `/data3` raw-scan access,
which Polaris does not have. Steps 6 and 7 run on Polaris.

### The ladder

Matched rung for rung to
[`AtomiumS2_coded/runs/baseline`](../AtomiumS2_coded/runs/baseline)'s
**configs**: 256 iterations per rung, ending at 768. That folder's README
rung table says 512/256/128 ending at 896 — the table is wrong, and the
finished coded run on Polaris ends at `checkpoint_0768.h5`, confirmed against
the eagle output on 2026-12-02.

```
PASS 1   step6  config_step6_bin2_nopos.conf   iter   0 -> 256   positions frozen
         step6  config_step6_bin1_nopos.conf   iter 256 -> 512
STEP 7   step7  config_step6_bin1_nopos.conf   --iter 512 --bin 0 --ntheta 1800
                                               --score-radius 0.75
PASS 2   step6  config_step6_bin2.conf         iter   0 -> 256   <- applies it
         step6  config_step6_bin1.conf         iter 256 -> 512
         step6  config_step6_bin0.conf         iter 512 -> 768
```

`niter` is the handoff iteration **plus one**, so the configs read 257 / 513
/ 769 where the coded arm's read 256 / 512 / 768. `rec_mpi`'s loop is
`range(start_iter, niter)` — exclusive — and checkpoints land only on
`i % checkpoint_step == 0`, so `niter=256` stops at iteration 255 and the
newest file is `checkpoint_0224.h5`. The next rung's `start_iter=256` then
names a file that was never written, and `find_latest_checkpoint` keys on the
name, so it restarts from the Paganin seed without saying so. `niter=257`
executes iteration 256 and writes `checkpoint_0256.h5`. Same convention as
`AtomiumS1_HT_RD300` (1025 / 1281 / 1537). `preflight.py` warns when a config
breaks it.

**The coded arm's round numbers are not a bug.** `rec_coded_mpi` writes a
checkpoint at `niter` unconditionally after its loop
([`rec_coded_mpi.py:628-642`](../../src/holotomocupy/rec_coded_mpi.py#L628)),
added for precisely this failure mode; `rec_mpi` has no equivalent. The two
*engines* differ, not the two config sets. The accepted consequence is that
this arm runs 257 iterations per rung against the coded arm's 256 — one in
256, at matched handoff points.

| bin | nz = n | nzobj = nobj | nchunk | lam_laplacian |
|---|---|---|---|---|
| 2 | 512 | 816 | 16 | 8e-5 |
| 1 | 1024 | 1632 | 8 | 4e-5 |
| 0 | 2048 | 3264 | 4 | 0 |

**There is no seed-rebuild stage between the passes**, unlike the coded job.
The coded stage 5 folds `pos_obj` into the Paganin seed, so a corrected
position set has to be re-seeded to stay consistent with it. Here
`Reader.read_pos` adds `correct3d_extra` to the positions at read time
(`reader.py:287`) and the seed is untouched, so pass 2 is an ordinary restart.

---

## Run

### tomo5 — stages 1-5

```bash
cd experimental/AtomiumS2

# If mpirun fails with "prterun-exec-failed", tomo5's .bashrc-loaded nvhpc
# module is leaking OPAL_PREFIX into the conda env's own Open MPI -- load
# hpcx explicitly first:
#   export NVHPCSDK_HOME=/local/nvidia/hpc_sdk/Linux_x86_64/26.1
#   . ${NVHPCSDK_HOME}/comm_libs/13.1/hpcx/latest/hpcx-init.sh
#   hpcx_load

mpirun --mca opal_common_ucx_opal_mem_hooks 1 -np 4 ./set_affinity_gpu.sh \
       python steps15.py config_steps15.conf
```

`--mca opal_common_ucx_opal_mem_hooks 1` suppresses UCX's "unable to handle
VM_UNMAP event ... may cause data corruption" on tomo5. `set_affinity_gpu.sh`
matters as much for `OMP_NUM_THREADS=4` as for GPU pinning: without it each
rank's NumPy calls take all 32 cores, four ranks oversubscribe the machine,
and step 2's dezinger loop comes out slower than the single-process notebook.

Disk under `path_out`, with `start_level_rec=2`:

| | size |
|---|---|
| `data{k}` uint16 | 60.4 GB |
| flats + darks | 2.1 GB |
| `pdata{k}` f32 | 120.8 GB |
| `pdata{k}_{0,1,2}` | 158.6 GB |
| `_obj.h5` (bin 2 only) | 4.4 GB |
| `_proj.h5`, `_srdata.h5` | ~0.5 GB |
| **total** | **~347 GB** |

Check before moving on, not just at the end:

| after | check | good looks like |
|---|---|---|
| geometry | rank-0 log | `voxelsizes[0] = 7.0005 nm`, `z1[0] = 0.00295`, `detector_pixelsize = 3.0375e-6` |
| stage 1 | `h5ls` | `data{0..3}` `(1800, 2048, 2048)`; no `step1: broken frame` lines |
| stage 3 | `h5ls` | `cshifts_final (1800,4,2)`, `shrink (1800,4,2)`, `theta (1800,4)` |
| stage 4 | `h5ls` | `pdata{0..3}_{0,1,2}`, `pref{,_end}_{0,1,2}` |
| stage 5 | mid slice of `obj_init_re120_2` | no bright blob on the rotation axis |

### Slim copy, then Globus

Step 6 and step 7 never read `data{k}`, the flats/darks, or the unbinned
`pdata{k}` — only `pdata{k}_{0,1,2}`, `pref{,_end}_{0,1,2}`, `cshifts_final`,
`shrink`, `theta` and the geometry scalars (`reader.py:185-193, 271, 336,
396, 412`). Ship a slim copy, ~164 GB instead of ~347 GB:

```bash
python make_slim.py config_steps15.conf --dry-run   # what it would copy, seconds
python make_slim.py config_steps15.conf             # -> <path_out>/slim/
```

`make_slim.py` reads `ndist` from the data rather than assuming it, takes
`nlevels` from the config, and fails if any dataset it expects is absent.
Measured: 26 datasets, 158.7 GB out of a 342.1 GB source. `_proj.h5` and
`_srdata.h5` are diagnostics and are not copied.

Then Globus `slim/` to `/eagle/APS_IRI/cekmekci/AtomiumS2_md/`, and stripe the
output trees before the first run (`lfs setstripe` does not create parents):

```bash
R=/eagle/APS_IRI/cekmekci/AtomiumS2_md/rec
mkdir -p $R/baseline/pass1 $R/baseline/refined
lfs setstripe -c 8 -S 16M $R/baseline/pass1
lfs setstripe -c 8 -S 16M $R/baseline/refined
```

### Polaris — steps 6 and 7

```bash
ssh polaris
cd ~/holotomocupy_gpu_reduced/experimental/AtomiumS2
source ../polaris_env.sh
cd runs/baseline
qsub -v RUN_STEP7=0,RUN_PASS2=0 polaris_run.sh   # time pass 1 bin 2 first
qsub polaris_run.sh                              # then the full ladder
qstat -u $USER
```

`polaris_run.sh` runs `preflight.py` before each rung and `gpu_healthcheck.sh`
once, backs up `correct_correct3D_extra.txt` when step 7 is about to rewrite
it, and ends every `mpiexec` with `|| exit $?`. Stages are selected with
`RUN_PASS1` / `RUN_STEP7` / `RUN_PASS2` rather than by commenting lines out.

Checkpoint budget on eagle: a bin-0 checkpoint is `2 x 3264³ x 4 B = 278 GB`
and `checkpoint_step=32` over bin 0's 256 iterations writes 8 of them,
~2.2 TB; bin 1 adds ~280 GB per pass, bin 2 ~35 GB per pass.
**Budget ~2.8 TB.** Nothing prunes them.

---

## Things that will bite

**`model=` falls back to `amplitude`.** `config.py:145` defaults to the
amplitude misfit when the key is absent, and the superseded top-level
`config_step6.conf` has no `model=` line. Every config in `runs/` sets
`model=intensity` explicitly, which is what the coded arm uses. `err` is not
comparable across the two models.

**`paganin` is part of a dataset name.** Step 5 writes
`obj_init_re{paganin}_{bin}` and `Reader` reads it back by the same name, so
`config_steps15.conf` and every step-6 config must agree. `parse_args` reads
it with `cfg.int`, so it has to be integral.

**`rotation_center_shift` is applied three times, independently.** Step 4,
step 5 and `Reader.read_pos` each add it to the horizontal shift column. That
is not double counting — step 3 writes `cshifts_final` without it — but it
does mean all three must see the same number, or the seed and the forward
model use different rotation axes and you get two offset copies of the object.

**Step 5 only builds the bin-2 seed** (`start_level_rec=2`). That is all
anything reads: only the `start_iter=0` rungs call `read_obj`, and bin 1 and
bin 0 inherit the object through the checkpoint. Step 4 still writes all three
`pdata` levels, which are all read.

**The seed's imaginary part nearly went missing.** Step 5 writes
`obj_init_imag{p}_{bin}`; `reader.py` used to look only for
`obj_init_im{p}_{bin}`, never find it, and fill zeros with no error — so every
MD run before 2026-12-01 started from a beta=0 seed. `reader.py` now accepts
both spellings and logs which it found.

**`shrink_list.mat` does not exist for this scan.** `load_shrink_from_mats`
warns and returns zeros, which matches the fork's own preprocessed h5. That is
also why `rho`'s `tp` entry is 0 on every rung — there is no shrinkage to fit.

**Resume is manual.** `find_latest_checkpoint` globs
`checkpoint_*{start_iter:04}.h5` and returns `None` when `start_iter == 0`, so
it finds the checkpoint you *name*, not the newest on disk. After a preemption:
`ls {path_out}/checkpoints/`, set `start_iter` to the highest, set the `RUN_*`
switches to skip what finished, resubmit. The same keying is what makes the
bin2 → bin1 → bin0 handoff work, so it is not a bug.

**`shift_type=cubic`, not the coded arm's `fft`.** A correctness difference,
not a fairness one: `fft` is exact only at magnification 1, true of a
single-distance scan and false at three of this scan's four planes, where it
falls back to a chirp-z that is 7-30x slower for the same answer.

**Nothing auto-detects the machine.** The configs in `runs/` carry Polaris
paths; `config_steps15.conf` carries tomo5 paths.

---

## Superseded

`config_step6.conf` and the top-level `polaris_run.sh` are the pre-2026-12-01
single-rung recipe (bin 0, `niter=2048`, no ladder, no step 7, dead
`/data3/vnikitin/atomium/20240924/` paths, no `model=` key). They are not used
by anything in `runs/` and are kept only for reference.
