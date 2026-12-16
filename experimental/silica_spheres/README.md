# silica_spheres — coded-aperture holotomography, MAX IV / 19-BM, Nov 2026

Scans 366-374. The continuation of `silica_spheres_tomo_no_static_ca_re2`
with **actual silica spheres** in the capillary; that one was an empty
capillary, which is why its rotation axis was unfindable and its δβ sweep
was monotone.

Two stages. Stage A solves the aperture and the probe from a 9×9 mesh with
the sample in the beam; stage B uses them for the tomogram.

```
A   366 dark, 367 flat, 372 mesh   ->  code.npy, prb.npy   (2-D, RecHoloCoded)
B   366 dark, 367 flat, 368 tomo   ->  the volume          (3-D, RecCoded)
```

## Scan roles, measured 2026-11-26

| scan | t (s) | mean−dark | rel.std | role |
|---|---|---|---|---|
| 366 | 0 | — | — | dark |
| 367 | 27 | 20577 | 0.088 | **the flat** — clean beam, full flux |
| 368 | 181 | 17626 | 0.643 | tomo, 2502 frames, `tom_ry` 0→360, 307 GB |
| 371 | 4866 | 12059 | 0.086 | **DO NOT USE** — clean beam at 59% flux |
| 372 | 4950 | 17529 | 0.630 | 9×9 mesh, **sample present** |
| 374 | 5943 | 17606 | 0.639 | repeat of 372 — validation set |

**372 is coded holography, not an NFP.** The logbook calls it
"NFP_CA, 9x9, sample rot = 0 deg", which reads like a calibration of the
aperture alone. Averaging the mesh blurs the CA out and leaves a column of
packed spheres plus the capillary walls, sharp — and the spheres are visible
in single frames too. See `diag_stepA.png`.

**371 is a trap.** It is a genuine CA-out flat, but 371/367 = 0.5887
*uniformly* (2.7% rel.std, no gradient on either axis), so it is a flux drop
and not vignetting, confined to the 234 s gap after 368 ended. 368 holds to
±0.5% across all 74 minutes and 372 is back at full level 84 s later.
Normalising by 371 puts a 1.7× scale error straight into `prb`.

**No flat with the code and no sample exists in this group.** So `pos_code`
has no external anchor and is referenced to each scan's own mean motor
reading, making the absolute code position a gauge the solver fixes. And
`code.npy` has no measured ground truth — stage A's solve is the only
estimate of it.

## Geometry

Nothing is recorded in these files — no energy, no `z1`, no pixel size, not
one attribute, only `entry/measurement/*` motors and `exchange/data`.
Everything below is logbook, or carried from `..._re2` (same stage, same
beamline configuration).

```
energy 19.6099 keV   z1 0.526   z1_code 0.440 (was 0.489)   fdd 7.161
detector px 1.02 um  (0.51 x 2 -- THE DATA ARRIVES PRE-BINNED 2x2, 6392x9600)
sample voxel 74.92 nm   code voxel 62.67 nm   propagation 487.4 mm
```

Gap `z1 − z1_code` = **86 mm**, against 37 mm before: the aperture moved
49 mm upstream, so its Fresnel pattern spreads 2.3× further by the sample.
That is a gain in code diversity.

`z1_code = 0.440` is **nominal**. Unlike 0.489 it has no NFP scan to confirm
it against, because 372 has the sample in it, so stage A's joint solve has
to carry it — and `z1_code` trades most readily against the code's scale.

## The crops — A is WIDER than B, deliberately

```
stage A   crop 4096 x 4096,  crop_dy 0  crop_dx 0
stage B   crop 2048 x 2048,  crop_dy 0  crop_dx 0
```

Stage A measures the code only where its detector window reached — a disc of
radius `n_A/2 + max|pos_code_A|`. Stage B reads `n_B/2 + max|pos_code_B|`.

```
max|pos_code|   A (372) 171 px    B (368) 160 px

crop_n 2048 -> A measures |r| < 1195 px =  74.9 um
crop_n 4096 -> A measures |r| < 2219 px = 139.1 um
stage B reads             |r| < 1184 px =  74.2 um
```

At 2048 stage A clears stage B by **eleven pixels**. Beyond that radius
`code.npy` is still its `psi = 1` start, so any error in `pos_sign`, the
motor scale, or the solver's own refinement of `pos_code` pushes stage B
into code that was never measured. 4096 leaves 1035 px and costs little —
81 frames and a 2-D object, ~1.4 GB of working set.

re_2's rule `n0 >= n6 + 2*max|pos_code| + 2*max|shift0|` does **not**
transfer: there the code *was* the NFP object, so its own scan shifts
entered. Here the code plays the same role in both stages.

Stage A's rows are truncated (capillary 1447-5630 against a window of
1148-5244). Harmless for a 2-D object — no Radon transform to smear a cut
edge around a rotation axis.

The object fits either. Measure it on `<368>/flat` — the **rotationally averaged**
frame, where the CA is genuinely gone. Not on `<372>/flat`: the 9×9 mesh
only blurs the aperture, the speckle survives, and thresholding it returns
the speckle (1993 px at 50%, 5528 at 25%), not the object.

```
object columns 3898-5426   width 1528 = 114 um
object rows    1447-5630   height 4183
crop   columns 3776-5824   rows 2172-4220
-> margin left 122, right 398;  after edge_crop 36, 86 and 362
```

Each horizontal slice reconstructs independently, so the object must be
contained in **columns**; rows are a free choice of how much capillary to
reconstruct and may run off the frame. The object centre is column 4662
against a detector centre of 4800, so the margins are asymmetric —
`crop_dx = -138` would even them to 260 each. Left at 0 to match `..._re2`.

Every `2*crop` here is a power of two, which cuFFTDx requires: 2048 and
8192 at stage A's bins, 1024 to 4096 at stage B's. See `diag_crop.png`.

**The aperture is NOT the one from `..._re2`** — measured lattice pitch
7.13 µm there against 11.67 µm here, a ratio of 1.64 that no plausible
geometry error explains. And re_2's `code.npy` spans 178 µm at 34.83 nm
against the 321 µm grid stage B needs, so it would not cover even if it
matched. Stage A is required. See `diag_ca_compare.png`.

## The result directory

**Data in, results out — two separate trees.** `path` is read-only; every
run writes under `rec/<stage>/<run>/`. Decided 2026-11-27; `migrate_rec.sh`
moved the existing results and is idempotent.

```
/data3/cekmekci/silica_spheres/
  ht/     codedHT.h5 42 GB   obj_init.npy 134 GB      READ ONLY
  holo/   codedholo.h5 5.4 GB   code_init.npy 211 MB  READ ONLY
  rec/
    holo/stepA/        code.npy prb.npy checkpoints/ conv*.csv
    ht/adhoc/          config_stepB.conf run on its own -- checkpoint_0512
    ht/direct/         runs/direct      <- the production run
    ht/baseline/pass1/ runs/baseline
    ht/baseline/pass2/
    ht/baseline/step7_out/
```

Three keys do it, and only the middle one changes between runs:

```ini
rec      = /data3/cekmekci/silica_spheres/rec
run      = direct
path_out = %(rec)s/ht/%(run)s
```

`%(...)s` is configparser's `BasicInterpolation`, turned on at
`config.py:75` — the same mechanism `AtomiumS2_coded`'s configs use.

**Why.** Before this, `path` and `path_out` were the same directory (carried
from `..._re2`), so 176 GB of read-only input sat beside the checkpoints and
"delete the results" was a per-file operation. The run name also existed
nowhere except inside a path, so `ht/checkpoints/` was an orphan nobody could
name. It is now `rec/ht/adhoc/`, and `config_stepB.conf` says `run = adhoc`.

**Consequences worth knowing:**

- **`make_passes.py` takes the run name from its own folder name**, so
  `cp -r runs/direct runs/foo && cd runs/foo && python make_passes.py` gives
  a run that cannot collide with any other. Nothing on disk carries the run
  name in a *filename*.
- **Logs live with the results.** `run_passes.sh` writes
  `log_config_stepB_bin2.txt` and friends into `path_out`, and step 7's
  `step7_out/` is `rec/ht/<run>/step7_out/`. A result directory is
  self-describing and can be archived alone; the repo stays free of run
  output.
- **`obj_init_file` stays relative** in `config_stepB.conf`. `config.py:538`
  resolves it against `path`, not `path_out`, so the seed is read from the
  data tree rather than looked for inside the results.
- **Shell scripts cannot `sed` `path_out` any more.** Both `run_passes.sh`
  have a `pathout()` that calls the solver's own `parse_args_coded`, so
  where they look can never disagree with where `stepB.py` writes.
- **`--data-root` only has to move `rec`**, since `path_out` is a template.

## Run order

```bash
cd ~/Desktop/holotomocupy/experimental/silica_spheres
source ~/miniforge3/etc/profile.d/conda.sh && conda activate holotomocupy
export OMPI_MCA_opal_common_ucx_opal_mem_hooks=1

# --- stage A -------------------------------------------------------------
for nb in stepA1_convert stepA2_preprocess stepA3_shifts; do
    CUDA_VISIBLE_DEVICES=0 jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 $nb.ipynb
done
mpirun -np 3 ./set_affinity_gpu.sh python stepA.py config_stepA.conf
#   -> rec/holo/stepA/{code.npy,prb.npy}

# --- stage B -------------------------------------------------------------
for nb in stepB1_convert stepB2_preprocess stepB3_shifts; do
    CUDA_VISIBLE_DEVICES=0 jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 $nb.ipynb
done
CUDA_VISIBLE_DEVICES=0 jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 stepB4_paganin.ipynb
mpirun -np 3 ./set_affinity_gpu.sh python stepB.py config_stepB.conf
```

`--ExecutePreprocessor.timeout=-1` is **not optional** — nbconvert's default
is 30 s per cell. Note that `--inplace` puts cell output in the `.ipynb`,
not on stdout, so a redirected log shows only nbconvert's own messages.

**Run stepB3 after stepA.** It picks up `rec/holo/stepA/prb.npy` if it exists and
writes it into `/exchange/prb`, which is where `CodedReader` reads the probe
from; without it the probe falls back to the flat back-propagation. Because
A runs at crop 4096 and B at 2048, that handoff **upsamples to A's native
grid and then centre-crops to B's** — in that order; crop-then-upsample
gives the right shape from the wrong pixels. Both
`code.npy` and `prb.npy` transfer cleanly here — 372 and 368 are at the same
`grid_x` with the same aperture and the same flat — unlike `..._re2`, where
a static CA1 sat in one group and not the other.

## The production run — `runs/direct/`

bin 2 → bin 1 → bin 0, `rho[pos] = 0.01` throughout, seeded from the plain
`ht/obj_init.npy`. No first pass, no step 7, no seed rebuild.

```bash
cd runs/direct
python make_passes.py        # (re)write the three rung configs
./run_passes.sh --dry-run
./run_passes.sh              # ~10.5 h on tomo4's 3 GPUs, ~8 h on tomo5's 4
./run_passes.sh --from bin1  # bin 2 already done
```

| rung | `start_iter` → `niter` | `rho[pos]` | output |
|---|---|---|---|
| bin 2 | 0 → 512 | 0.01 | `rec/ht/direct/` |
| bin 1 | 512 → 768 | 0.01 | same |
| bin 0 | 768 → 1024 | 0.01 | same |

**Positions are still refined** — just by the solver, from the data misfit,
which on this sample finds 0.70 px rms col and 0.28 px row of real per-angle
motion plus the ~0.9 px of slow vertical drift that tracks time. What is gone
is step 7.

**Why step 7 is gone.** It cannot measure anything here.
[step7.py:284](experimental/silica_spheres/step7.py#L284) is
`d = project_chunked(cl, obj, nzc)` — it forward-projects the checkpoint
volume, so the stack it searches is self-consistent and the true drift is
**exactly zero by construction**. The advisor's own
`holotomo-coded-atomiums2/poly_shifts/README.md:22-41` says so outright:
*"It does not take measured projections and tell you the drift of that
scan… what it prints is how much drift the method invents on this sample."*
No objective and no knob can change that; there is no signal in a
re-projection.

[sweep_step7.py](experimental/silica_spheres/sweep_step7.py) measured the
whole grid on `checkpoint_0512` — score-radius 0.40/0.55/0.75/1.00 × degree
1–9 × 625 and 2502 angles × 128 and 384 slices:

```
radius  deg   entropy  d_entropy   invented    dc_x   var_y   var_x    d_TV
  0.40    1   4.93659   -0.00120      0.766   +0.00   1.083   0.000   -0.4%
  0.40    2   4.90928   -0.02852      2.633   -3.71   0.350   0.002  -20.6%
  0.55    9   4.86069   -0.02305      2.645   -3.68   0.510   0.415  -20.7%
  0.75    9   5.08722   -0.03367      4.434   -6.05   0.553   1.535  -20.1%
  1.00    9   5.23524   -0.05061     74.013   -6.82 104.274   6.020  -19.5%
```

Truth is zero, so `invented` is an error. The decomposition is the point:
it is almost entirely `dc_x`, a **constant** horizontal offset of −3.7
unbinned px. A constant horizontal shift of every projection is not a rigid
object translation — that would be `dx·cosθ + dy·sinθ`, which `gauge_curves`
already projects out — it is a **rotation-axis offset**, and smearing the
axis concentrates the grey-level histogram. So the search buys 0.02 nats of
entropy with 20% of the total variation, in every configuration, and
applying the result would add −3.7 px to an axis measured at −55.41 by two
independent methods. 2502 angles made it worse (−33.6% TV); 384 slices
changed nothing. Degree 1 is the only honest rung and fits a linear vertical
ramp, which is not what the real drift looks like.

## The two-pass ladder — `runs/baseline/`, kept as a template

**Not the production run** — see `runs/direct/` above. This is the full
two-pass structure for a sample where step 7 *does* work. The machinery is
correct; it just has nothing to carry on silica spheres.


The single `stepB.py` invocation above is the smoke test. The production run
is the two-pass ladder, which is `AtomiumS2_coded/runs/baseline`'s shape:

| stage | rungs | `rho[pos]` | why |
|---|---|---|---|
| pass 1 | bin 2 → bin 1 | **0** | positions frozen, so the drift stays *out* of the volume where step 7 can see it |
| step 7 | — | — | fits the per-angle drift by entropy autofocus |
| seed | — | — | Paganin + FBP rebuilt **with** that correction |
| pass 2 | bin 2 → bin 1 → bin 0 | 0.01 | positions free, refining what is left |

Patching a corrected `pos` onto pass 1's finished object does not work: that
object was reconstructed consistent with the *old* positions, so the two
disagree about the geometry. The seed has to be rebuilt.

```bash
cd runs/baseline
python make_passes.py        # (re)write the five rung configs
./run_passes.sh --dry-run    # check ranks and paths
./run_passes.sh              # ~14 h on tomo4's 3 GPUs, ~10 h on tomo5's 4
```

`make_passes.py` is the only place a rung parameter is set.
`../../config_stepB.conf` is the single source of truth for everything the
rungs share, and the generated configs carry a DO-NOT-EDIT header. Edit the
base and regenerate; edit a rung and it silently drifts.

`run_passes.sh` guards the three things that otherwise fail **silently**:

- `find_latest_checkpoint` globs `checkpoint_*{start_iter:04}.h5` and returns
  `None` when it is absent — the rung then cold-starts from the seed with no
  error, throwing away the rung above it.
- a missing `correct3d_extra_file` logs *"no …, positions unchanged"* and
  carries on, so pass 2 degrades into pass 1 with `pos` unfrozen.
- the seed and the solver must apply the **same** correction, or the data
  term rebuilds the object at its own positions — two offset copies.

The seed stage builds `seed_pass2_paganin.ipynb` and then flattens it with
`nb2py.py` and runs it as a plain script from `silica_spheres/`. That is not
cosmetic: the notebook does `sys.path.insert('.')` and `'../../src'`, and
`jupyter nbconvert --execute` gives the kernel the *notebook's* directory as
its cwd, so a notebook built into `runs/<run>/` cannot import
`maxiv_preprocess` or `holotomocupy` at all. A script also streams its output
to the log instead of burying it in the `.ipynb`, which is what `--inplace`
does.

**Expect pass 2 to need justifying.** Every step 7 correction measured on
this sample lowers total variation by 25–27% while lowering entropy by ~1%,
i.e. it buys entropy with blur, and `test_autofocus_on_data.py` recovers only
49.5% of a known injected drift against 96% on the stock phantom. Silica
spheres are homogeneous — sharp edges, flat interiors — and entropy is a
histogram measure, so blurring an edge concentrates the histogram more than
aligning it. Running both passes and comparing is the point. If pass 2 loses,
the answer is to skip step 7 and let `rho[pos] = 0.01` find the drift from
the data misfit, which it already does well.

### Running it on tomo5 — 4 GPUs

The next two sections apply to **either** run folder — substitute
`runs/direct` or `runs/baseline` for `<run>`. `runs/direct` is the production
one.

**Nothing moves.** `/data3` is `tomodata3-ib:/data3` over NFS and is the same
filesystem on tomo4 and tomo5, so the configs generated above work unchanged
and a run folder is the same folder from either host. There is no second
copy and no `--data-root` here; that is only for eagle.

```bash
ssh tomo5
cd ~/Desktop/holotomocupy/experimental/silica_spheres/runs/<run>
source ~/miniforge3/etc/profile.d/conda.sh && conda activate holotomocupy

nvidia-smi                      # 4 idle A100s, and nobody else's job on them
free -g                         # need ~970 GB free for the bin-0 rung
df -h /data3                    # need ~1.3 TB for checkpoints and seeds

./run_passes.sh --dry-run       # should print "ranks 4"
nohup ./run_passes.sh > run.log 2>&1 &
tail -f run.log
```

`NP` defaults to `nvidia-smi -L | wc -l`, so tomo5 picks up 4 ranks on its
own; pass `NP=3` to leave a card free for someone else. `set_affinity_gpu.sh`
maps rank *i* to GPU *i* % `ngpus`, so oversubscribing is possible but
pointless — two ranks on one card just halve its memory.

**Check `free -g` before the bin-0 rung, every time.** ~970 GB is summed over
ranks and **independent of the rank count** — MPI splits the same arrays, so
the 4th GPU buys parallelism, not headroom. It is pinned
(`cp.cuda.alloc_pinned_memory`) and taken all at once in `alloc_arrays` with
no graceful fallback, so a node that is 900 GB free does not run slower, it
dies. tomo5 has 3.9 TiB and tomo4 2.0 TiB, so both fit an idle machine; what
they do not fit is bin 0 alongside somebody else's reconstruction.

Use `--from` / `--only` to restart rather than re-running the ladder. The
stage names differ between the two folders — `runs/direct` names rungs,
`runs/baseline` names passes:

```bash
./run_passes.sh --from bin1     # runs/direct: bin 2 is done
./run_passes.sh --only bin0     # runs/direct: just the finest rung
./run_passes.sh --from step7    # runs/baseline: pass 1 is done
./run_passes.sh --from pass2    # runs/baseline: correction and seed in place
```

Resuming a part-finished rung is still manual: `ls
/data3/cekmekci/silica_spheres/ht/*/checkpoints/`, set `start_iter`
in that one config to the highest `checkpoint_NNNN`, and rerun. It must be an
**exact** match — `find_latest_checkpoint` globs
`checkpoint_*{start_iter:04}.h5` and silently cold-starts when it misses,
which is what `run_passes.sh`'s `Resuming from checkpoint` grep is there to
catch. Note this is one of the generated configs, so `make_passes.py` will
overwrite your edit the next time it runs.

### Running it on Polaris

Each run folder has its own `polaris_run.sh`, and its header is the
authoritative copy of everything below. `runs/direct/polaris_run.sh` runs the
three rungs and takes `RUNGS="bin1 bin0"` so a resubmit can skip what
finished; `runs/baseline/polaris_run.sh` runs the four stages and takes
`RUN_PASS1` / `RUN_STEP7` / `RUN_SEED` / `RUN_PASS2`.

**One folder = one run, and that is also how the data root is set.** The
configs carry absolute paths, so the Polaris run is a *different folder*:

```bash
cp -r runs/direct runs/polaris
cd runs/polaris
python make_passes.py --data-root /eagle/APS_IRI/cekmekci/silica_spheres
sed -i 's/^#PBS -N .*/#PBS -N silspheres_polaris/' polaris_run.sh
```

`--data-root` moves `path`, `path_out`, `obj_init_file` and `code_file`
together. `raw_dir` stays pointing at `/gdata` and that is correct — no stage
in the job opens it.

**Transfer these three files, and only these.** None is written to by the job.

| file | size | read by |
|---|---|---|
| `ht/codedHT.h5` | 42 GB | every stage |
| `ht/obj_init.npy` | 134 GB | the **bin-2 rung only** — the one rung with `start_iter=0` |
| `holo/code_init.npy` | 211 MB | every stage, via `code_file` |

`rec/holo/stepA/prb.npy` is **not** needed: `stepB` takes the probe from
`/exchange/prb` inside `codedHT.h5`, which `stepB3_shifts.ipynb` already
wrote there, and no config here has a `prb_file` key. `obj_init.npy` is built
unbinned once (2560³ complex64) and `read_obj` bins it per rung, so there is
no per-bin copy.

```bash
D=/eagle/APS_IRI/cekmekci/silica_spheres
rsync -aP --inplace /data3/cekmekci/silica_spheres/ht/{codedHT.h5,obj_init.npy} \
    polaris.alcf.anl.gov:$D/ht/
rsync -aP /data3/cekmekci/silica_spheres/holo/code_init.npy polaris.alcf.anl.gov:$D/holo/
bash ../../../../sync_polaris.sh          # the code, separately
```

**Stripe the output directories before the first run.** eagle defaults to
`stripe_count=1` — one OST for a 134 GB bin-0 checkpoint — and `lfs
setstripe` neither creates missing parents nor restripes files already there.

```bash
ssh polaris.alcf.anl.gov
D=/eagle/APS_IRI/cekmekci/silica_spheres
mkdir -p $D/ht $D/holo $D/rec/ht
lfs setstripe -c 8 -S 16M $D/ht $D/rec/ht
cd holotomocupy/experimental/silica_spheres/runs/polaris && qsub polaris_run.sh
```

Only the parents are striped by hand. The run directory itself is created
and striped by `polaris_run.sh`, from the `path_out` it resolves out of the
config — `run` is the folder's name, so a copied folder writes to
`rec/ht/polaris` and nothing may assume `rec/ht/direct`. The job prints
`Results:` on startup so you can see where it actually went.

`select=10` is the prod-queue minimum and comfortably above the memory
floor — bin 0 needs ~969 GB of node RAM summed over ranks, so **at least 3**
Polaris nodes at 512 GB each; the script refuses to start the bin-0 rung
below that, because `alloc_arrays` takes it all at once with no fallback.
40 ranks hold ~97 GB per node. `nchunk` is already sized for a 40 GB A100,
so no Polaris-specific GPU tuning is needed.

Walltime is a first guess, not a measurement. `runs/direct` asks for 2 h
against ~10.5 h on 3 local GPUs; `runs/baseline` asks for 3 h against ~14 h,
and its single-rank seed rebuild is the part that does not scale. Check the
per-rung timestamps in the log and adjust.

**Watching it and resubmitting.**

```bash
qstat -u $USER
tail -f runs/polaris/pbs-<jobid>.out          # the whole job
tail -f $D/rec/ht/polaris/log_config_stepB_bin2.txt
qsub -v RUNGS="bin1 bin0" polaris_run.sh      # bin 2 finished
qsub -v RUNGS=bin0 polaris_run.sh
```

A resubmit re-checks the inputs and the node count before launching
anything, so a wrong `RUNGS` fails in seconds rather than an hour in.

`preflight.py` is deliberately **not** run there — it reads the raw scans
under `raw_dir`, which stay at the APS. Run it on a tomo node before
transferring.

## The bin ladder

One invocation per rung, sharing `path_out`, chained by `start_iter`.
`CodedReader.read_checkpoint` upsamples `obj`/`prb`/`code` and rescales
`pos`/`pos_code` automatically — there is no separate upsample step.

| rung | `bin` | `nz` | `n` | `nzobj` | `nobj` | `ncode` | `nchunk` | `start_iter` | `niter` | `checkpoint_step` | node RAM | checkpoints |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4×4 | 2 | 512 | 512 | 640 | 640 | 1280 | 64 | 0 | 512 | 16 | ~42 GB | 67 GB |
| 2×2 | 1 | 1024 | 1024 | 1280 | 1280 | 2560 | 16 | 512 | 768 | 32 | ~192 GB | 134 GB |
| 1×1 | 0 | 2048 | 2048 | 2560 | 2560 | 5120 | 8 | 768 | 1024 | 64 | ~970 GB | 537 GB |

**Nothing prunes checkpoints**, and one is `nobj³` complex64 — 2.1 GB at
bin 2, 16.8 GB at bin 1, **134 GB at bin 0**. That is why `checkpoint_step`
scales with the bin: at 16 the bin-0 rung alone would write 2.1 TB. The
two-pass ladder as configured lands near 940 GB of checkpoints plus two
134 GB seeds. Every `start_iter` and `niter` is a multiple of its rung's
step, so do not change one without the other —
`make_passes.py --show` prints the per-rung total.

RAM is node-wide and **independent of rank count** — MPI splits the same
arrays, so more ranks buy GPU parallelism, not headroom. It is pinned
(`cp.cuda.alloc_pinned_memory`) and allocated all at once with no fallback,
so check `free -g` before the bin-0 rung. At ~970 GB bin 0 fits tomo4
(2.0 TiB) as well as tomo5 (3.9 TiB).

`start_iter` must name an **exact** `checkpoint_{start_iter:04}.h5` or
`find_latest_checkpoint` returns `None` and the rung silently cold-starts.
Look for `Resuming from checkpoint:` in every rung after the first.

`nchunk` is a GPU knob and scales linearly in `_pool_bytes_for`. At bin 2,
`nchunk=16` asks for only ~2.4 GiB of pool on this geometry, so there is
room to raise it — but the solver is PCIe-bandwidth-bound, not
launch-bound, so expect little from it beyond ~64.

## Open

- `rot_axis_offset = 0.0, -55.41` (row, col, unbinned). **Settled for col**:
  the 180° mirror pairs (index `k` and `k+1251`) gave −54.5 over 126 pairs
  at MAD 0.19 binned px, and the solver's own `pos` refinement then put a
  constant −0.91 px on top of it. **The row is pure gauge** — a 180° rotation
  about a vertical axis maps (row, col) → (row, −col), so the row is
  unchanged between mirror partners and the method has no leverage there at
  all; it reported +3.94 ± 21.01 binned px. Any value slides the volume in z
  and changes nothing else. The real vertical motion is ~0.9 unbinned px of
  slow drift that tracks *time*, which no constant can express and which
  `rho[pos] = 0.01` finds from the data misfit. If you re-measure col,
  **high-pass the 1-D profiles first** — on the `..._re2` data the broad
  illumination envelope, which does not mirror, captured the correlation and
  returned its own offset with a reassuringly tight MAD. A contaminated
  answer is stable, so reproducibility is not evidence.
- Step 7's entropy autofocus does not work on this sample — see the two-pass
  ladder section. `test_autofocus_on_data.py` is the ground-truth test.
  A band-pass `n/64`–`n/8` objective is the one that survived noise
  screening and is what would generalise to a smooth sample; it has not been
  implemented.
- `paganin = 200.0` is a placeholder. Unlike `..._re2` there is a real
  sample here, so the sweep should show an optimum.
- `pos_sign_x/y = -1` carried from the 279-299 group, not confirmed here.
  Stage A's solve is the test.
- `preflight.py` is an unmodified copy from `..._re2` and has **not** been
  adapted to the single-file layout.
- Scan 374 is unused — it is an independent repeat of 372 and the natural
  check on `code.npy`.
