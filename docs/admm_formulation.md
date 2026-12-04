# ADMM for `RecCoded` — formulation

Phase 3 deliverable of [`OPTIMIZER_VARIANTS_PLAN.md`](../OPTIMIZER_VARIANTS_PLAN.md).
**No code is written until the split in §4 is accepted or replaced.**

This is an implementation document, not manuscript material. The derivations
that go in the paper are the user's.

---

## 1. The objective as the code implements it

`RecCoded` minimises a scalar over

```
x = [prb, code, pos_code, proj, pos]
```

through the cascade `F0 ∘ F1 ∘ F2 ∘ F3 ∘ F4 ∘ F5`, one angle chunk at a time.
Writing the five stages as the code orders them, with `x5 = (prb, code,
pos_code, proj, pos)`,

| stage | source | action |
|---|---|---|
| `F5` | [`:1565`](../src/holotomocupy/rec_coded_mpi.py#L1565) | `ψ = S_pos(proj)`, magnification `m_obj(pos)`, via cached shift coefficients of `proj` |
| `F4` | [`:1509`](../src/holotomocupy/rec_coded_mpi.py#L1509) | `τ = exp(i ψ)` |
| `F3` | [`:1427`](../src/holotomocupy/rec_coded_mpi.py#L1427) | `χ = S_pos_code(code)`, with the frozen integer offset `code_off` |
| `F2` | [`:1358`](../src/holotomocupy/rec_coded_mpi.py#L1358) | `w1 = D_{z1c}(prb ⊙ χ)` |
| `F1` | [`:1304`](../src/holotomocupy/rec_coded_mpi.py#L1304) | `w2 = D_{z}(w1 ⊙ τ)` |
| `F0` | [`:1178`](../src/holotomocupy/rec_coded_mpi.py#L1178) | the misfit, dispatching on `self.model` |

with

```
F0_int = (1/N) Σ W (K|w2|² − d)²                     model = intensity
F0_amp = (1/N) Σ W (sqrt(K|w2|²) − sqrt(d))²         model = amplitude
```

`W = _mask_y ⊙ _mask_x` is the separable out-of-grid detector mask built by
`_build_data_mask`, `K = _blur` is the detector PSF (identity when
`psf_sigma = 0`), and `N = data_size` is the full `ntheta·ndist·nz·n` count,
unreduced by the mask. Two regularisers sit outside the cascade. The 3-D
Laplacian is added to `grads['obj']` by `cl_lap_term.gradient`
([`:1013`](../src/holotomocupy/rec_coded_mpi.py#L1013)) and the probe-fit term
does not exist in the coded engine at all.

### The coupling that is already a split

`proj` is a *variable of the cascade*, not a function of `obj` inside it. The
constraint

```
proj = redist( R(obj) )
```

is enforced **outside** the cascade and exactly, in two places.

- `precalc` ([`:644`](../src/holotomocupy/rec_coded_mpi.py#L644)) runs
  `fwd_tomo(obj) → proj_tmp`, then `redist(proj_tmp, vars['proj'])`, once at the
  start.
- `compute_gradient` ([`:665`](../src/holotomocupy/rec_coded_mpi.py#L665))
  pushes `grads['obj']` forward the same way so that `grads['proj']` is
  consistent before the Hessian sweeps, and `gradients`
  ([`:1002`](../src/holotomocupy/rec_coded_mpi.py#L1002)) pulls the proj-side
  gradient back through `redist` and `adj_tomo`.

So the object and the projection stack already live in two different MPI
layouts, already have separate storage, and are already related by a linear
operator applied at the boundary between them. What BH-CG does is maintain that
relation as a hard constraint every iteration. What ADMM would do is relax it
into a penalty and carry a dual. This is the single most important structural
fact for what follows, and it is why §4 recommends the split it does.

`prb` and `code` are replicated across ranks and their gradients are allreduced
([`:1021`](../src/holotomocupy/rec_coded_mpi.py#L1021)). `pos` and `pos_code`
are per-angle and small. `freeze_code` and `freeze_pos_code` zero their
gradients rather than removing them from the problem.

---

## 2. The preconditioner, and the symbol collision

`self.rho` is **not** an augmented-Lagrangian penalty. It is the block-diagonal
preconditioner, one entry per variable,

```
rho_sq = {obj, prb, pos, code, pos_code}        rec_coded_mpi.py:192
```

folded into the gradient inside `gradients_cascade`
([`:1058-1064`](../src/holotomocupy/rec_coded_mpi.py#L1058)), which therefore
returns `rho² ∇_x f` rather than `∇_x f`. Equivalently the solver works in

```
x = rho ⊙ x_tilde
```

and §2 of the implementation plan fixes the convention for all new code. Every
new optimizer runs in `x_tilde` with a plain Euclidean inner product, `rho`
appears only as `g_tilde = grads / rho` and `x += alpha · rho · d`, and nowhere
else.

**The ADMM penalty is written `σ` throughout this document and must be named
`sigma` in any code.** Never `rho`. The two are different objects, they appear
within three lines of each other in the driver, and conflating them produces a
silently wrong inner product rather than an error. Note also that
`lam_laplacian > 0` already forces `rho[obj] = 1`
([`:105-113`](../src/holotomocupy/rec_coded_mpi.py#L105)), so at the benchmark
setting of `lam_laplacian = 0` the object block of `rho` is free and must still
be held fixed across methods, per §7 of the plan.

---

## 3. Candidate splits

Throughout, `K` is the angle count, `N` the detector width, `M` the object
width. One projection stack is `K·N²` complex, one object is `M³` complex, so

```
projection stack / object  =  K / M  =  ntheta / nobj
```

For `AtomiumS2_coded` at bin 0 that ratio is `7200 / 2560 = 2.81`, which is
377.5 GB against 134.2 GB. For the multi-distance comparison arm it is
`1800 / 3264 = 0.55`. The ratio is large here *because* the coded acquisition
spends its frames on angles rather than on distances, and it is the reason any
projection-space dual is expensive for this experiment specifically.

### 3.1 Tomographic consistency, `proj − R(obj) = 0`

**A notation warning.** The manuscript appendix writes `ψ_k =
S_{r^u_k}(R_{θ_k}(u))`, with the object-plane shift included. The code's
`proj` is the *unshifted* stack, and `F5` applies the shift downstream. The
split below is on `proj`, not on the manuscript's `ψ`, and the distinction
matters because it is what keeps the constraint linear. This document uses
`proj` throughout.

The constraint is **linear** in `obj`, since both `R` and the `redist` are
linear, and it involves no other variable. In particular it does not involve
`pos`. The object-plane shift sits inside `F5`, downstream of the split, and
`_m_obj` ([`:1420`](../src/holotomocupy/rec_coded_mpi.py#L1420)) returns unit
magnification keyed only on the chunk's angle count, because one distance means
no magnification. So `pos` belongs cleanly in the cascade block and all of the
nonconvexity stays on one side. With a scaled dual `λ` the augmented Lagrangian
is

```
L = f_cascade(prb, code, pos_code, proj, pos)  +  lam_lap·Lap(obj)
      + (σ/2) ‖proj − R(obj) + λ‖²
```

**cascade subproblem** — `min` over `(proj, prb, code, pos_code, pos)` of
`f_cascade + (σ/2)‖proj − v‖²` with `v = R(obj) − λ`. This is the whole coded
phase-retrieval problem with a proximal term. It reuses the cascade unchanged.
The proximal term adds `σ(proj − v)` to the `proj` gradient and a constant `σ`
to the `proj` block of the Hessian, which is a one-line change in each of
`gradients_cascade` and `hessian_cascade`.

`prb`, `code` and `pos_code` cannot be moved out of this block. The
`obj`-subproblem below does not contain them, and the only way to separate them
is a second split at `w1`, which buys another per-angle dual and is strictly
worse.

**obj-subproblem** — `min` over `obj` of `(σ/2)‖proj + λ − R(obj)‖² +
lam_lap·Lap(obj)`. Quadratic. CG on the normal equations
`(R*R + ...)obj = R*(proj + λ)`, accumulating `R*R·d` chunk-wise with the
existing `fwd_tomo` and `adj_tomo`, so the projection stack is never
materialised for this block beyond chunk scratch.

**dual** — `λ ← λ + (proj − R(obj))`, one streaming pass.

**Storage.** `λ` is one projection stack and is irreducible, in the sense that
it carries information between outer iterations and cannot be recomputed from
the other variables. Everything else depends on how the cascade subproblem is
solved, which is the fork in §3.3.

### 3.2 Detector-plane split, `z − (F1∘…∘F5)(x) = 0`

Makes `F0` a cheap closed-form prox, per pixel, for either misfit model. Two
objections.

The constraint is **nonlinear**, since it contains the exponential and both
bilinear products, so the theory that makes ADMM attractive does not apply and
the obj-side subproblem is no easier than the original problem. And `z` is
detector-shaped, `K·nz·n` complex, which at bin 0 is `7200 × 2048² × 8` =
241 GB, so `z` plus its dual is 483 GB and the cascade still has to be solved
underneath. It does not reuse the cascade the way §3.1 does and it is not
recommended.

### 3.3 The fork inside the cascade subproblem

This decides both the memory and the fairness of the comparison, and it is the
part that needs a decision rather than a derivation.

**(a) Solve it jointly, with BH-CG.** The honest choice. A global conjugate
direction over the whole stack means `proj`, `grads['proj']` and `etas['proj']`
are all full-size, plus `λ`. That is four projection stacks where BH-CG itself holds
three plus `proj_tmp` — and `proj_tmp` is a recomputable redistribution buffer
while `λ` is state. ADMM is then strictly worse on memory, by construction, and
the benchmark will say so.

**(b) Solve it by block alternation.** `proj` chunk-wise with `prb`/`code`
held, then a streaming pass for `prb`/`code`. Memory collapses to chunk scratch
plus `proj` and `λ`. But the inner solver is then exactly the method the paper argues
against, so a win for BH-CG over this ADMM is uninformative and a referee will
say the inner loop was handicapped.

There is no third option that is both memory-competitive and algorithmically
fair. That is a result about the problem, not about the implementation, and it
is worth stating in the paper whichever way the benchmark goes.

### 3.4 Storage summary

Persistent state beyond what BH-CG already holds, in units of one projection
stack (`K·N²` complex, 377.5 GB at the bin-0 coded setting).

| method | extra persistent | at bin 0 |
|---|---|---|
| BH-CG | — | — |
| alternating minimisation | none | — |
| L-BFGS, history `m` | `2m` *objects*, not stacks | `m=5` → ~1.3 TB |
| ADMM §3.1 variant (a) | `λ` + one stack over BH-CG's working set | ~+755 GB |
| ADMM §3.1 variant (b) | `λ` only | ~+378 GB |
| ADMM §3.2 | `z` + dual, detector-shaped | ~+483 GB |

---

## 4. Recommendation

Stated as a recommendation, to accept or replace.

1. **Split at tomographic consistency, §3.1.** The constraint is linear, the
   subproblems reuse `fwd_tomo`/`adj_tomo` and the cascade without modification
   beyond one proximal term, and the split sits exactly on the layout boundary
   the code already maintains.
2. **Solve the cascade subproblem with BH-CG, variant (a).** Accept that ADMM will
   then lose on memory. A fair comparison that ADMM loses is worth more than a
   favourable one that is contestable, and the memory result becomes measured
   rather than argued.
3. **Adaptive `σ` by residual balancing** rather than a hand-tuned constant, so
   that "the penalty was tuned badly" is not available as an objection. Report
   the schedule, not a value.
4. **Benchmark at tier 2 only**, the bin-2 rung, per §7 of the plan. The
   asymptotic storage argument is made by counting, not by running, so there is
   no reason to spend a bin-0 ladder on it.
5. **Do not implement §3.2.**

## 5. Open questions

- Does the cascade subproblem need solving to any accuracy, or does one BH-CG
  sweep per outer iteration suffice? Inexact ADMM is standard but the nonconvex
  convergence theory is weaker, and the answer changes the cost by an order of
  magnitude. This is the single biggest open item.
- Stopping criterion and initialisation. The natural start is `λ = 0` with
  `proj = redist(R(obj_paganin))`, which is exactly what `precalc` already
  computes, so the first outer iteration begins at BH-CG's own starting point.
- Whether the Laplacian belongs in the obj-subproblem, as written above, or in
  neither. At the benchmark setting `lam_laplacian = 0` it is absent and the
  question can be deferred.
