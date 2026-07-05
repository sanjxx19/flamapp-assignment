# Parametric Curve Parameter Estimation

## Problem Statement

Recover three unknown parameters — θ, M, and X — for the parametric curve

```
x(t) = t·cos(θ) − e^(M|t|)·sin(0.3t)·sin(θ) + X
y(t) = 42 + t·sin(θ) + e^(M|t|)·sin(0.3t)·cos(θ)
```

over `6 < t < 60`, with `0° < θ < 50°`, `−0.05 < M < 0.05`, `0 < X < 100`. A file
`xy_data.csv` contains points known to lie on this curve, but with two pieces of
information withheld: the `t` value behind each point, and the order the points
were generated in. The only usable signal is the raw shape of the point cloud.

## Reading the structure before writing any code

Rearranging to isolate the translation terms:

```
(x − X)  = t·cos(θ) − v·sin(θ)
(y − 42) = t·sin(θ) + v·cos(θ)      where v = e^(M|t|)·sin(0.3t)
```

This is a 2D rotation matrix applied to the point `(t, v)`, then shifted by `(X,
42)`. So the "curve" is really: a straight line along `t`, paired with a
second axis carrying an exponentially-growing-or-shrinking sine wave `v`,
rotated together by θ and translated by `X`. That reframing matters because it
turns "fit three opaque numbers" into "recover a rotation angle, a horizontal
shift, and a growth rate" — and it's what makes Method 2 below possible at
all: rotations are invertible in closed form, so part of this problem doesn't
need to be searched for, only undone.

## Two independent methods

The dataset provides no ordering and no `t` per point, so before any fitting
could happen, the first real decision was: **how do you compare a candidate
curve against a cloud of points that have no assigned position along it?**
Both methods below answer that question differently, which is also why
agreement between them is meaningful rather than assumed.

### Method 1 — Chamfer-distance point-cloud matching

This treats the problem as point-cloud-to-curve registration rather than
classic curve-fitting:

1. For a candidate `(θ, M, X)`, sample the curve densely over `t ∈ [6, 60]`.
2. For every one of the data points, find its nearest point on that sampled
   curve. This is done with a **`cKDTree`** rather than brute-force distance
   comparison — with 1500 data points and thousands of curve samples,
   re-evaluated on every optimizer iteration, brute force would mean millions
   of distance computations per candidate; a KD-tree turns each lookup into
   an O(log n) search instead of a full scan.
3. Average the L1 (Manhattan) distance to each nearest match into a single
   loss. L1 was used deliberately, not L2, because it's the assignment's own
   grading metric — optimizing directly for what's being graded, rather than
   a proxy, removes one source of mismatch between "what the fit minimizes"
   and "what the score measures."
4. Minimize this loss with `differential_evolution` first. The `sin(0.3t)`
   term makes the loss landscape genuinely non-convex — nearby-looking
   parameter combinations can produce similarly-shaped wiggles at different
   phases, creating false minima a local method could lock onto. A
   population-based global optimizer, which perturbs and recombines many
   candidates across generations rather than descending from one starting
   point, was chosen specifically to avoid that trap.
5. Polish with **Nelder-Mead**, not a gradient method, and with a much finer
   curve sampling (20,000 points instead of 1,500). Nearest-neighbor
   assignment can flip discretely as parameters shift by a tiny amount, which
   makes the loss technically non-smooth at a fine scale — exactly the
   condition that breaks gradient-based polishers, since they rely on the
   function changing smoothly, but leaves a direct-evaluation method like
   Nelder-Mead unaffected. The coarser sampling during the global stage was a
   deliberate speed/precision trade-off: that stage evaluates the loss
   thousands of times, so cheaper per-call cost matters there, whereas the
   polish only needs a handful of evaluations and can afford precision.

### Method 2 — algebraic inversion + closed-form regression, as a structurally independent check

Rather than trust Method 1 alone, a second method was built that shares
almost none of its machinery — different objective, different math, no
nearest-neighbor step at all — specifically so that agreement between the two
would carry real evidential weight rather than being two runs of the same
idea.

The rotation identified above can be undone exactly, for any candidate
`(θ, X)`, independently for each point — no ordering or grouping required:

```
t = (x − X)·cos(θ) + (y − 42)·sin(θ)
v = −(x − X)·sin(θ) + (y − 42)·cos(θ)
```

If `(θ, X)` are the correct values, every recovered `v_i` should equal
`e^(M·t_i)·sin(0.3·t_i)` for one single, consistent `M`. Taking a logarithm
turns that exponential relationship into a straight line through the origin:

```
ln(v / sin(0.3t)) = M·t
```

which means `M` is not searched for at all — it drops out of an **ordinary
least-squares regression** through the origin, a single closed-form
computation. This is a meaningful efficiency: it removes an entire dimension
from what would otherwise be a 3D nonlinear search, replacing it with linear
algebra. Two guards were needed to make the regression numerically honest:

- Points where `sin(0.3t)` is near zero were dropped before dividing by it —
  dividing by a near-zero value amplifies tiny numerical noise into wildly
  large, misleading ratios.
- Points where the resulting ratio wasn't positive were dropped too, since
  `e^(M|t|)` is positive by definition — a non-positive ratio is a signal
  that either the candidate `(θ, X)` or that specific point can't be trusted,
  not evidence to force into the regression anyway.
- The regression was constrained through the origin deliberately: the true
  model has no constant term at `t = 0`, and allowing a free intercept would
  let the regression quietly absorb error that should instead show up in the
  residual, hiding rather than reporting bad `(θ, X)` guesses.

What's left is a 2D search over `(θ, X)` only, still non-convex for the same
periodic reason as Method 1, so it's handled the same way in spirit: a coarse
grid pass over the full bounded region first (cheap here, since each
evaluation is now just a rotation plus a linear regression, not a
nearest-neighbor search), followed by local `Nelder-Mead` refinement.

### Why cross-checking two structurally different methods matters here

If both methods shared the same failure mode — say, both got fooled by the
same false minimum in the periodic landscape — agreement would be
worthless. But Method 1 never computes or checks `M` analytically, and
Method 2 never does a nearest-neighbor search at all. The two share no
machinery except the underlying model itself. Landing on matching values
independently is much stronger evidence of correctness than either result
alone.

## Validation

**On synthetic ground-truth data (to prove the pipeline before trusting it on
real data):** a test dataset of 1500 points was generated from known values
(θ=30°, M=0.03, X=55), shuffled into random order to mimic the real
situation — no ordering, no `t` given — and run through both methods blind.

| | θ (deg) | M | X |
|---|---|---|---|
| Ground truth | 30.0000 | 0.03000 | 55.0000 |
| Method 1 (Chamfer) | 29.999984 | 0.030000 | 54.999953 |
| Method 2 (algebraic) | 30.000000 | 0.030000 | 55.000000 |

Both methods recovered the true parameters to within 5×10⁻⁵, and agreed with
each other to 5+ decimal places, despite sharing no computation. L1 distance
between the fitted curve and the (shuffled) synthetic data:

| Metric | Value |
|---|---|
| Mean | 0.000403 |
| Median | 0.000390 |
| Max | 0.001291 |
| Total | 0.604239 |

For a curve spanning roughly 50+ units in both axes, distances at the
0.0004-unit scale are optimizer tolerance, not real mismatch. The overlay
plot (`fit_overlay.png`) confirms this visually — the fitted curve passes
through every point, including through the wiggle's direction changes, with
no visible gap.

**On the actual provided dataset:** *pending — run `fit_curve.py` against the
real `xy_data.csv` to populate this section with the true fitted θ, M, X and
their L1 validation stats. The synthetic test above validates that the
method itself is correct; it does not yet reflect the answer for the specific
dataset given in this assignment.*

## Final Equation (template — fill in from the real run)

```
\left(t*\cos(THETA_RAD)-e^{M\left|t\right|}\cdot\sin(0.3t)\sin(THETA_RAD)+X,42+t*\sin(THETA_RAD)+e^{M\left|t\right|}\cdot\sin(0.3t)\cos(THETA_RAD)\right)
```

Domain: `6 ≤ t ≤ 60`

## Files in This Repo

- `fit_curve.py` — full implementation of both methods, cross-check, L1
  validation, and overlay plot generation
- `xy_data.csv` — the provided data (place here before running)
- `fit_overlay.png` — fitted curve plotted against the data (generated by the
  script)
- `README.md` — this file

## How to Run

```
pip install numpy pandas scipy matplotlib
python solve_curve.py xy_data.csv
```

## Tools & References

- [SciPy `differential_evolution`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.differential_evolution.html) — global optimizer, Method 1
- [SciPy `minimize` (Nelder-Mead)](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-neldermead.html) — local polish, both methods
- [SciPy `cKDTree`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html) — nearest-point lookup for Chamfer/L1 distance
- [NumPy](https://numpy.org/) — vectorized curve evaluation, closed-form regression
- [pandas](https://pandas.pydata.org/) — CSV loading
- [Matplotlib](https://matplotlib.org/) — overlay visualization
- [Desmos](https://www.desmos.com/) — independent visual verification
