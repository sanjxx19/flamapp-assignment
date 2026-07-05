"""

Recovers theta, M, X for:
    x(t) = t*cos(theta) - exp(M*|t|)*sin(0.3t)*sin(theta) + X
    y(t) = 42 + t*sin(theta) + exp(M*|t|)*sin(0.3t)*cos(theta)
given only a shuffled point cloud (x_i, y_i), 6 < t < 60, t unknown per point.

Two independent methods are run and cross-checked:

  Method 1 (Chamfer / nearest-point matching):
      Treat this as point-cloud-to-curve registration. For a candidate
      (theta, M, X), densely sample the curve and, for every data point,
      find its nearest point on that curve via a KD-tree (fast lookup
      instead of brute-force O(N*grid) comparison). Average these
      nearest-point L1 distances into a single loss and minimize it
      globally (differential_evolution) then polish locally (Nelder-Mead,
      finer curve sampling).

  Method 2 (algebraic inversion + closed-form regression):
      For ANY candidate (theta, X) -- with no search over M at all --
      each point can be rotated back to recover a candidate (t_i, v_i)
      pair directly via linear algebra:
          t = (x-X)*cos(theta) + (y-42)*sin(theta)
          v = -(x-X)*sin(theta) + (y-42)*cos(theta)
      If (theta, X) are correct, v_i should equal exp(M*t_i)*sin(0.3*t_i)
      for a single consistent M. Taking logs turns this into a line
      through the origin: ln(v/sin(0.3t)) = M*t, solvable by ordinary
      least squares -- no iterative search needed for M. Only (theta, X)
      need to be searched (2D instead of 3D), and the search is a coarse
      grid pass (cheap, since each evaluation is now just a rotation +
      linear regression) followed by local refinement.

Because the two methods use different objectives, different math, and
different optimizers, agreement between them is strong evidence of
correctness -- not something either method could hit by coincidence.

Usage:
    python fit_curve.py xy_data.csv
"""

import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.optimize import differential_evolution, minimize

THETA_BOUNDS_DEG = (0.0, 50.0)
M_BOUNDS = (-0.05, 0.05)
X_BOUNDS = (0.0, 100.0)
T_LO, T_HI = 6.0, 60.0


def curve_xy(t, theta_rad, M, X):
    env = np.exp(M * np.abs(t)) * np.sin(0.3 * t)
    x = t * np.cos(theta_rad) - env * np.sin(theta_rad) + X
    y = 42.0 + t * np.sin(theta_rad) + env * np.cos(theta_rad)
    return x, y


def to_latex(theta_deg, M, X):
    th = np.deg2rad(theta_deg)
    return (
        f"\\left(t*\\cos({th:.6f})-e^{{{M:.6f}\\left|t\\right|}}"
        f"\\cdot\\sin(0.3t)\\sin({th:.6f})+{X:.6f},"
        f"42+t*\\sin({th:.6f})+e^{{{M:.6f}\\left|t\\right|}}"
        f"\\cdot\\sin(0.3t)\\cos({th:.6f})\\right)"
    )


# ---------------------------------------------------------------------------
# Method 1: Chamfer / nearest-point matching
# ---------------------------------------------------------------------------

def chamfer_l1_loss(params, x_data, y_data, n_curve_pts):
    theta_deg, M, X = params
    theta = np.deg2rad(theta_deg)
    t_grid = np.linspace(T_LO, T_HI, n_curve_pts)
    xc, yc = curve_xy(t_grid, theta, M, X)

    tree = cKDTree(np.column_stack([xc, yc]))
    data_pts = np.column_stack([x_data, y_data])
    dists, idx = tree.query(data_pts, k=1)  # Euclidean nearest neighbor

    # report/optimize L1 (Manhattan) distance to that nearest matched point,
    # matching the assignment's grading metric
    nearest = np.column_stack([xc[idx], yc[idx]])
    l1 = np.abs(data_pts - nearest).sum(axis=1)
    return l1.mean()


def fit_method1(x_data, y_data):
    bounds = [THETA_BOUNDS_DEG, M_BOUNDS, X_BOUNDS]

    # Global stage: coarse curve sampling for speed (evaluated many times)
    global_res = differential_evolution(
        chamfer_l1_loss,
        bounds=bounds,
        args=(x_data, y_data, 1500),
        seed=42,
        maxiter=200,
        popsize=30,
        tol=1e-10,
        polish=False,  # we'll do our own polish with a finer grid below
    )

    # Local stage: fine curve sampling, Nelder-Mead (loss is technically
    # non-smooth because nearest-neighbor assignment can flip discretely,
    # so a gradient-based polish isn't appropriate here)
    local_res = minimize(
        chamfer_l1_loss,
        x0=global_res.x,
        args=(x_data, y_data, 20000),
        method="Nelder-Mead",
        options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 2000},
    )

    theta_deg, M, X = local_res.x
    return theta_deg, M, X, local_res.fun


# ---------------------------------------------------------------------------
# Method 2: algebraic inversion + closed-form regression for M
# ---------------------------------------------------------------------------

def invert_tv(x_data, y_data, theta_rad, X):
    """Rotate data back into (t, v) coordinates for a candidate (theta, X).
    This needs no knowledge of point order -- each point is handled independently."""
    xs = x_data - X
    ys = y_data - 42.0
    t = xs * np.cos(theta_rad) + ys * np.sin(theta_rad)
    v = -xs * np.sin(theta_rad) + ys * np.cos(theta_rad)
    return t, v


def best_M_given_theta_X(x_data, y_data, theta_rad, X):
    """Closed-form: given (theta, X), solve for the single best M via
    least squares on ln(v / sin(0.3t)) = M*t (line through the origin)."""
    t, v = invert_tv(x_data, y_data, theta_rad, X)

    s = np.sin(0.3 * t)
    # Drop points where sin(0.3t) is too close to zero (dividing by it
    # amplifies noise into huge, misleading ratios) and where the ratio
    # isn't positive (exp(M|t|) must be > 0 by definition, so a
    # non-positive ratio means this (theta, X) guess -- or this point --
    # can't be trusted).
    ratio = v / np.where(np.abs(s) > 1e-3, s, np.nan)
    valid = np.isfinite(ratio) & (ratio > 1e-6) & (np.abs(s) > 0.05)

    if valid.sum() < 20:
        return None, np.inf

    ln_ratio = np.log(ratio[valid])
    t_valid = t[valid]

    # Least squares through the origin: M = sum(t*ln_ratio) / sum(t^2)
    M = np.sum(t_valid * ln_ratio) / np.sum(t_valid ** 2)
    M = np.clip(M, M_BOUNDS[0], M_BOUNDS[1])

    # residual for scoring this (theta, X) candidate
    pred = M * t_valid
    resid = np.mean((pred - ln_ratio) ** 2)
    return M, resid


def fit_method2(x_data, y_data, coarse_n=60):
    """Coarse grid over (theta, X) since the log-space objective is still
    non-convex (periodic sin(0.3t) term), then local refinement."""
    theta_grid = np.linspace(*THETA_BOUNDS_DEG, coarse_n)
    X_grid = np.linspace(*X_BOUNDS, coarse_n)

    best = (None, None, None, np.inf)
    for th_deg in theta_grid:
        th = np.deg2rad(th_deg)
        for Xc in X_grid:
            M, resid = best_M_given_theta_X(x_data, y_data, th, Xc)
            if M is not None and resid < best[3]:
                best = (th_deg, M, Xc, resid)

    theta0, M0, X0, _ = best

    def objective(params):
        th_deg, Xc = params
        th = np.deg2rad(th_deg)
        _, resid = best_M_given_theta_X(x_data, y_data, th, Xc)
        return resid

    refine = minimize(
        objective,
        x0=[theta0, X0],
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-12, "maxiter": 2000},
    )
    theta_deg, X = refine.x
    M, resid = best_M_given_theta_X(x_data, y_data, np.deg2rad(theta_deg), X)
    return theta_deg, M, X, resid


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def l1_validation(theta_deg, M, X, x_data, y_data, n_curve_pts=50000):
    theta = np.deg2rad(theta_deg)
    t_grid = np.linspace(T_LO, T_HI, n_curve_pts)
    xc, yc = curve_xy(t_grid, theta, M, X)
    tree = cKDTree(np.column_stack([xc, yc]))
    data_pts = np.column_stack([x_data, y_data])
    _, idx = tree.query(data_pts, k=1)
    nearest = np.column_stack([xc[idx], yc[idx]])
    l1 = np.abs(data_pts - nearest).sum(axis=1)
    return {
        "mean": l1.mean(),
        "median": np.median(l1),
        "max": l1.max(),
        "total": l1.sum(),
    }


def plot_overlay(theta_deg, M, X, x_data, y_data, out_path="fit_overlay.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    theta = np.deg2rad(theta_deg)
    t_grid = np.linspace(T_LO, T_HI, 2000)
    xc, yc = curve_xy(t_grid, theta, M, X)

    plt.figure(figsize=(8, 6))
    plt.scatter(x_data, y_data, s=6, alpha=0.4, label="data", color="tab:purple")
    plt.plot(xc, yc, color="tab:red", linewidth=1.5, label="fitted curve")
    plt.legend()
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Fitted curve vs. data")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "xy_data.csv"
    df = pd.read_csv(csv_path)
    x_data = df["x"].to_numpy()
    y_data = df["y"].to_numpy()

    print("=== Method 1: Chamfer / nearest-point matching ===")
    th1, M1, X1, loss1 = fit_method1(x_data, y_data)
    print(f"theta={th1:.6f} deg, M={M1:.6f}, X={X1:.6f}, mean L1 loss={loss1:.6f}")

    print("\n=== Method 2: algebraic inversion + closed-form regression ===")
    th2, M2, X2, resid2 = fit_method2(x_data, y_data)
    print(f"theta={th2:.6f} deg, M={M2:.6f}, X={X2:.6f}, log-space residual={resid2:.8f}")

    print("\n=== Cross-check ===")
    print(f"theta diff = {abs(th1-th2):.6f} deg, M diff = {abs(M1-M2):.6f}, X diff = {abs(X1-X2):.6f}")

    # use Method 1's result as final (directly optimizes the assignment's
    # own L1 grading metric); Method 2 serves as an independent check
    theta_deg, M, X = th1, M1, X1

    print("\n=== Validation: L1 distance, data vs. fitted curve ===")
    stats = l1_validation(theta_deg, M, X, x_data, y_data)
    for k, v in stats.items():
        print(f"  {k}: {v:.6f}")

    plot_overlay(theta_deg, M, X, x_data, y_data)
    print("\nSaved overlay plot to fit_overlay.png")

    print("\n=== Final parameters ===")
    print(f"theta = {theta_deg:.6f} deg ({np.deg2rad(theta_deg):.6f} rad)")
    print(f"M     = {M:.6f}")
    print(f"X     = {X:.6f}")

    print("\n=== Desmos LaTeX ===")
    print(to_latex(theta_deg, M, X))
