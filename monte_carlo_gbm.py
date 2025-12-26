# monte_carlo_gbm.py
# Monte Carlo portfolio simulation using Geometric Brownian Motion (GBM)
# with correlated shocks via covariance matrix + Cholesky.

import numpy as np
import matplotlib.pyplot as plt

def build_covariance_matrix(sigmas, corr):
    """
    sigmas: (n_assets,) annual volatilities
    corr:   (n_assets, n_assets) correlation matrix
    returns: (n_assets, n_assets) annual covariance matrix
    """
    sigmas = np.asarray(sigmas, dtype=float)
    corr = np.asarray(corr, dtype=float)
    return np.outer(sigmas, sigmas) * corr

def monte_carlo_gbm_portfolio(
    V0=10_000,
    S0=None,
    weights=None,
    mu_annual=None,
    sigma_annual=None,
    corr=None,
    T_years=1.0,
    steps_per_year=12,
    n_sims=10_000,
    seed=42,
):
    """
    Returns:
      prices_paths: (n_sims, n_steps+1, n_assets) simulated price paths
      V_paths:      (n_sims, n_steps+1) simulated portfolio value paths
    """
    rng = np.random.default_rng(seed)

    # --- Inputs / defaults ---
    if mu_annual is None:
        mu_annual = np.array([0.08, 0.10, 0.04], dtype=float)
    if sigma_annual is None:
        sigma_annual = np.array([0.15, 0.20, 0.10], dtype=float)
    if corr is None:
        corr = np.array([
            [1.0, 0.4, 0.2],
            [0.4, 1.0, 0.3],
            [0.2, 0.3, 1.0]
        ], dtype=float)
    n_assets = len(mu_annual)

    if weights is None:
        weights = np.array([0.5, 0.3, 0.2], dtype=float)
    weights = np.asarray(weights, dtype=float)
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("weights must sum to 1")

    if S0 is None:
        S0 = np.ones(n_assets, dtype=float) * 100.0
    S0 = np.asarray(S0, dtype=float)

    # --- Time setup ---
    n_steps = int(T_years * steps_per_year)
    dt = 1.0 / steps_per_year  # in years

    # --- Build covariance per step and Cholesky ---
    Sigma_annual = build_covariance_matrix(sigma_annual, corr)
    Sigma_step = Sigma_annual * dt

    # Cholesky can fail if matrix isn't positive definite due to rounding issues
    # Add a tiny jitter if needed.
    jitter = 1e-12
    try:
        L = np.linalg.cholesky(Sigma_step)
    except np.linalg.LinAlgError:
        L = np.linalg.cholesky(Sigma_step + jitter * np.eye(n_assets))

    # --- Drift term for GBM (vector length n_assets) ---
    drift = (mu_annual - 0.5 * (sigma_annual ** 2)) * dt

    # --- Allocate arrays ---
    prices_paths = np.zeros((n_sims, n_steps + 1, n_assets), dtype=float)
    prices_paths[:, 0, :] = S0

    V_paths = np.zeros((n_sims, n_steps + 1), dtype=float)
    V_paths[:, 0] = V0

    # --- Simulate ---
    for t in range(n_steps):
        # Z: independent standard normals (n_sims x n_assets)
        Z = rng.standard_normal(size=(n_sims, n_assets))

        # eps: correlated shocks (n_sims x n_assets)
        eps = Z @ L.T

        # log-return for each asset this step: drift + eps
        log_returns = drift + eps

        # Update prices: S_{t+1} = S_t * exp(log_returns)
        prices_paths[:, t + 1, :] = prices_paths[:, t, :] * np.exp(log_returns)

        # Update portfolio value using weights on relative price changes from S0
        relative_prices = prices_paths[:, t + 1, :] / S0
        V_paths[:, t + 1] = V0 * (relative_prices * weights).sum(axis=1)

    return prices_paths, V_paths

def risk_metrics(V_paths, V0=10_000):
    """
    Compute simple summary risk metrics based on final portfolio value.
    """
    V_T = V_paths[:, -1]
    returns = V_T / V0 - 1.0
    exp_return = returns.mean()
    vol = returns.std(ddof=1)
    prob_loss = (returns < 0).mean()
    var_5 = np.percentile(returns, 5)
    cvar_5 = returns[returns <= var_5].mean()
    return {
        "Expected return": exp_return,
        "Volatility": vol,
        "Prob. loss": prob_loss,
        "VaR 5%": var_5,
        "CVaR 5%": cvar_5,
    }

if __name__ == "__main__":
    prices, V = monte_carlo_gbm_portfolio(
        V0=10_000,
        T_years=1.0,
        steps_per_year=12,
        n_sims=10_000,
        seed=7,
    )

    metrics = risk_metrics(V, V0=10_000)
    for k, v in metrics.items():
        print(f"{k}: {v:.6f}")

    # --- Plot: histogram of final portfolio values ---
    plt.figure()
    plt.hist(V[:, -1], bins=50)
    plt.title("Distribution of Final Portfolio Values (GBM Monte Carlo)")
    plt.xlabel("Final portfolio value")
    plt.ylabel("Count")
    plt.show()

    # --- Plot: a few sample portfolio paths ---
    plt.figure()
    for i in range(10):
        plt.plot(V[i, :])
    plt.title("Sample Portfolio Value Paths")
    plt.xlabel("Time step (monthly)")
    plt.ylabel("Portfolio value")
    plt.show()
