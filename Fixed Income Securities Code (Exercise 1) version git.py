# -*- coding: utf-8 -*-
"""
Created on Sun Feb 15 17:20:32 2026

@author: durie
"""


import numpy as np
from financepy.models.black_scholes_analytic import bs_value, bs_delta
from financepy.utils.global_types import OptionTypes


def DeltaHedge(K, S0, r, mu, sigma, T, N, rng, q=0.0, sigma_real=None):
    """
    Simuleer delta hedging van een Europese put met een self-financing portfolio.

    Parameters
    ----------
    K : float
        Strike
    S0 : float
        Spot op t=0
    r : float
        Continu samengestelde risk-free rate
    mu : float
        Echte drift van het aandeel (niet per se r)
    sigma : float
        Volatiliteit gebruikt in Black-Scholes prijs/delta (model-vol)
    T : float
        Looptijd in jaren
    N : int
        Aantal hedge momenten per jaar
    rng : numpy random generator
        Bijvoorbeeld: np.random.default_rng(seed)
    q : float
        Dividend yield (default 0)
    sigma_real : float or None
        Echte volatiliteit in simulatie (default = sigma)

    Returns
    -------
    (S_T, payoff, realized_variance, replication_error)
    """
    if sigma_real is None:
        sigma_real = sigma

    dt = T / N  #time step is dt
    sqrt_dt = np.sqrt(dt)

    S = float(S0)

    opt_type = OptionTypes.EUROPEAN_PUT.value
    V0 = float(bs_value(S, T, K, r, q, sigma, opt_type))
    delta = float(bs_delta(S, T, K, r, q, sigma, opt_type))

    # Self-financing portfolio: delta aandelen + cash
    cash = V0 - delta * S

    # Realized variance op log returns
    sum_sq_log_returns = 0.0

    for i in range(1, N + 1):
        # 1) Simuleer volgende stockprijs (GBM)
        z = rng.standard_normal()
        S_next = S * np.exp((mu - 0.5 * sigma_real**2) * dt + sigma_real * sqrt_dt * z)

        # log return voor realized variance
        log_ret = np.log(S_next / S)
        sum_sq_log_returns += log_ret * log_ret

        # 2) Cash groeit tegen r
        cash *= np.exp(r * dt)

        # 3) Re-hedge (niet op maturity)
        tau = T - i * dt
        if i < N:
            new_delta = float(bs_delta(S_next, tau, K, r, q, sigma, opt_type))
            cash -= (new_delta - delta) * S_next
            delta = new_delta

        S = S_next

    S_T = S
    payoff = max(K - S_T, 0.0)
    portfolio_value = delta * S_T + cash

    realized_variance = sum_sq_log_returns / T
    replication_error = portfolio_value - payoff

    return S_T, payoff, realized_variance, replication_error


def RunDeltaHedgeMC(n_paths, K, S0, r, mu, sigma, T, N, q=0.0, sigma_real=None, seed=None):
    """
    Roept DeltaHedge n_paths keer aan en verzamelt alle outputs in numpy arrays.

    Returns
    -------
    dict met arrays: {"S_T": ..., "payoff": ..., "rv": ..., "err": ...}
    """
    if sigma_real is None:
        sigma_real = sigma

    rng = np.random.default_rng(seed)

    S_T = np.empty(n_paths, dtype=float)
    payoff = np.empty(n_paths, dtype=float)
    rv = np.empty(n_paths, dtype=float)
    err = np.empty(n_paths, dtype=float)

    for i in range(n_paths):
        S_T[i], payoff[i], rv[i], err[i] = DeltaHedge(
            K=K, S0=S0, r=r, mu=mu, sigma=sigma, T=T, N=N,
            rng=rng, q=q, sigma_real=sigma_real
        )

    return {"S_T": S_T, "payoff": payoff, "rv": rv, "err": err}


# ---- voorbeeld run ----
if __name__ == "__main__":
    res = RunDeltaHedgeMC(
        n_paths=10000,
        K=100, S0=100, r=0.04, mu=0.05, sigma=0.20, T=1.0, N=52,
        seed=123
    )
    print("Mean error:", res["err"].mean())
    print("Var  error:", res["err"].var(ddof=1))
    
import matplotlib.pyplot as plt


def PlotErrorVsST(K, S0, r, mu, sigma, T, n_paths=10000, seed=123):
    """
    Maakt scatter plots van replication error vs S(T) voor N=12, 52, 252.
    """
    Ns = [12, 52, 252]

    for N in Ns:
        res = RunDeltaHedgeMC(
            n_paths=n_paths,
            K=K, S0=S0, r=r, mu=mu, sigma=sigma, T=T, N=N,
            seed=seed
        )

        plt.figure()
        plt.scatter(res["S_T"], res["err"], s=5, alpha=0.4)
        plt.xlabel("S(T)")
        plt.ylabel("Replication error (portfolio - payoff)")
        plt.title(f"Delta hedge error vs S(T)  (N={N}, paths={n_paths})")
        plt.axhline(0.0)
        plt.show()


# ---- run d) ----
if __name__ == "__main__":
    PlotErrorVsST(
        K=100, S0=100, r=0.04, mu=0.05, sigma=0.20, T=1.0,
        n_paths=10000,
        seed=123
    )

def ErrorMeanVarianceTable(K, S0, r, mu, sigma, T, n_paths=10000, seed=123, q=0.0, sigma_real=None):
    """
    (e) Compute the mean and variance of the option hedging error (replication error).
    Prints a small table for N = 12, 52, 252.
    """
    Ns = [12, 52, 252]

    print("\n(e) Mean and variance of the hedging (replication) error")
    print(f"{'N':>6}  {'Mean(error)':>15}  {'Var(error)':>15}")
    print("-" * 42)

    for N in Ns:
        res = RunDeltaHedgeMC(
            n_paths=n_paths,
            K=K, S0=S0, r=r, mu=mu, sigma=sigma, T=T, N=N,
            q=q, sigma_real=sigma_real,
            seed=seed
        )

        errors = res["err"]
        mean_err = float(np.mean(errors))
        var_err  = float(np.var(errors, ddof=1))  # sample variance

        print(f"{N:>6}  {mean_err:>15.8f}  {var_err:>15.8f}")


# ---- run (e) ----
if __name__ == "__main__":
    ErrorMeanVarianceTable(
        K=100, S0=100, r=0.04, mu=0.05, sigma=0.20, T=1.0,
        n_paths=10000,
        seed=123
    )

def PlotRealizedVolVsError(K, S0, r, mu, sigma, T, n_paths=10000, seed=123, q=0.0, sigma_real=None):
    """
    (f) Create a scatterplot of the realized volatilities vs the replication error.
    We plot this for N = 12, 52, 252.
    """
    if sigma_real is None:
        sigma_real = sigma

    Ns = [12, 52, 252]
    markers = {12: "o", 52: "x", 252: "^"}
    labels = {12: "N=12", 52: "N=52", 252: "N=252"}

    plt.figure()

    for N in Ns:
        res = RunDeltaHedgeMC(
            n_paths=n_paths,
            K=K, S0=S0, r=r, mu=mu, sigma=sigma, T=T, N=N,
            q=q, sigma_real=sigma_real,
            seed=seed
        )

        realized_vol = np.sqrt(res["rv"])  # realized variance -> realized volatility

        plt.scatter(realized_vol, res["err"], s=8, alpha=0.35,
                    marker=markers[N], label=labels[N])

    plt.xlabel("Realized volatility over [0,T]")
    plt.ylabel("Replication error (portfolio - payoff)")
    plt.title(f"Realized volatility vs replication error (paths={n_paths})")
    plt.axhline(0.0)
    plt.legend()
    plt.show()


# ---- run (f) ----
if __name__ == "__main__":
    PlotRealizedVolVsError(
        K=100, S0=100, r=0.04, mu=0.05, sigma=0.20, T=1.0,
        n_paths=10000,
        seed=123
    )
    
def DriftImpactTable(K, S0, r, sigma, T, N=52, n_paths=10000, seed=123, q=0.0, sigma_real=None):
    """
    (g) For mu in [2.5%, 5.0%, 7.5%, 10%], compute:
        - mean absolute hedging error: E[ |error| ]
        - variance of hedging error: Var(error)
    using 10,000 paths and N=52.
    Prints a table.
    """
    mus = [0.025, 0.05, 0.075, 0.10]

    print("\n(g) Drift sensitivity of hedging error (N=52, paths=10,000)")
    print(f"{'mu':>8}  {'Mean(|error|)':>18}  {'Var(error)':>15}")
    print("-" * 47)

    for mu in mus:
        res = RunDeltaHedgeMC(
            n_paths=n_paths,
            K=K, S0=S0, r=r, mu=mu, sigma=sigma, T=T, N=N,
            q=q, sigma_real=sigma_real,
            seed=seed
        )

        errors = res["err"]
        mean_abs_err = float(np.mean(np.abs(errors)))
        var_err = float(np.var(errors, ddof=1))  # sample variance

        print(f"{mu:>8.4f}  {mean_abs_err:>18.8f}  {var_err:>15.8f}")


# ---- run (g) ----
if __name__ == "__main__":
    DriftImpactTable(
        K=100, S0=100, r=0.04, sigma=0.20, T=1.0,
        N=52, n_paths=10000, seed=123
    )
