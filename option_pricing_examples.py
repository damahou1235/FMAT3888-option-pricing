# option_pricing_examples.py
# Numerical examples for option pricing:
# Monte Carlo (plain/antithetic/control) & Finite Difference (explicit/implicit/CN)
# plus Down-and-Out barrier (MC & CN on full grid)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import erf

# ====================== Parameters ======================
S0, K, r, sigma, T = 100.0, 100.0, 0.05, 0.2, 1.0

# ====================== Black–Scholes ====================
def norm_cdf(x):
    return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))

def bs_call(S0, K, r, sigma, T):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm_cdf(d1) - K * np.exp(-r * T) * norm_cdf(d2)

bs_true = bs_call(S0, K, r, sigma, T)

# ====================== Monte Carlo ======================
def mc_call(S0, K, r, sigma, T, n_paths=100_000, seed=123, method="plain"):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_paths)
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    payoff = np.maximum(ST - K, 0.0)
    disc = np.exp(-r * T) * payoff

    if method == "plain":
        return disc.mean(), disc.std(ddof=1) / np.sqrt(n_paths)

    if method == "antithetic":
        ST2 = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * (-Z))
        payoff2 = np.maximum(ST2 - K, 0.0)
        disc2 = np.exp(-r * T) * payoff2
        y = 0.5 * (disc + disc2)
        return y.mean(), y.std(ddof=1) / np.sqrt(n_paths)

    if method == "control":
        EST = S0 * np.exp(r * T)
        beta = np.cov(disc, ST, ddof=1)[0, 1] / np.var(ST, ddof=1)
        y = disc - beta * (ST - EST)
        return y.mean(), y.std(ddof=1) / np.sqrt(n_paths)

    raise ValueError("Unknown MC method")

# ====================== FDM Utilities ====================
def solve_tridiag(a, b, c, d):
    """Thomas algorithm for tri-diagonal linear systems. a[0]=0, c[-1]=0."""
    n = len(b)
    cp = np.zeros(n)
    dp = np.zeros(n)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / denom if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom
    x = np.zeros(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x

def build_grid(Smax, M, T, N):
    dS = Smax / M
    dt = T / N
    S = np.linspace(0.0, Smax, M + 1)
    return S, dS, dt

def bc_euro_call(S, K, r, T, t):
    """Boundary conditions for European call at time t (going backward)."""
    return 0.0, max(S[-1] - K * np.exp(-r * (T - t)), 0.0)

def bs_coeff(i, dS, r, sigma, S):
    Si = S[i]
    alpha = 0.5 * (sigma**2 * Si**2) / (dS**2)
    beta  = 0.5 * (r * Si) / dS
    return alpha, beta

# ====================== FDM Schemes (European) ======================
def fdm_explicit(S0, K, r, sigma, T, Smax=None, M=200, N=20_000):
    if Smax is None:
        Smax = 4 * K
    S, dS, dt = build_grid(Smax, M, T, N)
    V = np.maximum(S - K, 0.0)  # terminal payoff
    for n in range(N, 0, -1):
        t = (n - 1) * dt
        Vnew = V.copy()
        low, high = bc_euro_call(S, K, r, T, t)
        Vnew[0] = low
        Vnew[-1] = high
        for i in range(1, len(S) - 1):
            alpha, beta = bs_coeff(i, dS, r, sigma, S)
            a = dt * (alpha - beta)
            b = 1.0 - dt * (2 * alpha + r)
            c = dt * (alpha + beta)
            Vnew[i] = a * V[i - 1] + b * V[i] + c * V[i + 1]
        V = Vnew
    return np.interp(S0, S, V)

def fdm_implicit(S0, K, r, sigma, T, Smax=None, M=400, N=4_000):
    if Smax is None:
        Smax = 4 * K
    S, dS, dt = build_grid(Smax, M, T, N)
    m = len(S)
    V = np.maximum(S - K, 0.0)
    for n in range(N, 0, -1):
        t = (n - 1) * dt
        a = np.zeros(m - 2); b = np.zeros(m - 2); c = np.zeros(m - 2); d = np.zeros(m - 2)
        low, high = bc_euro_call(S, K, r, T, t)
        for i in range(1, m - 1):
            idx = i - 1
            alpha, beta = bs_coeff(i, dS, r, sigma, S)
            A = -dt * (alpha - beta)
            B =  1.0 + dt * (2 * alpha + r)
            C = -dt * (alpha + beta)
            a[idx] = A; b[idx] = B; c[idx] = C
            d[idx] = V[i]
        d[0]  -= a[0]  * low
        d[-1] -= c[-1] * high
        a[0] = 0.0; c[-1] = 0.0
        Vmid = solve_tridiag(a, b, c, d)
        V[0] = low; V[-1] = high; V[1:-1] = Vmid
    return np.interp(S0, S, V)

def fdm_cn(S0, K, r, sigma, T, Smax=None, M=400, N=4_000):
    if Smax is None:
        Smax = 4 * K
    S, dS, dt = build_grid(Smax, M, T, N)
    m = len(S)
    V = np.maximum(S - K, 0.0)
    for n in range(N, 0, -1):
        t = (n - 1) * dt
        a = np.zeros(m - 2); b = np.zeros(m - 2); c = np.zeros(m - 2); d = np.zeros(m - 2)
        low, high = bc_euro_call(S, K, r, T, t)
        for i in range(1, m - 1):
            idx = i - 1
            alpha, beta = bs_coeff(i, dS, r, sigma, S)
            A = -0.5 * dt * (alpha - beta)
            B =  1.0 + 0.5 * dt * (2 * alpha + r)
            C = -0.5 * dt * (alpha + beta)
            a[idx] = A; b[idx] = B; c[idx] = C
            A2 =  0.5 * dt * (alpha - beta)
            B2 =  1.0 - 0.5 * dt * (2 * alpha + r)
            C2 =  0.5 * dt * (alpha + beta)
            d[idx] = A2 * V[i - 1] + B2 * V[i] + C2 * V[i + 1]
        d[0]  -= a[0]  * low
        d[-1] -= c[-1] * high
        a[0] = 0.0; c[-1] = 0.0
        Vmid = solve_tridiag(a, b, c, d)
        V[0] = low; V[-1] = high; V[1:-1] = Vmid
    return np.interp(S0, S, V)

# ============ Barrier Option: Down-and-Out Call ==========
def mc_barrier_do(S0, K, r, sigma, T, B, n_paths=100_000, n_steps=252, seed=123):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    disc = np.exp(-r * T)
    payoff = np.zeros(n_paths)
    for p in range(n_paths):
        S = S0
        knocked = False
        for k in range(n_steps):
            z = rng.standard_normal()
            S = S * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)
            if S <= B:
                knocked = True
                break
        payoff[p] = 0.0 if knocked else max(S - K, 0.0)
    return disc * np.mean(payoff)

def fdm_cn_barrier_DO(S0, K, r, sigma, T, B, Smax=None, M=800, N=8_000):
    """
    CN on full grid [0, Smax], with absorbing barrier at S=B:
    V(B, t) = 0. Solve unknowns only on (B, Smax).
    """
    if Smax is None:
        Smax = 4 * K
    S, dS, dt = build_grid(Smax, M, T, N)
    m = len(S)

    # terminal payoff on full grid
    V = np.maximum(S - K, 0.0)

    # index of barrier (grid point <= B and the next > B)
    j = np.searchsorted(S, B, side='right') - 1  # S[j] <= B < S[j+1]
    j = max(0, min(j, m - 2))  # clamp index

    for n in range(N, 0, -1):
        t = (n - 1) * dt
        low_val  = 0.0                                     # V(B, t) = 0
        high_val = max(S[-1] - K * np.exp(-r * (T - t)), 0.0)

        # Unknowns are nodes i = j+1 ... m-2 (exclude boundaries at j and m-1)
        n_unknown = (m - 2) - (j + 1) + 1
        if n_unknown <= 0:
            break  # barrier too close to Smax

        a = np.zeros(n_unknown); b = np.zeros(n_unknown); c = np.zeros(n_unknown); d = np.zeros(n_unknown)

        # assemble
        for k in range(n_unknown):
            i = (j + 1) + k  # actual grid index
            alpha, beta = bs_coeff(i, dS, r, sigma, S)

            A = -0.5 * dt * (alpha - beta)
            Bc =  1.0 + 0.5 * dt * (2 * alpha + r)
            C = -0.5 * dt * (alpha + beta)

            a[k] = A if k > 0 else 0.0
            b[k] = Bc
            c[k] = C if k < n_unknown - 1 else 0.0

            A2 =  0.5 * dt * (alpha - beta)
            B2 =  1.0 - 0.5 * dt * (2 * alpha + r)
            C2 =  0.5 * dt * (alpha + beta)

            d[k] = A2 * V[i - 1] + B2 * V[i] + C2 * V[i + 1]

        # incorporate current-time boundaries into RHS
        d[0]  -= (-0.5 * dt * (bs_coeff(j+1, dS, r, sigma, S)[0] - bs_coeff(j+1, dS, r, sigma, S)[1])) * low_val
        d[-1] -= (-0.5 * dt * (bs_coeff(m-2, dS, r, sigma, S)[0] + bs_coeff(m-2, dS, r, sigma, S)[1])) * high_val

        Vmid = solve_tridiag(a, b, c, d)

        # write back solution and enforce boundaries
        V[j]   = low_val
        V[-1]  = high_val
        V[j+1:m-1] = Vmid

        # enforce absorbing condition on S <= B
        V[:j+1] = 0.0

    return np.interp(S0, S, V)

# ====================== Main routine =====================
if __name__ == "__main__":
    print(f"BS truth: {bs_true:.8f}")

    # ---- MC single-run ----
    res_plain = mc_call(S0, K, r, sigma, T, n_paths=50_000, method="plain")
    res_anti  = mc_call(S0, K, r, sigma, T, n_paths=50_000, method="antithetic")
    res_ctrl  = mc_call(S0, K, r, sigma, T, n_paths=50_000, method="control")

    mc_table = pd.DataFrame({
        "Method": ["MC-Plain", "MC-Antithetic", "MC-Control"],
        "Price":  [res_plain[0], res_anti[0], res_ctrl[0]],
        "StdErr": [res_plain[1], res_anti[1], res_ctrl[1]],
    })
    mc_table["AbsErr"] = np.abs(mc_table["Price"] - bs_true)
    mc_table.to_csv("mc_single_run.csv", index=False)
    print(mc_table)

    # MC convergence (antithetic)
    gridN = np.array([1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000])
    errs = []
    for n in gridN:
        price, _ = mc_call(S0, K, r, sigma, T, n_paths=int(n), method="antithetic", seed=123)
        errs.append(abs(price - bs_true))
    conv_df = pd.DataFrame({"N": gridN, "AbsError": errs})
    conv_df.to_csv("mc_convergence.csv", index=False)

    plt.figure(figsize=(6,4))
    plt.plot(conv_df["N"], conv_df["AbsError"], marker="o")
    plt.xscale("log")
    plt.xlabel("Number of paths (log scale)")
    plt.ylabel("Absolute error")
    plt.title("MC (Antithetic) — Error vs Number of Paths")
    plt.tight_layout()
    plt.savefig("fig_mc_convergence.png", dpi=200)
    plt.close()

    # ---- FDM single-run (European) ----
    price_exp = fdm_explicit(S0, K, r, sigma, T, M=200, N=20_000)
    price_imp = fdm_implicit(S0, K, r, sigma, T, M=400, N=4_000)
    price_cn  = fdm_cn(      S0, K, r, sigma, T, M=400, N=4_000)
    fdm_table = pd.DataFrame({
        "Method": ["FDM-Explicit", "FDM-Implicit", "FDM-CrankNicolson", "BS (truth)"],
        "Price":  [price_exp, price_imp, price_cn, bs_true]
    })
    fdm_table["AbsErr"] = np.abs(fdm_table["Price"] - bs_true)
    fdm_table.to_csv("fdm_single_run.csv", index=False)
    print(fdm_table)

    # CN grid refinement (fix N, vary M)
    Ms = np.array([100, 200, 400, 800])
    N_fixed = 4_000
    prices = [fdm_cn(S0, K, r, sigma, T, M=int(M), N=N_fixed) for M in Ms]
    cn_df = pd.DataFrame({"M": Ms, "Price": prices})
    cn_df["AbsError"] = np.abs(cn_df["Price"] - bs_true)
    cn_df.to_csv("cn_grid_refinement.csv", index=False)

    plt.figure(figsize=(6,4))
    plt.plot(cn_df["M"], cn_df["AbsError"], marker="o")
    plt.xscale("log")
    plt.xlabel("Spatial grid size M (log scale)")
    plt.ylabel("Absolute error")
    plt.title("Crank–Nicolson — Error vs M (N fixed)")
    plt.tight_layout()
    plt.savefig("fig_cn_refinement.png", dpi=200)
    plt.close()

