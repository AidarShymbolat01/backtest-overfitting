"""
Backtest overfitting: how good does the *best* of N useless strategies look?

Every "strategy" here is pure noise: its daily returns are i.i.d. normal with
mean zero, so its true Sharpe ratio is exactly 0. We generate N of them, pick
the one with the best Sharpe ratio on the "past" (in-sample), and then see
how that winner does on "new" data (out-of-sample).

Statistics note: for i.i.d. normal returns, the annualised Sharpe ratio over
T = 252 days equals the t-statistic of the mean, which follows an exact
Student t distribution with T - 1 degrees of freedom. The script reports
theory and p-values both with that exact distribution and with the common
normal approximation, so the effect of the approximation can be seen directly.

Usage:
    python backtest_overfitting.py                 # default: 1000 trials per N
    python backtest_overfitting.py --trials 300    # faster, noisier
"""

import argparse
import csv
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, stats

TRADING_DAYS = 252          # one year of daily returns
DAILY_VOL = 0.01            # 1% daily volatility (the scale does not matter for Sharpe)
T_IS = TRADING_DAYS         # in-sample length ("the past")
T_OOS = TRADING_DAYS        # out-of-sample length ("new data")
N_GRID = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
SIGNIFICANCE = 0.05         # one-sided level used for the "naive" and "corrected" tests

T_DIST = stats.t(df=T_IS - 1)   # exact null distribution of the in-sample t-statistic
NORMAL = stats.norm()           # the usual approximation


def sharpe(returns):
    """Annualised Sharpe ratio, computed separately for every row."""
    mean = returns.mean(axis=1)
    std = returns.std(axis=1, ddof=1)
    return mean / std * np.sqrt(TRADING_DAYS)


def expected_max(n, dist):
    """E[max of n i.i.d. draws from a frozen scipy distribution], by numerical integration."""
    if n == 1:
        return 0.0
    integrand = lambda x: x * n * dist.pdf(x) * dist.cdf(x) ** (n - 1)
    value, _ = integrate.quad(integrand, -12, 12, limit=400)
    return value


def run_one_n(n, trials, rng):
    """Repeat the experiment `trials` times for a pool of n random strategies."""
    best_is = np.empty(trials)
    best_oos = np.empty(trials)
    for k in range(trials):
        returns = rng.normal(0.0, DAILY_VOL, size=(n, T_IS + T_OOS))
        sharpe_is = sharpe(returns[:, :T_IS])
        winner = int(np.argmax(sharpe_is))
        best_is[k] = sharpe_is[winner]
        best_oos[k] = sharpe(returns[winner:winner + 1, T_IS:])[0]
    return best_is, best_oos


def sidak(p, n):
    """Sidak-corrected p-value for the best of n independent tests."""
    return -np.expm1(n * np.log1p(-np.clip(p, 0, 1 - 1e-12)))


def summarise(n, best_is, best_oos):
    trials = len(best_is)
    scale = np.sqrt(TRADING_DAYS / T_IS)                   # Sharpe = scale * t-statistic
    t_stat = best_is / scale
    p_t = T_DIST.sf(t_stat)                                # exact
    p_normal = NORMAL.sf(t_stat)                           # approximation
    return {
        "N": n,
        "trials": trials,
        "mean_best_sharpe_in_sample": best_is.mean(),
        "theory_expected_max_t": scale * expected_max(n, T_DIST),
        "theory_expected_max_normal": scale * expected_max(n, NORMAL),
        "mean_best_sharpe_out_of_sample": best_oos.mean(),
        "oos_standard_error": best_oos.std(ddof=1) / np.sqrt(trials),
        "share_best_in_sample_sharpe_ge_2": float((best_is >= 2).mean()),
        "naive_false_positive_rate_t": float((p_t < SIGNIFICANCE).mean()),
        "corrected_false_positive_rate_t": float((sidak(p_t, n) < SIGNIFICANCE).mean()),
        "naive_false_positive_rate_normal": float((p_normal < SIGNIFICANCE).mean()),
        "corrected_false_positive_rate_normal": float((sidak(p_normal, n) < SIGNIFICANCE).mean()),
    }


def make_plots(rows, outdir, n_hist=1000, hist_data=None):
    ns = [r["N"] for r in rows]

    # Figure 1: best in-sample Sharpe vs best out-of-sample Sharpe
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ns, [r["mean_best_sharpe_in_sample"] for r in rows], "o-", label="Best strategy, in-sample (the past)")
    ax.plot(ns, [r["theory_expected_max_t"] for r in rows], "k--", label="Theory: expected max (exact t distribution)")
    ax.plot(ns, [r["theory_expected_max_normal"] for r in rows], ":", color="gray", label="Theory: normal approximation")
    oos = np.array([r["mean_best_sharpe_out_of_sample"] for r in rows])
    se = np.array([r["oos_standard_error"] for r in rows])
    ax.plot(ns, oos, "s-", label="Same strategy, out-of-sample (new data)")
    ax.fill_between(ns, oos - 1.96 * se, oos + 1.96 * se, alpha=0.2)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Number of random strategies tried (N)")
    ax.set_ylabel("Annualised Sharpe ratio (mean over trials)")
    ax.set_title("Picking the best of N pure-noise strategies")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "sharpe_vs_n.png"), dpi=150)
    plt.close(fig)

    # Figure 2: how often a useless strategy looks "statistically significant"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ns, [100 * r["naive_false_positive_rate_t"] for r in rows], "o-", label="Naive test (ignores N)")
    ax.plot(ns, [100 * r["corrected_false_positive_rate_t"] for r in rows], "s-", label="Corrected for N, exact t p-values")
    ax.plot(ns, [100 * r["corrected_false_positive_rate_normal"] for r in rows], "^:", label="Corrected for N, normal approximation")
    ax.axhline(100 * SIGNIFICANCE, color="gray", ls="--", lw=0.8, label="Intended 5% error rate")
    ax.set_xscale("log")
    ax.set_xlabel("Number of random strategies tried (N)")
    ax.set_ylabel("% of trials where the best strategy is declared 'significant'")
    ax.set_title("False discoveries: testing only the winner")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "false_positives_vs_n.png"), dpi=150)
    plt.close(fig)

    # Figure 3: in-sample vs out-of-sample for one fixed N
    if hist_data is not None:
        best_is, best_oos = hist_data
        fig, ax = plt.subplots(figsize=(8, 5))
        bins = np.linspace(-3, 5, 50)
        ax.hist(best_is, bins=bins, alpha=0.6, label="In-sample (selected)")
        ax.hist(best_oos, bins=bins, alpha=0.6, label="Out-of-sample (same strategies)")
        ax.set_xlabel("Annualised Sharpe ratio")
        ax.set_ylabel("Number of trials")
        ax.set_title(f"Winner of N = {n_hist}: before and after selection")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"hist_n{n_hist}.png"), dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=1000, help="repetitions per value of N")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rows = []
    hist_n = 1000
    hist_data = None
    start = time.time()
    print(f"{'N':>6} {'IS best':>8} {'th(t)':>7} {'th(norm)':>8} {'OOS':>7} {'+-SE':>6} "
          f"{'naive':>6} {'corr(t)':>8} {'corr(norm)':>10}")
    for n in N_GRID:
        best_is, best_oos = run_one_n(n, args.trials, rng)
        row = summarise(n, best_is, best_oos)
        rows.append(row)
        if n == hist_n:
            hist_data = (best_is, best_oos)
        print(f"{n:>6} {row['mean_best_sharpe_in_sample']:>8.3f} {row['theory_expected_max_t']:>7.3f} "
              f"{row['theory_expected_max_normal']:>8.3f} {row['mean_best_sharpe_out_of_sample']:>7.3f} "
              f"{row['oos_standard_error']:>6.3f} {row['naive_false_positive_rate_t']:>6.3f} "
              f"{row['corrected_false_positive_rate_t']:>8.3f} {row['corrected_false_positive_rate_normal']:>10.3f}",
              flush=True)

    with open(os.path.join(args.outdir, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    make_plots(rows, args.outdir, n_hist=hist_n, hist_data=hist_data)
    print(f"\nDone in {time.time() - start:.0f}s. Results saved to '{args.outdir}/'.")


if __name__ == "__main__":
    main()
