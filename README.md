# Backtest Overfitting: How Good Does the Best of N Useless Strategies Look?

A small Monte Carlo study of one of the most common traps in quantitative research: **if you try enough strategies and keep the best one, the winner looks great even when every strategy is pure noise.**

## Research question

How much is the Sharpe ratio of the best strategy inflated when it is selected from N strategies that have no real edge, and what happens to it on data it has not seen?

## Method

- Each "strategy" has daily returns drawn i.i.d. from a normal distribution with **mean zero**, so its true Sharpe ratio is exactly 0.
- Every strategy gets 252 days of "past" (in-sample) and 252 days of "new" (out-of-sample) returns.
- For each pool size N, the strategy with the highest in-sample annualised Sharpe is selected, then its out-of-sample Sharpe is recorded.
- This is repeated 1,000 times per N (seed 42), for N from 1 to 10,000. Reported numbers are averages over trials.
- **Theory check:** for i.i.d. normal returns over 252 days, the annualised Sharpe ratio equals the t-statistic of the mean, so under the null it follows an exact Student t distribution with 251 degrees of freedom. The best in-sample Sharpe should therefore match the expected maximum of N such t variables (computed by numerical integration). I also compute the expected maximum under the common normal approximation, to see how much the approximation matters.
- **Significance check:** I test only the winner at the one-sided 5% level, either naively (as if it were the only strategy tried) or with a Sidak correction for the N strategies tried. The correction is computed with exact t p-values and, for comparison, with normal-approximation p-values.

## Results

Mean annualised Sharpe of the selected strategy (1,000 trials per row). "Significant" columns show how often the winner passes a one-sided 5% test.

| N | In-sample | Theory, exact t | Theory, normal approx. | Out-of-sample (± SE) | In-sample Sharpe ≥ 2 | Naive "significant" | Corrected, exact t | Corrected, normal approx. |
|------:|------:|------:|------:|-------------:|-----:|-----:|-----:|-----:|
| 1 | 0.010 | 0.000 | 0.000 | -0.025 ± 0.032 | 2.5% | 5.1% | 5.1% | 5.1% |
| 10 | 1.534 | 1.546 | 1.539 | -0.002 ± 0.031 | 20.7% | 41.2% | 4.7% | 5.1% |
| 100 | 2.551 | 2.527 | 2.508 | 0.042 ± 0.032 | 91.0% | 99.4% | 5.3% | 6.2% |
| 1,000 | 3.301 | 3.280 | 3.241 | 0.009 ± 0.031 | 100% | 100% | 6.3% | 7.6% |
| 10,000 | 3.925 | 3.914 | 3.852 | 0.018 ± 0.032 | 100% | 100% | 5.8% | 8.2% |

Full table: [`results/results.csv`](results/results.csv).

![Sharpe vs N](results/sharpe_vs_n.png)

![False positives vs N](results/false_positives_vs_n.png)

![Winner of N=1000 before and after selection](results/hist_n1000.png)

## Findings

1. **The winner's Sharpe grows with N even though nothing real is there.** Among 100 random strategies the best one typically has a Sharpe around 2.6, and among 10,000 it is around 3.9. A Sharpe above 2 is usually considered very good.
2. **The simulation matches the exact theory.** The mean best in-sample Sharpe is within about 0.04 of the expected maximum of t(251) variables for every N, and within about 0.025 for N ≥ 50, which is the size of the Monte Carlo noise. The normal approximation is slightly off: it underestimates the expected maximum, by about 0.06 at N = 10,000, because a normal distribution has thinner tails than the t distribution.
3. **The edge disappears on new data.** The out-of-sample Sharpe of the winner is close to zero for every N (average of about 0.01 over N ≥ 2). One row (N = 20, +0.075) is about 2.3 standard errors above zero, which is not surprising when 13 rows are examined.
4. **Naive testing produces false discoveries.** Already at N = 10, the winner passes a 5% test in about 41% of trials, and from N = 100 on it passes almost always. With the Sidak correction and exact t p-values, the false-positive rate stays between 4.5% and 6.3% for all N (average 5.4%), consistent with the intended 5% given the noise of 1,000 trials (about 0.7 percentage points). With normal-approximation p-values the corrected rate drifts up to about 8% at large N, again because of the thin normal tails.

**Practical takeaway:** a backtest result is only meaningful together with *how many variants were tried to get it*. Without that number, a high Sharpe says very little.

## Limitations

- Strategies are independent and returns are i.i.d. normal. This is what makes the exact t distribution valid; real strategies are correlated (which lowers the effective N), and real returns have fat tails and autocorrelation, so the exact results here would not carry over directly.
- The Sidak correction assumes independent strategies. It is a simple baseline, not the best available method.
- One horizon only (252 days in-sample, 252 out-of-sample). Shorter samples would inflate the effect further.
- Only the null case (true Sharpe = 0) is simulated. I do not study how the method behaves when some strategies have a real edge.

## Possible extensions

- Add strategies with a small true edge and measure how often selection finds them versus a noise strategy.
- Correlated strategies: how does the inflation shrink as correlation grows?
- Vary the sample length T and check how the inflation scales.

## How to run

```bash
pip install -r requirements.txt
python backtest_overfitting.py                  # about 3 minutes with defaults
python backtest_overfitting.py --trials 300     # faster, noisier
python backtest_overfitting.py --trials 1000 --seed 7
```

Outputs go to `results/` (CSV plus three figures).
