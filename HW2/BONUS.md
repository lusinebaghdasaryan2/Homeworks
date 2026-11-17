# BONUS: Better implementation plan

**Observation from the run:** with epsilon = 1/t, Epsilon-Greedy explores only ~ln(20000) ≈ 10 times in total, so it can lock onto a suboptimal ad (here bandit 2) for thousands of trials. Thompson Sampling reached regret 18 vs. 6181.

1. **Better exploration for Epsilon-Greedy:** use epsilon_t = min(1, c·K / t) or 1/sqrt(t) (guarantees enough exploration), or optimistic initial values. Or replace it with **UCB1/UCB-Normal**.
2. **Unknown variance:** use Thompson Sampling with a Normal-Gamma (Normal-Inverse-Gamma) posterior instead of assuming known precision; in real A/B tests the noise level is never known.
3. **Realistic reward model:** ad data is usually binary (click / no click) -> Beta-Bernoulli Thompson Sampling; use Gaussian only for continuous revenue.
4. **Principled stopping rule:** stop the test when the posterior probability that one ad is best exceeds e.g. 95%, or when expected loss falls below a threshold. This saves traffic versus a fixed 20000 trials.
5. **Non-stationarity:** add discounting / sliding window so the algorithm adapts when ad performance drifts.
6. **Contextual bandits (LinUCB / contextual Thompson):** choose the ad based on user features (country, device, time) instead of one global best ad.
7. **Delayed feedback / batching:** update posteriors in batches to match real ad-serving systems.
8. **Engineering:** vectorize with numpy, run many seeds (e.g. 100) and plot mean ± std of regret rather than a single run, unit tests (pytest), type hints, docstrings via `pyment`, config via a dataclass/YAML.
