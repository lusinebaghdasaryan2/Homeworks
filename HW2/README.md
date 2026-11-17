# Homework 2: A/B Testing with Multi-Armed Bandits

Four advertisements (bandits) with true mean rewards `[1, 2, 3, 4]` are tested for 20,000 trials
with two algorithms. Rewards are Gaussian with the bandit's mean and known precision 1.0.

## How to run

```bash
pip install -r requirements.txt
python Bandit.py
```

The script runs both algorithms, logs the results (loguru), and writes the outputs below
into the current folder.

## Algorithms

- **Epsilon-Greedy:** explores a random bandit with probability `epsilon = 1/t`, otherwise exploits the bandit with the highest average reward.
- **Thompson Sampling (known precision):** a Normal prior `N(0, 1/1)` on each bandit's mean. The posterior is updated in closed form using the known reward precision. Each trial samples from every posterior and pulls the largest sample.

## Outputs

| File | Content |
|---|---|
| `rewards.csv` | All rewards: `Bandit, Reward, Algorithm` (40,000 rows) |
| `EpsilonGreedy_rewards.csv`, `ThompsonSampling_rewards.csv` | Rewards per algorithm |
| `plot1_EpsilonGreedy.png`, `plot1_ThompsonSampling.png` | Learning process of each bandit (linear and log scale) |
| `plot2_comparison.png` | Cumulative reward and cumulative regret of both algorithms |

## Results (seed 42, 20,000 trials)

| Algorithm | Cumulative reward | Average reward | Cumulative regret |
|---|---|---|---|
| Epsilon-Greedy | 73,907 | 3.695 | 6,181 |
| Thompson Sampling | 79,767 | 3.988 | 18 |

Thompson Sampling clearly performs better. With `epsilon = 1/t`, Epsilon-Greedy explores only
about ln(20000) ≈ 10 times in total, so it stayed on the second-best bandit for ~6,000 trials
before an exploration step found the best one. Thompson Sampling concentrated on the best
bandit almost immediately.

## Bonus

See [`BONUS.md`](BONUS.md) for a better implementation plan.
