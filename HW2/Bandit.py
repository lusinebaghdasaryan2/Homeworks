"""
A/B Testing with Multi-Armed Bandits: Epsilon-Greedy vs. Thompson Sampling.

Four advertisement options (bandits) with true mean rewards ``[1, 2, 3, 4]``
are tested for 20000 trials.  Observed rewards are Gaussian with the arm's
mean and a *known* precision ``tau`` (variance = 1 / tau).

Run this file to execute the full experiment.  It will:
    * run Epsilon-Greedy (epsilon = 1/t) and Thompson Sampling (known precision),
    * save plots (``plot1_*.png``, ``plot2_comparison.png``),
    * save the rewards in ``rewards.csv`` with columns ``Bandit, Reward, Algorithm``,
    * log the average / cumulative reward and the cumulative regret.

Use ``logger`` (loguru) instead of ``print()``.
"""
############################### LOGGER
import csv
import os
from abc import ABC, abstractmethod

import matplotlib
matplotlib.use("Agg")  # no GUI needed, figures are saved to disk
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger

############################### EXPERIMENT SETTINGS
Bandit_Reward = [1, 2, 3, 4]   # true mean reward of each advertisement
NumberOfTrials = 20000         # number of pulls for each algorithm
PRECISION = 1.0                # known precision (1/variance) of the reward noise
SEED = 42                      # reproducibility
OUTPUT_DIR = "."               # where csv / png files are written


class Bandit(ABC):
    ##==== DO NOT REMOVE ANYTHING FROM THIS CLASS ====##

    @abstractmethod
    def __init__(self, p):
        pass

    @abstractmethod
    def __repr__(self):
        pass

    @abstractmethod
    def pull(self):
        pass

    @abstractmethod
    def update(self):
        pass

    @abstractmethod
    def experiment(self):
        pass

    @abstractmethod
    def report(self):
        # store data in csv
        # print average reward (use f strings to make it informative)
        # print average regret (use f strings to make it informative)
        pass

    ##==== ADDITIONAL (NON-ABSTRACT) HELPERS SHARED BY ALL ALGORITHMS ====##

    def _save_csv(self, path):
        """Store every reward as a row ``{Bandit, Reward, Algorithm}``.

        Parameters
        ----------
        path : str
            Destination csv file.
        """
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Bandit", "Reward", "Algorithm"])
            for arm, reward in zip(self.chosen, self.rewards):
                writer.writerow([int(arm), float(reward), self.name])

    def _log_summary(self):
        """Log average reward, cumulative reward, average and cumulative regret."""
        logger.info(f"[{self.name}] cumulative reward : {self.cumulative_reward[-1]:.2f}")
        logger.info(f"[{self.name}] average reward    : {self.rewards.mean():.4f}")
        logger.info(f"[{self.name}] cumulative regret : {self.cumulative_regret[-1]:.2f}")
        logger.info(f"[{self.name}] average regret    : {self.cumulative_regret[-1] / len(self.rewards):.4f}")
        logger.info(f"[{self.name}] pulls per bandit  : {dict(enumerate(self.counts.tolist()))}")
        logger.info(f"[{self.name}] final estimates   : {np.round(self.estimates, 3).tolist()}")

#--------------------------------------#


class Visualization():
    """Plotting helpers for the bandit experiments."""

    def plot1(self, algorithms, out_dir=OUTPUT_DIR):
        """Visualize the learning process (performance) of each bandit.

        For every algorithm a figure is produced with the estimated mean reward
        of each bandit over the trials, on a linear (left) and a log (right)
        x-axis.  Dashed horizontal lines are the true means.

        Parameters
        ----------
        algorithms : list of Bandit
            Algorithms whose ``experiment()`` has already been run.
        out_dir : str
            Directory where the figures are saved.
        """
        for algo in algorithms:
            t = np.arange(1, len(algo.rewards) + 1)
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            for ax, scale in zip(axes, ["linear", "log"]):
                for i in range(algo.k):
                    line, = ax.plot(t, algo.estimate_history[:, i], label=f"Bandit {i} (est.)")
                    ax.axhline(algo.p[i], color=line.get_color(), linestyle="--", alpha=0.5)
                ax.set_xscale(scale)
                ax.set_title(f"{algo.name}: learning process ({scale} scale)")
                ax.set_xlabel("Trial")
                ax.set_ylabel("Estimated mean reward")
                ax.grid(alpha=0.3)
            axes[0].legend()
            fig.tight_layout()
            path = os.path.join(out_dir, f"plot1_{algo.name}.png")
            fig.savefig(path, dpi=130)
            plt.close(fig)
            logger.info(f"Saved {path}")

    def plot2(self, eg, ts, out_dir=OUTPUT_DIR):
        """Compare E-greedy and Thompson Sampling.

        Left: cumulative rewards.  Right: cumulative regrets.

        Parameters
        ----------
        eg : EpsilonGreedy
            Finished Epsilon-Greedy experiment.
        ts : ThompsonSampling
            Finished Thompson Sampling experiment.
        out_dir : str
            Directory where the figure is saved.
        """
        t = np.arange(1, len(eg.rewards) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].plot(t, eg.cumulative_reward, label=eg.name)
        axes[0].plot(t, ts.cumulative_reward, label=ts.name)
        axes[0].set_title("Cumulative reward")
        axes[1].plot(t, eg.cumulative_regret, label=eg.name)
        axes[1].plot(t, ts.cumulative_regret, label=ts.name)
        axes[1].set_title("Cumulative regret")
        for ax in axes:
            ax.set_xlabel("Trial")
            ax.grid(alpha=0.3)
            ax.legend()
        axes[0].set_ylabel("Cumulative reward")
        axes[1].set_ylabel("Cumulative regret")
        fig.tight_layout()
        path = os.path.join(out_dir, "plot2_comparison.png")
        fig.savefig(path, dpi=130)
        plt.close(fig)
        logger.info(f"Saved {path}")

#--------------------------------------#


class EpsilonGreedy(Bandit):
    """Epsilon-Greedy algorithm with epsilon decaying as ``1/t``.

    At trial ``t`` a random bandit is explored with probability ``1/t``;
    otherwise the bandit with the highest estimated mean is exploited.
    """

    name = "EpsilonGreedy"

    def __init__(self, p, n_trials=NumberOfTrials, precision=PRECISION, seed=SEED):
        """Initialize the algorithm.

        Parameters
        ----------
        p : list of float
            True mean reward of every bandit.
        n_trials : int
            Number of trials.
        precision : float
            Known precision (1/variance) of the Gaussian reward noise.
        seed : int
            Random seed.
        """
        self.p = np.asarray(p, dtype=float)
        self.k = len(self.p)
        self.n_trials = n_trials
        self.tau = precision
        self.rng = np.random.default_rng(seed)
        self.estimates = np.zeros(self.k)           # sample mean per bandit
        self.counts = np.zeros(self.k, dtype=int)   # pulls per bandit
        self.chosen = np.zeros(n_trials, dtype=int)
        self.rewards = np.zeros(n_trials)
        self.estimate_history = np.zeros((n_trials, self.k))
        self.epsilon_history = np.zeros(n_trials)

    def __repr__(self):
        return (f"EpsilonGreedy(p={self.p.tolist()}, n_trials={self.n_trials}, "
                f"epsilon=1/t, precision={self.tau})")

    def pull(self, arm):
        """Pull a bandit and observe a noisy reward.

        Parameters
        ----------
        arm : int
            Index of the bandit.

        Returns
        -------
        float
            Reward drawn from ``N(p[arm], 1/tau)``.
        """
        return self.p[arm] + self.rng.standard_normal() / np.sqrt(self.tau)

    def update(self, arm, reward):
        """Update the running mean of the pulled bandit.

        Parameters
        ----------
        arm : int
            Index of the pulled bandit.
        reward : float
            Observed reward.
        """
        self.counts[arm] += 1
        self.estimates[arm] += (reward - self.estimates[arm]) / self.counts[arm]

    def experiment(self):
        """Run the experiment for ``n_trials`` trials with ``epsilon = 1/t``."""
        logger.info(f"Starting {self!r}")
        for t in range(1, self.n_trials + 1):
            epsilon = 1.0 / t
            if self.rng.random() < epsilon:
                arm = int(self.rng.integers(self.k))          # explore
            else:
                best = np.flatnonzero(self.estimates == self.estimates.max())
                arm = int(self.rng.choice(best))              # exploit (random tie-break)
            reward = self.pull(arm)
            self.update(arm, reward)
            i = t - 1
            self.chosen[i], self.rewards[i] = arm, reward
            self.estimate_history[i] = self.estimates
            self.epsilon_history[i] = epsilon
        self.cumulative_reward = np.cumsum(self.rewards)
        self.cumulative_regret = np.cumsum(self.p.max() - self.p[self.chosen])
        logger.success(f"{self.name} finished")

    def report(self, out_dir=OUTPUT_DIR):
        """Store rewards in a csv file and log the performance.

        Parameters
        ----------
        out_dir : str
            Directory of the csv file ``EpsilonGreedy_rewards.csv``.
        """
        self._save_csv(os.path.join(out_dir, f"{self.name}_rewards.csv"))
        self._log_summary()

#--------------------------------------#


class ThompsonSampling(Bandit):
    """Thompson Sampling for Gaussian rewards with *known* precision.

    Each bandit has a Normal prior on its mean, ``N(mu0, 1/lambda0)``.  With
    known reward precision ``tau`` the posterior after ``n`` observations is
    Normal with precision ``lambda0 + n*tau`` and mean
    ``(lambda0*mu0 + tau*sum(x)) / (lambda0 + n*tau)``.
    """

    name = "ThompsonSampling"

    def __init__(self, p, n_trials=NumberOfTrials, precision=PRECISION,
                 prior_mean=0.0, prior_precision=1.0, seed=SEED + 1):
        """Initialize the algorithm.

        Parameters
        ----------
        p : list of float
            True mean reward of every bandit.
        n_trials : int
            Number of trials.
        precision : float
            Known precision (1/variance) of the reward noise.
        prior_mean : float
            Mean of the prior on every bandit's mean.
        prior_precision : float
            Precision of the prior (small value = weak prior).
        seed : int
            Random seed.
        """
        self.p = np.asarray(p, dtype=float)
        self.k = len(self.p)
        self.n_trials = n_trials
        self.tau = precision
        self.prior_mean = prior_mean
        self.prior_precision = prior_precision
        self.rng = np.random.default_rng(seed)
        self.estimates = np.full(self.k, prior_mean, dtype=float)    # posterior means
        self.precisions = np.full(self.k, prior_precision, dtype=float)  # posterior precisions
        self.counts = np.zeros(self.k, dtype=int)
        self._sums = np.zeros(self.k)
        self.chosen = np.zeros(n_trials, dtype=int)
        self.rewards = np.zeros(n_trials)
        self.estimate_history = np.zeros((n_trials, self.k))

    def __repr__(self):
        return (f"ThompsonSampling(p={self.p.tolist()}, n_trials={self.n_trials}, "
                f"known precision={self.tau}, prior=N({self.prior_mean}, 1/{self.prior_precision}))")

    def pull(self, arm):
        """Pull a bandit and observe a noisy reward.

        Parameters
        ----------
        arm : int
            Index of the bandit.

        Returns
        -------
        float
            Reward drawn from ``N(p[arm], 1/tau)``.
        """
        return self.p[arm] + self.rng.standard_normal() / np.sqrt(self.tau)

    def update(self, arm, reward):
        """Bayesian update of the posterior of the pulled bandit.

        Parameters
        ----------
        arm : int
            Index of the pulled bandit.
        reward : float
            Observed reward.
        """
        self.counts[arm] += 1
        self._sums[arm] += reward
        self.precisions[arm] = self.prior_precision + self.counts[arm] * self.tau
        self.estimates[arm] = ((self.prior_precision * self.prior_mean + self.tau * self._sums[arm])
                               / self.precisions[arm])

    def experiment(self):
        """Run the experiment: sample from each posterior, pull the argmax."""
        logger.info(f"Starting {self!r}")
        for t in range(self.n_trials):
            samples = self.rng.normal(self.estimates, 1.0 / np.sqrt(self.precisions))
            arm = int(np.argmax(samples))
            reward = self.pull(arm)
            self.update(arm, reward)
            self.chosen[t], self.rewards[t] = arm, reward
            self.estimate_history[t] = self.estimates
        self.cumulative_reward = np.cumsum(self.rewards)
        self.cumulative_regret = np.cumsum(self.p.max() - self.p[self.chosen])
        logger.success(f"{self.name} finished")

    def report(self, out_dir=OUTPUT_DIR):
        """Store rewards in a csv file and log the performance.

        Parameters
        ----------
        out_dir : str
            Directory of the csv file ``ThompsonSampling_rewards.csv``.
        """
        self._save_csv(os.path.join(out_dir, f"{self.name}_rewards.csv"))
        self._log_summary()




def comparison(out_dir=OUTPUT_DIR):
    """Run both algorithms and compare them visually and numerically.

    Produces ``plot1_*.png`` (learning process), ``plot2_comparison.png``
    (cumulative reward / regret), the combined ``rewards.csv``
    (``Bandit, Reward, Algorithm``) and a logged summary table.

    Parameters
    ----------
    out_dir : str
        Directory for all outputs.

    Returns
    -------
    tuple
        The finished ``(EpsilonGreedy, ThompsonSampling)`` objects.
    """
    os.makedirs(out_dir, exist_ok=True)
    eg = EpsilonGreedy(Bandit_Reward)
    ts = ThompsonSampling(Bandit_Reward)
    for algo in (eg, ts):
        algo.experiment()
        algo.report(out_dir)

    viz = Visualization()
    viz.plot1([eg, ts], out_dir)
    viz.plot2(eg, ts, out_dir)

    # combined csv: {Bandit, Reward, Algorithm}
    path = os.path.join(out_dir, "rewards.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Bandit", "Reward", "Algorithm"])
        for algo in (eg, ts):
            for arm, reward in zip(algo.chosen, algo.rewards):
                writer.writerow([int(arm), float(reward), algo.name])
    logger.info(f"Saved {path}")

    # numeric comparison
    logger.info("=" * 60)
    logger.info(f"{'Algorithm':<18}{'CumReward':>12}{'AvgReward':>12}{'CumRegret':>12}")
    for algo in (eg, ts):
        logger.info(f"{algo.name:<18}{algo.cumulative_reward[-1]:>12.1f}"
                    f"{algo.rewards.mean():>12.4f}{algo.cumulative_regret[-1]:>12.1f}")
    better = ts if ts.cumulative_regret[-1] < eg.cumulative_regret[-1] else eg
    logger.info(f"Lower cumulative regret: {better.name}")
    return eg, ts


if __name__=='__main__':

    logger.info("Starting the A/B testing experiment: Epsilon-Greedy vs Thompson Sampling")
    comparison()
    logger.success("All experiments finished without errors")
