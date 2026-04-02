"""
utils.py
--------
Shared utilities for training, evaluation, and plotting.

Contains:
  - MetricsLogger  : records per-episode metrics during training
  - plot_training_curves : generates and saves matplotlib figures
  - evaluate_agent  : runs N evaluation episodes and returns summary stats
  - save_hyperparameter_table : saves CSV of hyperparameter sweep results
"""

import os
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend suitable for headless servers
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch


# ------------------------------------------------------------------
# MetricsLogger
# ------------------------------------------------------------------
class MetricsLogger:
    """
    Lightweight episodic metrics tracker compatible with SB3 callbacks.

    Attributes
    ----------
    episode_rewards   : list of float - total reward per episode
    episode_lengths   : list of int   - steps per episode
    adherence_rates   : list of float - appointment adherence rate per episode
    risk_scores       : list of float - final risk score per episode
    dropout_flags     : list of bool  - whether episode ended in dropout
    """

    def __init__(self):
        self.episode_rewards  = []
        self.episode_lengths  = []
        self.adherence_rates  = []
        self.risk_scores      = []
        self.dropout_flags    = []

    def record(self, total_reward, length, info):
        self.episode_rewards.append(total_reward)
        self.episode_lengths.append(length)
        self.adherence_rates.append(info.get("adherence_rate", 0.0))
        self.risk_scores.append(info.get("risk_score", 1.0))
        reason = info.get("term_reason", None)
        self.dropout_flags.append(reason is not None and "dropout" in reason)

    def summary(self):
        """Return dict of mean metrics over all recorded episodes."""
        if not self.episode_rewards:
            return {}
        return {
            "mean_reward":    float(np.mean(self.episode_rewards)),
            "std_reward":     float(np.std(self.episode_rewards)),
            "mean_adherence": float(np.mean(self.adherence_rates)),
            "mean_risk":      float(np.mean(self.risk_scores)),
            "dropout_rate":   float(np.mean(self.dropout_flags)),
            "n_episodes":     len(self.episode_rewards),
        }

    def save_json(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {
            "episode_rewards":  self.episode_rewards,
            "episode_lengths":  self.episode_lengths,
            "adherence_rates":  self.adherence_rates,
            "risk_scores":      self.risk_scores,
            "dropout_flags":    [int(x) for x in self.dropout_flags],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load_json(cls, path):
        with open(path) as f:
            data = json.load(f)
        logger = cls()
        logger.episode_rewards  = data["episode_rewards"]
        logger.episode_lengths  = data["episode_lengths"]
        logger.adherence_rates  = data["adherence_rates"]
        logger.risk_scores      = data["risk_scores"]
        logger.dropout_flags    = [bool(x) for x in data["dropout_flags"]]
        return logger


# ------------------------------------------------------------------
# SB3 callback for logging
# ------------------------------------------------------------------
try:
    from stable_baselines3.common.callbacks import BaseCallback

    class EpisodeLoggerCallback(BaseCallback):
        """
        SB3 callback that records per-episode metrics into a MetricsLogger.
        Works with vectorised environments (VecEnv).
        """

        def __init__(self, logger: MetricsLogger, verbose=0):
            super().__init__(verbose)
            self._ep_logger = logger
            self._ep_reward = None
            self._ep_length = None

        def _on_training_start(self):
            n = self.training_env.num_envs
            self._ep_reward = np.zeros(n)
            self._ep_length = np.zeros(n, dtype=int)

        def _on_step(self) -> bool:
            rewards   = self.locals["rewards"]
            dones     = self.locals["dones"]
            infos     = self.locals["infos"]

            self._ep_reward += rewards
            self._ep_length += 1

            for i, done in enumerate(dones):
                if done:
                    info = infos[i]
                    # SB3 wraps terminal info inside "terminal_observation"
                    # but episode stats are in the top-level info dict
                    self._ep_logger.record(
                        total_reward=float(self._ep_reward[i]),
                        length=int(self._ep_length[i]),
                        info=info,
                    )
                    self._ep_reward[i] = 0.0
                    self._ep_length[i] = 0
            return True

except ImportError:
    # SB3 not available; callback won't be used
    EpisodeLoggerCallback = None


# ------------------------------------------------------------------
# Evaluate agent
# ------------------------------------------------------------------
def evaluate_agent(model, env_fn, n_episodes=20, deterministic=True):
    """
    Run `n_episodes` evaluation episodes with the given SB3 model.

    Parameters
    ----------
    model    : SB3 policy (must implement .predict())
    env_fn   : callable that returns a fresh PrenatalCareEnv instance
    n_episodes : int
    deterministic : bool

    Returns
    -------
    dict with mean/std metrics
    """
    logger = MetricsLogger()
    for _ in range(n_episodes):
        env = env_fn()
        obs, info = env.reset()
        done = False
        total_reward = 0.0
        steps = 0
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(int(action))
            total_reward += reward
            steps += 1
            done = terminated or truncated
        logger.record(total_reward, steps, info)
    return logger.summary()


# ------------------------------------------------------------------
# Plotting
# ------------------------------------------------------------------
def smooth(values, window=10):
    """Moving-average smoothing for reward curves."""
    if len(values) < window:
        return np.array(values, dtype=float)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_training_curves(loggers: dict, output_dir: str, prefix: str = ""):
    """
    Generate and save training curve figures.

    Parameters
    ----------
    loggers    : dict {algorithm_name: MetricsLogger}
    output_dir : str - directory to save figures
    prefix     : str - filename prefix
    """
    os.makedirs(output_dir, exist_ok=True)
    algorithms = list(loggers.keys())
    n_alg = len(algorithms)

    # --- Figure 1: Cumulative reward curves (subplots per algorithm) ---
    fig, axes = plt.subplots(1, n_alg, figsize=(5 * n_alg, 4), sharey=False)
    if n_alg == 1:
        axes = [axes]
    for ax, alg in zip(axes, algorithms):
        rewards = loggers[alg].episode_rewards
        if not rewards:
            continue
        smoothed = smooth(rewards)
        ax.plot(rewards, alpha=0.3, color="steelblue", label="raw")
        ax.plot(range(len(rewards) - len(smoothed), len(rewards)),
                smoothed, color="steelblue", linewidth=2, label="smoothed")
        ax.set_title(alg, fontsize=12)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Total Reward")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Episode Reward Curves", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, f"{prefix}reward_curves.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")

    # --- Figure 2: Adherence rates per algorithm ---
    fig, ax = plt.subplots(figsize=(8, 4))
    for alg in algorithms:
        rates = loggers[alg].adherence_rates
        if not rates:
            continue
        sm = smooth(rates)
        ax.plot(range(len(rates) - len(sm), len(rates)),
                sm, linewidth=2, label=alg)
    ax.set_title("Appointment Adherence Rate Over Training", fontsize=13)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Adherence Rate")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, f"{prefix}adherence_curves.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")

    # --- Figure 3: Risk score trajectories ---
    fig, ax = plt.subplots(figsize=(8, 4))
    for alg in algorithms:
        risks = loggers[alg].risk_scores
        if not risks:
            continue
        sm = smooth(risks)
        ax.plot(range(len(risks) - len(sm), len(risks)),
                sm, linewidth=2, label=alg)
    ax.set_title("Final Risk Score Trend Over Training", fontsize=13)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Final Risk Score")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, f"{prefix}risk_curves.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")

    # --- Figure 4: Dropout rates ---
    fig, ax = plt.subplots(figsize=(8, 4))
    for alg in algorithms:
        dropouts = loggers[alg].dropout_flags
        if not dropouts:
            continue
        # Rolling dropout rate
        window = 20
        rolling = [
            np.mean(dropouts[max(0, i - window): i + 1])
            for i in range(len(dropouts))
        ]
        ax.plot(rolling, linewidth=2, label=alg)
    ax.set_title("Rolling Dropout Rate Over Training", fontsize=13)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Dropout Rate (rolling 20)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, f"{prefix}dropout_curves.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_algorithm_comparison(results: dict, output_dir: str):
    """
    Bar chart comparing final mean reward and adherence across algorithms.

    Parameters
    ----------
    results : dict {alg_name: {mean_reward, mean_adherence, mean_risk, ...}}
    output_dir : str
    """
    os.makedirs(output_dir, exist_ok=True)
    algs    = list(results.keys())
    rewards = [results[a].get("mean_reward", 0) for a in algs]
    adh     = [results[a].get("mean_adherence", 0) for a in algs]
    risk    = [results[a].get("mean_risk", 0) for a in algs]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    colors = ["#3FB950", "#58A6FF", "#D29922", "#F85149"]

    def bar_plot(ax, values, title, ylabel, colors):
        bars = ax.bar(algs, values, color=colors[:len(algs)], edgecolor="white", linewidth=0.8)
        ax.set_title(title, fontsize=12)
        ax.set_ylabel(ylabel)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01 * max(values + [0.001]),
                    f"{val:.3f}", ha="center", va="bottom", fontsize=10)
        ax.grid(axis="y", alpha=0.3)

    bar_plot(axes[0], rewards, "Mean Episode Reward",    "Reward",    colors)
    bar_plot(axes[1], adh,     "Mean Adherence Rate",    "Rate",      colors)
    bar_plot(axes[2], risk,    "Mean Final Risk Score",  "Risk Score",colors)

    fig.suptitle("Algorithm Comparison - Evaluation", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, "algorithm_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_random_policy_stats(metrics: dict, output_dir: str):
    """
    Plot metrics from a random policy demonstration.

    Parameters
    ----------
    metrics : dict with keys 'rewards', 'risk_scores', 'engagement',
              'attendance', 'actions'
    output_dir : str
    """
    os.makedirs(output_dir, exist_ok=True)
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    # --- Rewards ---
    ax1 = fig.add_subplot(gs[0, 0])
    rewards = metrics.get("rewards", [])
    ax1.plot(rewards, color="#3FB950", linewidth=1.5)
    cum = np.cumsum(rewards)
    ax1.plot(cum, color="#58A6FF", linewidth=1.5, linestyle="--", label="cumulative")
    ax1.set_title("Rewards (Random Policy)", fontsize=11)
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Reward")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    # --- Risk score ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(metrics.get("risk_scores", []), color="#F85149", linewidth=1.5)
    ax2.set_title("Risk Score Trajectory", fontsize=11)
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Risk Score")
    ax2.grid(alpha=0.3)

    # --- Engagement ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(metrics.get("engagement", []), color="#D29922", linewidth=1.5)
    ax3.set_title("Engagement Level", fontsize=11)
    ax3.set_xlabel("Step")
    ax3.set_ylabel("Engagement")
    ax3.grid(alpha=0.3)

    # --- Attendance history ---
    ax4 = fig.add_subplot(gs[1, 0])
    att = metrics.get("attendance", [])
    colors_att = ["#3FB950" if a else "#F85149" for a in att]
    ax4.bar(range(len(att)), att, color=colors_att, width=0.8)
    ax4.set_title("Attendance per Opportunity", fontsize=11)
    ax4.set_xlabel("Appointment Slot")
    ax4.set_ylabel("Attended (1=Yes, 0=No)")
    ax4.set_ylim(-0.1, 1.5)
    ax4.grid(axis="y", alpha=0.3)

    # --- Action distribution ---
    ax5 = fig.add_subplot(gs[1, 1])
    from environment.custom_env import ACTION_NAMES
    actions = metrics.get("actions", [])
    counts = [actions.count(i) for i in range(len(ACTION_NAMES))]
    ax5.barh(ACTION_NAMES, counts, color="#BC8CFF")
    ax5.set_title("Action Distribution (Random)", fontsize=11)
    ax5.set_xlabel("Count")
    ax5.grid(axis="x", alpha=0.3)

    # --- Cumulative reward ---
    ax6 = fig.add_subplot(gs[1, 2])
    if rewards:
        cum = np.cumsum(rewards)
        color = "#3FB950" if cum[-1] >= 0 else "#F85149"
        ax6.plot(cum, color=color, linewidth=2)
        ax6.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax6.set_title("Cumulative Reward", fontsize=11)
    ax6.set_xlabel("Step")
    ax6.set_ylabel("Cumulative Reward")
    ax6.grid(alpha=0.3)

    fig.suptitle("Random Policy Demonstration - Prenatal Care Environment",
                 fontsize=13, fontweight="bold")

    path = os.path.join(output_dir, "random_policy_demo.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# ------------------------------------------------------------------
# Hyperparameter table
# ------------------------------------------------------------------
def save_hyperparameter_table(rows: list, path: str):
    """
    Save hyperparameter sweep results to CSV.

    Parameters
    ----------
    rows : list of dicts, each row is one experiment
    path : str - output CSV file path
    """
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved hyperparameter table: {path}")


# ------------------------------------------------------------------
# Additional analysis plots (objective, entropy, convergence, generalisation)
# ------------------------------------------------------------------
def plot_dqn_objective_curve(model, env_fn, n_steps: int = 5000, save_path: str = "plots/dqn_loss.png"):
    """
    Approximate DQN TD loss curve using the trained model on fresh rollouts.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.policy.set_training_mode(False)
    q_net = model.q_net
    q_tgt = model.q_net_target

    env = env_fn()
    obs, _ = env.reset()
    losses = []

    for _ in range(n_steps):
        act, _ = model.predict(obs, deterministic=True)
        next_obs, reward, terminated, truncated, _ = env.step(int(act))
        done = terminated or truncated

        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        next_obs_t = torch.as_tensor(next_obs, dtype=torch.float32).unsqueeze(0)
        act_t = torch.as_tensor([int(act)], dtype=torch.int64)
        rew_t = torch.as_tensor([reward], dtype=torch.float32)
        done_t = torch.as_tensor([float(done)], dtype=torch.float32)

        with torch.no_grad():
            q_vals = q_net(obs_t)
            q_val = q_vals.gather(1, act_t.view(-1, 1)).squeeze(1)
            q_next = q_tgt(next_obs_t).max(dim=1).values
            target = rew_t + (1.0 - done_t) * model.gamma * q_next
        td_loss = (q_val - target).pow(2).mean().item()
        losses.append(td_loss)

        obs = next_obs
        if done:
            obs, _ = env.reset()

    env.close()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(losses, color="#3FB950", linewidth=1.5, alpha=0.8, label="TD loss")
    ax.set_title("DQN Objective (TD Loss)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("TD Loss")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_policy_entropy(models: dict, env_fn, n_steps: int = 4000, save_path: str = "plots/policy_entropy.png"):
    """
    Plot policy entropy over rollout steps for policy-gradient models.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))

    for name, model in models.items():
        env = env_fn()
        obs, _ = env.reset()
        entropies = []

        for _ in range(n_steps):
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            dist = model.policy.get_distribution(obs_t)
            entropy = dist.distribution.entropy().mean().item()
            entropies.append(entropy)
            act, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(int(act))
            if terminated or truncated:
                obs, _ = env.reset()

        env.close()
        ax.plot(entropies, linewidth=1.5, label=name)

    ax.set_title("Policy Entropy Over Time", fontsize=13, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("Entropy")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_convergence_from_metrics(results_dir: str, threshold: float = 85.0,
                                  save_path: str = "plots/convergence.png"):
    """
    Plot episodes-to-convergence for each algorithm based on metrics JSON files.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    algo_prefixes = {
        "DQN": "dqn",
        "REINFORCE": "reinforce",
        "PPO": "ppo",
        "A2C": "a2c",
    }
    convergence = {}

    for name, prefix in algo_prefixes.items():
        episodes_to_converge = []
        for run_id in range(1, 11):
            path = os.path.join(results_dir, f"{prefix}_run{run_id}_metrics.json")
            if not os.path.exists(path):
                continue
            logger = MetricsLogger.load_json(path)
            ep_idx = None
            for i, r in enumerate(logger.episode_rewards):
                if r >= threshold:
                    ep_idx = i + 1
                    break
            episodes_to_converge.append(ep_idx if ep_idx is not None else len(logger.episode_rewards))
        if episodes_to_converge:
            convergence[name] = episodes_to_converge

    if not convergence:
        print("No metrics found for convergence plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 4))
    for name, vals in convergence.items():
        ax.plot(vals, marker="o", linewidth=2, label=name)
    ax.set_title(f"Convergence Episodes (reward ≥ {threshold})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Run Index")
    ax.set_ylabel("Episodes to Converge")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_generalisation(models: dict, env_class, seeds: list, save_path: str = "plots/generalisation.png"):
    """
    Evaluate models on unseen seeds and plot mean reward with error bars.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    results = {}

    for name, model in models.items():
        rewards = []
        for seed in seeds:
            env = env_class(seed=seed)
            obs, _ = env.reset()
            done = False
            total_reward = 0.0
            while not done:
                act, _ = model.predict(obs, deterministic=True)
                obs, r, terminated, truncated, _ = env.step(int(act))
                total_reward += r
                done = terminated or truncated
            rewards.append(total_reward)
            env.close()
        results[name] = rewards

    fig, ax = plt.subplots(figsize=(8, 4))
    algos = list(results.keys())
    means = [np.mean(results[a]) for a in algos]
    stds = [np.std(results[a]) for a in algos]
    ax.bar(algos, means, yerr=stds, color="#3FB950", alpha=0.8, capsize=5)
    ax.set_title("Generalisation Test (Unseen Seeds)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Mean Episode Reward")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_agent_diagram(save_path: str = "plots/agent_diagram.png"):
    """Create a simple agent-environment loop diagram."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")

    # Boxes
    boxes = {
        "Agent": (0.1, 0.4, 0.25, 0.2),
        "Environment": (0.65, 0.4, 0.25, 0.2),
        "State": (0.4, 0.65, 0.2, 0.15),
        "Reward": (0.4, 0.15, 0.2, 0.15),
    }
    for label, (x, y, w, h) in boxes.items():
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, linewidth=2))
        ax.text(x + w/2, y + h/2, label, ha="center", va="center", fontsize=12)

    # Arrows
    ax.annotate("", xy=(0.35, 0.5), xytext=(0.65, 0.5), arrowprops=dict(arrowstyle="->", lw=2))
    ax.text(0.5, 0.53, "Action", ha="center", fontsize=10)
    ax.annotate("", xy=(0.65, 0.6), xytext=(0.5, 0.65), arrowprops=dict(arrowstyle="->", lw=2))
    ax.annotate("", xy=(0.5, 0.35), xytext=(0.65, 0.4), arrowprops=dict(arrowstyle="->", lw=2))
    ax.text(0.52, 0.28, "Reward", ha="center", fontsize=10)
    ax.annotate("", xy=(0.35, 0.5), xytext=(0.4, 0.65), arrowprops=dict(arrowstyle="->", lw=2))
    ax.text(0.38, 0.62, "State", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")
