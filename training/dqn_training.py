"""
dqn_training.py
---------------
DQN (Deep Q-Network) training for the Prenatal Care Adherence environment.

Implements 10 hyperparameter runs as required by the assignment rubric.
Each run varies: learning_rate, gamma, batch_size, buffer_size,
exploration_fraction, and target_update_interval.

Usage (from project root):
    python training/dqn_training.py

Or via main.py:
    python main.py train --algo dqn
"""

import os
import sys
import time
import numpy as np

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from environment.custom_env import PrenatalCareEnv
from utils import (
    MetricsLogger,
    EpisodeLoggerCallback,
    save_hyperparameter_table,
    evaluate_agent,
)


# ------------------------------------------------------------------
# Hyperparameter grid (10 runs)
# ------------------------------------------------------------------
# Each entry is one experiment. Column names become the CSV table headers.
# Varied: learning_rate, gamma, batch_size, buffer_size,
#         exploration_fraction, target_update_interval, net_arch
DQN_HYPERPARAMS = [
    # run 1 - baseline / default-like
    {
        "run_id": 1,
        "learning_rate": 1e-3,
        "gamma": 0.99,
        "batch_size": 64,
        "buffer_size": 50000,
        "exploration_fraction": 0.20,
        "target_update_interval": 500,
        "net_arch": "[64, 64]",
    },
    # run 2 - lower learning rate, more exploration
    {
        "run_id": 2,
        "learning_rate": 5e-4,
        "gamma": 0.99,
        "batch_size": 64,
        "buffer_size": 50000,
        "exploration_fraction": 0.30,
        "target_update_interval": 500,
        "net_arch": "[64, 64]",
    },
    # run 3 - higher learning rate, faster updates
    {
        "run_id": 3,
        "learning_rate": 2e-3,
        "gamma": 0.95,
        "batch_size": 128,
        "buffer_size": 100000,
        "exploration_fraction": 0.15,
        "target_update_interval": 250,
        "net_arch": "[128, 128]",
    },
    # run 4 - large batch, large buffer
    {
        "run_id": 4,
        "learning_rate": 1e-3,
        "gamma": 0.99,
        "batch_size": 256,
        "buffer_size": 200000,
        "exploration_fraction": 0.20,
        "target_update_interval": 1000,
        "net_arch": "[128, 128]",
    },
    # run 5 - low gamma (myopic agent)
    {
        "run_id": 5,
        "learning_rate": 1e-3,
        "gamma": 0.85,
        "batch_size": 64,
        "buffer_size": 50000,
        "exploration_fraction": 0.25,
        "target_update_interval": 500,
        "net_arch": "[64, 64]",
    },
    # run 6 - very high gamma (long-horizon)
    {
        "run_id": 6,
        "learning_rate": 5e-4,
        "gamma": 0.999,
        "batch_size": 64,
        "buffer_size": 50000,
        "exploration_fraction": 0.30,
        "target_update_interval": 500,
        "net_arch": "[64, 64]",
    },
    # run 7 - deeper network
    {
        "run_id": 7,
        "learning_rate": 1e-3,
        "gamma": 0.99,
        "batch_size": 128,
        "buffer_size": 100000,
        "exploration_fraction": 0.20,
        "target_update_interval": 500,
        "net_arch": "[256, 256, 128]",
    },
    # run 8 - aggressive exploration, small batch
    {
        "run_id": 8,
        "learning_rate": 1e-3,
        "gamma": 0.97,
        "batch_size": 32,
        "buffer_size": 50000,
        "exploration_fraction": 0.40,
        "target_update_interval": 200,
        "net_arch": "[64, 64]",
    },
    # run 9 - conservative exploration, larger network
    {
        "run_id": 9,
        "learning_rate": 2e-4,
        "gamma": 0.99,
        "batch_size": 256,
        "buffer_size": 150000,
        "exploration_fraction": 0.10,
        "target_update_interval": 750,
        "net_arch": "[128, 64]",
    },
    # run 10 - fast target updates, moderate settings
    {
        "run_id": 10,
        "learning_rate": 1.5e-3,
        "gamma": 0.98,
        "batch_size": 64,
        "buffer_size": 50000,
        "exploration_fraction": 0.20,
        "target_update_interval": 100,
        "net_arch": "[64, 64]",
    },
]

TOTAL_TIMESTEPS = 100_000   # per run; increase for better convergence
MODEL_DIR       = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "dqn")
RESULTS_DIR     = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def parse_net_arch(net_arch_str):
    """Parse '[64, 64]' string to list of ints."""
    return [int(x.strip()) for x in net_arch_str.strip("[]").split(",")]


def train_dqn(run_id=None, total_timesteps=TOTAL_TIMESTEPS, verbose=1):
    """
    Train DQN on the PrenatalCareEnv.

    Parameters
    ----------
    run_id : int or None
        If None, runs all 10 hyperparameter combinations.
        If int, runs only that specific run_id (1-based).
    total_timesteps : int
    verbose : int

    Returns
    -------
    best_model_path : str - path to the best saved model
    results : list of dicts - hyperparameter + performance for each run
    """
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    runs_to_execute = (
        [hp for hp in DQN_HYPERPARAMS if hp["run_id"] == run_id]
        if run_id is not None
        else DQN_HYPERPARAMS
    )

    results = []
    best_mean_reward = -np.inf
    best_model_path  = None

    for hp in runs_to_execute:
        rid = hp["run_id"]
        print(f"\n[DQN] Starting run {rid}/{len(DQN_HYPERPARAMS)} ...")
        print(f"      Hyperparams: {hp}")
        t0 = time.time()

        # Build env
        env = make_vec_env(
            lambda: Monitor(PrenatalCareEnv()),
            n_envs=1,
        )

        # Build net_arch
        net_arch = parse_net_arch(hp["net_arch"])
        policy_kwargs = dict(net_arch=net_arch)

        # Instantiate model
        model = DQN(
            policy="MlpPolicy",
            env=env,
            learning_rate=hp["learning_rate"],
            gamma=hp["gamma"],
            batch_size=hp["batch_size"],
            buffer_size=hp["buffer_size"],
            exploration_fraction=hp["exploration_fraction"],
            target_update_interval=hp["target_update_interval"],
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            seed=42 + rid,
        )

        # Logger callback
        ep_logger = MetricsLogger()
        if EpisodeLoggerCallback is not None:
            callback = EpisodeLoggerCallback(ep_logger)
        else:
            callback = None

        # Train
        model.learn(total_timesteps=total_timesteps, callback=callback)
        elapsed = time.time() - t0

        # Save model
        model_path = os.path.join(MODEL_DIR, f"dqn_run{rid}")
        model.save(model_path)

        # Evaluate
        eval_results = evaluate_agent(
            model,
            env_fn=lambda: PrenatalCareEnv(),
            n_episodes=20,
            deterministic=True,
        )

        mean_reward = eval_results.get("mean_reward", 0.0)
        if mean_reward > best_mean_reward:
            best_mean_reward = mean_reward
            best_model_path  = model_path
            best_path = os.path.join(MODEL_DIR, "dqn_best")
            model.save(best_path)
            print(f"      New best DQN model (run {rid}): mean_reward={mean_reward:.3f}")

        # Save episode logger
        ep_logger.save_json(os.path.join(RESULTS_DIR, f"dqn_run{rid}_metrics.json"))

        # Collect results row
        row = dict(hp)
        row.update({
            "mean_reward":    round(mean_reward, 4),
            "std_reward":     round(eval_results.get("std_reward", 0.0), 4),
            "mean_adherence": round(eval_results.get("mean_adherence", 0.0), 4),
            "mean_risk":      round(eval_results.get("mean_risk", 0.0), 4),
            "dropout_rate":   round(eval_results.get("dropout_rate", 0.0), 4),
            "train_time_s":   round(elapsed, 1),
        })
        results.append(row)

        print(f"      Run {rid} complete | mean_reward={mean_reward:.3f} | "
              f"adherence={eval_results.get('mean_adherence', 0):.3f} | "
              f"time={elapsed:.1f}s")
        env.close()

    # Save hyperparameter table
    save_hyperparameter_table(
        results,
        os.path.join(RESULTS_DIR, "dqn_hyperparameter_table.csv"),
    )

    print(f"\n[DQN] Best model saved at: {best_model_path}")
    return best_model_path, results


if __name__ == "__main__":
    train_dqn()
