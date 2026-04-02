"""
pg_training.py
--------------
Policy Gradient training for the Prenatal Care Adherence environment.

Implements three algorithms: REINFORCE (via SB3's A2C with n_steps=full episode),
PPO (Proximal Policy Optimization), and A2C (Advantage Actor-Critic).

Each algorithm runs 10 hyperparameter experiments as required by the rubric.

Hyperparameters varied:
  REINFORCE : learning_rate, gamma, n_steps, ent_coef, max_grad_norm
  PPO       : learning_rate, gamma, n_steps, batch_size, ent_coef, clip_range, n_epochs
  A2C       : learning_rate, gamma, n_steps, ent_coef, vf_coef, max_grad_norm

Usage (from project root):
    python training/pg_training.py

Or via main.py:
    python main.py train --algo ppo
    python main.py train --algo a2c
    python main.py train --algo reinforce
"""

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO, A2C
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from environment.custom_env import PrenatalCareEnv, MAX_STEPS
from utils import (
    MetricsLogger,
    EpisodeLoggerCallback,
    save_hyperparameter_table,
    evaluate_agent,
)


TOTAL_TIMESTEPS = 100_000
MODEL_DIR       = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "pg")
RESULTS_DIR     = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

# ------------------------------------------------------------------
# REINFORCE hyperparameter grid (10 runs)
# SB3 does not have a standalone REINFORCE class; we approximate
# REINFORCE using A2C with vf_coef=0 and n_steps equal to episode
# length (Monte Carlo returns), no critic gradient contribution.
# ------------------------------------------------------------------
REINFORCE_HYPERPARAMS = [
    {"run_id": 1,  "learning_rate": 3e-4,  "gamma": 0.99,  "n_steps": MAX_STEPS, "ent_coef": 0.01, "max_grad_norm": 0.5},
    {"run_id": 2,  "learning_rate": 1e-3,  "gamma": 0.99,  "n_steps": MAX_STEPS, "ent_coef": 0.01, "max_grad_norm": 0.5},
    {"run_id": 3,  "learning_rate": 5e-4,  "gamma": 0.97,  "n_steps": MAX_STEPS, "ent_coef": 0.02, "max_grad_norm": 0.5},
    {"run_id": 4,  "learning_rate": 1e-4,  "gamma": 0.99,  "n_steps": MAX_STEPS, "ent_coef": 0.005,"max_grad_norm": 0.5},
    {"run_id": 5,  "learning_rate": 3e-4,  "gamma": 0.95,  "n_steps": MAX_STEPS, "ent_coef": 0.01, "max_grad_norm": 1.0},
    {"run_id": 6,  "learning_rate": 3e-4,  "gamma": 0.99,  "n_steps": MAX_STEPS, "ent_coef": 0.05, "max_grad_norm": 0.5},
    {"run_id": 7,  "learning_rate": 2e-3,  "gamma": 0.99,  "n_steps": MAX_STEPS, "ent_coef": 0.01, "max_grad_norm": 0.3},
    {"run_id": 8,  "learning_rate": 3e-4,  "gamma": 0.999, "n_steps": MAX_STEPS, "ent_coef": 0.01, "max_grad_norm": 0.5},
    {"run_id": 9,  "learning_rate": 5e-4,  "gamma": 0.99,  "n_steps": MAX_STEPS, "ent_coef": 0.00, "max_grad_norm": 0.5},
    {"run_id": 10, "learning_rate": 3e-4,  "gamma": 0.99,  "n_steps": MAX_STEPS, "ent_coef": 0.01, "max_grad_norm": 2.0},
]

# ------------------------------------------------------------------
# PPO hyperparameter grid (10 runs)
# ------------------------------------------------------------------
PPO_HYPERPARAMS = [
    # run 1 - SB3 PPO defaults (close to)
    {"run_id": 1,  "learning_rate": 3e-4,  "gamma": 0.99,  "n_steps": 256, "batch_size": 64,  "ent_coef": 0.01, "clip_range": 0.2, "n_epochs": 10},
    # run 2 - smaller clip range (more conservative updates)
    {"run_id": 2,  "learning_rate": 3e-4,  "gamma": 0.99,  "n_steps": 256, "batch_size": 64,  "ent_coef": 0.01, "clip_range": 0.1, "n_epochs": 10},
    # run 3 - larger clip range (less constrained)
    {"run_id": 3,  "learning_rate": 3e-4,  "gamma": 0.99,  "n_steps": 256, "batch_size": 64,  "ent_coef": 0.01, "clip_range": 0.3, "n_epochs": 10},
    # run 4 - higher entropy (more exploration)
    {"run_id": 4,  "learning_rate": 3e-4,  "gamma": 0.99,  "n_steps": 512, "batch_size": 128, "ent_coef": 0.05, "clip_range": 0.2, "n_epochs": 5},
    # run 5 - more epochs per update
    {"run_id": 5,  "learning_rate": 1e-4,  "gamma": 0.99,  "n_steps": 256, "batch_size": 64,  "ent_coef": 0.01, "clip_range": 0.2, "n_epochs": 20},
    # run 6 - lower gamma
    {"run_id": 6,  "learning_rate": 3e-4,  "gamma": 0.90,  "n_steps": 256, "batch_size": 64,  "ent_coef": 0.01, "clip_range": 0.2, "n_epochs": 10},
    # run 7 - larger rollout buffer
    {"run_id": 7,  "learning_rate": 3e-4,  "gamma": 0.99,  "n_steps": 1024,"batch_size": 256, "ent_coef": 0.01, "clip_range": 0.2, "n_epochs": 5},
    # run 8 - high learning rate
    {"run_id": 8,  "learning_rate": 1e-3,  "gamma": 0.99,  "n_steps": 256, "batch_size": 64,  "ent_coef": 0.01, "clip_range": 0.2, "n_epochs": 10},
    # run 9 - zero entropy (pure exploitation from early on)
    {"run_id": 9,  "learning_rate": 3e-4,  "gamma": 0.99,  "n_steps": 256, "batch_size": 64,  "ent_coef": 0.00, "clip_range": 0.2, "n_epochs": 10},
    # run 10 - very high gamma + high entropy
    {"run_id": 10, "learning_rate": 2e-4,  "gamma": 0.999, "n_steps": 512, "batch_size": 128, "ent_coef": 0.03, "clip_range": 0.15,"n_epochs": 8},
]

# ------------------------------------------------------------------
# A2C hyperparameter grid (10 runs)
# ------------------------------------------------------------------
A2C_HYPERPARAMS = [
    # run 1 - SB3 A2C defaults
    {"run_id": 1,  "learning_rate": 7e-4,  "gamma": 0.99,  "n_steps": 5,   "ent_coef": 0.01, "vf_coef": 0.5, "max_grad_norm": 0.5},
    # run 2 - larger rollout
    {"run_id": 2,  "learning_rate": 7e-4,  "gamma": 0.99,  "n_steps": 20,  "ent_coef": 0.01, "vf_coef": 0.5, "max_grad_norm": 0.5},
    # run 3 - higher entropy
    {"run_id": 3,  "learning_rate": 7e-4,  "gamma": 0.99,  "n_steps": 5,   "ent_coef": 0.05, "vf_coef": 0.5, "max_grad_norm": 0.5},
    # run 4 - lower value function coefficient
    {"run_id": 4,  "learning_rate": 7e-4,  "gamma": 0.99,  "n_steps": 5,   "ent_coef": 0.01, "vf_coef": 0.2, "max_grad_norm": 0.5},
    # run 5 - higher value function coefficient
    {"run_id": 5,  "learning_rate": 7e-4,  "gamma": 0.99,  "n_steps": 5,   "ent_coef": 0.01, "vf_coef": 1.0, "max_grad_norm": 0.5},
    # run 6 - lower learning rate
    {"run_id": 6,  "learning_rate": 1e-4,  "gamma": 0.99,  "n_steps": 10,  "ent_coef": 0.01, "vf_coef": 0.5, "max_grad_norm": 0.5},
    # run 7 - higher learning rate + large grad clip
    {"run_id": 7,  "learning_rate": 2e-3,  "gamma": 0.99,  "n_steps": 5,   "ent_coef": 0.01, "vf_coef": 0.5, "max_grad_norm": 2.0},
    # run 8 - lower gamma
    {"run_id": 8,  "learning_rate": 7e-4,  "gamma": 0.90,  "n_steps": 5,   "ent_coef": 0.01, "vf_coef": 0.5, "max_grad_norm": 0.5},
    # run 9 - zero entropy
    {"run_id": 9,  "learning_rate": 7e-4,  "gamma": 0.99,  "n_steps": 5,   "ent_coef": 0.00, "vf_coef": 0.5, "max_grad_norm": 0.5},
    # run 10 - longer rollout, lower lr
    {"run_id": 10, "learning_rate": 3e-4,  "gamma": 0.995, "n_steps": 40,  "ent_coef": 0.02, "vf_coef": 0.5, "max_grad_norm": 0.5},
]


# ------------------------------------------------------------------
# Generic training function
# ------------------------------------------------------------------
def _train_algorithm(
    algo_name: str,
    hyperparams_grid: list,
    model_subdir: str,
    total_timesteps: int = TOTAL_TIMESTEPS,
    verbose: int = 1,
    run_id: int = None,
):
    """
    Internal helper that trains a single algorithm across all hyperparameter
    combinations and saves results.

    Parameters
    ----------
    algo_name      : str - 'reinforce', 'ppo', or 'a2c'
    hyperparams_grid : list of dicts
    model_subdir   : str - subdirectory under models/pg/
    total_timesteps : int
    verbose        : int
    run_id         : int or None - if set, only run this specific run_id

    Returns
    -------
    best_model_path : str
    results         : list of dicts
    """
    out_dir = os.path.join(MODEL_DIR, model_subdir)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    runs_to_execute = (
        [hp for hp in hyperparams_grid if hp["run_id"] == run_id]
        if run_id is not None
        else hyperparams_grid
    )

    results = []
    best_mean_reward = -np.inf
    best_model_path  = None

    for hp in runs_to_execute:
        rid = hp["run_id"]
        print(f"\n[{algo_name.upper()}] Starting run {rid}/{len(hyperparams_grid)} ...")
        print(f"      Hyperparams: {hp}")
        t0 = time.time()

        env = make_vec_env(
            lambda: Monitor(PrenatalCareEnv()),
            n_envs=1,
        )

        # --- Build model based on algorithm ---
        if algo_name == "reinforce":
            # Approximate REINFORCE: A2C with vf_coef=0 and full-episode rollout
            model = A2C(
                policy="MlpPolicy",
                env=env,
                learning_rate=hp["learning_rate"],
                gamma=hp["gamma"],
                n_steps=hp["n_steps"],
                ent_coef=hp["ent_coef"],
                vf_coef=0.0,              # no critic - pure policy gradient
                max_grad_norm=hp["max_grad_norm"],
                verbose=verbose,
                seed=42 + rid,
            )

        elif algo_name == "ppo":
            model = PPO(
                policy="MlpPolicy",
                env=env,
                learning_rate=hp["learning_rate"],
                gamma=hp["gamma"],
                n_steps=hp["n_steps"],
                batch_size=hp["batch_size"],
                ent_coef=hp["ent_coef"],
                clip_range=hp["clip_range"],
                n_epochs=hp["n_epochs"],
                verbose=verbose,
                seed=42 + rid,
            )

        elif algo_name == "a2c":
            model = A2C(
                policy="MlpPolicy",
                env=env,
                learning_rate=hp["learning_rate"],
                gamma=hp["gamma"],
                n_steps=hp["n_steps"],
                ent_coef=hp["ent_coef"],
                vf_coef=hp["vf_coef"],
                max_grad_norm=hp["max_grad_norm"],
                verbose=verbose,
                seed=42 + rid,
            )
        else:
            raise ValueError(f"Unknown algorithm: {algo_name}")

        # Logger callback
        ep_logger = MetricsLogger()
        callback = EpisodeLoggerCallback(ep_logger) if EpisodeLoggerCallback else None

        # Train
        model.learn(total_timesteps=total_timesteps, callback=callback)
        elapsed = time.time() - t0

        # Save model
        model_path = os.path.join(out_dir, f"{algo_name}_run{rid}")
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
            best_path = os.path.join(out_dir, f"{algo_name}_best")
            model.save(best_path)
            print(f"      New best {algo_name.upper()} model (run {rid}): "
                  f"mean_reward={mean_reward:.3f}")

        # Save episode logger
        ep_logger.save_json(
            os.path.join(RESULTS_DIR, f"{algo_name}_run{rid}_metrics.json")
        )

        # Build result row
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
        os.path.join(RESULTS_DIR, f"{algo_name}_hyperparameter_table.csv"),
    )

    print(f"\n[{algo_name.upper()}] Best model saved at: {best_model_path}")
    return best_model_path, results


# ------------------------------------------------------------------
# Public training functions
# ------------------------------------------------------------------
def train_reinforce(run_id=None, total_timesteps=TOTAL_TIMESTEPS, verbose=1):
    """Train REINFORCE (Monte Carlo policy gradient via A2C with vf_coef=0)."""
    return _train_algorithm(
        "reinforce", REINFORCE_HYPERPARAMS, "reinforce",
        total_timesteps=total_timesteps, verbose=verbose, run_id=run_id,
    )


def train_ppo(run_id=None, total_timesteps=TOTAL_TIMESTEPS, verbose=1):
    """Train PPO (Proximal Policy Optimization)."""
    return _train_algorithm(
        "ppo", PPO_HYPERPARAMS, "ppo",
        total_timesteps=total_timesteps, verbose=verbose, run_id=run_id,
    )


def train_a2c(run_id=None, total_timesteps=TOTAL_TIMESTEPS, verbose=1):
    """Train A2C (Advantage Actor-Critic)."""
    return _train_algorithm(
        "a2c", A2C_HYPERPARAMS, "a2c",
        total_timesteps=total_timesteps, verbose=verbose, run_id=run_id,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train policy gradient methods")
    parser.add_argument(
        "--algo", choices=["reinforce", "ppo", "a2c", "all"], default="all",
        help="Algorithm to train"
    )
    parser.add_argument(
        "--timesteps", type=int, default=TOTAL_TIMESTEPS,
        help="Total training timesteps per run"
    )
    args = parser.parse_args()

    if args.algo in ("reinforce", "all"):
        train_reinforce(total_timesteps=args.timesteps)
    if args.algo in ("ppo", "all"):
        train_ppo(total_timesteps=args.timesteps)
    if args.algo in ("a2c", "all"):
        train_a2c(total_timesteps=args.timesteps)
