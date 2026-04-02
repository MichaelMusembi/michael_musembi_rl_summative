"""
main.py
-------
Entry point for the Prenatal Care Adherence RL project.

Available commands
------------------
  train     - Train one or all RL algorithms (DQN, REINFORCE, PPO, A2C)
  play      - Run best-performing model with live Pygame visualisation
  random    - Run random policy demo and save static plots
  evaluate  - Evaluate saved models and print comparison table
  plots     - Generate all training/comparison plots from saved results

Examples
--------
  python main.py train --algo all --timesteps 100000
  python main.py train --algo dqn --timesteps 200000
  python main.py play  --algo ppo
  python main.py random --steps 80
  python main.py evaluate
  python main.py plots
"""

import argparse
import os
import sys
import json
import time
import numpy as np

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from environment.custom_env import PrenatalCareEnv, ACTION_NAMES

MODEL_DIR   = os.path.join(os.path.dirname(__file__), "models")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
PLOTS_DIR   = os.path.join(os.path.dirname(__file__), "plots")


# ------------------------------------------------------------------
# Train command
# ------------------------------------------------------------------
def cmd_train(args):
    """Train one or all RL algorithms."""
    timesteps = args.timesteps
    algo = args.algo.lower()

    if algo in ("dqn", "all"):
        from training.dqn_training import train_dqn
        print("\n--- Training DQN ---")
        train_dqn(total_timesteps=timesteps, verbose=args.verbose)

    if algo in ("reinforce", "all"):
        from training.pg_training import train_reinforce
        print("\n--- Training REINFORCE ---")
        train_reinforce(total_timesteps=timesteps, verbose=args.verbose)

    if algo in ("ppo", "all"):
        from training.pg_training import train_ppo
        print("\n--- Training PPO ---")
        train_ppo(total_timesteps=timesteps, verbose=args.verbose)

    if algo in ("a2c", "all"):
        from training.pg_training import train_a2c
        print("\n--- Training A2C ---")
        train_a2c(total_timesteps=timesteps, verbose=args.verbose)

    print("\nTraining complete. Models saved to models/")


# ------------------------------------------------------------------
# Play command
# ------------------------------------------------------------------
def cmd_play(args):
    """
    Load the best model for the specified algorithm and run it with
    live Pygame visualisation.
    """
    algo = args.algo.lower()

    # Resolve model path
    model_paths = {
        "dqn":      os.path.join(MODEL_DIR, "dqn",          "dqn_best"),
        "reinforce":os.path.join(MODEL_DIR, "pg", "reinforce", "reinforce_best"),
        "ppo":      os.path.join(MODEL_DIR, "pg", "ppo",      "ppo_best"),
        "a2c":      os.path.join(MODEL_DIR, "pg", "a2c",      "a2c_best"),
    }

    if algo not in model_paths:
        print(f"Unknown algorithm: {algo}. Choose from: dqn, reinforce, ppo, a2c")
        return

    model_path = model_paths[algo]
    zip_path   = model_path + ".zip"

    if not os.path.exists(zip_path):
        print(f"Model not found at {zip_path}")
        print("Run 'python main.py train' first.")
        return

    # Load the correct SB3 class
    if algo == "dqn":
        from stable_baselines3 import DQN as SBModel
    else:
        from stable_baselines3 import A2C as SBModel
        if algo == "ppo":
            from stable_baselines3 import PPO as SBModel

    print(f"Loading {algo.upper()} model from {zip_path} ...")
    model = SBModel.load(model_path)

    # Run with visualisation
    env = PrenatalCareEnv(render_mode="human")
    obs, info = env.reset()
    done       = False
    total_rew  = 0.0
    step       = 0

    print(f"\nRunning {algo.upper()} agent in the prenatal care environment ...")
    print("Close the pygame window to stop.\n")

    while not done:
        env.render()
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        total_rew += reward
        step += 1
        done = terminated or truncated

        print(
            f"Step {step:>3} | Action: {ACTION_NAMES[action]:<24} | "
            f"Reward: {reward:>6.2f} | CumRew: {total_rew:>8.2f} | "
            f"Week: {info['gestational_week']:>2}/40 | "
            f"Risk: {info['risk_score']:.3f} | "
            f"Eng: {info['engagement']:.3f} | "
            f"Adherence: {info['adherence_rate']*100:.1f}%"
        )

    env.render()   # final frame
    time.sleep(2)
    env.close()

    print(f"\nEpisode finished | Total reward: {total_rew:.2f} | "
          f"Adherence: {info['adherence_rate']*100:.1f}% | "
          f"Final risk: {info['risk_score']:.3f}")


# ------------------------------------------------------------------
# Random policy demo command
# ------------------------------------------------------------------
def cmd_random(args):
    """
    Run a random policy for `args.steps` steps, log metrics, and save
    static plots. Does NOT use any trained model.
    """
    n_steps = args.steps
    render  = not args.no_render

    env = PrenatalCareEnv(render_mode="human" if render else None)
    obs, info = env.reset()
    done = False
    step = 0

    metrics = {
        "rewards":    [],
        "risk_scores":[],
        "engagement": [],
        "attendance": [],
        "actions":    [],
    }

    print(f"\nRunning random policy for up to {n_steps} steps ...")
    if render:
        print("Close the pygame window to stop early.\n")

    while not done and step < n_steps:
        if render:
            frame = env.render()
            if frame is None and render:
                # Window closed
                break

        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step += 1

        metrics["rewards"].append(reward)
        metrics["risk_scores"].append(info["risk_score"])
        metrics["engagement"].append(info["engagement"])
        metrics["actions"].append(action)
        if len(env.attendance_history) > len(metrics["attendance"]):
            metrics["attendance"] = list(env.attendance_history)

        print(
            f"Step {step:>3} | Action: {ACTION_NAMES[action]:<24} | "
            f"Reward: {reward:>6.2f} | "
            f"Risk: {info['risk_score']:.3f} | "
            f"Eng: {info['engagement']:.3f}"
        )

    if render:
        time.sleep(1)
    env.close()

    # Save plots
    from utils import plot_random_policy_stats
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plot_random_policy_stats(metrics, PLOTS_DIR)

    # Save raw metrics JSON
    metrics_path = os.path.join(RESULTS_DIR, "random_policy_metrics.json")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    def _to_native_list(values):
        return [float(v) if isinstance(v, (np.floating, float)) else int(v) for v in values]

    safe_metrics = {
        "rewards": _to_native_list(metrics.get("rewards", [])),
        "risk_scores": _to_native_list(metrics.get("risk_scores", [])),
        "engagement": _to_native_list(metrics.get("engagement", [])),
        "attendance": _to_native_list(metrics.get("attendance", [])),
        "actions": _to_native_list(metrics.get("actions", [])),
    }
    with open(metrics_path, "w") as f:
        json.dump(safe_metrics, f, indent=2)
    print(f"\nRandom policy metrics saved to: {metrics_path}")


# ------------------------------------------------------------------
# Evaluate command
# ------------------------------------------------------------------
def cmd_evaluate(args):
    """
    Load all saved best models, run evaluation episodes, and print
    a comparison table. Also generates comparison plots.
    """
    from utils import evaluate_agent, plot_algorithm_comparison

    algo_map = {
        "DQN":      ("dqn",  os.path.join(MODEL_DIR, "dqn",            "dqn_best")),
        "REINFORCE":("a2c",  os.path.join(MODEL_DIR, "pg", "reinforce", "reinforce_best")),
        "PPO":      ("ppo",  os.path.join(MODEL_DIR, "pg", "ppo",       "ppo_best")),
        "A2C":      ("a2c",  os.path.join(MODEL_DIR, "pg", "a2c",       "a2c_best")),
    }

    comparison = {}
    for algo_label, (sb3_type, path) in algo_map.items():
        zip_path = path + ".zip"
        if not os.path.exists(zip_path):
            print(f"Skipping {algo_label}: model not found at {zip_path}")
            continue

        if sb3_type == "dqn":
            from stable_baselines3 import DQN as SBModel
        elif sb3_type == "ppo":
            from stable_baselines3 import PPO as SBModel
        else:
            from stable_baselines3 import A2C as SBModel

        model = SBModel.load(path)
        results = evaluate_agent(model, env_fn=lambda: PrenatalCareEnv(),
                                 n_episodes=args.n_episodes, deterministic=True)
        comparison[algo_label] = results
        print(f"\n{algo_label}:")
        for k, v in results.items():
            print(f"  {k:<20}: {v:.4f}")

    if comparison:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        plot_algorithm_comparison(comparison, PLOTS_DIR)
        print(f"\nComparison plot saved to: {PLOTS_DIR}/algorithm_comparison.png")


# ------------------------------------------------------------------
# Plots command
# ------------------------------------------------------------------
def cmd_plots(args):
    """
    Load all saved training metrics from results/ and regenerate all
    training curve plots.
    """
    from utils import (
        MetricsLogger, plot_training_curves, plot_dqn_objective_curve,
        plot_policy_entropy, plot_convergence_from_metrics,
        plot_generalisation, plot_agent_diagram,
    )
    from stable_baselines3 import DQN, PPO, A2C

    # Load available loggers
    loggers = {}
    algo_prefixes = {
        "DQN":       "dqn",
        "REINFORCE": "reinforce",
        "PPO":       "ppo",
        "A2C":       "a2c",
    }

    for label, prefix in algo_prefixes.items():
        # Try to concatenate all run metrics
        combined = MetricsLogger()
        for run_id in range(1, 11):
            path = os.path.join(RESULTS_DIR, f"{prefix}_run{run_id}_metrics.json")
            if os.path.exists(path):
                rl = MetricsLogger.load_json(path)
                combined.episode_rewards  += rl.episode_rewards
                combined.episode_lengths  += rl.episode_lengths
                combined.adherence_rates  += rl.adherence_rates
                combined.risk_scores      += rl.risk_scores
                combined.dropout_flags    += rl.dropout_flags

        if combined.episode_rewards:
            loggers[label] = combined

    if not loggers:
        print("No training metrics found in results/. Run training first.")
        return

    os.makedirs(PLOTS_DIR, exist_ok=True)
    plot_training_curves(loggers, PLOTS_DIR)

    # DQN objective curve
    dqn_path = os.path.join(MODEL_DIR, "dqn", "dqn_best.zip")
    if os.path.exists(dqn_path):
        dqn_model = DQN.load(dqn_path)
        plot_dqn_objective_curve(dqn_model, lambda: PrenatalCareEnv(seed=123),
                                 save_path=os.path.join(PLOTS_DIR, "dqn_loss.png"))

    # Policy entropy (PPO, A2C, REINFORCE)
    pg_models = {}
    ppo_path = os.path.join(MODEL_DIR, "pg", "ppo", "ppo_best.zip")
    a2c_path = os.path.join(MODEL_DIR, "pg", "a2c", "a2c_best.zip")
    reinforce_path = os.path.join(MODEL_DIR, "pg", "reinforce", "reinforce_best.zip")
    if os.path.exists(ppo_path):
        pg_models["PPO"] = PPO.load(ppo_path)
    if os.path.exists(a2c_path):
        pg_models["A2C"] = A2C.load(a2c_path)
    if os.path.exists(reinforce_path):
        pg_models["REINFORCE"] = A2C.load(reinforce_path)
    if pg_models:
        plot_policy_entropy(pg_models, lambda: PrenatalCareEnv(seed=456),
                            save_path=os.path.join(PLOTS_DIR, "policy_entropy.png"))

    # Convergence plot from metrics
    plot_convergence_from_metrics(RESULTS_DIR, threshold=85.0,
                                  save_path=os.path.join(PLOTS_DIR, "convergence.png"))

    # Generalisation test on unseen seeds
    gen_models = {}
    if os.path.exists(dqn_path):
        gen_models["DQN"] = DQN.load(dqn_path)
    if os.path.exists(ppo_path):
        gen_models["PPO"] = PPO.load(ppo_path)
    if os.path.exists(a2c_path):
        gen_models["A2C"] = A2C.load(a2c_path)
    if os.path.exists(reinforce_path):
        gen_models["REINFORCE"] = A2C.load(reinforce_path)
    if gen_models:
        plot_generalisation(gen_models, PrenatalCareEnv,
                            seeds=[1001, 2002, 3003, 4004, 5005],
                            save_path=os.path.join(PLOTS_DIR, "generalisation.png"))

    # Agent diagram
    plot_agent_diagram(save_path=os.path.join(PLOTS_DIR, "agent_diagram.png"))

    print(f"\nAll plots saved to: {PLOTS_DIR}/")


# ------------------------------------------------------------------
# CLI parser
# ------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(
        description="Prenatal Care Adherence - RL Training and Evaluation",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command")

    # train
    p_train = sub.add_parser("train", help="Train RL agent(s)")
    p_train.add_argument(
        "--algo", default="all",
        choices=["all", "dqn", "reinforce", "ppo", "a2c"],
        help="Algorithm to train (default: all)"
    )
    p_train.add_argument(
        "--timesteps", type=int, default=100_000,
        help="Total training timesteps per run (default: 100000)"
    )
    p_train.add_argument("--verbose", type=int, default=1)

    # play
    p_play = sub.add_parser("play", help="Run best model with visualisation")
    p_play.add_argument(
        "--algo", default="ppo",
        choices=["dqn", "reinforce", "ppo", "a2c"],
        help="Algorithm to play (default: ppo)"
    )

    # random
    p_rand = sub.add_parser("random", help="Random policy demo")
    p_rand.add_argument("--steps", type=int, default=80,
                        help="Number of steps (default: 80)")
    p_rand.add_argument("--no-render", action="store_true",
                        help="Disable pygame window (headless mode)")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate saved models")
    p_eval.add_argument("--n-episodes", type=int, default=50,
                        help="Number of evaluation episodes (default: 50)")

    # plots
    sub.add_parser("plots", help="Regenerate all training plots")

    return parser


if __name__ == "__main__":
    parser = build_parser()
    args   = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    if args.command == "train":
        cmd_train(args)
    elif args.command == "play":
        cmd_play(args)
    elif args.command == "random":
        cmd_random(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    elif args.command == "plots":
        cmd_plots(args)
    else:
        parser.print_help()
