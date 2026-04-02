import os
import pandas as pd
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
PLOTS_DIR = os.path.join(ROOT, "plots")

TABLES = {
    "dqn": "dqn_hyperparameter_table.csv",
    "reinforce": "reinforce_hyperparameter_table.csv",
    "ppo": "ppo_hyperparameter_table.csv",
    "a2c": "a2c_hyperparameter_table.csv",
}


def render_table(df, title, out_path):
    """Render a pandas DataFrame as a PNG table."""
    # Format floats for readability
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].map(lambda x: f"{x:.4f}")

    n_rows, n_cols = df.shape
    fig_w = max(12, n_cols * 1.1)
    fig_h = max(3, n_rows * 0.35)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.2)

    ax.set_title(title, fontsize=12, pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    for name, filename in TABLES.items():
        path = os.path.join(RESULTS_DIR, filename)
        if not os.path.exists(path):
            print(f"Missing: {path}")
            continue

        df = pd.read_csv(path)
        title = f"{name.upper()} Hyperparameter Runs (10)"
        out_path = os.path.join(PLOTS_DIR, f"{name}_hyperparameter_table.png")
        render_table(df, title, out_path)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
