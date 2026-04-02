# Prenatal Care Adherence - Reinforcement Learning Project

## Mission

This project applies reinforcement learning to optimize maternal health interventions.
The agent acts as a digital health coordinator, selecting actions each step to maximize
prenatal appointment adherence and reduce maternal risk across a simulated 40-week
pregnancy journey.

The environment models realistic patient dynamics: engagement decay, access barriers,
symptom severity, reminder fatigue, and clinician escalation effects.

---

## Repository Structure

```
mamacare_michael_rl_summative/
├── environment/
│   ├── custom_env.py        # Custom Gymnasium environment (PrenatalCareEnv)
│   ├── rendering.py         # Pygame dashboard visualisation
│   └── __init__.py
├── training/
│   ├── dqn_training.py      # DQN: 10 hyperparameter runs
│   ├── pg_training.py       # REINFORCE, PPO, A2C: 10 runs each
│   └── __init__.py
├── models/
│   ├── dqn/                 # Saved DQN models (.zip)
│   └── pg/
│       ├── reinforce/       # Saved REINFORCE models
│       ├── ppo/             # Saved PPO models
│       └── a2c/             # Saved A2C models
├── plots/                   # Generated training and comparison plots
├── results/                 # Episode metrics JSON and hyperparameter CSV tables
├── main.py                  # CLI entry point
├── utils.py                 # Shared utilities: logging, plotting, evaluation
├── requirements.txt
└── README.md
```

---

## Environment Overview

### Domain

Prenatal care adherence in a resource-constrained setting. Each episode simulates one
pregnancy from the current gestational week to week 40. The agent selects interventions
at each step (2 steps per gestational week, 80 max steps per episode).

### Action Space (8 discrete actions)

| Index | Action                | Description                                         |
|-------|-----------------------|-----------------------------------------------------|
| 0     | Schedule_Appointment  | Book the next prenatal visit                        |
| 1     | Send_SMS_Reminder     | Send a text reminder (subject to fatigue penalty)   |
| 2     | Phone_Call_Outreach   | Personal call; higher engagement boost              |
| 3     | Education_Module      | Send health education; slow risk reduction          |
| 4     | Transport_Voucher     | Provide travel support; reduces access barrier      |
| 5     | Risk_Screening_Check  | Clinical screening; reduces risk and symptoms       |
| 6     | Escalate_To_Clinician | Fast risk reduction; overuse reduces engagement     |
| 7     | No_Action             | Take no intervention; engagement decays slowly      |

### Observation Space (16 continuous features, all in [0, 1])

```
gestational_week_ratio, risk_score, attendance[-1], attendance[-2],
attendance[-3], engagement, access_barrier_index, symptom_severity,
support_network_strength, missed_streak_ratio, education_completion_ratio,
escalations_ratio, reminder_fatigue_ratio, socioeconomic_index,
parity_ratio, appointment_due
```

### Reward Structure

```
+2.0   Attended scheduled appointment
+1.0   Risk score decreased this step
+0.5   Engagement level increased this step
-2.0   Missed scheduled appointment (no-show)
-1.0   Spam outreach (reminder fatigue exceeded threshold)
+5.0   Terminal bonus: healthy delivery with adherence >= 70%
-5.0   Terminal penalty: patient dropout
```

### Termination Conditions

- Delivery (gestational week reaches 40)
- Engagement dropout (engagement < 0.05)
- No-show streak (4 consecutive missed appointments)
- Max steps truncation (80 steps)

---

## Installation

```bash
git clone https://github.com/MichaelMusembi/michael_musembi_rl_summative.git
cd michael_musembi_rl_summative
```

```bash
pip install -r requirements.txt
```

Requirements: Python 3.10+, PyTorch (CPU is sufficient for training).

---

## Usage

### Train all algorithms (10 runs each, 100k timesteps per run)

```bash
python main.py train --algo all --timesteps 100000
```

### Train a single algorithm

```bash
python main.py train --algo dqn
python main.py train --algo ppo
python main.py train --algo a2c
python main.py train --algo reinforce
```

### Run best model with live visualisation

```bash
python main.py play --algo ppo
```

The pygame dashboard shows:
- Gestational timeline with colour-coded risk level
- Live metrics (risk, engagement, access barrier, symptoms, support)
- Attendance log (green dot = attended, red = missed)
- Last 10 actions (colour-coded chips)
- Cumulative reward trend line

### Random policy demonstration (no training required)

```bash
python main.py random --steps 80
```

Runs a random agent for 80 steps, logs metrics, and saves static plots to `plots/`.
This satisfies the "static file" assignment requirement.

### Evaluate all saved models

```bash
python main.py evaluate --n-episodes 50
```

Prints per-algorithm summary statistics and saves a comparison bar chart.

### Regenerate all training plots

```bash
python main.py plots
```

Produces:
- `plots/reward_curves.png`        - Episode reward curves (all algorithms)
- `plots/adherence_curves.png`     - Adherence rate trends
- `plots/risk_curves.png`          - Final risk score trends
- `plots/dropout_curves.png`       - Rolling dropout rate
- `plots/dqn_loss.png`             - DQN objective (TD loss)
- `plots/policy_entropy.png`       - Policy entropy over time
- `plots/convergence.png`          - Convergence episodes per run
- `plots/generalisation.png`       - Generalisation test on unseen seeds
- `plots/agent_diagram.png`        - Agent-environment loop diagram
- `plots/algorithm_comparison.png` - Bar chart comparison
- `plots/random_policy_demo.png`   - Random policy statistics

---

## Algorithms and Hyperparameter Tuning

Each algorithm is trained for 10 runs with varied hyperparameters.
Results are saved as CSV tables in `results/`:

```
results/dqn_hyperparameter_table.csv
results/reinforce_hyperparameter_table.csv
results/ppo_hyperparameter_table.csv
results/a2c_hyperparameter_table.csv
```

### DQN - key parameters varied
`learning_rate`, `gamma`, `batch_size`, `buffer_size`,
`exploration_fraction`, `target_update_interval`, `net_arch`

### REINFORCE - key parameters varied
`learning_rate`, `gamma`, `n_steps` (full episode), `ent_coef`, `max_grad_norm`

### PPO - key parameters varied
`learning_rate`, `gamma`, `n_steps`, `batch_size`, `ent_coef`,
`clip_range`, `n_epochs`

### A2C - key parameters varied
`learning_rate`, `gamma`, `n_steps`, `ent_coef`, `vf_coef`, `max_grad_norm`

---

## Notes on REINFORCE Implementation

SB3 does not provide a standalone REINFORCE class. REINFORCE is approximated
using A2C with `vf_coef=0.0` (disabling critic gradient contribution) and
`n_steps=MAX_STEPS` (full-episode Monte Carlo returns), which is equivalent
to the REINFORCE algorithm with entropy regularisation.

---

## Output Files

After a full training run:

```
models/dqn/dqn_best.zip            # Best DQN model
models/pg/ppo/ppo_best.zip         # Best PPO model
models/pg/a2c/a2c_best.zip         # Best A2C model
models/pg/reinforce/reinforce_best.zip

results/dqn_run1_metrics.json      # Per-run episode metrics
results/dqn_hyperparameter_table.csv
results/ppo_hyperparameter_table.csv
results/a2c_hyperparameter_table.csv
results/reinforce_hyperparameter_table.csv

plots/reward_curves.png
plots/adherence_curves.png
plots/risk_curves.png
plots/dropout_curves.png
plots/dqn_loss.png
plots/policy_entropy.png
plots/convergence.png
plots/generalisation.png
plots/agent_diagram.png
plots/algorithm_comparison.png
plots/random_policy_demo.png
```

---

## Author

Michael Musa Musembi 
African Leadership University - Software Engineering (2027)  