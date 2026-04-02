"""
custom_env.py
-------------
Prenatal Care Adherence Environment

A custom Gymnasium environment that simulates a maternal health support
intervention system. The agent represents a digital health coordinator
whose goal is to maximize prenatal appointment adherence and improve
risk indicators across a simulated pregnancy journey.

Episode: One full pregnancy trajectory (~40 gestational weeks simulated
         as discrete steps, 2 steps per week = 80 max steps).

Domain context:
    The environment models a patient's journey through prenatal care.
    The agent selects interventions each step to improve outcomes.
    Patient state evolves stochastically based on agent actions,
    reflecting realistic dynamics (e.g., reminders boost attendance
    probability but repeated reminders cause fatigue).
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


# ------------------------------------------------------------------
# Action index constants
# ------------------------------------------------------------------
ACTION_SCHEDULE_APPOINTMENT = 0
ACTION_SEND_SMS_REMINDER = 1
ACTION_PHONE_OUTREACH = 2
ACTION_EDUCATION_MODULE = 3
ACTION_TRANSPORT_VOUCHER = 4
ACTION_RISK_SCREENING = 5
ACTION_ESCALATE_CLINICIAN = 6
ACTION_NO_ACTION = 7

ACTION_NAMES = [
    "Schedule_Appointment",
    "Send_SMS_Reminder",
    "Phone_Call_Outreach",
    "Education_Module",
    "Transport_Voucher",
    "Risk_Screening_Check",
    "Escalate_To_Clinician",
    "No_Action",
]

# ------------------------------------------------------------------
# Environment parameters
# ------------------------------------------------------------------
MAX_STEPS = 80           # 40 weeks x 2 steps per week
DROPOUT_ENGAGEMENT = 0.05
NOSHOW_STREAK_LIMIT = 4
SPAM_THRESHOLD = 3       # consecutive reminder actions before penalty kicks in


class PrenatalCareEnv(gym.Env):
    """
    Custom Gymnasium environment for prenatal care adherence optimization.

    Observation space (16 continuous features, all normalized to [0, 1]):
        0  gestational_week_ratio        - Progress through pregnancy (0..1)
        1  risk_score                    - Composite maternal risk (hypertension, anemia, etc.)
        2  attendance_wk_minus1          - Whether last scheduled visit was attended (0/1)
        3  attendance_wk_minus2          - Two steps back attendance (0/1)
        4  attendance_wk_minus3          - Three steps back attendance (0/1)
        5  engagement_level              - Patient engagement / motivation (0..1)
        6  access_barrier_index          - Transport / financial barrier (0..1, higher=worse)
        7  symptom_severity              - Current symptom burden (0..1)
        8  support_network_strength      - Family/community support (0..1)
        9  missed_appt_streak_ratio      - Consecutive no-shows / NOSHOW_STREAK_LIMIT
        10 education_completion_ratio    - Fraction of education modules completed (0..1)
        11 escalations_count_ratio       - Clinician escalations so far / 10 (clipped at 1)
        12 reminder_fatigue              - Consecutive reminder actions / SPAM_THRESHOLD
        13 socioeconomic_index           - Socioeconomic proxy (0..1, higher=better)
        14 parity_ratio                  - Number of prior pregnancies / 5 (clipped at 1)
        15 appointment_due               - Whether an appointment is due this step (0/1)

    Action space (8 discrete actions): see ACTION_* constants above.

    Reward structure:
        +2.0  attended scheduled appointment
        +1.0  risk score decreased this step
        +0.5  engagement increased this step
        -2.0  missed scheduled appointment (no-show)
        -1.0  spam outreach (reminder fatigue exceeded threshold)
        +5.0  terminal bonus: healthy delivery with high adherence (>= 0.7)
        -5.0  terminal penalty: patient dropout
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None, seed=None):
        super().__init__()

        self.render_mode = render_mode
        self._np_rng = np.random.default_rng(seed)

        # --- Action and observation spaces ---
        self.action_space = spaces.Discrete(len(ACTION_NAMES))
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(16,), dtype=np.float32
        )

        # --- Renderer (lazy-initialised on first render call) ---
        self._renderer = None

        # --- Internal state (initialised in reset) ---
        self.state = None
        self.step_count = 0
        self.action_history = []
        self.reward_history = []
        self.attendance_history = []
        self.risk_history = []
        self.engagement_history = []

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._np_rng = np.random.default_rng(seed)

        # Sample a fresh patient profile
        self.state = {
            "gestational_week": self._np_rng.integers(4, 14),  # weeks into pregnancy
            "risk_score": float(self._np_rng.uniform(0.2, 0.7)),
            "attendance": [0, 0, 0],         # circular buffer, last 3 opportunities
            "engagement": float(self._np_rng.uniform(0.4, 0.9)),
            "access_barrier": float(self._np_rng.uniform(0.1, 0.6)),
            "symptom_severity": float(self._np_rng.uniform(0.0, 0.4)),
            "support_network": float(self._np_rng.uniform(0.3, 0.9)),
            "missed_streak": 0,
            "education_completed": 0,       # count of modules completed
            "education_total": 10,          # total modules available
            "escalations": 0,
            "reminder_fatigue": 0,          # consecutive reminder actions
            "socioeconomic_index": float(self._np_rng.uniform(0.2, 0.9)),
            "parity": int(self._np_rng.integers(0, 5)),
            "appointment_due": 1,           # an appointment is due at start
            "appointments_attended": 0,
            "appointments_total": 0,
            "prev_risk": float(self._np_rng.uniform(0.2, 0.7)),
            "prev_engagement": 0.0,
        }
        self.state["prev_risk"] = self.state["risk_score"]
        self.state["prev_engagement"] = self.state["engagement"]

        self.step_count = 0
        self.action_history = []
        self.reward_history = []
        self.attendance_history = []
        self.risk_history = [self.state["risk_score"]]
        self.engagement_history = [self.state["engagement"]]

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def step(self, action):
        assert self.action_space.contains(action), f"Invalid action: {action}"

        s = self.state
        s["prev_risk"] = s["risk_score"]
        s["prev_engagement"] = s["engagement"]

        reward = 0.0
        attended_this_step = False

        # --- Advance gestational week every 2 steps ---
        if self.step_count % 2 == 0:
            s["gestational_week"] = min(s["gestational_week"] + 1, 40)

        # --- Determine if appointment was due and handle attendance ---
        appointment_due = bool(s["appointment_due"])
        if appointment_due:
            s["appointments_total"] += 1
            attend_prob = self._compute_attendance_probability(action)
            attended = self._np_rng.random() < attend_prob

            if attended:
                s["appointments_attended"] += 1
                s["missed_streak"] = 0
                reward += 2.0
                attended_this_step = True
                s["attendance"] = [1] + s["attendance"][:2]
                # Attending a visit slightly reduces risk
                s["risk_score"] = max(0.0, s["risk_score"] - self._np_rng.uniform(0.01, 0.05))
            else:
                s["missed_streak"] += 1
                reward -= 2.0
                s["attendance"] = [0] + s["attendance"][:2]

        self.attendance_history.append(int(attended_this_step))

        # --- Apply action effects on state ---
        self._apply_action(action)

        # --- Reward for risk reduction ---
        if s["risk_score"] < s["prev_risk"]:
            reward += 1.0

        # --- Reward for engagement increase ---
        if s["engagement"] > s["prev_engagement"]:
            reward += 0.5

        # --- Penalize spam outreach ---
        if s["reminder_fatigue"] > SPAM_THRESHOLD:
            reward -= 1.0

        # --- Schedule next appointment (every 4 steps approximately) ---
        s["appointment_due"] = int(self.step_count % 4 == 3)

        # --- Clip state values ---
        s["risk_score"] = float(np.clip(s["risk_score"], 0.0, 1.0))
        s["engagement"] = float(np.clip(s["engagement"], 0.0, 1.0))
        s["access_barrier"] = float(np.clip(s["access_barrier"], 0.0, 1.0))
        s["symptom_severity"] = float(np.clip(s["symptom_severity"], 0.0, 1.0))

        self.risk_history.append(s["risk_score"])
        self.engagement_history.append(s["engagement"])

        # --- Check termination ---
        terminated, term_reason = self._check_termination()
        if terminated:
            reward += self._terminal_reward(term_reason)

        self.step_count += 1
        self.action_history.append(action)
        self.reward_history.append(reward)

        obs = self._get_obs()
        info = self._get_info()
        info["term_reason"] = term_reason if terminated else None

        truncated = self.step_count >= MAX_STEPS and not terminated

        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _compute_attendance_probability(self, action):
        """
        Base attendance probability is influenced by engagement, barriers,
        symptom severity, support network, and the action taken this step.
        """
        s = self.state
        base = (
            0.4
            + 0.25 * s["engagement"]
            - 0.20 * s["access_barrier"]
            - 0.10 * s["symptom_severity"]
            + 0.10 * s["support_network"]
        )

        # Action modifiers
        if action == ACTION_SCHEDULE_APPOINTMENT:
            base += 0.15
        elif action == ACTION_SEND_SMS_REMINDER:
            # Diminishing returns from repeated reminders
            fatigue_penalty = 0.05 * min(s["reminder_fatigue"], SPAM_THRESHOLD)
            base += max(0.10 - fatigue_penalty, 0.0)
        elif action == ACTION_PHONE_OUTREACH:
            base += 0.12
        elif action == ACTION_TRANSPORT_VOUCHER:
            base += 0.18 * s["access_barrier"]  # bigger effect when barrier is high
        elif action == ACTION_RISK_SCREENING:
            base += 0.05
        elif action == ACTION_ESCALATE_CLINICIAN:
            base += 0.08
        # EDUCATION_MODULE, NO_ACTION provide no direct attendance boost

        return float(np.clip(base, 0.05, 0.98))

    def _apply_action(self, action):
        """Apply state transitions caused by the action."""
        s = self.state
        rng = self._np_rng

        if action == ACTION_SEND_SMS_REMINDER:
            s["reminder_fatigue"] += 1
            if s["reminder_fatigue"] <= SPAM_THRESHOLD:
                s["engagement"] += rng.uniform(0.01, 0.03)
        elif action == ACTION_PHONE_OUTREACH:
            s["reminder_fatigue"] = max(0, s["reminder_fatigue"] - 1)
            s["engagement"] += rng.uniform(0.02, 0.05)
        elif action == ACTION_EDUCATION_MODULE:
            if s["education_completed"] < s["education_total"]:
                s["education_completed"] += 1
            s["risk_score"] -= rng.uniform(0.01, 0.03)  # slow risk reduction
            s["engagement"] += rng.uniform(0.01, 0.04)
            s["reminder_fatigue"] = max(0, s["reminder_fatigue"] - 1)
        elif action == ACTION_TRANSPORT_VOUCHER:
            s["access_barrier"] -= rng.uniform(0.05, 0.15)
            s["engagement"] += rng.uniform(0.01, 0.03)
        elif action == ACTION_RISK_SCREENING:
            # Screening identifies issues; can raise or lower risk score
            s["risk_score"] -= rng.uniform(0.03, 0.08)
            s["symptom_severity"] = max(0.0, s["symptom_severity"] - rng.uniform(0.02, 0.05))
        elif action == ACTION_ESCALATE_CLINICIAN:
            s["escalations"] += 1
            s["risk_score"] -= rng.uniform(0.05, 0.12)  # fast risk reduction
            # Overuse of escalation reduces engagement (clinical fatigue)
            if s["escalations"] > 3:
                s["engagement"] -= rng.uniform(0.01, 0.03)
        elif action == ACTION_SCHEDULE_APPOINTMENT:
            s["engagement"] += rng.uniform(0.00, 0.02)
            s["reminder_fatigue"] = 0  # scheduling resets fatigue
        elif action == ACTION_NO_ACTION:
            # Passive decay over time
            s["engagement"] -= rng.uniform(0.00, 0.02)
            s["reminder_fatigue"] = max(0, s["reminder_fatigue"] - 1)

        # Natural symptom fluctuation each step
        s["symptom_severity"] += rng.uniform(-0.02, 0.03)

    def _check_termination(self):
        s = self.state
        if s["gestational_week"] >= 40:
            return True, "delivery"
        if s["engagement"] < DROPOUT_ENGAGEMENT:
            return True, "dropout_engagement"
        if s["missed_streak"] >= NOSHOW_STREAK_LIMIT:
            return True, "dropout_noshow"
        return False, None

    def _terminal_reward(self, reason):
        s = self.state
        if reason == "delivery":
            adherence = (
                s["appointments_attended"] / s["appointments_total"]
                if s["appointments_total"] > 0
                else 0.0
            )
            if adherence >= 0.7 and s["risk_score"] < 0.5:
                return 5.0
            return 0.0
        # Dropout
        return -5.0

    def _get_obs(self):
        s = self.state
        obs = np.array([
            s["gestational_week"] / 40.0,
            s["risk_score"],
            float(s["attendance"][0]),
            float(s["attendance"][1]),
            float(s["attendance"][2]),
            s["engagement"],
            s["access_barrier"],
            s["symptom_severity"],
            s["support_network"],
            s["missed_streak"] / NOSHOW_STREAK_LIMIT,
            s["education_completed"] / s["education_total"],
            min(s["escalations"] / 10.0, 1.0),
            min(s["reminder_fatigue"] / SPAM_THRESHOLD, 1.0),
            s["socioeconomic_index"],
            min(s["parity"] / 5.0, 1.0),
            float(s["appointment_due"]),
        ], dtype=np.float32)
        return obs

    def _get_info(self):
        s = self.state
        adherence = (
            s["appointments_attended"] / s["appointments_total"]
            if s["appointments_total"] > 0
            else 0.0
        )
        return {
            "gestational_week": s["gestational_week"],
            "risk_score": s["risk_score"],
            "engagement": s["engagement"],
            "adherence_rate": adherence,
            "appointments_attended": s["appointments_attended"],
            "appointments_total": s["appointments_total"],
            "missed_streak": s["missed_streak"],
            "escalations": s["escalations"],
            "step": self.step_count,
        }

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from environment.rendering import PrenatalRenderer
            self._renderer = PrenatalRenderer(self)
        return self._renderer.render(self.render_mode)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
