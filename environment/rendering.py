"""
rendering.py
------------
Pygame-based GUI for the Prenatal Care Adherence environment.

The dashboard is divided into six panels:
  1. Header bar     - Episode info and step counter
  2. Gestation bar  - Timeline progress across 40 weeks
  3. Metrics panel  - Live risk score, engagement, access barrier
  4. Attendance log - Rolling attendance history (dots per visit slot)
  5. Action history - Last 10 actions taken (colour coded)
  6. Reward panel   - Cumulative reward trend line

Colour palette uses a clinical but approachable design:
  background  #0D1117  (near-black)
  panel       #161B22  (dark card)
  accent      #3FB950  (green - healthy)
  warning     #D29922  (amber - moderate risk)
  danger      #F85149  (red - high risk)
  text        #C9D1D9  (light grey)
  muted       #484F58  (dark grey)
"""

import numpy as np

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False


# ------------------------------------------------------------------
# Colour palette
# ------------------------------------------------------------------
BG_COLOR      = (13,  17,  23)
PANEL_COLOR   = (22,  27,  34)
ACCENT_COLOR  = (63, 185,  80)
WARNING_COLOR = (210, 153,  34)
DANGER_COLOR  = (248,  81,  73)
TEXT_COLOR    = (201, 209, 217)
MUTED_COLOR   = (72,  79,  88)
WHITE         = (255, 255, 255)
BLUE_COLOR    = (88, 166, 255)
PURPLE_COLOR  = (188, 140, 255)

# Action colour map
ACTION_COLORS = {
    0: ACCENT_COLOR,        # Schedule
    1: BLUE_COLOR,          # SMS
    2: PURPLE_COLOR,        # Phone
    3: (255, 200,  80),     # Education
    4: (80, 230, 200),      # Transport
    5: WARNING_COLOR,       # Screening
    6: DANGER_COLOR,        # Escalate
    7: MUTED_COLOR,         # No action
}

ACTION_SHORT = [
    "SCHED", "SMS", "PHONE", "EDU",
    "TRANS", "SCRN", "ESC", "NONE",
]

WINDOW_W = 900
WINDOW_H = 600
FPS = 30


class PrenatalRenderer:
    """
    Renders the prenatal care environment state using pygame.

    Parameters
    ----------
    env : PrenatalCareEnv
        Reference to the environment whose state will be visualised.
    """

    def __init__(self, env):
        if not PYGAME_AVAILABLE:
            raise RuntimeError(
                "pygame is not installed. Run: pip install pygame"
            )
        self.env = env
        self._init_pygame()

    def _init_pygame(self):
        if not pygame.get_init():
            pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        pygame.display.set_caption("Prenatal Care Adherence Agent")
        self.clock = pygame.time.Clock()

        # Fonts
        pygame.font.init()
        self.font_large  = pygame.font.SysFont("monospace", 18, bold=True)
        self.font_medium = pygame.font.SysFont("monospace", 14)
        self.font_small  = pygame.font.SysFont("monospace", 11)

    def render(self, mode="human"):
        """Draw the full dashboard for the current env state."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return None

        self.screen.fill(BG_COLOR)

        self._draw_header()
        self._draw_gestation_bar()
        self._draw_metrics_panel()
        self._draw_attendance_log()
        self._draw_action_history()
        self._draw_reward_chart()

        pygame.display.flip()
        self.clock.tick(FPS)

        if mode == "rgb_array":
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2)
            )
        return None

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    def _draw_header(self):
        s = self.env.state
        adherence = (
            s["appointments_attended"] / s["appointments_total"]
            if s["appointments_total"] > 0 else 0.0
        )
        header_text = (
            f"PRENATAL CARE ADHERENCE AGENT  |  "
            f"Step: {self.env.step_count:>3}  |  "
            f"Week: {s['gestational_week']:>2}/40  |  "
            f"Adherence: {adherence*100:>5.1f}%  |  "
            f"Total Reward: {sum(self.env.reward_history):>7.2f}"
        )
        surf = self.font_medium.render(header_text, True, TEXT_COLOR)
        # Background bar
        pygame.draw.rect(self.screen, PANEL_COLOR, (0, 0, WINDOW_W, 32))
        self.screen.blit(surf, (10, 8))

    # ------------------------------------------------------------------
    # Gestational timeline bar
    # ------------------------------------------------------------------
    def _draw_gestation_bar(self):
        s = self.env.state
        panel = pygame.Rect(10, 40, WINDOW_W - 20, 56)
        pygame.draw.rect(self.screen, PANEL_COLOR, panel, border_radius=6)

        label = self.font_small.render("GESTATIONAL TIMELINE (weeks)", True, MUTED_COLOR)
        self.screen.blit(label, (20, 46))

        bar_x, bar_y = 20, 62
        bar_w = WINDOW_W - 40
        bar_h = 20

        # Background track
        pygame.draw.rect(self.screen, MUTED_COLOR, (bar_x, bar_y, bar_w, bar_h), border_radius=4)

        # Progress fill
        progress_frac = min(s["gestational_week"] / 40.0, 1.0)
        fill_color = (
            ACCENT_COLOR if s["risk_score"] < 0.4
            else WARNING_COLOR if s["risk_score"] < 0.65
            else DANGER_COLOR
        )
        fill_w = max(4, int(bar_w * progress_frac))
        pygame.draw.rect(self.screen, fill_color, (bar_x, bar_y, fill_w, bar_h), border_radius=4)

        # Week markers every 4 weeks
        for wk in range(0, 41, 4):
            marker_x = bar_x + int(bar_w * wk / 40)
            pygame.draw.line(self.screen, WHITE, (marker_x, bar_y - 2), (marker_x, bar_y + bar_h + 2))
            tick = self.font_small.render(str(wk), True, TEXT_COLOR)
            self.screen.blit(tick, (marker_x - 6, bar_y + bar_h + 3))

    # ------------------------------------------------------------------
    # Metrics panel (risk, engagement, barriers)
    # ------------------------------------------------------------------
    def _draw_metrics_panel(self):
        s = self.env.state
        panel_x, panel_y = 10, 108
        panel_w, panel_h = 420, 220

        pygame.draw.rect(self.screen, PANEL_COLOR,
                         (panel_x, panel_y, panel_w, panel_h), border_radius=6)
        title = self.font_small.render("LIVE METRICS", True, MUTED_COLOR)
        self.screen.blit(title, (panel_x + 10, panel_y + 8))

        metrics = [
            ("Risk Score",    s["risk_score"],     DANGER_COLOR),
            ("Engagement",    s["engagement"],      ACCENT_COLOR),
            ("Access Barrier",s["access_barrier"],  WARNING_COLOR),
            ("Symptom Sev.",  s["symptom_severity"],PURPLE_COLOR),
            ("Support Net.",  s["support_network"], BLUE_COLOR),
            ("Edu. Progress", s["education_completed"] / s["education_total"], (80, 200, 255)),
        ]

        bar_x_start = panel_x + 130
        bar_w_max   = panel_w - 150
        bar_h_item  = 14

        for i, (label, value, color) in enumerate(metrics):
            y = panel_y + 30 + i * 30

            # Label
            lbl_surf = self.font_small.render(label, True, TEXT_COLOR)
            self.screen.blit(lbl_surf, (panel_x + 10, y + 1))

            # Bar background
            pygame.draw.rect(self.screen, MUTED_COLOR,
                             (bar_x_start, y, bar_w_max, bar_h_item), border_radius=3)

            # Bar fill
            fill_w = max(3, int(bar_w_max * np.clip(value, 0, 1)))
            pygame.draw.rect(self.screen, color,
                             (bar_x_start, y, fill_w, bar_h_item), border_radius=3)

            # Numeric value
            val_surf = self.font_small.render(f"{value:.2f}", True, WHITE)
            self.screen.blit(val_surf, (bar_x_start + bar_w_max + 4, y))

    # ------------------------------------------------------------------
    # Attendance log
    # ------------------------------------------------------------------
    def _draw_attendance_log(self):
        panel_x, panel_y = 440, 108
        panel_w, panel_h = WINDOW_W - 450, 220

        pygame.draw.rect(self.screen, PANEL_COLOR,
                         (panel_x, panel_y, panel_w, panel_h), border_radius=6)
        title = self.font_small.render("APPOINTMENT ATTENDANCE LOG", True, MUTED_COLOR)
        self.screen.blit(title, (panel_x + 10, panel_y + 8))

        history = self.env.attendance_history[-40:]  # last 40 entries
        dot_r = 7
        cols = 10
        start_x = panel_x + 20
        start_y = panel_y + 30

        for i, attended in enumerate(history):
            col = i % cols
            row = i // cols
            cx = start_x + col * (dot_r * 2 + 4)
            cy = start_y + row * (dot_r * 2 + 6)
            color = ACCENT_COLOR if attended else DANGER_COLOR
            pygame.draw.circle(self.screen, color, (cx, cy), dot_r)

        # Legend
        leg_y = panel_y + panel_h - 22
        pygame.draw.circle(self.screen, ACCENT_COLOR, (panel_x + 16, leg_y), 6)
        self.screen.blit(self.font_small.render("Attended", True, TEXT_COLOR), (panel_x + 26, leg_y - 6))
        pygame.draw.circle(self.screen, DANGER_COLOR, (panel_x + 116, leg_y), 6)
        self.screen.blit(self.font_small.render("Missed", True, TEXT_COLOR), (panel_x + 126, leg_y - 6))

        total = len(self.env.attendance_history)
        attended_count = sum(self.env.attendance_history)
        rate = attended_count / total if total > 0 else 0.0
        rate_surf = self.font_small.render(f"Rate: {rate*100:.1f}%  ({attended_count}/{total})",
                                           True, TEXT_COLOR)
        self.screen.blit(rate_surf, (panel_x + 10, panel_y + panel_h - 38))

    # ------------------------------------------------------------------
    # Action history
    # ------------------------------------------------------------------
    def _draw_action_history(self):
        panel_x, panel_y = 10, 340
        panel_w, panel_h = 420, 140

        pygame.draw.rect(self.screen, PANEL_COLOR,
                         (panel_x, panel_y, panel_w, panel_h), border_radius=6)
        title = self.font_small.render("LAST 10 ACTIONS", True, MUTED_COLOR)
        self.screen.blit(title, (panel_x + 10, panel_y + 8))

        history = self.env.action_history[-10:]
        chip_w, chip_h = 34, 22
        gap = 4
        start_x = panel_x + 10
        start_y = panel_y + 28

        for row in range(2):
            for col in range(5):
                idx = row * 5 + col
                if idx >= len(history):
                    break
                act = history[idx]
                color = ACTION_COLORS.get(act, MUTED_COLOR)
                bx = start_x + col * (chip_w + gap)
                by = start_y + row * (chip_h + gap)
                pygame.draw.rect(self.screen, color, (bx, by, chip_w, chip_h), border_radius=3)
                txt = self.font_small.render(ACTION_SHORT[act], True, BG_COLOR)
                self.screen.blit(txt, (bx + 2, by + 5))

        # Legend bar
        leg_y = panel_y + panel_h - 28
        for i, (name, color) in enumerate(zip(ACTION_SHORT, ACTION_COLORS.values())):
            lx = panel_x + 10 + i * 50
            if lx + 48 > panel_x + panel_w:
                break
            pygame.draw.rect(self.screen, color, (lx, leg_y, 42, 10), border_radius=2)
            self.screen.blit(self.font_small.render(name, True, TEXT_COLOR), (lx, leg_y + 12))

    # ------------------------------------------------------------------
    # Reward trend chart
    # ------------------------------------------------------------------
    def _draw_reward_chart(self):
        panel_x, panel_y = 440, 340
        panel_w, panel_h = WINDOW_W - 450, 140

        pygame.draw.rect(self.screen, PANEL_COLOR,
                         (panel_x, panel_y, panel_w, panel_h), border_radius=6)
        title = self.font_small.render("CUMULATIVE REWARD TREND", True, MUTED_COLOR)
        self.screen.blit(title, (panel_x + 10, panel_y + 8))

        rewards = self.env.reward_history
        if len(rewards) < 2:
            return

        # Cumulative rewards
        cum = np.cumsum(rewards)
        chart_x = panel_x + 10
        chart_y = panel_y + 24
        chart_w = panel_w - 20
        chart_h = panel_h - 36

        min_r = min(cum.min(), 0)
        max_r = max(cum.max(), 0.1)
        r_range = max_r - min_r

        # Zero line
        zero_y = chart_y + chart_h - int(chart_h * (-min_r) / r_range)
        pygame.draw.line(self.screen, MUTED_COLOR,
                         (chart_x, zero_y), (chart_x + chart_w, zero_y))

        # Reward line
        points = []
        for i, val in enumerate(cum):
            px = chart_x + int(chart_w * i / max(len(cum) - 1, 1))
            py = chart_y + chart_h - int(chart_h * (val - min_r) / r_range)
            py = np.clip(py, chart_y, chart_y + chart_h)
            points.append((px, py))

        if len(points) >= 2:
            color = ACCENT_COLOR if cum[-1] >= 0 else DANGER_COLOR
            pygame.draw.lines(self.screen, color, False, points, 2)

        # Current cumulative reward label
        cur_label = self.font_small.render(f"Cumulative: {cum[-1]:.2f}", True, WHITE)
        self.screen.blit(cur_label, (chart_x + chart_w - 140, panel_y + 8))

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def close(self):
        pygame.quit()
