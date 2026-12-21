"""Non-learning baseline defenders to compare the RL agents against."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ALLOW, BLOCK, ISOLATE, MONITOR  # noqa: E402

N_CLASSES = 7


class RandomPolicy:
    name = "Random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs):
        return int(self.rng.integers(4))


class AllowAllPolicy:
    """No defense at all - shows how bad things get undefended."""
    name = "Allow-all"

    def act(self, obs):
        return ALLOW


class RuleBasedPolicy:
    """A typical static IPS rule set built on the same detector:
    block anything the detector flags as an attack with confidence > 0.5,
    monitor uncertain flags, isolate a host only when a critical-severity
    attack is detected with high confidence, or when a host that already has
    repeated alerts triggers another one ("repeat offender" rule)."""
    name = "Rule-based"

    def act(self, obs):
        p = obs[:N_CLASSES]
        pred, conf, sev = int(p.argmax()), float(p.max()), float(obs[N_CLASSES + 1])
        host_alert = float(obs[N_CLASSES + 2])
        if pred == 0:
            return ALLOW
        if (sev >= 0.99 and conf > 0.9) or host_alert > 0.5:
            return ISOLATE
        if conf > 0.5:
            return BLOCK
        return MONITOR
