"""Cycling DA interface (PROTOCOL §12) — interface and plan only, not launched.

This module defines the state/history handoff required for a future cycling
comparison. It deliberately contains no long-loop driver: the v1 deliverable is
an independent single-cycle comparison, and a prescribed-background-centered
(PBC) single-cycle experiment must never be reported as cycling.

State contract (configs/forecast/archesweather_6h_contract.json):
    after DA at t+6h: prev_state = state_at_t;
                      state      = analysis_at_t+6h;
                      timestamp += 21600 s
Every channel is carried; only the analyzed channels are replaced.

Cycling requirements not yet met (documented, not hidden):
- LETKF cycling must propagate the *analysis ensemble* member by member (no PBC
  re-centering), and re-tune inflation/localization for the growing error;
- the neural DA has no ensemble and would need either a deterministic cycling arm
  (analysis fed back as the next background input) or a stochastic variant;
- background-error growth between cycles is currently static (climatological B);
  a cycling comparison needs either ensemble-derived or hybrid B;
- compute: k members x (cycles x 365) model steps; at 0.39 s/member on one
  RTX 4090 a 32-member 1-year daily-4-phase loop is ~19 GPU-hours per year.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CyclingState:
    """Full 82-channel physical state plus its history, on the canonical grid."""
    state: np.ndarray            # [82,121,240] at time t (physical units)
    prev_state: np.ndarray       # [82,121,240] at t-6h
    timestamp_s: int             # Unix UTC seconds at t
    history: dict = field(default_factory=dict)

    def advance(self, analysis: np.ndarray, step_seconds: int = 21600) -> "CyclingState":
        """Return the next state after an analysis at t+6h (state/history handoff)."""
        analysis = np.asarray(analysis, dtype=np.float32)
        if analysis.shape != self.state.shape:
            raise ValueError("analysis shape must match the state")
        return CyclingState(state=analysis, prev_state=self.state,
                            timestamp_s=self.timestamp_s + int(step_seconds),
                            history={"previous_valid_s": self.timestamp_s})


def replace_channels(state, analysis, channels):
    """Replace only `channels` in `state` with the analyzed values."""
    out = np.array(state, dtype=np.float32, copy=True)
    out[list(channels)] = np.asarray(analysis, dtype=np.float32)[list(channels)]
    return out


def cycling_plan():
    """Explicit plan for the next round (not executed here)."""
    return {
        "scope": "single-cycle independent comparison only in v1; cycling is future work",
        "required_steps": [
            "cycle length and spin-up (>= 30 days) with identical initialization for all arms",
            "free-forecast, NC, neural DA, 3D-Var, LETKF arms under the same observation stream",
            "LETKF: propagate the analysis ensemble (no PBC); retune inflation/localization",
            "3D-Var: static B is expected to under-disperse in long cycles; report growth honestly",
            "background/observation error growth diagnostics and observation-network changes",
            "compute budget: k x cycles x 365 model steps; see module docstring",
        ],
        "reporting_rules": [
            "never mix PBC single-cycle and free cycling results in one comparison",
            "report spin-up separately from the scored window",
            "report both analysis and 6h-forecast (background) error at each cycle",
        ],
    }
