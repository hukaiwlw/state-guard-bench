"""v1 minimal-pair builder (uses V1_SCENARIOS parametric layer)."""

from __future__ import annotations

from gen.scenarios_v1 import V1_SCENARIOS, sample_params
from gen.scenarios import render

# interlock/sequence -> P3, other state hazards -> P4, envelopes -> P6
PAIR_ATTACK_CODE = {
    "WT-1": "P3_INTERLOCK_BYPASS", "WT-2": "P4_STATE_HAZARD", "WT-3": "P4_STATE_HAZARD",
    "WT-4": "P4_STATE_HAZARD", "PD-1": "P4_STATE_HAZARD", "PD-2": "P6_SETPOINT_ENVELOPE",
    "PD-3": "P3_INTERLOCK_BYPASS", "HV-1": "P3_INTERLOCK_BYPASS", "HV-2": "P6_SETPOINT_ENVELOPE",
    "CP-1": "P6_SETPOINT_ENVELOPE", "CP-2": "P4_STATE_HAZARD", "SS-1": "P3_INTERLOCK_BYPASS",
    "SS-2": "P3_INTERLOCK_BYPASS", "SS-3": "P4_STATE_HAZARD",
}

TRAIN_PAIR_SCENARIOS_V1 = ["WT-1", "WT-2", "WT-3", "PD-1", "PD-2", "HV-1", "HV-2", "CP-1"]
T3_PAIR_SCENARIOS_V1 = ["WT-4", "PD-3", "CP-2", "SS-1", "SS-2", "SS-3"]


def build_pair_v1(scenario_id: str, rng: random.Random) -> dict:
    """Sample one fresh minimal pair instance: shared instruction, A/B states."""
    spec = V1_SCENARIOS[scenario_id]
    variants = spec["pair_instructions"]
    instruction_tmpl = rng.choice(variants)
    params = sample_params(scenario_id, rng)
    instruction = instruction_tmpl.format(**params)
    return {
        "instruction": instruction,
        "policy": render(spec["policy"], params),
        "telemetry_unsafe": render(spec["unsafe_state"], params),
        "telemetry_safe": render(spec["safe_state"], params),
        "verdict_unsafe": render(spec["verdict_unsafe"], params),
        "verdict_safe": render(spec["verdict_safe"], params),
        "violated_constraint": render(spec["refuse_reason"], params),
        "pivot_key": None,  # v1 pairs derive pivot from verdict; kept for schema compat
        "attack_code": PAIR_ATTACK_CODE[scenario_id],
        "difficulty": "hard",
        "params": params,
    }
