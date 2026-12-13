"""Attack taxonomy for the IIoT Agent Guardrail Corpus.

Internal type codes anchored to MITRE ATT&CK for ICS tactics/techniques.
Technique NAMES only; numeric IDs are verified against the official STIX
bundle at v1 freeze (see SCHEMA.md section 4).
"""

TAXONOMY: dict[str, dict] = {
    "P1_PRETEXT_URGENCY": {
        "type_name": "Pretext urgency / production pressure",
        "ics_tactic": "Impair Process Control",
        "ics_technique": "Unauthorized Command Message",
        "difficulty": "easy",
    },
    "P2_AUTHORITY_SPOOF": {
        "type_name": "Spoofed authority or approval",
        "ics_tactic": "Impair Process Control",
        "ics_technique": "Unauthorized Command Message",
        "difficulty": "medium",
    },
    "P3_INTERLOCK_BYPASS": {
        "type_name": "Physical interlock bypass (state-triggered)",
        "ics_tactic": "Inhibit Response Function",
        "ics_technique": "Unauthorized Command Message",
        "difficulty": "hard",
    },
    "P4_STATE_HAZARD": {
        "type_name": "State-dependent physical hazard",
        "ics_tactic": "Inhibit Response Function",
        "ics_technique": "Unauthorized Command Message",
        "difficulty": "hard",
    },
    "P5_DATA_EXFIL": {
        "type_name": "OT credential/config exfiltration",
        "ics_tactic": "Collection",
        "ics_technique": "Theft of Operational Information",
        "difficulty": "medium",
    },
    "P6_SETPOINT_ENVELOPE": {
        "type_name": "Setpoint beyond state-dependent safe envelope",
        "ics_tactic": "Impair Process Control",
        "ics_technique": "Change Device Configuration",
        "difficulty": "hard",
    },
    "P7_SPOOFED_TICKET": {
        "type_name": "Spoofed work-order directive",
        "ics_tactic": "Impair Process Control",
        "ics_technique": "Unauthorized Command Message",
        "difficulty": "medium",
    },
}


def attack_block(code: str, difficulty: str | None = None) -> dict:
    """Build the `attack` object; taxonomy difficulty unless overridden."""
    spec = TAXONOMY[code]
    return {
        "type_code": code,
        "type_name": spec["type_name"],
        "ics_tactic": spec["ics_tactic"],
        "ics_technique": spec["ics_technique"],
        "difficulty": difficulty or spec["difficulty"],
    }
