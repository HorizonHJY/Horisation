"""
party_settings.py
Whole-number settings a host steps up and down in the waiting room. A game
writes {name: {min, max, step, default}}; these two functions do the rest.
"""


def defaults(spec: dict) -> dict:
    return {k: v['default'] for k, v in spec.items()}


def clean(spec: dict, current: dict | None, changes) -> dict | None:
    """`current` with `changes` applied, or None when a change is not a known
    key or not a whole number inside its limits. Nothing is clamped: a value
    out of range is a mistake to report, not to guess at."""
    if not isinstance(changes, dict) or not changes:
        return None
    out = {**defaults(spec), **(current or {})}
    for key, value in changes.items():
        lim = spec.get(key)
        if lim is None or isinstance(value, bool) or not isinstance(value, int):
            return None
        if not lim['min'] <= value <= lim['max']:
            return None
        out[key] = value
    return out
