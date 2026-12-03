"""Coverage checks only. Never return/export dataset values or per-security records."""
from collections import Counter
from datetime import date
import math


def validate_config(cfg):
    required = {"start_date", "end_date", "initial_cash", "benchmark", "time_zone", "fields", "required_fields"}
    if not isinstance(cfg, dict) or set(cfg) != required:
        raise ValueError("Probe config: missing or unknown keys; expected " + str(sorted(required)))
    start, end = date.fromisoformat(cfg["start_date"]), date.fromisoformat(cfg["end_date"])
    if start >= end or (end - start).days > 14:
        raise ValueError("Probe must span 1–14 calendar days; do not use it as a full backtest")
    if isinstance(cfg["initial_cash"], bool) or not isinstance(cfg["initial_cash"], (int, float)) or not math.isfinite(cfg["initial_cash"]) or cfg["initial_cash"] <= 0:
        raise ValueError("initial_cash must be a finite positive number")
    if not isinstance(cfg["fields"], dict) or not cfg["fields"]:
        raise ValueError("Probe fields must be a nonempty mapping")
    for name, spec in cfg["fields"].items():
        if not isinstance(spec, dict) or set(spec) != {"path", "period"}:
            raise ValueError("Field " + name + ": missing or unknown keys")
        if not isinstance(spec["path"], str) or not spec["path"] or any(not p.isidentifier() for p in spec["path"].split(".")):
            raise ValueError("Invalid field path: " + name)
        if spec["period"] is not None and spec["period"] not in {"ThreeMonths", "TwelveMonths", "OneYear", "FiveYears"}:
            raise ValueError("Unsupported period: " + name)
    if not isinstance(cfg["required_fields"], list) or not cfg["required_fields"] or not set(cfg["required_fields"]) <= set(cfg["fields"]):
        raise ValueError("required_fields must name existing configured fields")
    for key in ["benchmark", "time_zone"]:
        if not isinstance(cfg[key], str) or not cfg[key]:
            raise ValueError(key + " must be a nonempty string")
    return cfg


def field_status(row, spec):
    """Return an availability category, never a number taken from the dataset."""
    try:
        value = row
        for part in spec["path"].split("."):
            value = getattr(value, part)
        if spec["period"] is not None:
            if not value.HasPeriodValue(spec["period"]):
                return "missing_period"
            value = value.GetPeriodValue(spec["period"])
        if value is None:
            return "missing_value"
        return "available" if math.isfinite(float(value)) else "nonfinite"
    except AttributeError:
        return "missing_property"
    except (TypeError, ValueError, OverflowError):
        return "invalid_value"
    except Exception:
        # A retired Morningstar field can throw on access. Do not leak exception
        # contents (which might include raw values) or silently replace the metric.
        return "access_error"


def coverage(rows, cfg):
    counts = {name: Counter() for name in cfg["fields"]}
    total = 0
    for row in rows:
        total += 1
        for name, spec in cfg["fields"].items():
            counts[name][field_status(row, spec)] += 1
    return total, {name: dict(count) for name, count in counts.items()}
