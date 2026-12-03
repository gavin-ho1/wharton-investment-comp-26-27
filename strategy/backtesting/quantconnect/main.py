"""QuantConnect cloud data-access probe. No orders; not the investment strategy."""
from AlgorithmImports import *
from datetime import date
import json

from probe import coverage, validate_config
from probe_config import CONFIG


class GlanceFundamentalProbe(QCAlgorithm):
    def initialize(self):
        self._cfg = validate_config(CONFIG)
        self.debug("CONFIG SOURCE: uploaded probe_config.py")
        # Separate short lines avoid platform message-length truncation of the config.
        for key, value in self._cfg.items():
            if key == "fields":
                for name, spec in value.items():
                    self.debug("CONFIG fields." + name + "=" + json.dumps(spec, sort_keys=True))
            else:
                self.debug("CONFIG " + key + "=" + json.dumps(value))
        start, end = date.fromisoformat(self._cfg["start_date"]), date.fromisoformat(self._cfg["end_date"])
        self.set_start_date(start.year, start.month, start.day)
        self.set_end_date(end.year, end.month, end.day)
        self.set_time_zone(self._cfg["time_zone"])
        self.set_cash(self._cfg["initial_cash"])
        self.add_equity(self._cfg["benchmark"], Resolution.DAILY)
        self.set_benchmark(self._cfg["benchmark"])
        self.universe_settings.resolution = Resolution.DAILY
        self.universe_settings.asynchronous = False
        self._checked = False
        self.add_universe(self._check_universe)

    def _check_universe(self, fundamentals):
        if self._checked:
            return Universe.UNCHANGED
        total, counts = coverage((f for f in fundamentals if f.has_fundamental_data), self._cfg)
        if total == 0:
            raise RuntimeError("No historical fundamental rows available; verify dataset access and dates")
        self.debug("HISTORICAL_UNIVERSE_ROWS=" + str(total))
        for name, status in counts.items():
            self.debug("FIELD_AVAILABILITY " + name + " " + json.dumps(status, sort_keys=True))
        missing = [name for name in self._cfg["required_fields"] if "available" not in counts[name]]
        if missing:
            raise RuntimeError("Required probe fields unavailable: " + ", ".join(missing) + "; mapping/coverage needs review, no metric substitution")
        self._checked = True
        self.debug("PROBE_COMPLETE: access/field coverage only; five-year normalized ROE, timing, classifications and full strategy remain unverified")
        return []

    def on_end_of_algorithm(self):
        if not self._checked:
            raise RuntimeError("Probe never received a historical fundamental universe")
