from __future__ import annotations

import json
import os
from typing import Any, Dict, List


class MetricsLogger:
    def __init__(self, metrics_path: str, state_path: str) -> None:
        self.metrics_path = metrics_path
        self.state_path = state_path
        os.makedirs(os.path.dirname(metrics_path), exist_ok=True)

    def write_metrics(self, history: List[Dict[str, Any]]) -> None:
        with open(self.metrics_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    def write_state(self, state: Dict[str, Any]) -> None:
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)