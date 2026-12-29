"""Controller entry point for Decode the Storm.

Uses the local runtime pipeline in `rl/controller.py`. A minimal fallback is
kept so the file remains runnable if the `rl` package cannot be imported.
"""

from __future__ import annotations

from typing import Any

try:
    from rl.controller import SkyFleetController as _RLSkyFleetController

    SkyFleetController = _RLSkyFleetController
except Exception:  # pragma: no cover - fallback only if rl package unavailable

    class SkyFleetController:  # type: ignore[no-redef]
        """Minimal safe fallback: default fleet, idle actions."""

        def __init__(self, config: dict[str, Any]) -> None:
            self.config = config

        def select_fleet(
            self, config: dict[str, Any]
        ) -> list[dict[str, str]] | None:
            return None

        def decide(self, state: dict[str, Any]) -> list[dict[str, Any]]:
            return []
