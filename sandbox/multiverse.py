"""Synchronized 4x4 Multiverse Phase-Space Wall runner for the Playable Sandbox."""

from __future__ import annotations

import base64
from dataclasses import replace
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from evolutionary.chronicle import _clip_rgb
from evolutionary.config import SimulationConfig
from evolutionary.engine import Engine
from evolutionary.snapshot import _compute_clear_graph_metrics, _compute_fallback_color_metrics


AXIS_LABELS: Dict[str, str] = {
    "attack_cost": "Raid Energy Cost",
    "parameter_influence": "Gift Persuasion",
    "mutation_sigma": "Birth Noise",
    "trade_synergy": "Trade Bonus",
    "color_adopt_prob": "Team Color Spread",
    "loot_efficiency": "Raid Loot Share",
    "retaliation_rate": "Fight-Back Risk",
    "decision_threshold": "Action Threshold",
    "seasonal_amplitude": "Season Swings",
}

MULTIVERSE_AXIS_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "combat_vs_persuasion",
        "name": "Raid Cost vs. Gift Persuasion",
        "description": "Compare how costly raids and persuasive gifts carve empires vs. perpetual skirmishes.",
        "x_param": "attack_cost",
        "x_label": AXIS_LABELS["attack_cost"],
        "x_values": [0.0, 1.5, 3.0, 5.0],
        "y_param": "parameter_influence",
        "y_label": AXIS_LABELS["parameter_influence"],
        "y_values": [0.0, 0.03, 0.08, 0.20],
    },
    {
        "id": "mutation_vs_trade",
        "name": "Birth Noise vs. Trade Bonus",
        "description": "Watch how mutation rate and trade synergy balance stable trade networks against chaos.",
        "x_param": "mutation_sigma",
        "x_label": AXIS_LABELS["mutation_sigma"],
        "x_values": [0.02, 0.08, 0.16, 0.30],
        "y_param": "trade_synergy",
        "y_label": AXIS_LABELS["trade_synergy"],
        "y_values": [1.0, 1.15, 1.30, 1.50],
    },
    {
        "id": "color_vs_loot",
        "name": "Team Color Spread vs. Raid Loot",
        "description": "Explore whether visible banners hold teams together when raiding becomes lucrative.",
        "x_param": "color_adopt_prob",
        "x_label": AXIS_LABELS["color_adopt_prob"],
        "x_values": [0.0, 0.35, 0.70, 1.0],
        "y_param": "loot_efficiency",
        "y_label": AXIS_LABELS["loot_efficiency"],
        "y_values": [0.0, 0.35, 0.75, 1.0],
    },
]

_ALLOWED_SWEEP_PARAMS = frozenset(AXIS_LABELS.keys())
_MAX_SPARKLINE_LEN = 60


def _encode_thumbnail_rgb_b64(island: Any) -> str:
    """Render a compact HxWx3 uint8 RGB thumbnail of the mini-world and base64-encode it."""
    land = island.land
    h, w = int(land.shape[0]), int(land.shape[1])
    img = np.zeros((h, w, 3), dtype=np.uint8)

    passable = getattr(land, "passable", None)
    fertility = getattr(land, "fertility", None)
    owner_grid = land.owner

    for r in range(h):
        row_obj = owner_grid[r]
        for c in range(w):
            if passable is not None and not bool(passable[r, c]):
                img[r, c, 0] = 44
                img[r, c, 1] = 48
                img[r, c, 2] = 60
                continue
            mem = row_obj[c]
            if mem is not None:
                rgb = _clip_rgb(getattr(mem, "_current_color", (160, 160, 160)))
                img[r, c, 0] = rgb[0]
                img[r, c, 1] = rgb[1]
                img[r, c, 2] = rgb[2]
            else:
                fert = float(fertility[r, c]) if fertility is not None else 1.0
                if fert >= 1.35:
                    img[r, c, 0] = 24
                    img[r, c, 1] = 42
                    img[r, c, 2] = 34
                elif fert <= 0.6:
                    img[r, c, 0] = 34
                    img[r, c, 1] = 30
                    img[r, c, 2] = 26
                else:
                    img[r, c, 0] = 20
                    img[r, c, 1] = 25
                    img[r, c, 2] = 34

    return base64.b64encode(np.ascontiguousarray(img, dtype=np.uint8).tobytes()).decode("ascii")


class _MultiverseCell:
    __slots__ = ("row", "col", "x_val", "y_val", "engine", "sparkline")

    def __init__(
        self,
        row: int,
        col: int,
        x_val: float,
        y_val: float,
        engine: Engine,
    ) -> None:
        self.row = row
        self.col = col
        self.x_val = float(x_val)
        self.y_val = float(y_val)
        self.engine = engine
        self.sparkline: List[float] = []
        self._append_spark()

    def _append_spark(self) -> None:
        island = self.engine.island
        ctx = getattr(island, "round_context", None) or {}
        if "dominant_color_share" in ctx:
            dom = float(ctx["dominant_color_share"])
        else:
            dom = float(_compute_fallback_color_metrics(island.current_members)["dominant_color_share"])
        self.sparkline.append(round(dom, 4))
        if len(self.sparkline) > _MAX_SPARKLINE_LEN:
            del self.sparkline[: len(self.sparkline) - _MAX_SPARKLINE_LEN]

    def step(self, rounds: int) -> None:
        for _ in range(rounds):
            if self.engine.island.current_member_num <= 1:
                break
            self.engine.step()
            self._append_spark()

    def to_payload(self) -> Dict[str, Any]:
        island = self.engine.island
        h, w = int(island.land.shape[0]), int(island.land.shape[1])
        ctx = getattr(island, "round_context", None) or {}
        living = island.current_members
        pop = len(living)

        if "dominant_color_share" in ctx:
            dom = float(ctx["dominant_color_share"])
        else:
            dom = float(_compute_fallback_color_metrics(living)["dominant_color_share"])

        if "clear_density" in ctx:
            clear_density = float(ctx["clear_density"])
        else:
            clear_density, _ = _compute_clear_graph_metrics(living)

        attack_rate = float(ctx.get("attack_rate", 0.0))
        offer_rate = float(ctx.get("benefit_rate", 0.0))

        return {
            "row": self.row,
            "col": self.col,
            "x_val": round(self.x_val, 4),
            "y_val": round(self.y_val, 4),
            "round": int(island.current_round),
            "seed": int(getattr(island, "_random_seed", 0)),
            "H": h,
            "W": w,
            "rgb_b64": _encode_thumbnail_rgb_b64(island),
            "population": pop,
            "dominant_color_share": round(dom, 4),
            "clear_density": round(clear_density, 4),
            "attack_rate": round(attack_rate, 4),
            "offer_rate": round(offer_rate, 4),
            "sparkline": list(self.sparkline),
        }


class MultiverseRunner:
    """Runs up to 16 (4x4) synchronized mini-worlds across two selectable World Law axes."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.active: bool = False
        self.x_param: str = "attack_cost"
        self.y_param: str = "parameter_influence"
        self.x_values: List[float] = [0.0, 1.5, 3.0, 5.0]
        self.y_values: List[float] = [0.0, 0.03, 0.08, 0.20]
        self.world_rows: int = 14
        self.world_cols: int = 14
        self.members: int = 20
        self.seed: int = 42
        self.base_preset: str = "modern"
        self._cells: Dict[Tuple[int, int], _MultiverseCell] = {}

    def start(
        self,
        *,
        x_param: Optional[str] = None,
        x_values: Optional[Sequence[float]] = None,
        y_param: Optional[str] = None,
        y_values: Optional[Sequence[float]] = None,
        rows: int = 14,
        cols: int = 14,
        members: int = 20,
        seed: int = 42,
        base_preset: str = "modern",
        axis_preset: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Initialize a synchronized grid of mini-worlds across (x_param, y_param)."""
        with self._lock:
            preset_obj = None
            if axis_preset:
                for p in MULTIVERSE_AXIS_PRESETS:
                    if p["id"] == axis_preset:
                        preset_obj = p
                        break

            xp = str(x_param or (preset_obj["x_param"] if preset_obj else "attack_cost"))
            yp = str(y_param or (preset_obj["y_param"] if preset_obj else "parameter_influence"))

            if xp not in _ALLOWED_SWEEP_PARAMS:
                raise ValueError(f"Unsupported X axis parameter: {xp!r}")
            if yp not in _ALLOWED_SWEEP_PARAMS:
                raise ValueError(f"Unsupported Y axis parameter: {yp!r}")

            xv = [float(v) for v in (x_values if x_values is not None else (preset_obj["x_values"] if preset_obj else [0.0, 1.5, 3.0, 5.0]))]
            yv = [float(v) for v in (y_values if y_values is not None else (preset_obj["y_values"] if preset_obj else [0.0, 0.03, 0.08, 0.20]))]

            if not xv or not yv:
                raise ValueError("Axis value lists must be non-empty.")
            xv = xv[:4]
            yv = yv[:4]

            world_h = max(8, min(32, int(rows)))
            world_w = max(8, min(32, int(cols)))
            max_mem = max(4, world_h * world_w - 4)
            init_mem = max(4, min(max_mem, int(members)))
            run_seed = int(seed)

            self.x_param = xp
            self.y_param = yp
            self.x_values = xv
            self.y_values = yv
            self.world_rows = world_h
            self.world_cols = world_w
            self.members = init_mem
            self.seed = run_seed
            self.base_preset = str(base_preset or "modern")
            self._cells = {}

            for r_idx, y_val in enumerate(yv):
                for c_idx, x_val in enumerate(xv):
                    overrides: Dict[str, Any] = {
                        "land_shape": (world_h, world_w),
                        "init_member_num": init_mem,
                        "random_seed": run_seed,
                        xp: float(x_val),
                        yp: float(y_val),
                    }
                    try:
                        cfg = SimulationConfig.preset(self.base_preset, **overrides)
                    except (ValueError, KeyError):
                        cfg = SimulationConfig.preset("modern", **overrides)
                    engine = Engine(config=cfg)
                    self._cells[(r_idx, c_idx)] = _MultiverseCell(
                        row=r_idx,
                        col=c_idx,
                        x_val=x_val,
                        y_val=y_val,
                        engine=engine,
                    )

            self.active = True
            return self.state()

    def step(self, rounds: int = 5) -> Dict[str, Any]:
        """Advance every mini-world by `rounds` synchronized steps."""
        with self._lock:
            if not self.active or not self._cells:
                self.start()
            n_rounds = max(1, min(50, int(rounds)))
            for r_idx in range(len(self.y_values)):
                for c_idx in range(len(self.x_values)):
                    cell = self._cells.get((r_idx, c_idx))
                    if cell is not None:
                        cell.step(n_rounds)
            return self.state()

    def state(self) -> Dict[str, Any]:
        """Return compact JSON payload describing the 4x4 multiverse wall."""
        with self._lock:
            cells_out: List[Dict[str, Any]] = []
            max_round = 0
            for r_idx in range(len(self.y_values)):
                for c_idx in range(len(self.x_values)):
                    cell = self._cells.get((r_idx, c_idx))
                    if cell is not None:
                        payload = cell.to_payload()
                        cells_out.append(payload)
                        if payload["round"] > max_round:
                            max_round = payload["round"]

            return {
                "active": bool(self.active and bool(cells_out)),
                "x_param": self.x_param,
                "x_label": AXIS_LABELS.get(self.x_param, self.x_param),
                "x_values": list(self.x_values),
                "y_param": self.y_param,
                "y_label": AXIS_LABELS.get(self.y_param, self.y_param),
                "y_values": list(self.y_values),
                "grid_rows": len(self.y_values),
                "grid_cols": len(self.x_values),
                "world_rows": self.world_rows,
                "world_cols": self.world_cols,
                "seed": self.seed,
                "round": max_round,
                "presets": MULTIVERSE_AXIS_PRESETS,
                "axis_labels": AXIS_LABELS,
                "cells": cells_out,
            }

    def get_promote_config(
        self,
        row: int,
        col: int,
        *,
        scale_up: bool = True,
    ) -> SimulationConfig:
        """Build a full-screen Petri Dish SimulationConfig from mini-world cell (row, col)."""
        with self._lock:
            cell = self._cells.get((int(row), int(col)))
            if cell is None:
                raise KeyError(f"Multiverse cell ({row}, {col}) does not exist")
            base_cfg = cell.engine.config
            if not scale_up:
                return replace(base_cfg)

            h, w = base_cfg.land_shape
            new_h = max(24, int(h))
            new_w = max(24, int(w))
            new_members = min(new_h * new_w - 6, max(36, int(base_cfg.init_member_num)))
            return replace(
                base_cfg,
                land_shape=(new_h, new_w),
                init_member_num=new_members,
            )


__all__ = [
    "AXIS_LABELS",
    "MULTIVERSE_AXIS_PRESETS",
    "MultiverseRunner",
]
