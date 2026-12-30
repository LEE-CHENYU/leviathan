"""Non-LLM programmatic Evolutionary Leviathan package."""

from __future__ import annotations

from typing import Any

from evolutionary.analyzer import Analyzer, Tracer
from evolutionary.config import PRESET_METADATA, PRESET_NAMES, SimulationConfig
from evolutionary.engine import Engine
from evolutionary.island import Island
from evolutionary.land import Land
from evolutionary.member import ARCHETYPES, Member, colored, make_archetype_params

__all__ = [
    "ARCHETYPES",
    "Analyzer",
    "Chronicle",
    "Engine",
    "Island",
    "Land",
    "Member",
    "PRESET_METADATA",
    "PRESET_NAMES",
    "SimulationConfig",
    "Tracer",
    "build_frame_metadata",
    "build_frame_snapshot",
    "colored",
    "inspect_member",
    "make_archetype_params",
    "pack_binary_frame",
    "unpack_binary_frame",
]


def __getattr__(name: str) -> Any:
    if name == "Chronicle":
        from evolutionary.chronicle import Chronicle

        return Chronicle
    if name in (
        "build_frame_metadata",
        "build_frame_snapshot",
        "pack_binary_frame",
        "unpack_binary_frame",
        "inspect_member",
    ):
        from evolutionary import snapshot

        if name == "build_frame_snapshot":
            return getattr(snapshot, "build_frame_snapshot", snapshot.build_frame_metadata)
        return getattr(snapshot, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
