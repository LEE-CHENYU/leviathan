"""Thread-safe live controller for the Evolutionary Leviathan Playable Sandbox."""

from __future__ import annotations

from dataclasses import replace
import math
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from evolutionary.chronicle import Chronicle, _clip_rgb
from evolutionary.config import DEFAULT_PRESET, PRESET_METADATA, SimulationConfig
from evolutionary.engine import Engine
from evolutionary.member import Member
from evolutionary.snapshot import (
    _extract_laws,
    build_frame_metadata,
    build_member_roster,
    inspect_member as snapshot_inspect_member,
    pack_binary_frame,
)
from sandbox.multiverse import MULTIVERSE_AXIS_PRESETS, MultiverseRunner


PRESET_INFO: List[Dict[str, str]] = [
    {
        "id": "minimal",
        "name": PRESET_METADATA["minimal"]["label"],
        "description": PRESET_METADATA["minimal"]["description"],
        "terrain_preset": SimulationConfig.preset("minimal").terrain_preset,
    },
    {
        "id": "modern",
        "name": "Modern Balanced",
        "description": "Balanced raids, trade bonuses, fertile oases, and gentle seasons.",
        "terrain_preset": "oases",
    },
    {
        "id": "silk_road",
        "name": "Silk Roads",
        "description": "Lower border thresholds and higher trade bonuses spark long-range trade highways.",
        "terrain_preset": "flat",
    },
    {
        "id": "tribal_wars",
        "name": "Tribal Wars",
        "description": "Strong team colors, rapid gift persuasion, lucrative raids, and dramatic betrayals.",
        "terrain_preset": "flat",
    },
    {
        "id": "mountain_divide",
        "name": "Mountain Divide",
        "description": "A central mountain range splits the island into two separately evolving worlds.",
        "terrain_preset": "mountain_split",
    },
    {
        "id": "classic",
        "name": "Legacy Classic",
        "description": "Original austere physics with scorched-earth raids and blind team colors.",
        "terrain_preset": "flat",
    },
]

ARCHETYPE_INFO: List[Dict[str, str]] = [
    {"id": "raider", "name": "Raider", "description": "Aggressive neighbor who attacks often and keeps borders shut."},
    {"id": "trader", "name": "Trader", "description": "Generous gifter who opens borders and spreads peaceful habits."},
    {"id": "parochial_altruist", "name": "Tribe Defender", "description": "Kind to same-color teammates but fiercely hostile to outsiders."},
    {"id": "trojan_betrayer", "name": "Trojan Betrayer", "description": "Preys on teammates from inside large coalitions."},
    {"id": "builder", "name": "Builder", "description": "Peaceful homesteader focused on families, open borders, and land sharing."},
]

TOUR_CHAPTERS: List[Dict[str, Any]] = [
    {
        "id": "neighbors_raids",
        "number": 1,
        "title": "1. Neighbors & Raids",
        "summary": (
            "With team colors turned off, creatures rely only on health, food, and past grudges to decide when to raid. "
            "Click any creature to open its Glass Brain and watch how raid costs and fight-back risk shape behavior."
        ),
        "recommended_lens": "empires",
        "preset": "modern",
        "config_overrides": {
            "land_shape": (18, 18),
            "init_member_num": 24,
            "random_seed": 101,
            "terrain_preset": "flat",
            "color_visible": False,
            "parameter_influence": 0.0,
            "loot_efficiency": 0.80,
            "attack_cost": 1.5,
            "retaliation_rate": 0.25,
            "trade_synergy": 1.05,
            "seasonal_amplitude": 0.0,
            "free_genome_bounds": True,
        },
        "drop_archetypes": [],
    },
    {
        "id": "team_colors",
        "number": 2,
        "title": "2. Team Colors & Persuasion",
        "summary": (
            "Gifting food spreads both team colors and peaceful habits across fertile oases. "
            "Watch colorful coalitions take root — then toggle Team Color Sight off in World Laws to test if peace holds."
        ),
        "recommended_lens": "empires",
        "preset": "modern",
        "config_overrides": {
            "land_shape": (22, 22),
            "init_member_num": 32,
            "random_seed": 202,
            "terrain_preset": "oases",
            "color_visible": True,
            "color_adopt_prob": 1.0,
            "parameter_influence": 0.08,
            "trade_synergy": 1.20,
            "loot_efficiency": 0.70,
            "attack_cost": 2.0,
            "seasonal_amplitude": 0.10,
            "free_genome_bounds": True,
        },
        "drop_archetypes": [],
    },
    {
        "id": "insider_betrayal",
        "number": 3,
        "title": "3. Insider Betrayal",
        "summary": (
            "Big peaceful coalitions attract disguised raiders who strike from inside the team and shatter banners into fresh colors. "
            "Switch to Secret Personalities (key 4) to spot red raiders hiding inside green teams before a schism erupts."
        ),
        "recommended_lens": "genes",
        "preset": "tribal_wars",
        "config_overrides": {
            "land_shape": (22, 22),
            "init_member_num": 32,
            "random_seed": 303,
            "terrain_preset": "flat",
            "color_visible": True,
            "color_adopt_prob": 0.95,
            "fresh_schism_color": True,
            "parameter_influence": 0.10,
            "loot_efficiency": 0.85,
            "attack_cost": 1.2,
            "retaliation_rate": 0.20,
            "free_genome_bounds": True,
        },
        "drop_archetypes": [
            ("trojan_betrayer", 7, 7),
            ("trojan_betrayer", 14, 14),
        ],
    },
    {
        "id": "open_borders",
        "number": 4,
        "title": "4. Open-Border Highways",
        "summary": (
            "When neighbors trust each other enough to grant passage, trade leaps across multiple territories in a single round. "
            "Press key 2 for the Silk Roads lens to watch glowing open-border corridors weave across the island."
        ),
        "recommended_lens": "silk_roads",
        "preset": "silk_road",
        "config_overrides": {
            "land_shape": (24, 24),
            "init_member_num": 36,
            "random_seed": 404,
            "terrain_preset": "oases",
            "decision_threshold": 0.60,
            "trade_synergy": 1.30,
            "parameter_influence": 0.05,
            "attack_cost": 2.5,
            "loot_efficiency": 0.60,
            "free_genome_bounds": True,
        },
        "drop_archetypes": [],
    },
    {
        "id": "mountain_divide",
        "number": 5,
        "title": "5. Mountain Divide",
        "summary": (
            "An impassable mountain range splits the island into two isolated hemispheres evolving different customs under shifting seasons. "
            "Let both sides diverge for 20 rounds, then grab the Carve Pass brush to open a canyon and watch worlds collide."
        ),
        "recommended_lens": "empires",
        "preset": "mountain_divide",
        "config_overrides": {
            "land_shape": (24, 24),
            "init_member_num": 36,
            "random_seed": 505,
            "terrain_preset": "mountain_split",
            "seasonal_amplitude": 0.15,
            "loot_efficiency": 0.75,
            "attack_cost": 2.0,
            "trade_synergy": 1.15,
            "free_genome_bounds": True,
        },
        "drop_archetypes": [],
    },
]


def _public_chapters() -> List[Dict[str, Any]]:
    return [
        {
            "id": ch["id"],
            "number": ch["number"],
            "title": ch["title"],
            "summary": ch["summary"],
            "recommended_lens": ch["recommended_lens"],
            "preset": ch["preset"],
        }
        for ch in TOUR_CHAPTERS
    ]


class SandboxSession:
    """Thread-safe controller wrapping Engine, Chronicle, Specimen Freezer, and Multiverse."""

    def __init__(
        self,
        config: Optional[SimulationConfig] = None,
        *,
        preset: str = DEFAULT_PRESET,
        paused: bool = True,
        fps: float = 8.0,
    ) -> None:
        self.lock = threading.RLock()
        self.paused: bool = bool(paused)
        self.fps: float = float(max(0.5, min(30.0, fps)))
        self.preset_name: str = str(preset or DEFAULT_PRESET).strip().lower()
        self.active_chapter: Optional[str] = None

        self.chronicle = Chronicle(max_events=160, replay_capacity=120, trace_capacity=300)
        self.multiverse = MultiverseRunner()
        self._freezer: Dict[str, Dict[str, Any]] = {}
        self._freezer_counter: int = 0

        self._cached_frame: Optional[bytes] = None
        self._frame_dirty: bool = True
        self._control_seq: int = 0
        self._frame_seq: int = 0

        if config is None:
            try:
                config = SimulationConfig.preset(self.preset_name)
            except (ValueError, KeyError):
                self.preset_name = DEFAULT_PRESET
                config = SimulationConfig.preset(DEFAULT_PRESET)

        self.engine = Engine(config=config)
        self._record_current_frame()

    # ── Internal frame caching & replay capture ──────────────────────────────

    def _invalidate_cache(self) -> None:
        self._frame_seq += 1
        self._frame_dirty = True
        self._cached_frame = None

    def _record_current_frame(self) -> bytes:
        round_num = int(self.engine.island.current_round)
        frame = self.chronicle.capture_replay_frame(
            round_num,
            lambda: pack_binary_frame(
                self.engine.island,
                chronicle=self.chronicle,
                paused=self.paused,
                fps=self.fps,
                control_seq=self._control_seq,
            ),
        )
        self._frame_seq += 1
        self._cached_frame = frame
        self._frame_dirty = False
        return frame

    def _recreate_engine(
        self,
        config: SimulationConfig,
        *,
        preset_name: Optional[str] = None,
        active_chapter: Optional[str] = None,
    ) -> None:
        self.engine = Engine(config=config)
        self.chronicle.reset()
        if preset_name is not None:
            self.preset_name = preset_name
        self.active_chapter = active_chapter
        self._invalidate_cache()
        self._record_current_frame()

    # ── Simulation Stepping & Frame Access ───────────────────────────────────

    def step(self, steps: int = 1) -> bytes:
        """Advance the live simulation by `steps` rounds and return the latest LVF1 frame."""
        with self.lock:
            n = max(1, min(50, int(steps)))
            for _ in range(n):
                if self.engine.island.current_member_num <= 0:
                    break
                self.engine.step()
                self.chronicle.observe(self.engine.island)
                self._record_current_frame()
            return self.get_frame_bytes()

    def step_if_playing(self) -> Optional[Tuple[int, bytes]]:
        """Advance one round only while unpaused and populated; return (frame_seq, frame_bytes) or None."""
        with self.lock:
            if self.paused or self.engine.island.current_member_num <= 0:
                return None
            self.engine.step()
            self.chronicle.observe(self.engine.island)
            frame = self._record_current_frame()
            return self._frame_seq, frame

    def get_versioned_frame(self) -> Tuple[int, Optional[bytes]]:
        """Return (frame_seq, current live LVF1 frame bytes) atomically under the session lock."""
        with self.lock:
            frame = self.get_frame_bytes()
            return self._frame_seq, frame

    def get_frame_bytes(self, round_num: Optional[int] = None) -> Optional[bytes]:
        """Return current live LVF1 frame bytes, or a historical replay frame if `round_num` is set."""
        with self.lock:
            if round_num is not None:
                r = int(round_num)
                frame = self.chronicle.get_replay_frame(r)
                if frame is not None:
                    return frame
                if r == int(self.engine.island.current_round):
                    return self._record_current_frame()
                return None
            if not self._frame_dirty and self._cached_frame is not None:
                return self._cached_frame
            frame = pack_binary_frame(
                self.engine.island,
                chronicle=self.chronicle,
                paused=self.paused,
                fps=self.fps,
                control_seq=self._control_seq,
            )
            self._cached_frame = frame
            self._frame_dirty = False
            return frame

    def get_replay_frame(self, round_num: int) -> Optional[bytes]:
        return self.get_frame_bytes(round_num=round_num)

    def get_metadata(self) -> Dict[str, Any]:
        with self.lock:
            return build_frame_metadata(
                self.engine.island,
                chronicle=self.chronicle,
                paused=self.paused,
                fps=self.fps,
                control_seq=self._control_seq,
            )

    def get_state_payload(self, *, websockets_available: bool = False) -> Dict[str, Any]:
        with self.lock:
            return {
                "metadata": self.get_metadata(),
                "presets": PRESET_INFO,
                "tour_chapters": _public_chapters(),
                "freezer": self.list_freezer(),
                "preset": self.preset_name,
                "active_chapter": self.active_chapter,
                "websockets_available": bool(websockets_available),
                "multiverse_presets": MULTIVERSE_AXIS_PRESETS,
                "archetypes": ARCHETYPE_INFO,
            }

    # ── Playback, Reset, Presets, and Guided Tour Chapters ───────────────────

    def _build_config_with_overrides(
        self,
        preset_name: Optional[str],
        params: Dict[str, Any],
    ) -> Tuple[SimulationConfig, str]:
        base_name = str(preset_name or self.preset_name or DEFAULT_PRESET).strip().lower()
        if base_name == "arena":
            base_name = "modern"

        overrides: Dict[str, Any] = {}
        if params.get("seed") is not None:
            overrides["random_seed"] = int(params["seed"])
        elif params.get("random_seed") is not None:
            overrides["random_seed"] = int(params["random_seed"])

        rows = params.get("rows")
        cols = params.get("cols")
        if params.get("land_shape") is not None:
            ls = params["land_shape"]
            rows, cols = int(ls[0]), int(ls[1])
        if rows is not None or cols is not None:
            cur_h, cur_w = self.engine.config.land_shape
            h = max(6, min(64, int(rows if rows is not None else cur_h)))
            w = max(6, min(64, int(cols if cols is not None else cur_w)))
            overrides["land_shape"] = (h, w)

        members = params.get("members")
        if members is None:
            members = params.get("init_member_num")
        if members is not None:
            overrides["init_member_num"] = max(2, int(members))

        if params.get("terrain_preset"):
            overrides["terrain_preset"] = str(params["terrain_preset"])

        try:
            cfg = SimulationConfig.preset(base_name, **overrides)
        except (ValueError, KeyError):
            base_name = DEFAULT_PRESET
            cfg = SimulationConfig.preset(DEFAULT_PRESET, **overrides)

        # Ensure init_member_num strictly fits inside land_shape
        max_members = max(2, cfg.land_shape[0] * cfg.land_shape[1] - 2)
        if cfg.init_member_num > max_members:
            cfg = replace(cfg, init_member_num=max_members)

        return cfg, base_name

    def load_chapter(self, chapter_ref: Any) -> Dict[str, Any]:
        """Load one of the 5 curated plain-English Guided Tour chapters."""
        with self.lock:
            chapter = None
            ref_str = str(chapter_ref).strip().lower()
            aliases = {
                "silk_roads": "open_borders",
                "silk_road": "open_borders",
            }
            ref_str = aliases.get(ref_str, ref_str)
            for ch in TOUR_CHAPTERS:
                if (
                    ch["id"].lower() == ref_str
                    or str(ch["number"]) == ref_str
                    or f"ch{ch['number']}" == ref_str
                ):
                    chapter = ch
                    break
            if chapter is None:
                raise ValueError(f"Unknown tour chapter: {chapter_ref!r}")

            cfg = SimulationConfig.preset(chapter["preset"], **chapter["config_overrides"])
            self._control_seq += 1
            self._recreate_engine(cfg, preset_name=chapter["preset"], active_chapter=chapter["id"])

            # Optional chapter-specific setup drops (e.g., Trojan Betrayers in Chapter 3)
            for arch, r, c in chapter.get("drop_archetypes", ()):
                try:
                    self.engine.island.apply_brush("drop_archetype", int(r), int(c), radius=1.0, archetype=str(arch))
                except Exception:
                    pass
            self._record_current_frame()

            return {
                "ok": True,
                "round": int(self.engine.island.current_round),
                "paused": self.paused,
                "fps": self.fps,
                "control_seq": self._control_seq,
                "replay_available_rounds": self.chronicle.replay_range(),
                "preset": self.preset_name,
                "active_chapter": self.active_chapter,
                "chapter": {
                    "id": chapter["id"],
                    "number": chapter["number"],
                    "title": chapter["title"],
                    "summary": chapter["summary"],
                    "recommended_lens": chapter["recommended_lens"],
                },
            }

    def handle_control(self, cmd: str, **params: Any) -> Dict[str, Any]:
        """Handle playback, step, reset, preset, speed, and tour chapter commands."""
        action = str(cmd or "").strip().lower()
        # Signal pause immediately before waiting on `self.lock` so an in-flight step
        # never packs a stale `paused=False` frame or allows another tick to start.
        if action == "pause":
            self.paused = True

        with self.lock:
            if action in ("chapter", "tour"):
                chapter_ref = params.get("chapter_id")
                if chapter_ref is None:
                    chapter_ref = params.get("chapter")
                if chapter_ref is None:
                    raise ValueError("chapter command requires 'chapter_id' or 'chapter'")
                if params.get("fps") is not None:
                    self.fps = float(max(0.5, min(30.0, float(params["fps"]))))
                return self.load_chapter(chapter_ref)

            if action == "speed" and params.get("fps") is None:
                raise ValueError("speed command requires 'fps'")

            if action not in ("play", "pause", "toggle", "speed", "step", "reset", "preset"):
                raise ValueError(f"Unknown control command: {cmd!r}")

            if params.get("fps") is not None:
                self.fps = float(max(0.5, min(30.0, float(params["fps"]))))

            self._control_seq += 1

            if action == "play":
                self.paused = False
                self._invalidate_cache()
            elif action == "pause":
                self.paused = True
                self._invalidate_cache()
            elif action == "toggle":
                self.paused = not self.paused
                self._invalidate_cache()
            elif action == "speed":
                self._invalidate_cache()
            elif action == "step":
                steps = int(params.get("steps", 1) or 1)
                self.step(steps=steps)
            elif action in ("reset", "preset"):
                preset_arg = params.get("preset")
                if action == "reset" and preset_arg is None:
                    # Preserve current laws when simply resetting with same/new seed unless preset specified
                    cur = self.engine.config
                    seed = params.get("seed", params.get("random_seed"))
                    rows = params.get("rows")
                    cols = params.get("cols")
                    members = params.get("members", params.get("init_member_num"))
                    terrain = params.get("terrain_preset")
                    h = max(6, min(64, int(rows))) if rows is not None else cur.land_shape[0]
                    w = max(6, min(64, int(cols))) if cols is not None else cur.land_shape[1]
                    mem_n = max(2, int(members)) if members is not None else cur.init_member_num
                    mem_n = min(mem_n, max(2, h * w - 2))
                    cfg = replace(
                        cur,
                        land_shape=(h, w),
                        init_member_num=mem_n,
                        random_seed=int(seed) if seed is not None else cur.random_seed,
                        terrain_preset=str(terrain) if terrain else cur.terrain_preset,
                    )
                    self._recreate_engine(cfg, preset_name=self.preset_name, active_chapter=None)
                else:
                    cfg, resolved_name = self._build_config_with_overrides(preset_arg, params)
                    self._recreate_engine(cfg, preset_name=resolved_name, active_chapter=None)
                if params.get("pause_on_reset"):
                    self.paused = True
                    self._invalidate_cache()

            return {
                "ok": True,
                "round": int(self.engine.island.current_round),
                "paused": self.paused,
                "fps": self.fps,
                "control_seq": self._control_seq,
                "replay_available_rounds": self.chronicle.replay_range(),
                "preset": self.preset_name,
                "active_chapter": self.active_chapter,
            }

    # ── Live World Laws, Brushes, Glass Brain, and Gene Splicer ──────────────

    def update_world_laws(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """Hot-update World Laws on the running island without resetting."""
        with self.lock:
            clean_updates = dict(updates or {})
            if clean_updates:
                self.engine.island.update_world_laws(**clean_updates)
                # Keep engine.config synchronized with island.config
                if hasattr(self.engine.island, "config"):
                    self.engine.config = self.engine.island.config
                self._record_current_frame()
            return _extract_laws(self.engine.island)

    def apply_brush(
        self,
        kind: str,
        r: int,
        c: int,
        radius: float = 1.5,
        archetype: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Apply a tactile God-Mode mouse brush onto the live island."""
        with self.lock:
            res = self.engine.island.apply_brush(
                str(kind),
                int(r),
                int(c),
                radius=float(radius),
                archetype=archetype,
            )
            self.chronicle.sync_live_events(self.engine.island)
            self._record_current_frame()
            if isinstance(res, dict):
                out = dict(res)
                if "affected" not in out:
                    out["affected"] = int(
                        out.get("tiles_affected", out.get("affected_tiles", out.get("count", 1)))
                    )
                out["ok"] = True
                return out
            return {"ok": True, "affected": int(res) if isinstance(res, (int, float)) else 1}

    def inspect_member(self, member_id: int) -> Dict[str, Any]:
        with self.lock:
            return snapshot_inspect_member(self.engine.island, int(member_id), chronicle=self.chronicle)

    def get_history(
        self,
        *,
        round_num: Optional[int] = None,
        from_round: Optional[int] = None,
        to_round: Optional[int] = None,
        member_id: Optional[int] = None,
        types: Optional[Sequence[str]] = None,
        limit: int = 200,
    ) -> Dict[str, Any]:
        """Return structured forensic history for a single round or filtered cross-round timeline."""
        with self.lock:
            return self.chronicle.query_history(
                round_num=round_num,
                from_round=from_round,
                to_round=to_round,
                member_id=member_id,
                types=types,
                limit=limit,
            )

    def get_member_roster(self) -> List[Dict[str, Any]]:
        """Return all living and deceased creatures with status, upkeep, and death summaries."""
        with self.lock:
            return build_member_roster(self.engine.island, chronicle=self.chronicle)

    def splice_member_gene(
        self,
        member_id: int,
        action: str,
        input_name: str,
        value: float,
    ) -> Dict[str, Any]:
        with self.lock:
            ok = self.engine.island.splice_member_gene(
                int(member_id),
                str(action),
                str(input_name),
                float(value),
            )
            if not ok:
                raise ValueError(
                    f"Could not splice gene ({action!r}, {input_name!r}) on member {member_id}"
                )
            self._record_current_frame()
            return {
                "ok": True,
                "inspector": self.inspect_member(int(member_id)),
            }

    # ── Specimen Freezer & Champions Arena ───────────────────────────────────

    def list_freezer(self) -> List[Dict[str, Any]]:
        with self.lock:
            out: List[Dict[str, Any]] = []
            for spec in self._freezer.values():
                out.append(
                    {
                        "id": spec["id"],
                        "label": spec["label"],
                        "name": spec["name"],
                        "coalition_name": spec["coalition_name"],
                        "rgb": list(spec["rgb"]),
                        "archetype_rgb": list(spec["archetype_rgb"]),
                        "personality_bars": dict(spec["personality_bars"]),
                        "productivity": float(spec["productivity"]),
                        "generation": int(spec["generation"]),
                        "origin_round": int(spec["origin_round"]),
                        "land_num": int(spec["land_num"]),
                    }
                )
            return out

    def freeze_member(self, member_id: int, label: Optional[str] = None) -> Dict[str, Any]:
        with self.lock:
            raw = self.engine.island.freeze_specimen(int(member_id))
            self._freezer_counter += 1
            spec_id = f"spec_{self._freezer_counter}"

            # Resolve coalition name cleanly from chronicle
            coalition_name = "Independent"
            for m in self.engine.island.all_members:
                if int(m.id) == int(member_id):
                    coalition_name = self.chronicle.coalition_name_for_member(m)
                    break

            origin_round = int(raw.get("origin_round", self.engine.island.current_round))
            base_name = str(raw.get("name", f"Creature #{member_id}"))
            display_label = str(label).strip() if label and str(label).strip() else f"{base_name} (R{origin_round})"

            stored = dict(raw)
            stored["id"] = spec_id
            stored["label"] = display_label
            stored["name"] = base_name
            stored["coalition_name"] = coalition_name
            stored["rgb"] = list(_clip_rgb(raw.get("rgb", (180, 120, 90))))
            stored["archetype_rgb"] = list(_clip_rgb(raw.get("archetype_rgb", stored["rgb"])))
            stored["personality_bars"] = dict(raw.get("personality_bars", {}))
            stored["productivity"] = float(raw.get("productivity", 17.5))
            stored["generation"] = int(raw.get("generation", 0))
            stored["origin_round"] = origin_round
            stored["land_num"] = int(raw.get("land_num", 1))

            self._freezer[spec_id] = stored
            return {
                "id": stored["id"],
                "label": stored["label"],
                "name": stored["name"],
                "coalition_name": stored["coalition_name"],
                "rgb": stored["rgb"],
                "archetype_rgb": stored["archetype_rgb"],
                "personality_bars": stored["personality_bars"],
                "productivity": stored["productivity"],
                "generation": stored["generation"],
                "origin_round": stored["origin_round"],
                "land_num": stored["land_num"],
            }

    def drop_specimen(self, specimen_id: str, r: int, c: int) -> Dict[str, Any]:
        with self.lock:
            spec = self._freezer.get(str(specimen_id))
            if spec is None:
                raise KeyError(f"Specimen {specimen_id!r} not found in freezer")
            member = self.engine.island.drop_specimen(spec, int(r), int(c))
            if member is None:
                raise RuntimeError("Could not drop specimen onto the grid")
            self.chronicle.sync_live_events(self.engine.island)
            self._record_current_frame()
            return {
                "ok": True,
                "member_id": int(member.id),
                "name": str(member.name),
                "pos": [int(r), int(c)],
            }

    def delete_specimen(self, specimen_id: str) -> bool:
        with self.lock:
            return self._freezer.pop(str(specimen_id), None) is not None

    def launch_arena(
        self,
        specimen_ids: Sequence[str],
        *,
        rows: int = 20,
        cols: int = 20,
        copies_each: int = 4,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Stage a clean head-to-head Champions Arena pitting frozen specimens against each other."""
        with self.lock:
            chosen: List[Dict[str, Any]] = []
            for sid in specimen_ids:
                spec = self._freezer.get(str(sid))
                if spec is not None:
                    chosen.append(spec)
            if not chosen:
                raise ValueError("Select at least one frozen specimen to launch an arena.")

            h = max(10, min(48, int(rows)))
            w = max(10, min(48, int(cols)))
            chosen = chosen[: min(8, max(1, h * w - 2))]
            copies = max(1, min(12, int(copies_each)))
            total_fighters = len(chosen) * copies
            while total_fighters >= h * w - 2 and copies > 1:
                copies -= 1
                total_fighters = len(chosen) * copies
            if total_fighters < 2:
                copies = 2
                total_fighters = len(chosen) * copies

            cfg = SimulationConfig(
                init_member_num=total_fighters,
                land_shape=(h, w),
                random_seed=int(seed),
                terrain_preset="flat",
                color_visible=True,
                fresh_schism_color=True,
                free_genome_bounds=True,
                loot_efficiency=0.75,
                attack_cost=1.5,
                retaliation_rate=0.25,
                trade_synergy=1.15,
                seasonal_amplitude=0.0,
                parameter_influence=0.04,
            )
            self.engine = Engine(config=cfg)
            self.chronicle.reset()
            island = self.engine.island

            # Relocate all initial members cleanly into evenly spaced team sectors
            for m in list(island.current_members):
                for loc in list(m.owned_land):
                    island._discard_land(m, loc)

            n_teams = len(chosen)
            center_r, center_c = h / 2.0, w / 2.0
            ring_radius = min(h, w) * 0.30
            occupied: set[Tuple[int, int]] = set()
            expected_len = len(Member._DECISION_INPUT_NAMES)

            slot = 0
            for team_idx, spec in enumerate(chosen):
                angle = 2.0 * math.pi * team_idx / float(max(1, n_teams))
                anchor_r = int(round(center_r + ring_radius * math.sin(angle))) % h
                anchor_c = int(round(center_c + ring_radius * math.cos(angle))) % w
                team_rgb = np.array(_clip_rgb(spec.get("rgb", (180, 120, 90))), dtype=int)
                team_cid = team_idx + 1
                team_founder_id = island.current_members[slot].id
                raw_params = spec.get("innate_params") or spec.get("parameter_dict") or {}

                # Spiral search around team anchor for `copies` distinct tiles
                team_tiles: List[Tuple[int, int]] = []
                max_rad = max(h, w)
                for rad in range(max_rad):
                    if len(team_tiles) >= copies:
                        break
                    for dr in range(-rad, rad + 1):
                        for dc in range(-rad, rad + 1):
                            if max(abs(dr), abs(dc)) != rad:
                                continue
                            tile = ((anchor_r + dr) % h, (anchor_c + dc) % w)
                            if tile not in occupied:
                                occupied.add(tile)
                                team_tiles.append(tile)
                                if len(team_tiles) >= copies:
                                    break
                        if len(team_tiles) >= copies:
                            break

                for copy_idx in range(copies):
                    m = island.current_members[slot]
                    slot += 1
                    m.name = f"{spec['name']} #{copy_idx + 1}"
                    m._color = team_rgb.copy()
                    m._current_color = team_rgb.copy()
                    if hasattr(m, "coalition_id"):
                        m.coalition_id = team_cid
                    if hasattr(m, "founder_id"):
                        m.founder_id = team_founder_id
                    m.productivity = float(spec.get("productivity", m.productivity))
                    m.vitality = 80.0
                    m.cargo = 45.0
                    m.age = 22
                    m.generation = int(spec.get("generation", 0))

                    for act in Member._DECISION_NAMES:
                        if act in raw_params:
                            arr = np.asarray(raw_params[act], dtype=float).copy()
                            if arr.size < expected_len:
                                arr = np.concatenate([arr, np.zeros(expected_len - arr.size, dtype=float)])
                            elif arr.size > expected_len:
                                arr = arr[:expected_len]
                            if hasattr(m, "innate_params"):
                                m.innate_params[act] = arr.copy()
                            if hasattr(m, "learned_params"):
                                m.learned_params[act] = np.zeros_like(arr)
                            m.parameter_dict[act] = arr.copy()

                    island._acquire_land(m, team_tiles[copy_idx])

            # Neutral fair starting relationships & fresh reward snapshots for arena
            n_cur = island.current_member_num
            for key in list(island.relationship_dict.keys()):
                mat = np.zeros((n_cur, n_cur), dtype=float)
                np.fill_diagonal(mat, np.nan)
                island.relationship_dict[key] = mat
            if hasattr(island, "invalidate_overlap_cache"):
                island.invalidate_overlap_cache()
            if hasattr(island, "_next_coalition_seq"):
                island._next_coalition_seq = max(int(island._next_coalition_seq), n_teams + 1)
            if hasattr(island, "_round_snapshot"):
                island._round_snapshot = {
                    m.id: (m.vitality, m.cargo, m.land_num)
                    for m in island.current_members
                }

            self.preset_name = "arena"
            self.active_chapter = None
            self._control_seq += 1
            self._invalidate_cache()
            self._record_current_frame()

            return {
                "ok": True,
                "round": int(island.current_round),
                "population": int(island.current_member_num),
                "preset": "arena",
                "control_seq": self._control_seq,
            }

    # ── Multiverse Wrappers ──────────────────────────────────────────────────

    def start_multiverse(self, **kwargs: Any) -> Dict[str, Any]:
        return self.multiverse.start(**kwargs)

    def step_multiverse(self, rounds: int = 5) -> Dict[str, Any]:
        return self.multiverse.step(rounds=rounds)

    def get_multiverse_state(self) -> Dict[str, Any]:
        return self.multiverse.state()

    def promote_multiverse_cell(
        self,
        row: int,
        col: int,
        *,
        scale_up: bool = True,
    ) -> Dict[str, Any]:
        with self.lock:
            cfg = self.multiverse.get_promote_config(int(row), int(col), scale_up=bool(scale_up))
            self._control_seq += 1
            self._recreate_engine(cfg, preset_name=self.multiverse.base_preset, active_chapter=None)
            return {
                "ok": True,
                "round": int(self.engine.island.current_round),
                "row": int(row),
                "col": int(col),
                "laws": _extract_laws(self.engine.island),
                "control_seq": self._control_seq,
            }


__all__ = [
    "ARCHETYPE_INFO",
    "PRESET_INFO",
    "SandboxSession",
    "TOUR_CHAPTERS",
]
