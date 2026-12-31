"""Command-line runner for the Evolutionary (non-LLM) Leviathan."""

from __future__ import annotations

import os

# Avoid OpenBLAS multi-thread overhead on small population relationship matrices
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from dataclasses import replace
import json
from typing import Any, Dict, Optional, Sequence, Tuple

from evolutionary.analyzer import Analyzer
from evolutionary.config import (
    DEFAULT_PRESET,
    PRESET_NAMES,
    SimulationConfig,
    VALID_LEARNING_MODES,
    VALID_MUTATION_MODES,
    VALID_TERRAIN_PRESETS,
)
from evolutionary.engine import Engine


def _parse_land_shape(spec: str) -> Tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected WxH grid spec (e.g. 15x15), got: {spec!r}")
    return int(parts[0]), int(parts[1])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the non-LLM programmatic Evolutionary Leviathan simulation.",
    )
    parser.add_argument(
        "--preset",
        type=str,
        choices=PRESET_NAMES,
        default=DEFAULT_PRESET,
        help="Starting world preset (default: %(default)s). Other flags override preset values.",
    )
    parser.add_argument("--members", type=int, default=None, help="Initial population (preset if omitted)")
    parser.add_argument("--land", type=_parse_land_shape, default=None, help="Grid size WxH (preset if omitted)")
    parser.add_argument("--rounds", type=int, default=50, help="Number of rounds to simulate (default: 50)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--terrain",
        type=str,
        choices=VALID_TERRAIN_PRESETS,
        default=None,
        help="Spatial terrain preset (flat, oases, mountain_split, archipelago, gradient)",
    )
    parser.add_argument(
        "--learning",
        action="store_true",
        help="Enable opt-in within-lifetime adaptive learning (Baldwin mode unless --learning-mode is set)",
    )
    parser.add_argument(
        "--learning-mode",
        type=str,
        choices=VALID_LEARNING_MODES,
        default=None,
        help="Within-lifetime learning mode: none, baldwin, or lamarckian",
    )
    parser.add_argument(
        "--mutation-mode",
        type=str,
        choices=VALID_MUTATION_MODES,
        default=None,
        help="Mutation operator: sparse_gaussian or legacy_uniform",
    )
    parser.add_argument("--mutation-rate", type=float, default=None, help="Per-gene mutation probability in sparse_gaussian mode")
    parser.add_argument("--mutation-sigma", type=float, default=None, help="Gaussian mutation std in sparse_gaussian mode")
    parser.add_argument("--parameter-influence", type=float, default=None, help="Cultural parameter absorption rate on offers")
    parser.add_argument("--threshold", type=float, default=None, help="Inner-product decision threshold")
    parser.add_argument("--color-visible", action=argparse.BooleanOptionalAction, default=None, help="Whether agents can observe team color")
    parser.add_argument("--color-adopt-prob", type=float, default=None, help="Probability gift receiver adopts giver's team color")
    parser.add_argument("--free-genome-bounds", action=argparse.BooleanOptionalAction, default=None, help="Relax all 23 gene inputs to [-1, 1]")
    parser.add_argument("--loot-efficiency", type=float, default=None, help="Fraction of raided cargo gained by attacker")
    parser.add_argument("--attack-cost", type=float, default=None, help="Attacker vitality cost per raid")
    parser.add_argument("--retaliation-rate", type=float, default=None, help="Surviving defender retaliation damage fraction")
    parser.add_argument("--trade-synergy", type=float, default=None, help="Multiplier on cargo received via gift/trade")
    parser.add_argument("--seasonal-amplitude", type=float, default=None, help="Seasonal harvest modulation amplitude (0..0.45)")
    parser.add_argument("--prob-fight", type=float, default=None, help="Fight interaction probability")
    parser.add_argument("--prob-trade", type=float, default=None, help="Trade interaction probability")
    parser.add_argument("--prob-land", type=float, default=None, help="Land gift probability")
    parser.add_argument("--prob-reproduce", type=float, default=None, help="Reproduction probability")
    parser.add_argument("--save-dir", type=str, default=None, help="Optional directory for logs and pickled snapshots")
    parser.add_argument("--save-period", type=int, default=0, help="Save island pickle every N rounds (default: 0 = off)")
    parser.add_argument("--report-every", type=int, default=10, help="Print progress every N rounds (default: 10)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit final summary as JSON")
    return parser


def build_config_from_args(args: argparse.Namespace) -> SimulationConfig:
    """Build the selected preset with any explicit CLI overrides."""
    base = SimulationConfig.preset(args.preset)
    overrides: Dict[str, Any] = {
        "rounds": int(args.rounds),
        "random_seed": int(args.seed),
        "record_path": args.save_dir,
        "save_period": int(args.save_period),
    }

    optional_map = (
        ("members", "init_member_num"),
        ("land", "land_shape"),
        ("terrain", "terrain_preset"),
        ("mutation_mode", "mutation_mode"),
        ("mutation_rate", "mutation_rate"),
        ("mutation_sigma", "mutation_sigma"),
        ("parameter_influence", "parameter_influence"),
        ("threshold", "decision_threshold"),
        ("color_visible", "color_visible"),
        ("color_adopt_prob", "color_adopt_prob"),
        ("free_genome_bounds", "free_genome_bounds"),
        ("loot_efficiency", "loot_efficiency"),
        ("attack_cost", "attack_cost"),
        ("retaliation_rate", "retaliation_rate"),
        ("trade_synergy", "trade_synergy"),
        ("seasonal_amplitude", "seasonal_amplitude"),
        ("prob_fight", "prob_fight"),
        ("prob_trade", "prob_trade"),
        ("prob_land", "prob_land"),
        ("prob_reproduce", "prob_reproduce"),
    )
    for arg_name, cfg_field in optional_map:
        val = getattr(args, arg_name, None)
        if val is not None:
            overrides[cfg_field] = val

    if args.learning_mode is not None:
        overrides["learning_mode"] = args.learning_mode
        overrides["enable_learning"] = args.learning_mode != "none"
    elif args.learning:
        overrides["enable_learning"] = True
        overrides["learning_mode"] = "baldwin"

    return replace(base, **overrides)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config = build_config_from_args(args)
    engine = Engine(config=config)

    def _on_round(summary, _island):
        if args.as_json:
            return
        r = summary["round"]
        if args.report_every > 0 and (r % args.report_every == 0 or r == args.rounds - 1):
            print(
                f"Round {r:4d} | pop={summary['population']:3d} "
                f"(+{summary['births']}/-{summary['deaths']}) | "
                f"gen={summary['mean_generation']:.2f} | "
                f"groups={summary['color_groups']:2d} (dom={summary['dominant_color_share']:.0%}) | "
                f"clr={summary.get('clear_density', 0.0):.2f} | "
                f"atk={summary['attack_total']:6.1f} offer={summary['benefit_total']:6.1f} | "
                f"gini={summary['gini_wealth']:.3f}"
            )

    history = engine.run(on_round=_on_round)
    analyzer = Analyzer(engine.island)
    final_summary = {
        "rounds_completed": len(history),
        "final_population": engine.island.current_member_num,
        "total_members_ever": len(engine.island.all_members),
        "gene_variance": analyzer.gene_variance(),
        "color_clusters": analyzer.color_clusters(),
        "last_round": history[-1] if history else None,
    }

    if args.as_json:
        print(json.dumps(final_summary, indent=2, default=str))
    else:
        clusters = final_summary["color_clusters"]
        group_label = "lineages" if not config.color_schisms and config.color_adopt_prob == 0.0 else "coalitions"
        print(
            f"\nDone after {final_summary['rounds_completed']} rounds: "
            f"pop={final_summary['final_population']} "
            f"(total ever={final_summary['total_members_ever']}), "
            f"{group_label}={clusters['num_groups']} "
            f"(dominant={clusters['largest_group_share']:.1%})."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
