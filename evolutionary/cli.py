"""Command-line runner for the Evolutionary (non-LLM) Leviathan."""

from __future__ import annotations

import argparse
import json
from typing import Optional, Sequence, Tuple

from evolutionary.analyzer import Analyzer
from evolutionary.engine import Engine, SimulationConfig


def _parse_land_shape(spec: str) -> Tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected WxH grid spec (e.g. 15x15), got: {spec!r}")
    return int(parts[0]), int(parts[1])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the non-LLM programmatic Evolutionary Leviathan simulation.",
    )
    parser.add_argument("--members", type=int, default=30, help="Initial population (default: 30)")
    parser.add_argument("--land", type=_parse_land_shape, default=(15, 15), help="Grid size WxH (default: 15x15)")
    parser.add_argument("--rounds", type=int, default=50, help="Number of rounds to simulate (default: 50)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--learning",
        action="store_true",
        help="Enable opt-in within-lifetime adaptive learning and strategy profiles (off by default)",
    )
    parser.add_argument(
        "--parameter-influence",
        type=float,
        default=None,
        help="Cultural parameter absorption rate on offers (default: Member._PARAMETER_INFLUENCE)",
    )
    parser.add_argument("--threshold", type=float, default=1.0, help="Inner-product decision threshold (default: 1.0)")
    parser.add_argument("--prob-fight", type=float, default=1.0, help="Fight interaction probability (default: 1.0)")
    parser.add_argument("--prob-trade", type=float, default=1.0, help="Trade interaction probability (default: 1.0)")
    parser.add_argument("--prob-land", type=float, default=1.0, help="Land gift probability (default: 1.0)")
    parser.add_argument("--prob-reproduce", type=float, default=1.0, help="Reproduction probability (default: 1.0)")
    parser.add_argument("--save-dir", type=str, default=None, help="Optional directory for logs and pickled snapshots")
    parser.add_argument("--save-period", type=int, default=0, help="Save island pickle every N rounds (default: 0 = off)")
    parser.add_argument("--report-every", type=int, default=10, help="Print progress every N rounds (default: 10)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit final summary as JSON")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config = SimulationConfig(
        init_member_num=args.members,
        land_shape=args.land,
        rounds=args.rounds,
        random_seed=args.seed,
        enable_learning=args.learning,
        parameter_influence=args.parameter_influence,
        decision_threshold=args.threshold,
        prob_fight=args.prob_fight,
        prob_trade=args.prob_trade,
        prob_land=args.prob_land,
        prob_reproduce=args.prob_reproduce,
        record_path=args.save_dir,
        save_period=args.save_period,
    )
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
        print(
            f"\nDone after {final_summary['rounds_completed']} rounds: "
            f"pop={final_summary['final_population']} "
            f"(total ever={final_summary['total_members_ever']}), "
            f"coalitions={clusters['num_groups']} "
            f"(dominant={clusters['largest_group_share']:.1%})."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
