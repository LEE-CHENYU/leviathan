#!/usr/bin/env python3
"""Targeted verification probes: no-timeout L=32/40 survival & round-1 learning heuristic confound."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evolutionary.config import SimulationConfig
from evolutionary.engine import Engine
from evolutionary.member import Member
from scripts.explore.foundational_sweeps import OUT_DIR, save_h5_with_scales, simulate_forensic


def _run_large_worker(task: Tuple[Any, ...]) -> Tuple[Any, Dict[str, Any]]:
    tag, L, rname, rkw, seed, rounds = task
    n0 = max(6, int(round((L * L) / 16.0)))
    res = simulate_forensic(
        {**rkw, "land_shape": (L, L), "init_member_num": n0, "random_seed": seed},
        rounds=rounds,
        count_rebuilds=True,
        time_budget_s=180.0,
    )
    return tag, res


def probe_round1_heuristic_confound(n_seeds: int = 20) -> Dict[str, float]:
    """Compare round-1 actions of learning_mode='none' vs 'baldwin' on IDENTICAL round-0 states.

    Before round 1 finishes, `apply_reward_update` has NEVER been called (`learned_params == 0`).
    Any difference at round 1 comes 100% from hardcoded learning heuristics (_STRATEGY_PROFILES,
    _target_scale color bonus, _update_adaptive_scales).
    """
    diffs = {k: [] for k in ("atk_none", "atk_bald", "ben_none", "ben_bald", "clr_none", "clr_bald")}
    for s in range(n_seeds):
        base = dict(
            land_shape=(24, 24),
            init_member_num=36,
            rounds=5,
            random_seed=s,
            free_genome_bounds=True,
            terrain_preset="flat",
            attack_cost=12.0,
            retaliation_rate=0.25,
        )
        e0 = Engine(config=SimulationConfig(learning_mode="none", **base))
        e1 = Engine(config=SimulationConfig(learning_mode="baldwin", **base))
        # Synchronize exact initial members & relationships so ONLY learning heuristics differ
        for m0, m1 in zip(e0.island.current_members, e1.island.current_members):
            for act in Member._DECISION_NAMES:
                m1.innate_params[act] = m0.innate_params[act].copy()
                m1.learned_params[act] = np.zeros_like(m0.innate_params[act])
            m1.sync_parameter_dict()
            m1.vitality, m1.cargo, m1.age, m1.productivity = m0.vitality, m0.cargo, m0.age, m0.productivity
            m1._color = m0._color.copy()
            m1._current_color = m0._current_color.copy()
        for k in e0.island.relationship_dict:
            e1.island.relationship_dict[k] = e0.island.relationship_dict[k].copy()
        e1.island.invalidate_overlap_cache()

        s0 = e0.step()
        s1 = e1.step()
        diffs["atk_none"].append(float(s0["attack_rate"]))
        diffs["atk_bald"].append(float(s1["attack_rate"]))
        diffs["ben_none"].append(float(s0["benefit_rate"]))
        diffs["ben_bald"].append(float(s1["benefit_rate"]))
        diffs["clr_none"].append(float(s0["clear_density"]))
        diffs["clr_bald"].append(float(s1["clear_density"]))

    return {k: float(np.mean(v)) for k, v in diffs.items()}


def main() -> int:
    print("[verify_probes] 1) Round-1 heuristic confound check (20 paired seeds)...", flush=True)
    r1 = probe_round1_heuristic_confound(20)
    print("Round-1 paired (zero gradient updates yet):", json.dumps(r1, indent=2), flush=True)

    print("[verify_probes] 2) No-timeout L=32 and L=40 full 200-round check (4 seeds x 2 regimes)...", flush=True)
    rounds = 200
    seeds = [0, 1, 2, 3]
    Ls = [32, 40]
    regimes = [
        ("modern_oases", {"terrain_preset": "oases", "attack_cost": 2.0, "retaliation_rate": 0.25, "loot_efficiency": 0.75, "trade_synergy": 1.15, "seasonal_amplitude": 0.15, "free_genome_bounds": True}),
        ("stable_flat", {"terrain_preset": "flat", "attack_cost": 12.0, "retaliation_rate": 0.25, "loot_efficiency": 0.75, "trade_synergy": 1.15, "seasonal_amplitude": 0.0, "free_genome_bounds": True}),
    ]
    tasks = [
        ((ri, gi, si), L, rname, rkw, s, rounds)
        for ri, (rname, rkw) in enumerate(regimes)
        for gi, L in enumerate(Ls)
        for si, s in enumerate(seeds)
    ]
    with ProcessPoolExecutor(max_workers=12) as ex:
        results = list(ex.map(_run_large_worker, tasks))

    surv = np.zeros((2, 2, 4))
    endr = np.zeros((2, 2, 4))
    pop = np.zeros((2, 2, 4))
    maxp = np.zeros((2, 2, 4))
    ms = np.zeros((2, 2, 4))
    rb = np.zeros((2, 2, 4))
    dom = np.zeros((2, 2, 4))
    atk = np.zeros((2, 2, 4))
    ben = np.zeros((2, 2, 4))
    mnb = np.zeros((2, 2, 4))
    for (ri, gi, si), res in results:
        surv[ri, gi, si] = res["survived"]
        endr[ri, gi, si] = res["end_round"]
        pop[ri, gi, si] = res["tail_pop"]
        maxp[ri, gi, si] = res["max_pop"]
        ms[ri, gi, si] = res["mean_step_ms"]
        rb[ri, gi, si] = res["rebuilds_per_round"]
        dom[ri, gi, si] = res["tail_dom_color"]
        atk[ri, gi, si] = res["tail_attack_rate"]
        ben[ri, gi, si] = res["tail_benefit_rate"]
        mnb[ri, gi, si] = res["max_nb_blocked"]

    metrics = dict(r1)
    for ri, (rname, _) in enumerate(regimes):
        for gi, L in enumerate(Ls):
            sm = surv[ri, gi] > 0.5
            sr = float(np.mean(sm))
            er = endr[ri, gi].astype(int).tolist()
            pp = float(np.median(pop[ri, gi][sm])) if np.any(sm) else 0.0
            tpa = (L * L) / pp if pp > 0 else 0.0
            print(
                f"{rname:13s} L={L:2d} | surv={sr*100:4.0f}% | end_r={er} | pop_med={pp:5.1f} (A/N={tpa:4.1f}) | "
                f"atk={np.mean(atk[ri,gi][sm]) if np.any(sm) else 0:4.1f} | ben={np.mean(ben[ri,gi][sm]) if np.any(sm) else 0:4.1f} | "
                f"domC={np.mean(dom[ri,gi][sm]) if np.any(sm) else 0:.2f} | ms/r={np.mean(ms[ri,gi]):5.1f} | rb/r={np.mean(rb[ri,gi]):4.1f} | maxNbB={np.max(mnb[ri,gi]):4.0f}"
            )
            metrics[f"{rname}_L{L}_notimeout_surv"] = sr
            metrics[f"{rname}_L{L}_notimeout_pop_med"] = pp
            metrics[f"{rname}_L{L}_notimeout_ms"] = float(np.mean(ms[ri, gi]))

    h5_path = OUT_DIR / "verify_large_and_heuristics.h5"
    save_h5_with_scales(
        h5_path,
        arrays={
            "survived": surv, "end_round": endr, "tail_pop": pop, "max_pop": maxp,
            "mean_step_ms": ms, "rebuilds_per_round": rb, "tail_dom_color": dom,
            "tail_attack_rate": atk, "tail_benefit_rate": ben, "max_nb_blocked": mnb,
        },
        axes={
            "regime": (np.arange(2, dtype=np.int32), {"label": "regime", "attrs": {"names": [r[0] for r in regimes]}}),
            "grid_size": (np.array(Ls, dtype=np.int32), {"label": "grid_L"}),
            "seed": (np.array(seeds, dtype=np.int32), {"label": "random_seed"}),
        },
        dataset_meta={k: {"dims": ["regime", "grid_size", "seed"]} for k in (
            "survived", "end_round", "tail_pop", "max_pop", "mean_step_ms",
            "rebuilds_per_round", "tail_dom_color", "tail_attack_rate", "tail_benefit_rate", "max_nb_blocked"
        )},
        root_attrs={"study": "Verification Probes: Large-Grid No-Timeout & Round-1 Heuristic Confound", "round1_heuristics": r1},
    )
    print(f"Saved {h5_path}")
    print("METRICS_JSON: " + json.dumps({k: float(v) for k, v in metrics.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
