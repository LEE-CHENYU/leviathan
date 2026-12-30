"""Simulation runner and configuration for the Evolutionary Leviathan."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from evolutionary.island import Island


@dataclass
class SimulationConfig:
    """Configuration for a programmatic evolutionary Leviathan run."""

    init_member_num: int = 30
    land_shape: Tuple[int, int] = (15, 15)
    rounds: int = 100
    random_seed: Optional[int] = 42
    enable_learning: bool = False
    parameter_influence: Optional[float] = None
    decision_threshold: float = 1.0
    prob_fight: float = 1.0
    prob_trade: float = 1.0
    prob_land: float = 1.0
    prob_reproduce: float = 1.0
    colonize: bool = True
    record_path: Optional[str] = None
    save_period: int = 0
    stop_on_extinction: bool = True


class Engine:
    """Runs multi-round evolutionary Leviathan simulations and records macro trajectories."""

    def __init__(
        self,
        init_member_num: int = 30,
        land_shape: Tuple[int, int] = (15, 15),
        random_seed: Optional[int] = None,
        record_path: Optional[str] = None,
        *,
        config: Optional[SimulationConfig] = None,
        enable_learning: bool = False,
        parameter_influence: Optional[float] = None,
        decision_threshold: float = 1.0,
    ) -> None:
        if config is None:
            config = SimulationConfig(
                init_member_num=init_member_num,
                land_shape=land_shape,
                random_seed=random_seed,
                record_path=record_path,
                enable_learning=enable_learning,
                parameter_influence=parameter_influence,
                decision_threshold=decision_threshold,
            )
        self.config = config
        self.record_path = config.record_path
        if self.record_path:
            os.makedirs(self.record_path, exist_ok=True)

        self.island = Island(
            init_member_number=config.init_member_num,
            land_shape=config.land_shape,
            save_path=self.record_path,
            random_seed=config.random_seed,
            enable_learning=config.enable_learning,
            parameter_influence=config.parameter_influence,
            decision_threshold=config.decision_threshold,
        )
        self.history: List[Dict[str, Any]] = []

    def step(self, save_file: bool = False, log_status: bool = False) -> Dict[str, Any]:
        """Advance the simulation by one full evolutionary round."""
        cfg = self.config
        summary = self.island.step(
            prob_fight=cfg.prob_fight,
            prob_trade=cfg.prob_trade,
            prob_land=cfg.prob_land,
            prob_reproduce=cfg.prob_reproduce,
            colonize=cfg.colonize,
            save_file=save_file,
            log_status=log_status,
        )
        self.history.append(summary)
        return summary

    def run(
        self,
        rounds: Optional[int] = None,
        *,
        on_round: Optional[Callable[[Dict[str, Any], Island], None]] = None,
        log_status: bool = False,
    ) -> List[Dict[str, Any]]:
        """Execute up to `rounds` rounds, stopping early on extinction if configured."""
        total_rounds = self.config.rounds if rounds is None else int(rounds)
        save_period = int(self.config.save_period)

        for step_idx in range(total_rounds):
            if self.config.stop_on_extinction and self.island.current_member_num <= 1:
                break
            should_save = (
                bool(self.record_path)
                and save_period > 0
                and (step_idx % save_period == 0)
            )
            summary = self.step(save_file=should_save, log_status=log_status)
            if on_round is not None:
                on_round(summary, self.island)

        return self.history

    def to_dataframe(self) -> pd.DataFrame:
        """Convert scalar per-round macro history into a pandas DataFrame."""
        if not self.history:
            return pd.DataFrame()
        scalar_rows = [
            {k: v for k, v in row.items() if not isinstance(v, dict)}
            for row in self.history
        ]
        return pd.DataFrame(scalar_rows)

    def save(self, file_name: Optional[str] = None) -> str:
        """Pickle the current Island state to disk and return the saved file path."""
        if file_name is None:
            if not self.record_path:
                raise ValueError("Specify file_name or configure record_path to save.")
            file_name = os.path.join(self.record_path, f"round_{self.island.current_round}.island")
        self.island.save_to_pickle(file_name)
        return file_name
