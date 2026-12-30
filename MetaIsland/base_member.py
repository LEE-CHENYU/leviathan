from __future__ import annotations
from collections import defaultdict
import numpy as np
import pandas as pd
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import MetaIsland.base_island as Island
import MetaIsland.base_land as Land

def colored(rgb, text):
    r, g, b = rgb
    # return "\033[38;2;{};{};{}m{} \033[38;2;255;255;255m".format(r, g, b, text)
    return text

class Member():
    # 生产力
    # prod * (land / standard)**0.42
    _MIN_PRODUCTIVITY, _MAX_PRODUCTIVITY = 15, 19       # 生产力属性 (at 4 tiles: 15-19/round; at 1 tile: 8.4-10.6/round)
    _PRODUCE_ELASTICITY = 0.42                          # 生产力弹性，生产力随土地增长而增加的幂
    _STD_LAND = 4                                       # 土地标准，在这个土地时，每轮的产量等于productivity
    _MAX_VITALITY = 100
    _MAX_RECOVERY_PER_ROUND = 8.0                       # 每轮用食物恢复生命上限（战斗创伤会持续数轮）
    _GRANARY_SAFE_CARGO = 45.0                          # 免腐败粮仓容量
    _CARGO_SPOILAGE_RATE = 0.14                         # 超出粮仓容量的每轮腐败率
    _LAND_UPKEEP_FREE_TILES = 4                         # 免维护土地数
    _LAND_UPKEEP_PER_TILE = 0.60                        # 超出后每块领地的管理/维护成本（防止无脑扩张）

    # 决策
    _CARGO_SCALE = 0.02                                 # 在计算决策函数时，cargo的缩放量
    _RELATION_SCALES = [0.01, 0.01, 0.25]                  # 决策函数在计算相互关系时的缩放量
    _MAX_NEIGHBOR = 4                                   # 邻居数量最大值
    _DECISION_BACKEND = "gpt3.5"                        # 决策函数的后端(inner product, geminim, gpt3.5)

    # 初始值 (young/prime founders with meaningful variation and safe opening buffer)
    _INIT_MIN_VIT, _INIT_MAX_VIT = 60, 88             # 初始血量
    _INIT_MIN_CARGO, _INIT_MAX_CARGO = 30, 58         # 初始食物存储
    _INIT_MIN_AGE, _INIT_MAX_AGE = 12, 28             # 初始年龄
    _CHILD_VITALITY = 46                                # 出生时血量

    # 消耗相关计算参数 (base 11.5 requires ~3 tiles to break even; aging ramps from 62 to 125)
    _CONSUMPTION_BASE = 11.5                            # 基础消耗量
    _MAX_AGE = 125                                      # 理论年龄最大值（消耗值等于最大生命值的年龄）
    _COMSUMPTION_CLIMBING_AGE = int(0.5 * _MAX_AGE)     # 消耗量开始显著增长的年龄 (62)
    __AGING_EXPOENT = np.log(_MAX_VITALITY - _CONSUMPTION_BASE) / (_MAX_AGE - _COMSUMPTION_CLIMBING_AGE)

    # 行动量表
    _MIN_STRENGTH, _MAX_STRENGTH = 0.12, 0.24           # 攻击力占当前血量之比
    _MIN_STEAL, _MAX_STEAL = 0.12, 0.26                 # 偷盗值占当前血量之比
    _MIN_OFFER_PERCENTAGE, _MAX_OFFER_PERCENTAGE = 0.12, 0.22  # 给予值占当前仓库之比
    _MIN_OFFER = 5                                      # 给予最小值

    # 生育
    _MIN_REPRODUCE_AGE = 20                             # 最小生育年龄
    _LAND_HERITAGE = np.ceil(_STD_LAND / 2).astype(int) # 生育给予的土地数量

    # 决策参数的名字
    _DECISION_INPUT_NAMES = [
        "self_productivity",
        "self_vitality",
        "self_cargo",
        "self_age",
        "self_neighbor",

        "obj_productivity",
        "obj_vitality",
        "obj_cargo",
        "obj_age",
        "obj_neighbor",

        "victim_overlap",                   # 关系网重叠部分
        "benefit_overlap",
        "benefit_land_overlap",

        # 细化关系网内积
        # "victim_passive_passive",           # victim_passive_passive代表victim记忆中，self所拥的行，乘以obj所拥的行
        # "victim_passive_active",            # 第一个p/a代表self的记忆，第二个p/a代表obj的记忆
        # "victim_active_passive",            # passive - 行，active - 列
        # "victim_active_active",
        # "benefit_passive_passive",
        # "benefit_passive_active",
        # "benefit_active_passive",
        # "benefit_active_active",

        "victim_passive",                   # self对obj的记忆
        "victim_active",                    # obj对self的记忆
        "benefit_passive",
        "benefit_active",
        "benefit_land_passive",
        "benefit_land_active",
    ]

    @classmethod
    def born(
        cls, 
        parent_1: Member, 
        parent_2: Member,
        name: str,
        id: int,
        surviver_id: int,
        rng: np.random.Generator
    ) -> Member:

        child = Member(name, id, surviver_id, rng)
        child.parent_ids = [int(parent_1.id), int(parent_2.id)]
        child.generation = max(int(getattr(parent_1, "generation", 0)), int(getattr(parent_2, "generation", 0))) + 1
        parent_1.children_ids.append(int(child.id))
        parent_2.children_ids.append(int(child.id))

        # Inherit productivity from both parents with slight genetic mutation
        avg_prod = 0.5 * (float(parent_1.productivity) + float(parent_2.productivity))
        mutated = avg_prod + float(rng.normal(0.0, 0.8))
        child.productivity = float(np.clip(mutated, cls._MIN_PRODUCTIVITY, cls._MAX_PRODUCTIVITY))

        child.vitality = 0
        child.cargo = 0
        child.age = 0

        return child

    def __init__(
        self, 
        name: str, 
        id: int, 
        surviver_id: int,
        rng: np.random.Generator
        ) -> None:

        # 随机数生成器
        self._rng = rng

        # 姓名
        self.name = name
        self.id = id
        self.surviver_id = surviver_id      # Island.current_members中的编号

        # 亲人谱系 (serializable IDs — avoids deep-copy circular reference issues)
        self.parent_ids: List[int] = []
        self.children_ids: List[int] = []
        self.generation: int = 0
        self.last_reproduce_round: int = -100

        # 人物颜色
        self._color = [0, 0, 0]
        while np.std(self._color) < 100:
            self._color = np.round(self._rng.uniform(0, 255, size=3)).astype(int)
        self._current_color = self._color.copy()

        # 领地
        self.owned_land: List[Tuple[int, int]] = []
        self.land_num = 0
        self.avg_tile_fertility: float = 1.0

        self.current_clear_list = []
        self.current_self_blocked_list = []
        self.current_neighbor_blocked_list = []
        self.current_empty_loc_list = []

        # 生产相关的属性和状态
        self.productivity = self._rng.uniform(Member._MIN_PRODUCTIVITY, Member._MAX_PRODUCTIVITY)
        self.vitality = self._rng.uniform(Member._INIT_MIN_VIT, Member._INIT_MAX_VIT)
        self.cargo = self._rng.uniform(Member._INIT_MIN_CARGO, Member._INIT_MAX_CARGO)
        self.age = int(self._rng.uniform(Member._INIT_MIN_AGE, Member._INIT_MAX_AGE))

        # Per-round action summary (stamped by Island._stamp_member_action_summaries)
        self.last_round_actions = {"expand": 0, "attack": 0, "offer": 0, "offer_land": 0}
        self.last_round_attacks_made = {}    # {target_id: damage}
        self.last_round_attacks_received = {}  # {attacker_id: damage}
        self.last_round_offers_made = {}     # {target_id: amount}
        self.last_round_offers_received = {}   # {giver_id: amount}

        # Strategic snapshot mirrors (kept in sync by Island for direct mechanism/canary access)
        self.allies: List[int] = []
        self.borders: List[int] = []
        self.landmarks: List[str] = []
        self.power_score: float = 0.0

        # Cumulative interaction memory (decay-weighted)
        self.interaction_memory = {
            "attack_received": defaultdict(float),
            "attack_made": defaultdict(float),
            "benefit_received": defaultdict(float),
            "benefit_given": defaultdict(float),
            "land_received": defaultdict(float),
            "land_given": defaultdict(float),
        }

    @property
    def land(self) -> int:
        """Convenience alias for land_num (matches MemberProxy)."""
        return self.land_num

    @property
    def vit(self) -> float:
        """Convenience alias for vitality (matches MemberProxy)."""
        return self.vitality

    @vit.setter
    def vit(self, value: float) -> None:
        self.vitality = float(value)

    def __str__(self):
        """重载print函数表示"""
        return colored(self._current_color, f"{self.name}({self.id})")

    def __repr__(self):
        """重载其他print形式的表示"""
        return self.__str__()

    def record_interaction(self, kind: str, other_id: int, value: float) -> None:
        if kind in self.interaction_memory:
            self.interaction_memory[kind][other_id] += value

    def decay_interaction_memory(self, factor: float = 0.96) -> None:
        """Gently decay cumulative interaction memory each round so earned alliances persist for ~15-25 rounds."""
        for kind, mapping in self.interaction_memory.items():
            to_drop = []
            for other_id, val in list(mapping.items()):
                nv = float(val) * factor
                if nv < 0.25:
                    to_drop.append(other_id)
                else:
                    mapping[other_id] = nv
            for k in to_drop:
                del mapping[k]

# ##############################################################################
# ##################################### 状态 ####################################
    
    @property
    def strength(self) -> float:
        """战斗力：每次攻击造成的伤害"""
        return (
            self._rng.uniform(Member._MIN_STRENGTH, Member._MAX_STRENGTH)
            * self.vitality
        )
    
    @property
    def steal(self) -> float:
        """每次偷盗的收获"""
        return (
            self._rng.uniform(Member._MIN_STEAL, Member._MAX_STEAL) 
            * self.vitality
        )

    @property
    def offer(self) -> float:
        """每次给予的数额"""
        return (
            self._rng.uniform(Member._MIN_OFFER_PERCENTAGE, Member._MAX_OFFER_PERCENTAGE) 
            * self.cargo
        )

    @property
    def consumption(self) -> float:
        """每轮消耗量 (base upkeep + territory governance overhead + gentle imperial overstretch + aging)"""
        excess_tiles = max(0, int(self.land_num) - Member._LAND_UPKEEP_FREE_TILES)
        overstretch = max(0, int(self.land_num) - 12)
        land_upkeep = Member._LAND_UPKEEP_PER_TILE * excess_tiles + 0.06 * (overstretch ** 2)
        amount = (
            Member._CONSUMPTION_BASE
            + land_upkeep
            + np.exp(Member.__AGING_EXPOENT * (self.age - Member._COMSUMPTION_CLIMBING_AGE))
        )
        return float(amount)
    
    @property
    def overall_productivity(self) -> float:
        """
        基于土地与地形肥力的总产量
        """
        if self.land_num <= 0:
            return 0.0
        fert = float(getattr(self, "avg_tile_fertility", 1.0))
        return self.productivity * ((self.land_num / Member._STD_LAND) ** Member._PRODUCE_ELASTICITY) * fert

    def autopsy(self) -> bool:
        """验尸，在Member类中结算死亡，返回是否死亡"""
        if self.vitality <= 0:
            self.vitality = 0
            return True
        return False

    @property
    def is_qualified_to_reproduce(self):
        return (
            self.age >= Member._MIN_REPRODUCE_AGE
            and
            self.land_num >= Member._LAND_HERITAGE + 1
        )

    def center_of_land(self, land: Land.Land) -> np.ndarray:
        """
        估计土地的中心，方法：
        计算自己拥有的每一块土地到自己其他土地的“最短距离”，
        对于每一块土地，计算他离其他所有土地的距离之和，
        距离之和最短的土地，即为大致的中心
        """
        
        dis_mat = np.zeros((self.land_num, self.land_num))
        for idx_1, land_1 in enumerate(self.owned_land):
            for idx_2, land_2 in enumerate(self.owned_land):
                if idx_1 < idx_2:
                    dis_mat[idx_1, idx_2] = land.distance(land_1, land_2)**2
                    dis_mat[idx_2, idx_1] = dis_mat[idx_1, idx_2]
        
        total_dis = np.sum(dis_mat, axis=0)
        approxed_center_id = np.argmin(total_dis)

        return np.array(self.owned_land[approxed_center_id])

    #########################################################################
    ################################## 动作 ##################################
    
    def acquire_land(self, land_location: Tuple[int, int]):
        self.owned_land.append(land_location)
        self.land_num += 1

    def discard_land(self, land_location: Tuple[int, int]):
        assert land_location in self.owned_land, "只能丢弃拥有的土地"

        self.owned_land.remove(land_location)
        self.land_num -= 1
    
    def produce(self, season_multiplier: float = 1.0) -> float:
        """生产，将收获装入cargo"""
        yield_amount = float(self.overall_productivity) * float(season_multiplier)
        self.cargo += yield_amount
        return yield_amount

    def spoil_surplus(self, safe_cap: Optional[float] = None) -> float:
        """Perishable surplus food above granary capacity decays gently each round."""
        cap = float(Member._GRANARY_SAFE_CARGO if safe_cap is None else safe_cap)
        excess = float(self.cargo) - cap
        if excess <= 0:
            return 0.0
        lost = excess * Member._CARGO_SPOILAGE_RATE
        self.cargo = max(cap, float(self.cargo) - lost)
        return lost

    def consume(self) -> float:
        """Cover round upkeep from cargo first; any shortfall drains vitality."""
        needed = float(self.consumption)
        eaten = min(float(self.cargo), needed)
        self.cargo = max(0.0, float(self.cargo) - eaten)
        shortfall = needed - eaten
        if shortfall > 0:
            if self.vitality > shortfall:
                self.vitality -= shortfall
            else:
                consumed_total = eaten + self.vitality
                self.vitality = 0
                return consumed_total
        return needed

    def recover(self) -> None:
        """使用cargo恢复vitality (up to _MAX_RECOVERY_PER_ROUND per round)"""
        amount = min(
            float(self.cargo),
            float(Member._MAX_VITALITY - self.vitality),
            float(Member._MAX_RECOVERY_PER_ROUND),
        )
        if amount > 0:
            self.vitality += amount
            self.cargo -= amount

# ================================== 保存 =======================================
    def save_to_row(self):

        info_df = pd.DataFrame({
            "name": [self.name],
            "surviver_id": [self.surviver_id],
            "productivity": [self.productivity],
            "vitality": [self.vitality],
            "cargo": [self.cargo],
            "age": [self.age],
            "land_num": [self.land_num],
            "color_R": [self._color[0]],
            "color_G": [self._color[1]],
            "color_B": [self._color[2]],
            "current_R": [self._current_color[0]],
            "current_G": [self._current_color[1]],
            "current_B": [self._current_color[2]],
        }, index=[self.id])

        land_x = ""
        land_y = ""
        for x, y in self.owned_land:
            land_x = land_x + f"{x:d} "
            land_y = land_y + f"{y:d} "
        info_df["land_x"] = [land_x]
        info_df["land_y"] = [land_y]