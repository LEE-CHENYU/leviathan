import numpy as np
import pandas as pd
from MetaIsland.base_member import Member, colored
from MetaIsland.base_land import Land
from MetaIsland.settings import name_list

from utils.save import path_decorator

from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from time import time
import logging
import pickle 
# import dill
import sys
import itertools

from collections import defaultdict

class Island():
    _MIN_MAX_INIT_RELATION = {
        "victim": [-500, 1000],                # 若随机到负值，则该记忆初始化为0
        "benefit": [-500, 1000],        
        "benefit_land": [-30, 30],           
    }

    _NEIGHBOR_SEARCH_RANGE = 1000
    _REPRODUCE_REQUIREMENT = 75                             # 生育条件：双亲各自血量和仓库之和大于这个值
    _REPRODUCE_COOLDOWN = 8                                 # 生育冷却回合数
    assert _REPRODUCE_REQUIREMENT > Member._CHILD_VITALITY

    # 记录/输出周期
    _RECORD_PERIOD = 1

    def __init__(
        self, 
        init_member_number: int,
        land_shape: Tuple[int, int],
        save_path: str,
        random_seed: Optional[int] = None,
    ) -> None:

        # 设置并记录随机数种子
        self._create_from_file = False
        self._file_name = ""
        if random_seed is not None:
            self._random_seed = int(random_seed)
        else:
            self._random_seed = int(time())
        self._rng = np.random.default_rng(self._random_seed)

        # 保存路径
        self._save_path = path_decorator(save_path)
        self._logger = logging.getLogger(__name__)
        self._logger.setLevel(logging.INFO)
        handler = logging.FileHandler(f'{save_path}/log.txt')
        handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s \n%(message)s')
        handler.setFormatter(formatter)
        self._logger.addHandler(handler)

        # 初始人数，当前人数
        self._NAME_LIST = self._rng.permutation(name_list)

        self.init_member_num = init_member_number
        self.current_member_num = self.init_member_num
        self.max_population = max(10, int(init_member_number) * 2)

        # 初始人物列表，全体人物列表，当前人物列表
        self.init_members = [Member(self._NAME_LIST[i], id=i, surviver_id=i, rng=self._rng) for i in range(self.init_member_num)]
        self.all_members = self._backup_member_list(self.init_members)
        self.current_members = self._backup_member_list(self.init_members)

        # 地图
        assert land_shape[0] * land_shape[1] > init_member_number, "土地面积应该大于初始人口"
        self.land = Land(land_shape)
        # 为初始人口分配土地
        _loc_idx_list = self._rng.choice(
            a = range(land_shape[0] * land_shape[1]),
            size = self.init_member_num,
            replace = False,
        )
        _loc_list = [(int(loc_idx / land_shape[0]), loc_idx % land_shape[0]) for loc_idx in _loc_idx_list]
        for idx in range(self.init_member_num):
            self._acquire_land(self.all_members[idx], _loc_list[idx])

        # Generate deterministic terrain biomes & unclaimed World Landmarks (separate sub-RNG preserves member init determinism)
        self.land.generate_geography(self._random_seed, occupied=set(_loc_list))
        for m in self.all_members:
            self._refresh_member_fertility(m)

        # 初始人物关系
        # 关系矩阵M，第j行 (M[j, :]) 代表第j个主体的被动记忆（受伤/受赠……）
        # 若要修改（增减）人物关系，需要修改：self.relationship_dict, Member.DECISION_INPUT_NAMES, Member._generate_decision_inputs()
        self.relationship_dict = {
            'victim': None, 
            'benefit': None,
            'benefit_land': None
        }

        # Then populate with random values as before
        for key in self.relationship_dict:
            min_val, max_val = Island._MIN_MAX_INIT_RELATION[key]
            rela = self._rng.uniform(min_val, max_val, size=(self.init_member_num, self.init_member_num))
            np.fill_diagonal(rela, np.nan)
            self.relationship_dict[key] = rela

        assert len(self.relationship_dict) == len(Member._RELATION_SCALES), "关系矩阵数量和关系矩阵缩放量数量不一致"

        # 回合数
        self.current_round = 0

        # 记录动作 （每Island._RECORD_PERIOD输出、清空一次）
        self.record_action_dict = {
            "attack": {},
            "benefit": {},
            "benefit_land": {},
        }
        self._expand_counts = {}  # Track expand actions per member per round
        self._round_dividend_pairs = set()
        self._round_dividends_by_member = {}
        self.round_events = []       # Structured events for the current round
        self.last_round_events = []  # Snapshot of the previous round's events
        self.record_born = []
        self.record_death = []

        # 记录状态 （每Island._RECORD_PERIOD向末尾增append一个0）
        self.record_total_production = [0]
        self.record_total_consumption = [0]
        self.record_total_dict = {
            "attack": [0],
            "benefit": [0],
            "benefit_land": [0],
        }

    ############################################################################
    ################################ 基本操作 #################################### 

    def member_by_name(
        self,
        name: str,
    ) -> Member:
        for member in self.current_members:
            if member.name == name:
                return member
        
        for member in self.all_members:
            if member.name == name:
                return member

        raise KeyError(f"Member {name} not found!")

    # =============================== 成员增减 ===================================
    def _backup_member_list(
        self, 
        member_list: List[Member]
    ) -> List[Member]:
        """复制member_list"""
        return [member for member in member_list]

    def _member_list_append(
        self, 
        append: List[Member] = [], 
        appended_rela_rows: np.ndarray = [], 
        appended_rela_columns: np.ndarray = [],
    ) -> None:
        """
        向current_members，all_members增加一个列表的人物，
        增加current_member_num，
        修改relationships矩阵，
        修改人物surviver_id，
        """
        appended_num = len(append)
        prev_member_num = self.current_member_num

        if not isinstance(appended_rela_columns, np.ndarray):
            raise ValueError("关系矩阵增添的列应该是ndarray类型")
        if not isinstance(appended_rela_rows, np.ndarray):
            raise ValueError("关系矩阵增添的行应该是ndarray类型")
        assert appended_rela_columns.shape == (prev_member_num, appended_num), "输入关系列形状不匹配"
        assert appended_rela_rows.shape == (appended_num, prev_member_num), "输入关系行形状不匹配"

        # 向列表中增加人物
        for member in append:
            member.surviver_id = self.current_member_num
            self.current_members.append(member)
            self.all_members.append(member)

            self.current_member_num += 1

        # 记录出生
        self.record_born = self.record_born + append

        # 修改关系矩阵
        for key in self.relationship_dict.keys():
            # 无法直接进行赋值，需修改原数组尺寸后填入数值
            tmp_old = self.relationship_dict[key].copy()
            tmp_new = np.zeros((self.current_member_num, self.current_member_num))
            
            tmp_new[:prev_member_num, :prev_member_num] = tmp_old
            tmp_new[:prev_member_num, prev_member_num:] = appended_rela_columns
            tmp_new[prev_member_num:, :prev_member_num] = appended_rela_rows
            np.fill_diagonal(tmp_new, np.nan)

            self.relationship_dict[key] = tmp_new

        return

    def _member_list_drop(
        self, 
        drop: List[Member] = []
    ) -> None:
        """
        从current_members删除人物，
        减少current_member_num，
        修改relationships矩阵，
        重新修改全体人物surviver_id
        """
        print(f"Drop {len(drop)} members", drop)
        drop_id = np.array([member.id for member in drop])            # 校对id，确保正确删除
        print(f"Drop IDs: {drop_id}")
        drop_sur_id = np.array([member.surviver_id for member in drop])
        print(f"Drop Survivor IDs: {drop_sur_id}")

        if (drop_sur_id == None).any():
            raise AttributeError(f"被删除对象应该有surviver_id")

        for member in drop:
            assert member.owned_land == [], "被删除对象应该没有土地"

        # 排序，确保正确移除
        argsort_sur_id = np.argsort(drop_sur_id)[::-1]
        drop_id = drop_id[argsort_sur_id]
        drop_sur_id = drop_sur_id[argsort_sur_id]
        
        # 从列表中移除人物
        for idx in range(len(drop_id)):
            id_to_drop = drop_id[idx]
            sur_id_to_drop = drop_sur_id[idx]
            assert self.current_members[sur_id_to_drop].id == id_to_drop, "删除对象不匹配"

            self.current_members[sur_id_to_drop].surviver_id = None

            del self.current_members[sur_id_to_drop]
            self.current_member_num -= 1

        # 修改关系矩阵
        for key in self.relationship_dict.keys():
            # 无法直接进行赋值，需修改原数组尺寸后填入数值
            tmp = np.delete(self.relationship_dict[key], drop_sur_id, axis=0)
            tmp = np.delete(tmp, drop_sur_id, axis=1)

            self.relationship_dict[key] = tmp

        # 重新编号存活成员
        for sur_id in range(self.current_member_num):
            self.current_members[sur_id].surviver_id = sur_id
        
        return

    def member_list_modify(
        self, 
        append: List[Member] = [], 
        drop: List[Member] = [], 
        appended_rela_rows: np.ndarray = np.empty(0), 
        appended_rela_columns: np.ndarray = np.empty(0)
    ) -> None:
        """
        修改member_list，先增加人物，后修改
        记录出生、死亡
        """
        if append != []:
            self._member_list_append(
                append=append, 
                appended_rela_rows=appended_rela_rows, appended_rela_columns=appended_rela_columns
            )
        if drop != []:
            self._member_list_drop(
                drop=drop
            )

        return

    @property
    def is_dead(self,) -> bool:
        return self.current_member_num == 0

    @property
    def members(self) -> List[Member]:
        """Convenience alias for current_members (matches EngineProxy)."""
        return self.current_members

# ================================ 关系矩阵修改 ==================================
    def _overlap_of_relations(
        self, 
        principal: Member, 
        object: Member,
        normalize: bool = True,
        ) -> List[float]:
        """计算关系网内积"""

        def _normalize(arr):
            """剔除nan，归一化向量"""
            arr[principal.surviver_id] = 0
            arr[object.surviver_id] = 0
            norm = np.linalg.norm(arr)
            if norm == 0:
                return 0
            else:
                if normalize:
                    return arr / norm
                else:
                    return arr

        overlaps = []
        for relationship in list(self.relationship_dict.values()):
            
            pri_row = _normalize(relationship[principal.surviver_id, :].copy())
            pri_col = _normalize(relationship[:, principal.surviver_id].copy())
            obj_row = _normalize(relationship[object.surviver_id, :].copy())
            obj_col = _normalize(relationship[:, object.surviver_id].copy())

            overlaps.append((
                np.sum(np.sqrt(np.maximum(pri_row * obj_row, 0)))
                + np.sum(np.sqrt(np.maximum(pri_row * obj_col, 0)))
                + np.sum(np.sqrt(np.maximum(pri_col * obj_row, 0)))
                + np.sum(np.sqrt(np.maximum(pri_col * obj_col, 0))) / 4
            ))
        
        return overlaps

    def _relations_w_normalize(
        self,
        principal: Member,
        object: Member,
        normalize: bool = True,
    ) -> np.ndarray:
        """计算归一化（tanh）后的关系矩阵元"""
        elements = []
        for relationship in list(self.relationship_dict.values()):
            elements.append(relationship[principal.surviver_id, object.surviver_id])
            elements.append(relationship[object.surviver_id, principal.surviver_id])

        elements = np.array(elements)
        
        if normalize:
            result = elements * np.repeat(Member._RELATION_SCALES, 2)
            return np.tanh(result)
        else:
            return elements

    def relationship_modify(
        self, 
        relationship_name,
        member_1: Member, 
        member_2: Member, 
        add_value: float
    ) -> None:
        """
        增加矩阵元[member_1.surviver_id, member_2.surviver_id]
        """
        assert member_1 is not member_2, "不能修改关系矩阵中的对角元素"
        # Add key existence check
        if relationship_name not in self.relationship_dict:
            self.relationship_dict[relationship_name] = np.full(
                (self.init_member_num, self.init_member_num), np.nan
            )
        
        relationship = self.relationship_dict[relationship_name]
        relationship[member_1.surviver_id, member_2.surviver_id] += add_value

# =================================== 土地 ======================================
    def _refresh_member_fertility(self, member: Member) -> None:
        if not member.owned_land:
            member.avg_tile_fertility = 1.0
            return
        vals = [self.land.tile_fertility(loc) for loc in member.owned_land]
        member.avg_tile_fertility = float(sum(vals) / len(vals))

    def _acquire_land(
        self, 
        member: Member, 
        location: Tuple[int, int],
    ) -> None:
        assert self.land[location] is None, "获取的土地应该没有主人"

        loc_0, loc_1 = location
        self.land.owner[loc_0][loc_1] = member
        member.acquire_land(location)
        self._refresh_member_fertility(member)

    def _discard_land(
        self,
        member: Member,
        location: Tuple[int, int],
    ) -> None:
        assert location in member.owned_land, "只能丢弃拥有的土地"
        assert self.land[location] == member, "只能丢弃自己的土地"

        loc_0, loc_1 = location
        self.land.owner[loc_0][loc_1] = None
        member.discard_land(location)
        self._refresh_member_fertility(member)

    def get_neighbors(self):
        for member in self.current_members:
            self._get_neighbors(member, backend="inner product")

    def _get_neighbors(
        self, 
        member: Member,
        backend: Optional[str] = None,
    ) -> None:
        """
        存储四个列表：
        - clear_list: 允许通行
        - self_blocked_list: 与member直接接壤
        - neighbor_blocked_list: 与member间接接壤的成员以及作为桥梁的地主，存储格式为（地主，间接接壤成员）
        - empty_loc_list: 闲置土地
        """
        (
            member.current_clear_list,
            member.current_self_blocked_list,
            member.current_neighbor_blocked_list,
            member.current_empty_loc_list,
        ) = self.land.neighbors(
            member, 
            self, 
            Island._NEIGHBOR_SEARCH_RANGE,
            # decision_threshold=1,
            backend,
        )

    def _maintain_neighbor_list(self, member: Member):
        """
        删除已经死亡的邻居
        """
        member.current_clear_list = [
            neighbor for neighbor in member.current_clear_list 
            if not self.all_members[neighbor].autopsy()
        ]
        member.current_self_blocked_list = [
            neighbor for neighbor in member.current_self_blocked_list 
            if not self.all_members[neighbor].autopsy()
        ]
        member.current_neighbor_blocked_list = [
            neighbor for neighbor in member.current_neighbor_blocked_list 
            if not self.all_members[neighbor[0]].autopsy() and not self.all_members[neighbor[1]].autopsy()
        ]
        member.current_empty_loc_list = [
            loc for loc in member.current_empty_loc_list
            if self.land[loc] is None
        ]
        
    # ##############################################################################
    # ##################################### 记录 ####################################
    def _record_actions(
        self, 
        record_name: str, 
        member_1: Member, 
        member_2: Member, 
        value_1: float, 
        value_2: float = None
    ):
        record_dict = self.record_action_dict[record_name]

        # 记录双方的动作
        try:
            record_dict[(member_1.id, member_2.id)] += value_1
        except KeyError:
            record_dict[(member_1.id, member_2.id)] = value_1
        if value_2 is not None:
            try:
                record_dict[(member_2.id, member_1.id)] += value_2
            except KeyError:
                record_dict[(member_2.id, member_1.id)] = value_2

        # 记录总动作
        if value_2 is not None:
            self.record_total_dict[record_name][-1] += value_1 + value_2
        else:
            self.record_total_dict[record_name][-1] += value_1

    def _record_init_per_period(self) -> None:
        """Reset per-period records and append new totals."""
        for key in self.record_action_dict.keys():
            self.record_action_dict[key] = {}
        for key in self.record_total_dict.keys():
            self.record_total_dict[key].append(0)

        self.record_total_consumption.append(0)
        self.record_total_production.append(0)

        self._round_dividend_pairs = set()
        self._round_dividends_by_member = {}

        self.last_round_events = list(getattr(self, "round_events", []))
        self.round_events = []

        self.record_born = []
        self.record_death = []
        
    
    def _stamp_member_action_summaries(self) -> None:
        """Stamp per-member action data from record_action_dict onto members.

        Called at the start of new_round() BEFORE records are cleared, so the
        data from the *previous* round persists on members for mechanism code
        to read during the next round.
        """
        living_ids = {m.id for m in self.current_members}

        # Count actions per member
        action_counts: dict = {m.id: {"attack": 0, "offer": 0, "offer_land": 0, "expand": 0}
                               for m in self.current_members}
        action_map = {"attack": "attack", "benefit": "offer", "benefit_land": "offer_land"}
        for action_name, count_key in action_map.items():
            for (m1, _) in self.record_action_dict.get(action_name, {}):
                if m1 in action_counts:
                    action_counts[m1][count_key] += 1

        # Expand counts tracked separately (they don't go into record_action_dict)
        expand_counts = getattr(self, "_expand_counts", {})

        for member in self.current_members:
            counts = action_counts.get(member.id, {})
            member.last_round_actions = {
                "expand": int(expand_counts.get(member.id, 0)),
                "attack": int(counts.get("attack", 0)),
                "offer": int(counts.get("offer", 0)),
                "offer_land": int(counts.get("offer_land", 0)),
            }
            member.last_round_attacks_made = {}
            member.last_round_attacks_received = {}
            member.last_round_offers_made = {}
            member.last_round_offers_received = {}

        by_id = {m.id: m for m in self.current_members}

        for (m1, m2), val in self.record_action_dict.get("attack", {}).items():
            if m1 in by_id:
                by_id[m1].last_round_attacks_made[m2] = round(float(val), 2)
            if m2 in by_id:
                by_id[m2].last_round_attacks_received[m1] = round(float(val), 2)

        for (m1, m2), val in self.record_action_dict.get("benefit", {}).items():
            if m1 in by_id:
                by_id[m1].last_round_offers_made[m2] = round(float(val), 2)
            if m2 in by_id:
                by_id[m2].last_round_offers_received[m1] = round(float(val), 2)

        # Record interaction memory directly onto live current_members
        for (m1, m2), value in self.record_action_dict.get("attack", {}).items():
            if m1 in by_id:
                by_id[m1].record_interaction("attack_made", m2, value)
            if m2 in by_id:
                by_id[m2].record_interaction("attack_received", m1, value)

        for (m1, m2), value in self.record_action_dict.get("benefit", {}).items():
            if m1 in by_id:
                by_id[m1].record_interaction("benefit_given", m2, value)
            if m2 in by_id:
                by_id[m2].record_interaction("benefit_received", m1, value)

        for (m1, m2), value in self.record_action_dict.get("benefit_land", {}).items():
            if m1 in by_id:
                by_id[m1].record_interaction("land_given", m2, value)
            if m2 in by_id:
                by_id[m2].record_interaction("land_received", m1, value)

        # Reset expand counts for next round
        self._expand_counts = {}

    ############################################################################
    def save_current_island(self, path):
        current_member_df = self.current_members[0].save_to_row()
        for sur_id in range(1, self.current_member_num):
            current_member_df = pd.concat([
                current_member_df,
                self.current_members[sur_id].save_to_row()],
                axis=0
            )
        
        info_df = pd.DataFrame({
            "_create_from_file": [self._create_from_file],
            "_file_name": [self._file_name],
            "_seed": [self._random_seed],
            "init_member_num": [self.init_member_num],
            "current_member_num": [self.current_member_num],
            "current_round": [self.current_round],
            "land_shape": [f"{self.land.shape[0]} {self.land.shape[1]}"],
        })

        relationship_df = pd.DataFrame()
        for key, rela in self.relationship_dict.items():
            rela_df = pd.DataFrame(rela, index=None, columns=None)
            relationship_df = pd.concat([relationship_df, rela_df], axis=0)

        # 本轮之前保存的动作
        action_list = []
        for action_name, action_dict in self.record_action_dict.items():
            sub_action_info = [[key[0], key[1], value] for key, value in action_dict.items()]
            sub_action_df = pd.DataFrame(
                sub_action_info,
                columns=[f"{action_name}_1", f"{action_name}_2", "value"]
            )
            action_list.append(sub_action_df)
        born_df = pd.DataFrame(
            [member.id for member in self.record_born], 
            columns=["born"]
        )
        action_list.append(born_df)
        death_df = pd.DataFrame(
            [member.id for member in self.record_death], 
            columns=["death"]
        )
        action_list.append(death_df)
        action_df = pd.concat(action_list, axis=1)

        # 土地
        land_df = pd.DataFrame(
            self.land.owner_id()
        )
        
        current_member_df.to_csv(path + "members.csv")
        info_df.to_csv(path + "island_info.csv")
        relationship_df.to_csv(path + "relationships.csv")
        action_df.to_csv(path + "action.csv")
        land_df.to_csv(path + "land.csv")

    @classmethod
    def load_island(cls, path):

        current_member_df = pd.read_csv(path + "members.csv")
        info_df = pd.read_csv(path + "island_info.csv")
        relationship_df = pd.read_csv(path + "relationships.csv")
        action_df = pd.read_csv(path + "action.csv")
        land_df = pd.read_csv(path + "land.csv")

        """
        Not finished yet
        """

    def save_to_pickle(self, file_name: str) -> None:

        sys.setrecursionlimit(500000)

        file = open(file_name, 'wb') 
        pickle.dump(self, file)

    @classmethod
    def load_from_pickle(cls, file_name: str) -> "Island":
        file = open(file_name, 'rb') 
        return pickle.load(file)

    ############################################################################
    ################################## 模拟 #####################################
    @property 
    def shuffled_members(self) -> List[Member]:
        """
        打乱整个current_members列表
        """
        shuffled_members = self._backup_member_list(self.current_members)
        self._rng.shuffle(shuffled_members)

        return shuffled_members

    def declare_dead(self, member: Member):
        # 立即丢失所有土地
        for loc in member.owned_land.copy():
            self._discard_land(member, loc)
        # 清除member_2
        self.member_list_modify(drop=[member])
        # 记录死亡
        self.record_death.append(member)
        # log
        self._logger.info(f"{member.name}死了.")

    @property
    def season(self) -> str:
        """Current season name ('Spring', 'Summer', 'Autumn', or 'Winter')."""
        return self.current_season()[0]

    @property
    def season_multiplier(self) -> float:
        """Current seasonal harvest multiplier."""
        return self.current_season()[1]

    def sync_member_strategic_fields(self) -> None:
        """Mirror strategic geography/alliance attributes onto live Member objects for canary & mechanism parity."""
        power = self.compute_power_scores()
        for m in self.current_members:
            m.allies = self._count_mutual_allies(m, exclude_id=-1)
            m.borders = self.land.member_borders(m)
            m.landmarks = [str(lm.get("kind", "")) for lm in self.land.member_landmarks(m)]
            m.power_score = float(power.get(m.id, 0.0))

    def current_season(self) -> Tuple[str, float]:
        """Deterministic 12-round seasonal cycle affecting agricultural harvest."""
        phase = ((max(1, int(self.current_round)) - 1) % 12)
        if phase < 3:
            return ("Spring", 1.05)
        if phase < 6:
            return ("Summer", 1.20)
        if phase < 9:
            return ("Autumn", 1.00)
        return ("Winter", 0.72)

    def compute_power_scores(self) -> Dict[int, float]:
        """Pure composite strategic power score per living member (side-effect-free)."""
        scores: Dict[int, float] = {}
        for m in self.current_members:
            lms = self.land.member_landmarks(m)
            allies = self._count_mutual_allies(m, exclude_id=-1)
            score = (
                0.45 * float(m.vitality)
                + 0.35 * min(100.0, float(m.cargo))
                + 4.5 * float(m.land_num)
                + 12.0 * len(lms)
                + 4.0 * len(allies)
            )
            scores[int(m.id)] = round(score, 1)
        return scores

    def detect_coalitions(self) -> List[Dict[str, Any]]:
        """Detect connected alliance blocs (size >= 2) among living members."""
        living_by_id = {int(m.id): m for m in self.current_members}
        adj: Dict[int, set] = {mid: set() for mid in living_by_id}
        for m in self.current_members:
            for aid in self._count_mutual_allies(m, exclude_id=-1):
                if aid in living_by_id:
                    adj[int(m.id)].add(int(aid))
                    adj[int(aid)].add(int(m.id))
        power = self.compute_power_scores()
        total_power = max(1.0, sum(power.values()))
        visited = set()
        blocs: List[Dict[str, Any]] = []
        for mid in sorted(living_by_id.keys()):
            if mid in visited or not adj[mid]:
                continue
            comp = []
            stack = [mid]
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                comp.append(cur)
                for nb in sorted(adj[cur]):
                    if nb not in visited:
                        stack.append(nb)
            if len(comp) >= 2:
                comp.sort()
                bloc_power = round(sum(power.get(c, 0.0) for c in comp), 1)
                bloc_land = sum(int(living_by_id[c].land_num) for c in comp)
                bloc_lms = sum(len(self.land.member_landmarks(living_by_id[c])) for c in comp)
                blocs.append({
                    "member_ids": comp,
                    "power_score": bloc_power,
                    "power_share_pct": round(100.0 * bloc_power / total_power, 1),
                    "land_num": bloc_land,
                    "landmarks_count": bloc_lms,
                })
        blocs.sort(key=lambda b: (-b["power_score"], b["member_ids"]))
        return blocs

    def contested_borders(self) -> List[Dict[str, Any]]:
        """Return pairs of living non-allied members sharing a map border."""
        living_by_id = {int(m.id): m for m in self.current_members}
        seen = set()
        pairs: List[Dict[str, Any]] = []
        for m in self.current_members:
            allies = set(self._count_mutual_allies(m, exclude_id=-1))
            for nb_id in self.land.member_borders(m):
                if nb_id not in living_by_id or nb_id in allies:
                    continue
                key = (min(int(m.id), nb_id), max(int(m.id), nb_id))
                if key in seen:
                    continue
                seen.add(key)
                a, b = living_by_id[key[0]], living_by_id[key[1]]
                shared = self.land.shared_border_tiles(a, b)
                pairs.append({
                    "a_id": key[0],
                    "b_id": key[1],
                    "border_tiles": len(shared),
                })
        pairs.sort(key=lambda p: (-p["border_tiles"], p["a_id"], p["b_id"]))
        return pairs

    def nearest_unclaimed_landmark(self, member: Member) -> Optional[Dict[str, Any]]:
        """Find the closest unclaimed World Landmark to any tile owned by member."""
        if not member.owned_land:
            return None
        best = None
        best_dist = float("inf")
        for coord, lm in self.land.landmarks.items():
            if self.land[coord] is not None:
                continue
            d = min(self.land.distance(loc, coord) for loc in member.owned_land)
            if d < best_dist:
                best_dist = d
                best = {**lm, "distance": round(float(d), 1)}
        return best

    def produce(self) -> None:
        """
        生产：根据生产力、土地肥力与季节增加食物存储
        """
        _, mult = self.current_season()
        for member in self.current_members:
            self._refresh_member_fertility(member)
            self.record_total_production[-1] += member.produce(season_multiplier=float(mult))

    def _count_mutual_allies(self, target: Member, exclude_id: int) -> List[int]:
        """Return IDs of living bilateral trade allies of target (earned via offers, broken by raids)."""
        allies: List[int] = []
        t_mem = getattr(target, "interaction_memory", {}) or {}
        t_given = t_mem.get("benefit_given", {})
        t_recv = t_mem.get("benefit_received", {})
        t_atk_made = t_mem.get("attack_made", {})
        t_atk_recv = t_mem.get("attack_received", {})
        last_atk_made = getattr(target, "last_round_attacks_made", {}) or {}
        last_atk_recv = getattr(target, "last_round_attacks_received", {}) or {}
        # Include current-round offers and attacks not yet stamped into interaction_memory
        cur_benefit = self.record_action_dict.get("benefit", {})
        cur_attack = self.record_action_dict.get("attack", {})
        for other in self.current_members:
            if other.id in (target.id, exclude_id):
                continue
            # Active or recent betrayal immediately breaks the alliance
            if (
                cur_attack.get((target.id, other.id), 0.0) > 0
                or cur_attack.get((other.id, target.id), 0.0) > 0
                or float(last_atk_made.get(other.id, 0.0)) > 0
                or float(last_atk_recv.get(other.id, 0.0)) > 0
            ):
                continue
            given = float(t_given.get(other.id, 0.0)) + float(cur_benefit.get((target.id, other.id), 0.0))
            recv = float(t_recv.get(other.id, 0.0)) + float(cur_benefit.get((other.id, target.id), 0.0))
            hostility = float(t_atk_made.get(other.id, 0.0)) + float(t_atk_recv.get(other.id, 0.0))
            if given >= 2.0 and recv >= 2.0 and hostility < min(given, recv):
                allies.append(other.id)
        return allies

    def _attack(
        self, 
        member_1: Member, 
        member_2: Member
    ) -> None:
        if member_1 is member_2 or member_1.id == member_2.id:
            return
        if member_2.vitality <= 0 or member_2 not in self.current_members:
            return
        if member_1.vitality <= 0 or member_1 not in self.current_members:
            return

        if 'victim' not in self.relationship_dict:
            self.relationship_dict['victim'] = np.full(
                (self.current_member_num, self.current_member_num), np.nan
            )

        was_ally = member_2.id in self._count_mutual_allies(member_1, exclude_id=-1)
        border_tiles = self.land.shared_border_tiles(member_1, member_2)
        is_border = len(border_tiles) > 0

        def_lms = self.land.member_landmarks(member_2)
        def_has_citadel = any(lm.get("kind") == "citadel" for lm in def_lms)

        # Compute base damage & raid loot
        strength_1 = float(member_1.strength)
        if is_border:
            strength_1 *= 1.15

        steal_1 = min(float(member_1.steal), float(member_2.cargo))

        # Mutual defense from bilateral allies + Stone Citadel (capped at 50%)
        allies = self._count_mutual_allies(member_2, exclude_id=member_1.id)
        ally_count = min(2, len(allies))
        mitigation = min(
            0.50,
            0.12 * ally_count + (0.25 if def_has_citadel else 0.0),
        )
        damage = strength_1 * (1.0 - mitigation)

        # Combat recoil / defender counter-resistance + campaign logistics
        recoil = (
            6.0
            + float(self._rng.uniform(0.06, 0.12)) * float(member_2.vitality)
            + 2.5 * ally_count
            + (4.0 if def_has_citadel else 0.0)
            + (0.0 if is_border else 2.5)
        )

        # Apply combat effects: loot transfers to attacker minus 15% raid spoilage & campaign cost
        member_2.vitality -= damage
        member_2.cargo = max(0.0, float(member_2.cargo) - steal_1)
        loot_gained = steal_1 * 0.85
        member_1.cargo = max(0.0, float(member_1.cargo) - 4.0) + loot_gained
        member_1.vitality = max(1.0, float(member_1.vitality) - recoil)

        # 修改关系矩阵
        self.relationship_modify("victim", member_2, member_1, damage + steal_1)

        # 记录动作
        self._record_actions(
            "attack",
            member_1,
            member_2,
            damage + steal_1,
        )

        killed = member_2.autopsy()
        captured_tile = None
        captured_landmark = None

        # Border conquest: strong border raids seize a frontier tile (and any landmark on it)
        if is_border and not killed and member_2.land_num > 1 and (damage >= 12.0 or float(member_2.vitality) < 55.0):
            atk_center = member_1.center_of_land(self.land)

            def _tile_priority(loc: Tuple[int, int]) -> Tuple[int, float, Tuple[int, int]]:
                lm_rank = 0 if loc in self.land.landmarks else 1
                return (lm_rank, float(self.land.distance(atk_center, loc)), loc)

            chosen = min(border_tiles, key=_tile_priority)
            self._discard_land(member_2, chosen)
            self._acquire_land(member_1, chosen)
            captured_tile = [int(chosen[0]), int(chosen[1])]
            if chosen in self.land.landmarks:
                captured_landmark = self.land.landmarks[chosen].get("name")

        if hasattr(self, "round_events"):
            self.round_events.append({
                "type": "attack",
                "round_id": self.current_round,
                "actor_id": member_1.id,
                "target_id": member_2.id,
                "damage": round(damage, 2),
                "loot": round(loot_gained, 2),
                "recoil": round(recoil, 2),
                "ally_defense": ally_count,
                "citadel_defense": def_has_citadel,
                "border_raid": is_border,
                "betrayal": was_ally,
                "captured_tile": captured_tile,
                "captured_landmark": captured_landmark,
                "killed": killed,
            })

        # 结算死亡
        if killed:
            if hasattr(self, "round_events"):
                self.round_events.append({
                    "type": "death",
                    "round_id": self.current_round,
                    "member_id": member_2.id,
                    "name": member_2.name,
                    "cause": "combat",
                    "killer_id": member_1.id,
                })
            # Seize up to 2 adjacent border tiles on a fatal border kill before discarding the rest
            seized_on_kill = 0
            for loc in border_tiles[:2]:
                if loc in member_2.owned_land:
                    self._discard_land(member_2, loc)
                    self._acquire_land(member_1, loc)
                    seized_on_kill += 1
            self.declare_dead(member_2)
            if seized_on_kill == 0:
                # Non-bordering kill still awards a free conquest expansion
                self._expand(member_1, free=True)

        # 若攻击目标的颜色和自身相同，攻击者恢复颜色（退出组织）
        if np.allclose(member_1._current_color, member_2._current_color):
            member_1._current_color = member_1._color.copy()


    def fight(
        self, 
        prob_to_fight: float = 1.0
        ):
        """
        战斗
        """

    def _offer(
        self, 
        member_1: Member, 
        member_2: Member
    ) -> None:
        """
        member_1 给予 member_2 (capped positive-sum aid + comparative-advantage bilateral trade dividend)
        """
        if member_1 is member_2 or member_1.id == member_2.id:
            return
        if member_1 not in self.current_members or member_2 not in self.current_members:
            return

        # Preserve a tiny survival reserve so helping others doesn't auto-starve the giver to 0
        available = max(0.0, float(member_1.cargo) - 4.0)
        amount = min(float(member_1.offer), available)

        if amount < 1.0:
            return 

        # Check whether member_2 has genuinely offered to member_1 in-game (earned reciprocity)
        m1_mem = getattr(member_1, "interaction_memory", {}) or {}
        prev_from_2 = float(m1_mem.get("benefit_received", {}).get(member_2.id, 0.0))
        cur_from_2 = float(self.record_action_dict.get("benefit", {}).get((member_2.id, member_1.id), 0.0))
        reciprocal = (
            (prev_from_2 + cur_from_2) >= 2.0
            or member_2.id in getattr(member_1, "last_round_offers_received", {})
        )

        # Base transfer + capped sharing efficiency (prevents infinite cargo printing)
        aid_bonus = min(2.0, 0.10 * amount)
        member_1.cargo -= amount
        member_2.cargo += amount + aid_bonus

        # Comparative-advantage trade dividend: capped at 1/pair/round and <=2/member/round
        trade_dividend = 0.0
        pair_key = (min(int(member_1.id), int(member_2.id)), max(int(member_1.id), int(member_2.id)))
        div_pairs = getattr(self, "_round_dividend_pairs", set())
        div_counts = getattr(self, "_round_dividends_by_member", {})
        if (
            reciprocal
            and pair_key not in div_pairs
            and div_counts.get(member_1.id, 0) < 2
            and div_counts.get(member_2.id, 0) < 2
        ):
            div_pairs.add(pair_key)
            div_counts[member_1.id] = div_counts.get(member_1.id, 0) + 1
            div_counts[member_2.id] = div_counts.get(member_2.id, 0) + 1

            base_div = min(2.5, 0.14 * amount)
            # Parent-child pairs get half dividend (encourages cross-house trade coalitions)
            p1 = set(getattr(member_1, "parent_ids", []) or [])
            p2 = set(getattr(member_2, "parent_ids", []) or [])
            if member_2.id in p1 or member_1.id in p2:
                base_div *= 0.5

            # Golden Bazaar bonus
            has_bazaar = any(
                lm.get("kind") == "market"
                for lm in (self.land.member_landmarks(member_1) + self.land.member_landmarks(member_2))
            )
            if has_bazaar:
                base_div += 2.5

            trade_dividend = round(base_div, 2)
            member_1.cargo += trade_dividend
            member_2.cargo += trade_dividend
            member_1.vitality = min(float(Member._MAX_VITALITY), float(member_1.vitality) + 0.5)
            member_2.vitality = min(float(Member._MAX_VITALITY), float(member_2.vitality) + 0.5)

        # 修改关系矩阵
        self.relationship_modify("benefit", member_2, member_1, amount)

        # 记录
        if amount > 1e-15:
            self._record_actions(
                "benefit",
                member_1,
                member_2,
                amount,
                None
            )
            if hasattr(self, "round_events"):
                self.round_events.append({
                    "type": "offer",
                    "round_id": self.current_round,
                    "actor_id": member_1.id,
                    "target_id": member_2.id,
                    "amount": round(amount, 2),
                    "aid_bonus": round(aid_bonus, 2),
                    "trade_dividend": round(trade_dividend, 2),
                    "reciprocal": reciprocal,
                })

        # 被给予者被染色
        member_2._current_color = member_1._current_color

    def _convert_id_list_to_member_list(self, id_list: List[int | Tuple[int,int]]) -> List[Member]:
        """
        将id_list转换为member_list
        """
        member_list = []
        for id in id_list:
            if isinstance(id, tuple):
                land_owner = self.all_members[id[0]]
                obj = self.all_members[id[1]]
                member_list.append((land_owner, obj))
            else:
                member_list.append(self.all_members[id])

        return member_list
        
    def trade(
        self,
        prob_to_trade: float = 1.0
        ):
        """
        交易与交流
        """

    def _expand(
        self,
        member: Member,
        free: bool = False,
        target: Any = None,
    ):
        """
        扩张 (claims best adjacent empty tile — Map Sites > Fertile Groves —
        or marches toward an optional target coord (r, c) or Member).
        """
        if member not in self.current_members or member.land_num <= 0:
            return
        over = max(0, int(member.land_num) - 12)
        expand_cost = 0.0 if free else (5.0 + 0.45 * float(member.land_num) + 1.5 * float(over))
        if not free and float(member.cargo) < expand_cost + 6.0:
            return

        candidates = self.land.adjacent_empty_tiles(member)
        if not candidates:
            self._maintain_neighbor_list(member)
            if len(member.current_empty_loc_list) == 0:
                self._get_neighbors(member, backend="inner product")
                self._maintain_neighbor_list(member)
            candidates = list(member.current_empty_loc_list)
        if not candidates:
            return

        target_coord: Optional[Tuple[int, int]] = None
        if isinstance(target, (tuple, list)) and len(target) == 2:
            try:
                target_coord = (int(target[0]) % self.land.shape[0], int(target[1]) % self.land.shape[1])
            except (TypeError, ValueError):
                target_coord = None
        elif isinstance(target, Member) and target.owned_land:
            cpos = target.center_of_land(self.land)
            target_coord = (int(cpos[0]), int(cpos[1]))

        if target_coord is not None:
            def _dir_key(c: Tuple[int, int]) -> Tuple[float, float, Tuple[int, int]]:
                lm_bonus = -1.5 if c in self.land.landmarks else 0.0
                return (float(self.land.distance(c, target_coord)) + lm_bonus, -self.land.tile_fertility(c), c)
            loc = min(candidates, key=_dir_key)
        else:
            def _val_key(c: Tuple[int, int]) -> Tuple[int, float, Tuple[int, int]]:
                has_lm = 0 if c in self.land.landmarks else 1
                return (has_lm, -self.land.tile_fertility(c), c)
            loc = min(candidates, key=_val_key)

        if expand_cost > 0:
            member.cargo = max(0.0, float(member.cargo) - expand_cost)
        self._acquire_land(member, loc)
        member.current_empty_loc_list = [
            c for c in member.current_empty_loc_list if c != loc
        ]
        if not hasattr(self, "_expand_counts"):
            self._expand_counts = {}
        self._expand_counts[member.id] = self._expand_counts.get(member.id, 0) + 1
        terrain_code = str(self.land.terrain[loc[0], loc[1]])
        lm = self.land.landmarks.get(loc)
        if hasattr(self, "round_events"):
            self.round_events.append({
                "type": "expand",
                "round_id": self.current_round,
                "actor_id": member.id,
                "coord": [int(loc[0]), int(loc[1])],
                "terrain": terrain_code,
                "cost": round(expand_cost, 2),
                "new_land_num": int(member.land_num),
                "landmark": lm.get("name") if lm else None,
            })
            if lm:
                self.round_events.append({
                    "type": "landmark_claimed",
                    "round_id": self.current_round,
                    "actor_id": member.id,
                    "landmark_kind": lm.get("kind"),
                    "landmark_name": lm.get("name"),
                    "coord": [int(loc[0]), int(loc[1])],
                })

    def colonize(
        self,
    ) -> None:
        """
        集体扩张
        """
        for member in self.shuffled_members:
            self._expand(member)

    def consume(
        self, 
    ):
        """
        消费

            1. 计算消耗量。消耗量会随着年龄逐步提升 
            2. 优先从仓库食物扣除消耗量，不足部分扣除血量，若血量小于零则记为死亡
            3. 从剩余仓库中吃食物恢复血量
            4. 按个体粮仓容量腐败超额余粮
            5. 若有死亡案例，更新集体列表，更新编号，更新关系矩阵
        """
        for member in list(self.current_members):
            consumption = member.consume()

            # 记录
            self.record_total_consumption[-1] += consumption

            if member.autopsy():
                if hasattr(self, "round_events"):
                    self.round_events.append({
                        "type": "death",
                        "round_id": self.current_round,
                        "member_id": member.id,
                        "name": member.name,
                        "cause": "old_age" if member.age >= 85 else "starvation",
                    })
                self.declare_dead(member)

        for member in self.current_members:
            member.recover()
            member.spoil_surplus()

    def _offer_land(
        self, 
        member_1: Member, 
        member_2: Member,
        assigned_pos: float = None,
    ) -> None:
        """
        member_1 给予 member_2。  
        选出离自己最远的，离对方最近的land。  
        在提供"理想"位置时，会自动在给予者的土地中选出离assigned_pos最近的土地。
        """
        if member_1 is member_2 or member_1.id == member_2.id:
            return
        # Protect giver's last tile unless explicit assigned_pos (e.g., reproduction heritage)
        if assigned_pos is None and member_1.land_num <= 1:
            return
        if member_1.land_num == 0:
            raise RuntimeError("给予土地的人应该拥有至少一块土地")
        if member_2.land_num == 0 and assigned_pos is None:
            return

        pos_1 = member_1.center_of_land(self.land)
        if assigned_pos is None:
            pos_2 = member_2.center_of_land(self.land)
        else:
            pos_2 = assigned_pos

        farthest_distance = -np.inf
        for land in member_1.owned_land:
            distance = self.land.distance(pos_1, land) - self.land.distance(pos_2, land)
            # distance = np.sum((pos_1 - land)**2) - np.sum((pos_2 - land)**2)
            if distance > farthest_distance:
                farthest_distance = distance
                farthest_pos = land
        pos = farthest_pos

        # 结算给予
        self._discard_land(member_1, pos)
        self._acquire_land(member_2, pos)

        # 修改关系矩阵
        self.relationship_modify("benefit_land", member_2, member_1, 1)

        # 记录
        self._record_actions(
            "benefit_land",
            member_1,
            member_2,
            1,
            None
        )
        if hasattr(self, "round_events"):
            self.round_events.append({
                "type": "offer_land",
                "round_id": self.current_round,
                "actor_id": member_1.id,
                "target_id": member_2.id,
                "coord": [int(pos[0]), int(pos[1])],
            })
            
        # 被给予者被染色
        member_2._current_color = member_1._current_color

    def land_distribute(
        self,
        prob_to_distr: float = 1.0
        ):
        """
        交易与交流
        """

    def can_bear(
        self,
        member_1: Member,
        member_2: Member,
        require_consent: bool = True,
    ) -> Tuple[bool, str]:
        """Validate whether member_1 and member_2 can safely and consensually reproduce."""
        if member_1 is member_2 or member_1.id == member_2.id:
            return False, "cannot reproduce with self"
        if member_1 not in self.current_members or member_2 not in self.current_members:
            return False, "both parents must be alive"
        max_pop = int(getattr(self, "max_population", 10))
        if len(self.current_members) >= max_pop:
            return False, f"population cap reached ({max_pop})"
        # Block close-kin reproduction (parent-child or full siblings) and prevent single-couple monopoly
        p1_parents = set(getattr(member_1, "parent_ids", []) or [])
        p2_parents = set(getattr(member_2, "parent_ids", []) or [])
        if member_1.id in p2_parents or member_2.id in p1_parents:
            return False, "cannot reproduce with parent or child"
        if p1_parents and p2_parents and (p1_parents & p2_parents):
            return False, "cannot reproduce with sibling"
        living_ids = {m.id for m in self.current_members}
        m1_living_kids = [cid for cid in (getattr(member_1, "children_ids", []) or []) if cid in living_ids]
        m2_living_kids = [cid for cid in (getattr(member_2, "children_ids", []) or []) if cid in living_ids]
        shared_living_kids = set(m1_living_kids) & set(m2_living_kids)
        if len(shared_living_kids) >= 2:
            return False, "pair already has 2 living heirs"
        if len(m1_living_kids) >= 3 or len(m2_living_kids) >= 3:
            return False, "parent already has 3 living heirs"
        if not member_1.is_qualified_to_reproduce:
            return False, f"parent {member_1.id} unqualified (need age>={Member._MIN_REPRODUCE_AGE}, land>={Member._LAND_HERITAGE + 1})"
        if not member_2.is_qualified_to_reproduce:
            return False, f"parent {member_2.id} unqualified (need age>={Member._MIN_REPRODUCE_AGE}, land>={Member._LAND_HERITAGE + 1})"
        if float(member_1.vitality) < 45.0 or float(member_2.vitality) < 45.0:
            return False, "both parents need vitality >= 45"
        if float(member_1.cargo) < 15.0 or float(member_2.cargo) < 15.0:
            return False, "both parents need cargo >= 15"
        if (float(member_1.cargo) + float(member_1.vitality)) < Island._REPRODUCE_REQUIREMENT or (
            float(member_2.cargo) + float(member_2.vitality)
        ) < Island._REPRODUCE_REQUIREMENT:
            return False, f"both parents need vitality+cargo >= {Island._REPRODUCE_REQUIREMENT}"
        cd = int(Island._REPRODUCE_COOLDOWN)
        if (self.current_round - int(getattr(member_1, "last_reproduce_round", -100))) < cd:
            return False, f"parent {member_1.id} on reproduction cooldown"
        if (self.current_round - int(getattr(member_2, "last_reproduce_round", -100))) < cd:
            return False, f"parent {member_2.id} on reproduction cooldown"
        if require_consent:
            allies = self._count_mutual_allies(member_1, exclude_id=-1)
            if member_2.id not in allies:
                return False, "reproduction requires bilateral alliance consent"
        return True, "ok"

    def _bear(
        self,
        member_1: Member, 
        member_2: Member,
        require_consent: bool = True,
    ):
        ok, reason = self.can_bear(member_1, member_2, require_consent=require_consent)
        if not ok:
            self._logger.info(f"\t生育未满足条件 ({member_1}, {member_2}): {reason}")
            return None

        child_id = len(self.all_members)
        child_sur_id = self.current_member_num

        child = Member.born(
            member_1,
            member_2,
            self._NAME_LIST[child_id % len(self._NAME_LIST)],
            child_id,
            child_sur_id,
            self._rng
        )
        self.member_list_modify(
            append=[child],
            appended_rela_columns=np.zeros((self.current_member_num, 1)),
            appended_rela_rows=np.zeros((1, self.current_member_num)),
        )
        
        # 计算双亲给予孩子初始血量 (from cargo first, keeping parents safely above 20 vitality)
        vitality_base = float(Member._CHILD_VITALITY)
        member_1_total = float(member_1.cargo) + float(member_1.vitality)
        member_2_total = float(member_2.cargo) + float(member_2.vitality)
        total = max(1.0, member_1_total + member_2_total)
        member_1_give = vitality_base * member_1_total / total
        member_2_give = vitality_base * member_2_total / total
        for parent, give in ((member_1, member_1_give), (member_2, member_2_give)):
            if parent.cargo >= give:
                parent.cargo -= give
            else:
                shortfall = give - float(parent.cargo)
                parent.cargo = 0.0
                parent.vitality = max(20.0, float(parent.vitality) - shortfall)
        child.vitality = vitality_base

        # 孩子与父母建立初始家族纽带 (bilateral family alliance from birth)
        self.relationship_modify("benefit", child, member_1, member_1_give)
        self.relationship_modify("benefit", child, member_2, member_2_give)
        for parent, give in ((member_1, member_1_give), (member_2, member_2_give)):
            child.record_interaction("benefit_received", parent.id, give)
            child.record_interaction("benefit_given", parent.id, 3.0)
            parent.record_interaction("benefit_given", child.id, give)
            parent.record_interaction("benefit_received", child.id, 3.0)

        # 父母无条件地offer孩子一次 (seed starting cargo)
        self._offer(member_1, child)
        self._offer(member_2, child)

        # 父母给予孩子土地 (1-2 tiles each while ensuring each parent keeps >= 2 tiles)
        center_pos = (member_1.center_of_land(self.land) + member_2.center_of_land(self.land)) / 2
        for parent in (member_1, member_2):
            tiles_to_give = min(int(Member._LAND_HERITAGE), max(1, int(parent.land_num) - 2))
            for _ in range(tiles_to_give):
                if parent.land_num > 1:
                    self._offer_land(parent, child, assigned_pos=center_pos)

        # 孩子计算、恢复血量
        child.recover()

        member_1.last_reproduce_round = self.current_round
        member_2.last_reproduce_round = self.current_round

        if hasattr(self, "round_events"):
            self.round_events.append({
                "type": "birth",
                "round_id": self.current_round,
                "child_id": child.id,
                "child_name": child.name,
                "parent_ids": [member_1.id, member_2.id],
                "generation": child.generation,
                "land_num": int(child.land_num),
                "vitality": round(float(child.vitality), 1),
                "cargo": round(float(child.cargo), 1),
            })

        self._logger.info(f"\t{member_1} 和 {member_2} 生育了 {child} (Gen {child.generation})")
        return child

    def reproduce(
        self, 
        prob_of_reproduce: float = 1.0
    ):
        """
        生育

            1. 择出满足年龄条件的人
            2. 随机分组，组内排序。
            3. 每组内便利，根据【生育决策】函数，判断互相好感，选择父母
            4. 判断双方是否满足生育条件（血量和仓库之和）
            5. 父母按比例扣除仓库数，总和为固定值，仓库不足时扣除血量。
            6. 产生孩子。设定孩子年龄（0），父母。孩子随机继承父母的基本属性与决策参数，添加**少许**随机浮动。孩子的初始血量为固定值（小于父母消耗值），存储……
            7. 父母无条件地offer孩子一次
            8. 若有出生案例，更新集体列表，更新编号，更新关系矩阵
            
        """

    def new_round(self, save_file: bool = True, log_status=False):
        # Gently decay prior cumulative interaction memory before stamping previous round's fresh actions
        for member in self.current_members:
            if hasattr(member, "decay_interaction_memory"):
                member.decay_interaction_memory(0.96)

        # ── Stamp per-member round summary for mechanism code access ──
        self._stamp_member_action_summaries()

        # 输出内容
        if self.current_round % Island._RECORD_PERIOD == 0:
            # 保存
            if save_file:
                # self.save_to_pickle(self._save_path + f"{self.current_round:d}.island")
                pass

            # 输出
            if log_status:
                self.log_status()

            # 初始化存储
            self._record_init_per_period()

        # 回合数+1
        self.current_round += 1

        # 每个存活成员增加一岁
        for member in self.current_members:
            member.age += 1

    def log_status(
        self,
        action = False,
        summary = True,
        members = True,
        log_instead_of_print = True,
        ):
        log_str = ""

        log_str += "#" * 21 + f" {self.current_round:d} " + "#" * 21 + "\n"

        if action:
            log_str += "=" * 21 + " 攻击 " + "=" * 21 + "\n"
            if self.record_action_dict["attack"] != {}:
                for (mem_1, mem_2), value in self.record_action_dict["attack"].items():
                    member_1 = self.all_members[mem_1]
                    member_2 = self.all_members[mem_2]
                    log_str += f"\t{member_1} --{value:.1f}-> {member_2} \n"

            log_str += "=" * 21 + " 给予 " + "=" * 21 + "\n"
            if self.record_action_dict["benefit"] != {}:
                for (mem_1, mem_2), value in self.record_action_dict["benefit"].items():
                    member_1 = self.all_members[mem_1]
                    member_2 = self.all_members[mem_2]
                    log_str += f"\t{member_1} --{value:.1f}-> {member_2} \n" 

            log_str += "=" * 20 + " 给予土地 " + "=" * 20 + "\n"
            if self.record_action_dict["benefit_land"] != {}:
                for (mem_1, mem_2), value in self.record_action_dict["benefit_land"].items():
                    member_1 = self.all_members[mem_1]
                    member_2 = self.all_members[mem_2]
                    log_str += f"\t{member_1} --{value:.1f}-> {member_2} \n"

        if summary:
            log_str += "=" * 50 + "\n"
            log_str += f"本轮出生：{self.record_born} \n"
            log_str += f"本轮死亡：{self.record_death} \n"
            log_str += f"本轮总给予：{self.record_total_dict['benefit'][-1]:.1f} \n"
            log_str += f"本轮总攻击：{self.record_total_dict['attack'][-1]:.1f} \n"
            log_str += f"本轮总产量：{self.record_total_production[-1]:.1f} \n"
            log_str += f"本轮总消耗：{self.record_total_consumption[-1]:.1f} \n"
            
        if members:
            log_str += "=" * 50 + "\n"
            log_str += "\t ID Sur_ID  姓名          年龄   血量    仓库    土地数 \n"
            for member in self.current_members:
                space_after_name = " " * (10 - len(member.name))

                mem_str = (
                    f"\t[{member.id}, {member.surviver_id}] "
                    f"{member.name}:{space_after_name}"
                    f"   {member.age}," 
                    f"   {member.vitality:.1f},"
                    f"   {member.cargo:.1f}"
                    f"   {member.land_num:d}({100*member.land_num/np.prod(self.land.shape):.1f}%)"
                    "\n"
                )

                if not log_instead_of_print:
                    mem_str = colored(
                            member._current_color,
                            mem_str
                        )
            
                log_str += mem_str

        if log_instead_of_print:
            self._logger.info(log_str)
        else:
            print(log_str)
