"""Shared island base classes (population, relationships, grid, persistence)."""

from __future__ import annotations

import logging
import math
import os
import pickle
import sys
from time import time
from typing import Any, Dict, List, Optional, Set, Tuple, Type, Union

import numpy as np
import pandas as pd

from shared.land import Land
from shared.member import IslandMemberBase, MemberBase, colored
from shared.save import path_decorator
from shared.settings import name_list


def _safe_hellinger_term(numer: np.ndarray, l_p: np.ndarray, l_q: np.ndarray) -> np.ndarray:
    denom = np.sqrt(l_p * l_q)
    out = np.zeros_like(numer, dtype=np.float64)
    np.divide(numer, denom, out=out, where=denom > 0.0)
    return np.clip(out, 0.0, 1.0)


def _build_l1_hellinger_overlap_state(relationship: np.ndarray) -> Dict[str, Any]:
    """Compute exact pairwise L1-normalized Hellinger overlap matrix and reusable incremental state."""
    n = relationship.shape[0]
    if n <= 2:
        return {
            "n": n,
            "overlap": np.zeros((n, n), dtype=np.float64),
            "inc_updates": 0,
        }

    mat = np.nan_to_num(np.asarray(relationship, dtype=np.float64), nan=0.0, copy=True)
    np.fill_diagonal(mat, 0.0)

    abs_mat = np.abs(mat)
    row_l1 = np.sum(abs_mat, axis=1)  # shape (N,)
    col_l1 = np.sum(abs_mat, axis=0)  # shape (N,)

    # Exact L1 norms for each pair (i, j) after zeroing both i and j (diagonal is already 0)
    l_u_row = np.maximum(row_l1[:, None] - abs_mat, 0.0)       # ||mat[i, \ {i, j}]||_1
    l_u_col = np.maximum(col_l1[:, None] - abs_mat.T, 0.0)     # ||mat[\ {i, j}, i]||_1
    l_v_row = np.maximum(row_l1[None, :] - abs_mat.T, 0.0)     # ||mat[j, \ {i, j}]||_1
    l_v_col = np.maximum(col_l1[None, :] - abs_mat, 0.0)       # ||mat[\ {i, j}, j]||_1

    # Exact algebraic split: sqrt(max(a*b, 0)) = sqrt(a+)*sqrt(b+) + sqrt(a-)*sqrt(b-)
    # Because diag(mat) == 0, k=i and k=j contribute identically 0 to all 4 products.
    p_pos = np.sqrt(np.maximum(mat, 0.0))
    p_neg = np.sqrt(np.maximum(-mat, 0.0))

    s_rr = (p_pos @ p_pos.T) + (p_neg @ p_neg.T)
    s_rc = (p_pos @ p_pos) + (p_neg @ p_neg)
    s_cr = s_rc.T
    s_cc = (p_pos.T @ p_pos) + (p_neg.T @ p_neg)

    t1 = _safe_hellinger_term(s_rr, l_u_row, l_v_row)
    t2 = _safe_hellinger_term(s_rc, l_u_row, l_v_col)
    t3 = _safe_hellinger_term(s_cr, l_u_col, l_v_row)
    t4 = _safe_hellinger_term(s_cc, l_u_col, l_v_col)

    overlap = (t1 + t2 + t3 + t4) * 0.25
    np.fill_diagonal(overlap, 0.0)
    return {
        "n": n,
        "abs_mat": abs_mat,
        "row_l1": row_l1,
        "col_l1": col_l1,
        "p_pos": p_pos,
        "p_neg": p_neg,
        "s_rr": s_rr,
        "s_rc": s_rc,
        "s_cc": s_cc,
        "overlap": overlap,
        "inc_updates": 0,
    }


def _apply_incremental_overlap_edits(
    state: Dict[str, Any],
    relationship: np.ndarray,
    edits: Dict[Tuple[int, int], float],
) -> None:
    """Apply exact O(K * N) updates to cached overlap state for K edited off-diagonal entries."""
    n = state["n"]
    if n <= 2 or not edits:
        return

    abs_mat = state["abs_mat"]
    row_l1 = state["row_l1"]
    col_l1 = state["col_l1"]
    p_pos = state["p_pos"]
    p_neg = state["p_neg"]
    s_rr = state["s_rr"]
    s_rc = state["s_rc"]
    s_cc = state["s_cc"]
    overlap = state["overlap"]

    dirty_nodes: Set[int] = set()
    for (r, c), raw_old in edits.items():
        if r == c or r < 0 or c < 0 or r >= n or c >= n:
            continue
        old_v = 0.0 if (raw_old != raw_old) else float(raw_old)
        raw_new = float(relationship[r, c])
        new_v = 0.0 if (raw_new != raw_new) else raw_new
        if new_v == old_v:
            continue

        old_p = float(p_pos[r, c])
        old_n = float(p_neg[r, c])
        new_p = math.sqrt(new_v) if new_v > 0.0 else 0.0
        new_n = math.sqrt(-new_v) if new_v < 0.0 else 0.0
        dp = new_p - old_p
        dn = new_n - old_n

        # Update Gram products using pre-edit p_pos/p_neg so off-diagonal deltas are exact
        if dp != 0.0 or dn != 0.0:
            delta_rr = dp * p_pos[:, c] + dn * p_neg[:, c]
            delta_rr[r] = (new_p * new_p - old_p * old_p) + (new_n * new_n - old_n * old_n)
            s_rr[r, :] += delta_rr
            s_rr[:, r] = s_rr[r, :]

            s_rc[r, :] += dp * p_pos[c, :] + dn * p_neg[c, :]
            s_rc[:, c] += dp * p_pos[:, r] + dn * p_neg[:, r]

            delta_cc = dp * p_pos[r, :] + dn * p_neg[r, :]
            delta_cc[c] = (new_p * new_p - old_p * old_p) + (new_n * new_n - old_n * old_n)
            s_cc[c, :] += delta_cc
            s_cc[:, c] = s_cc[c, :]

            p_pos[r, c] = new_p
            p_neg[r, c] = new_n

        old_abs = float(abs_mat[r, c])
        new_abs = abs(new_v)
        da = new_abs - old_abs
        if da != 0.0:
            abs_mat[r, c] = new_abs
            row_l1[r] = max(0.0, float(row_l1[r]) + da)
            col_l1[c] = max(0.0, float(col_l1[c]) + da)

        dirty_nodes.add(r)
        dirty_nodes.add(c)

    if not dirty_nodes:
        return

    nodes = np.fromiter(dirty_nodes, dtype=np.intp, count=len(dirty_nodes))
    a_uv = abs_mat[nodes, :]
    a_vu = abs_mat[:, nodes].T

    l_u_row = np.maximum(row_l1[nodes, None] - a_uv, 0.0)
    l_u_col = np.maximum(col_l1[nodes, None] - a_vu, 0.0)
    l_v_row = np.maximum(row_l1[None, :] - a_vu, 0.0)
    l_v_col = np.maximum(col_l1[None, :] - a_uv, 0.0)

    t1 = _safe_hellinger_term(s_rr[nodes, :], l_u_row, l_v_row)
    t2 = _safe_hellinger_term(s_rc[nodes, :], l_u_row, l_v_col)
    t3 = _safe_hellinger_term(s_rc[:, nodes].T, l_u_col, l_v_row)
    t4 = _safe_hellinger_term(s_cc[nodes, :], l_u_col, l_v_col)

    rows_ov = (t1 + t2 + t3 + t4) * 0.25
    overlap[nodes, :] = rows_ov
    overlap[:, nodes] = rows_ov.T
    overlap[nodes, nodes] = 0.0
    state["inc_updates"] += len(edits)


def _recompute_overlap_for_nodes(state: Dict[str, Any], dirty_nodes: Set[int]) -> None:
    """Recompute symmetric overlap rows & columns for a set of dirty node indices."""
    n = state["n"]
    if n <= 2 or not dirty_nodes:
        return
    nodes = np.fromiter(dirty_nodes, dtype=np.intp, count=len(dirty_nodes))
    abs_mat = state["abs_mat"]
    row_l1 = state["row_l1"]
    col_l1 = state["col_l1"]
    s_rr = state["s_rr"]
    s_rc = state["s_rc"]
    s_cc = state["s_cc"]
    overlap = state["overlap"]

    a_uv = abs_mat[nodes, :]
    a_vu = abs_mat[:, nodes].T

    l_u_row = np.maximum(row_l1[nodes, None] - a_uv, 0.0)
    l_u_col = np.maximum(col_l1[nodes, None] - a_vu, 0.0)
    l_v_row = np.maximum(row_l1[None, :] - a_vu, 0.0)
    l_v_col = np.maximum(col_l1[None, :] - a_uv, 0.0)

    t1 = _safe_hellinger_term(s_rr[nodes, :], l_u_row, l_v_row)
    t2 = _safe_hellinger_term(s_rc[nodes, :], l_u_row, l_v_col)
    t3 = _safe_hellinger_term(s_rc[:, nodes].T, l_u_col, l_v_row)
    t4 = _safe_hellinger_term(s_cc[nodes, :], l_u_col, l_v_col)

    rows_ov = (t1 + t2 + t3 + t4) * 0.25
    overlap[nodes, :] = rows_ov
    overlap[:, nodes] = rows_ov.T
    overlap[nodes, nodes] = 0.0


def _append_overlap_state(
    state: Dict[str, Any],
    new_relationship: np.ndarray,
    appended_num: int,
) -> Optional[Dict[str, Any]]:
    """Incrementally grow cached overlap state by `appended_num` members without O(N^3) matmul."""
    old_n = int(state["n"])
    new_n = old_n + int(appended_num)
    if new_n <= 2:
        return {
            "n": new_n,
            "overlap": np.zeros((new_n, new_n), dtype=np.float64),
            "inc_updates": 0,
        }
    if old_n <= 2 or "abs_mat" not in state:
        return None  # Caller falls back to full build (cheap for tiny N <= 2)

    def _pad2(arr: np.ndarray) -> np.ndarray:
        out = np.zeros((new_n, new_n), dtype=np.float64)
        out[:old_n, :old_n] = arr
        return out

    def _pad1(arr: np.ndarray) -> np.ndarray:
        out = np.zeros((new_n,), dtype=np.float64)
        out[:old_n] = arr
        return out

    grown: Dict[str, Any] = {
        "n": new_n,
        "abs_mat": _pad2(state["abs_mat"]),
        "row_l1": _pad1(state["row_l1"]),
        "col_l1": _pad1(state["col_l1"]),
        "p_pos": _pad2(state["p_pos"]),
        "p_neg": _pad2(state["p_neg"]),
        "s_rr": _pad2(state["s_rr"]),
        "s_rc": _pad2(state["s_rc"]),
        "s_cc": _pad2(state["s_cc"]),
        "overlap": _pad2(state["overlap"]),
        "inc_updates": int(state.get("inc_updates", 0)),
    }

    # Check if appended rows/cols contain any non-zero entries; in births they are all zero.
    sub_cols = np.nan_to_num(new_relationship[:old_n, old_n:], nan=0.0)
    sub_rows = np.nan_to_num(new_relationship[old_n:, :old_n], nan=0.0)
    if np.any(sub_cols != 0.0) or np.any(sub_rows != 0.0):
        edits: Dict[Tuple[int, int], float] = {}
        nz_c = np.argwhere(sub_cols != 0.0)
        for r, c_off in nz_c:
            edits[(int(r), old_n + int(c_off))] = 0.0
        nz_r = np.argwhere(sub_rows != 0.0)
        for r_off, c in nz_r:
            edits[(old_n + int(r_off), int(c))] = 0.0
        if len(edits) > max(8, new_n // 2):
            return None
        _apply_incremental_overlap_edits(grown, new_relationship, edits)
    return grown


def _drop_overlap_state(
    state: Dict[str, Any],
    drop_indices: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """Incrementally shrink cached overlap state after dropping `drop_indices` without O(N^3) matmul."""
    old_n = int(state["n"])
    drop_arr = np.unique(np.asarray(drop_indices, dtype=np.intp))
    k = int(drop_arr.size)
    if k == 0:
        return state
    new_n = old_n - k
    if new_n <= 2:
        return {
            "n": new_n,
            "overlap": np.zeros((new_n, new_n), dtype=np.float64),
            "inc_updates": 0,
        }
    if old_n <= 2 or "abs_mat" not in state:
        return None
    if k > max(4, old_n // 4) or int(state.get("inc_updates", 0)) >= 150:
        return None

    keep_mask = np.ones(old_n, dtype=bool)
    keep_mask[drop_arr] = False
    keep = np.nonzero(keep_mask)[0]

    abs_mat_old = state["abs_mat"]
    p_pos_old = state["p_pos"]
    p_neg_old = state["p_neg"]

    # Extract dropped rows/cols restricted to surviving indices
    abs_kd = abs_mat_old[np.ix_(keep, drop_arr)]   # (new_n, k)
    abs_dk = abs_mat_old[np.ix_(drop_arr, keep)]   # (k, new_n)

    row_l1_new = np.maximum(state["row_l1"][keep] - np.sum(abs_kd, axis=1), 0.0)
    col_l1_new = np.maximum(state["col_l1"][keep] - np.sum(abs_dk, axis=0), 0.0)
    row_l1_new[row_l1_new < 1e-12] = 0.0
    col_l1_new[col_l1_new < 1e-12] = 0.0

    dirty_mask = (np.sum(abs_kd, axis=1) > 0.0) | (np.sum(abs_dk, axis=0) > 0.0)
    dirty_idx = np.nonzero(dirty_mask)[0]

    s_rr_new = state["s_rr"][np.ix_(keep, keep)].copy()
    s_rc_new = state["s_rc"][np.ix_(keep, keep)].copy()
    s_cc_new = state["s_cc"][np.ix_(keep, keep)].copy()

    if dirty_idx.size > 0:
        p_pos_kd = p_pos_old[np.ix_(keep, drop_arr)]  # (new_n, k)
        p_neg_kd = p_neg_old[np.ix_(keep, drop_arr)]
        p_pos_dk = p_pos_old[np.ix_(drop_arr, keep)]  # (k, new_n)
        p_neg_dk = p_neg_old[np.ix_(drop_arr, keep)]

        # Subtract only on the active dirty x dirty subblock (exact because non-dirty entries are 0)
        d = dirty_idx
        p_kd_d = p_pos_kd[d, :]
        n_kd_d = p_neg_kd[d, :]
        p_dk_d = p_pos_dk[:, d]
        n_dk_d = p_neg_dk[:, d]

        sub = np.ix_(d, d)
        rr_sub = np.maximum(s_rr_new[sub] - (p_kd_d @ p_kd_d.T + n_kd_d @ n_kd_d.T), 0.0)
        rc_sub = np.maximum(s_rc_new[sub] - (p_kd_d @ p_dk_d + n_kd_d @ n_dk_d), 0.0)
        cc_sub = np.maximum(s_cc_new[sub] - (p_dk_d.T @ p_dk_d + n_dk_d.T @ n_dk_d), 0.0)
        rr_sub[rr_sub < 1e-12] = 0.0
        rc_sub[rc_sub < 1e-12] = 0.0
        cc_sub[cc_sub < 1e-12] = 0.0
        s_rr_new[sub] = rr_sub
        s_rc_new[sub] = rc_sub
        s_cc_new[sub] = cc_sub

    shrunk: Dict[str, Any] = {
        "n": new_n,
        "abs_mat": abs_mat_old[np.ix_(keep, keep)].copy(),
        "row_l1": row_l1_new,
        "col_l1": col_l1_new,
        "p_pos": p_pos_old[np.ix_(keep, keep)].copy(),
        "p_neg": p_neg_old[np.ix_(keep, keep)].copy(),
        "s_rr": s_rr_new,
        "s_rc": s_rc_new,
        "s_cc": s_cc_new,
        "overlap": state["overlap"][np.ix_(keep, keep)].copy(),
        "inc_updates": int(state.get("inc_updates", 0)) + int(dirty_idx.size),
    }

    if dirty_idx.size > 0:
        _recompute_overlap_for_nodes(shrunk, set(int(x) for x in dirty_idx))
    return shrunk


def _compute_l1_hellinger_overlap_matrix(relationship: np.ndarray) -> np.ndarray:
    """Compute exact pairwise L1-normalized Hellinger overlap matrix in O(N^2) via BLAS.

    For every pair (i, j) with i != j, indices i and j are excluded from both vectors
    BEFORE L1 normalization, matching the exact per-pair formula:
        (t_rr + t_rc + t_cr + t_cc) / 4.0
    where each term is sum_{k not in {i, j}} sqrt(max(p_k * q_k, 0)) over L1-normalized
    row/column vectors, strictly in [0.0, 1.0].
    """
    return _build_l1_hellinger_overlap_state(relationship)["overlap"]


class IslandBase:
    """Base population & relationship-matrix container shared by all Leviathan simulations."""

    all_members: List[MemberBase]
    current_members: List[MemberBase]

    def __init__(
        self,
        init_member_number: int,
        random_seed: Optional[int] = None,
    ) -> None:
        self._create_from_file = False
        self._file_name = ""

        if random_seed is not None:
            self._random_seed = int(random_seed)
        else:
            self._random_seed = int(time())
        self._rng = np.random.default_rng(self._random_seed)

        self._NAME_LIST = self._rng.permutation(name_list)
        self.init_member_num = int(init_member_number)
        self.current_member_num = self.init_member_num

        self.init_members: List[MemberBase] = []
        self.all_members: List[MemberBase] = []
        self.current_members: List[MemberBase] = []
        self.relationship_dict: Dict[str, np.ndarray] = {}
        self._overlap_cache: Optional[Dict[str, np.ndarray]] = None
        self._overlap_key_state: Dict[str, Dict[str, Any]] = {}
        self._overlap_pending_edits: Dict[str, Dict[Tuple[int, int], float]] = {}

    # ── Member lookups & reference resolution ────────────────────────────────

    def member_by_name(self, name: str) -> MemberBase:
        for member in self.current_members:
            if member.name == name:
                return member
        for member in self.all_members:
            if member.name == name:
                return member
        raise KeyError(f"Member {name} not found!")

    def _backup_member_list(self, member_list: List[Any]) -> List[Any]:
        return [member for member in member_list]

    def resolve_member_index(
        self,
        member_ref: Union[int, MemberBase],
        prefer_index: bool = True,
    ) -> Optional[int]:
        """Resolve a member reference (object, index, or stable id) to current_members index."""
        if member_ref is None:
            return None

        if isinstance(member_ref, MemberBase):
            idx = getattr(member_ref, "surviver_id", None)
            if isinstance(idx, int) and 0 <= idx < len(self.current_members):
                return idx
            member_ref = getattr(member_ref, "id", None)
            if member_ref is None:
                return None

        try:
            ref_int = int(member_ref)
        except (TypeError, ValueError):
            return None

        if prefer_index and 0 <= ref_int < len(self.current_members):
            return ref_int

        for idx, member in enumerate(self.current_members):
            if getattr(member, "id", None) == ref_int:
                return idx

        if 0 <= ref_int < len(self.current_members):
            return ref_int
        return None

    def resolve_member_index_by_id(self, member_id: Union[int, MemberBase]) -> Optional[int]:
        return self.resolve_member_index(member_id, prefer_index=False)

    def resolve_member_id(self, member_ref: Union[int, MemberBase]) -> Optional[int]:
        if isinstance(member_ref, MemberBase):
            return getattr(member_ref, "id", None)
        idx = self.resolve_member_index(member_ref, prefer_index=True)
        if idx is None or not (0 <= idx < len(self.current_members)):
            return None
        return getattr(self.current_members[idx], "id", None)

    def get_member_by_id(self, member_id: Union[int, MemberBase]) -> Optional[MemberBase]:
        idx = self.resolve_member_index_by_id(member_id)
        if idx is None:
            return None
        return self.current_members[idx]

    @property
    def is_dead(self) -> bool:
        return self.current_member_num == 0

    @property
    def shuffled_members(self) -> List[Any]:
        shuffled = self._backup_member_list(self.current_members)
        self._rng.shuffle(shuffled)
        return shuffled

    # ── Population list & relationship matrix mutations ──────────────────────

    def _member_list_append(
        self,
        append: Optional[List[Any]] = None,
        appended_rela_rows: Any = None,
        appended_rela_columns: Any = None,
    ) -> None:
        append = append or []
        appended_num = len(append)
        prev_member_num = self.current_member_num

        if self.relationship_dict:
            if not isinstance(appended_rela_columns, (np.ndarray, dict)):
                raise ValueError("关系矩阵增添的列应该是ndarray或dict类型")
            if not isinstance(appended_rela_rows, (np.ndarray, dict)):
                raise ValueError("关系矩阵增添的行应该是ndarray或dict类型")
            if isinstance(appended_rela_columns, dict):
                for key, item in appended_rela_columns.items():
                    assert item.shape == (prev_member_num, appended_num), f"对于{key}，输入关系列形状不匹配"
            else:
                assert appended_rela_columns.shape == (prev_member_num, appended_num), "输入关系列形状不匹配"
            if isinstance(appended_rela_rows, dict):
                for key, item in appended_rela_rows.items():
                    assert item.shape == (appended_num, prev_member_num), f"对于{key}，输入关系行形状不匹配"
            else:
                assert appended_rela_rows.shape == (appended_num, prev_member_num), "输入关系行形状不匹配"

        for member in append:
            member.surviver_id = self.current_member_num
            self.current_members.append(member)
            self.all_members.append(member)
            self.current_member_num += 1

        if hasattr(self, "record_born"):
            self.record_born = self.record_born + append

        for key in self.relationship_dict.keys():
            tmp_old = self.relationship_dict[key].copy()
            tmp_new = np.zeros((self.current_member_num, self.current_member_num))
            tmp_new[:prev_member_num, :prev_member_num] = tmp_old
            cols = appended_rela_columns[key] if isinstance(appended_rela_columns, dict) else appended_rela_columns
            rows = appended_rela_rows[key] if isinstance(appended_rela_rows, dict) else appended_rela_rows
            tmp_new[:prev_member_num, prev_member_num:] = cols
            tmp_new[prev_member_num:, :prev_member_num] = rows
            np.fill_diagonal(tmp_new, np.nan)
            self.relationship_dict[key] = tmp_new

    def _member_list_drop(self, drop: Optional[List[Any]] = None) -> None:
        drop = drop or []
        drop_id = np.array([member.id for member in drop])
        drop_sur_id = np.array([member.surviver_id for member in drop])

        if (drop_sur_id == None).any():  # noqa: E711
            raise AttributeError("被删除对象应该有surviver_id")

        for member in drop:
            if hasattr(member, "owned_land"):
                assert member.owned_land == [], "被删除对象应该没有土地"

        argsort_sur_id = np.argsort(drop_sur_id)[::-1]
        drop_id = drop_id[argsort_sur_id]
        drop_sur_id = drop_sur_id[argsort_sur_id]

        for idx in range(len(drop_id)):
            id_to_drop = drop_id[idx]
            sur_id_to_drop = drop_sur_id[idx]
            assert self.current_members[sur_id_to_drop].id == id_to_drop, "删除对象不匹配"
            self.current_members[sur_id_to_drop].surviver_id = None
            del self.current_members[sur_id_to_drop]
            self.current_member_num -= 1

        for key in self.relationship_dict.keys():
            tmp = np.delete(self.relationship_dict[key], drop_sur_id, axis=0)
            tmp = np.delete(tmp, drop_sur_id, axis=1)
            self.relationship_dict[key] = tmp

        for sur_id in range(self.current_member_num):
            self.current_members[sur_id].surviver_id = sur_id

    def _flush_pending_overlap_edits_before_resize(self) -> None:
        """Apply any queued cell edits to `_overlap_key_state` before a population resize."""
        key_state = getattr(self, "_overlap_key_state", None)
        pending = getattr(self, "_overlap_pending_edits", None)
        if not key_state or not pending:
            return
        for key in list(pending.keys()):
            edits = pending.pop(key, None)
            if not edits:
                continue
            state = key_state.get(key)
            rel = self.relationship_dict.get(key)
            if (
                state is None
                or rel is None
                or state.get("n") != rel.shape[0]
                or len(edits) > max(8, rel.shape[0] // 2)
                or state.get("inc_updates", 0) >= 400
            ):
                key_state.pop(key, None)
                continue
            _apply_incremental_overlap_edits(state, rel, edits)

    def member_list_modify(
        self,
        append: Optional[List[Any]] = None,
        drop: Optional[List[Any]] = None,
        appended_rela_rows: Any = None,
        appended_rela_columns: Any = None,
    ) -> None:
        key_state = getattr(self, "_overlap_key_state", None)
        if append:
            if key_state:
                self._flush_pending_overlap_edits_before_resize()
            appended_num = len(append)
            self._member_list_append(
                append=append,
                appended_rela_rows=appended_rela_rows,
                appended_rela_columns=appended_rela_columns,
            )
            if key_state:
                for key in list(key_state.keys()):
                    rel = self.relationship_dict.get(key)
                    if rel is None:
                        key_state.pop(key, None)
                        continue
                    grown = _append_overlap_state(key_state[key], rel, appended_num)
                    if grown is None:
                        key_state.pop(key, None)
                    else:
                        key_state[key] = grown
            self._overlap_cache = None
        if drop:
            if key_state:
                self._flush_pending_overlap_edits_before_resize()
            drop_sur_ids = np.array([member.surviver_id for member in drop], dtype=np.intp)
            self._member_list_drop(drop=drop)
            if key_state:
                for key in list(key_state.keys()):
                    shrunk = _drop_overlap_state(key_state[key], drop_sur_ids)
                    if shrunk is None:
                        key_state.pop(key, None)
                    else:
                        key_state[key] = shrunk
            self._overlap_cache = None

    # ── Relationship matrix math & vectorized overlap cache ──────────────────

    def invalidate_overlap_cache(
        self,
        key: Optional[str] = None,
        edited_cell: Optional[Tuple[int, int, float]] = None,
    ) -> None:
        """Clear cached pairwise relationship overlap matrices (incrementally when a single cell changed)."""
        self._overlap_cache = None
        key_state = getattr(self, "_overlap_key_state", None)
        pending = getattr(self, "_overlap_pending_edits", None)
        if key_state is None or pending is None:
            self._overlap_key_state = {}
            self._overlap_pending_edits = {}
            return
        if key is None:
            key_state.clear()
            pending.clear()
            return
        if key in key_state and edited_cell is not None:
            r, c, old_val = edited_cell
            edits = pending.setdefault(key, {})
            if (r, c) not in edits:
                edits[(r, c)] = old_val
        else:
            key_state.pop(key, None)
            pending.pop(key, None)

    def refresh_overlap_cache(self) -> None:
        """Precompute or incrementally update exact L1-normalized Hellinger overlap matrices."""
        key_state = getattr(self, "_overlap_key_state", None)
        pending = getattr(self, "_overlap_pending_edits", None)
        if key_state is None or pending is None:
            key_state = {}
            pending = {}
            self._overlap_key_state = key_state
            self._overlap_pending_edits = pending

        cache: Dict[str, np.ndarray] = {}
        for key, relationship in self.relationship_dict.items():
            if relationship is None:
                key_state.pop(key, None)
                pending.pop(key, None)
                continue

            n = relationship.shape[0]
            state = key_state.get(key)
            edits = pending.pop(key, None)

            if state is not None and state.get("n") == n:
                if not edits:
                    cache[key] = state["overlap"]
                    continue
                if n > 2 and len(edits) <= max(8, n // 2) and state.get("inc_updates", 0) < 400:
                    _apply_incremental_overlap_edits(state, relationship, edits)
                    cache[key] = state["overlap"]
                    continue

            new_state = _build_l1_hellinger_overlap_state(relationship)
            key_state[key] = new_state
            cache[key] = new_state["overlap"]

        self._overlap_cache = cache

    def _overlap_of_relations(
        self,
        principal: MemberBase,
        object: MemberBase,
        normalize: bool = True,
    ) -> List[float]:
        """Compute L1-normalized Hellinger structural overlap between two members' relations."""
        pri_idx = principal.surviver_id
        obj_idx = object.surviver_id
        if pri_idx is None or obj_idx is None or pri_idx == obj_idx:
            return [0.0 for _ in self.relationship_dict]

        cache = getattr(self, "_overlap_cache", None)
        if normalize and cache is not None and len(cache) == len(self.relationship_dict):
            overlaps: List[float] = []
            valid = True
            for key in self.relationship_dict.keys():
                mat = cache.get(key)
                if mat is None or pri_idx >= mat.shape[0] or obj_idx >= mat.shape[1]:
                    valid = False
                    break
                overlaps.append(float(mat[pri_idx, obj_idx]))
            if valid:
                return overlaps

        def _prepare(arr: np.ndarray) -> np.ndarray:
            vec = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, copy=True)
            vec[pri_idx] = 0.0
            vec[obj_idx] = 0.0
            if not normalize:
                return vec
            norm = float(np.sum(np.abs(vec)))
            if norm <= 0.0:
                return np.zeros_like(vec, dtype=np.float64)
            return vec / norm

        overlaps = []
        for relationship in list(self.relationship_dict.values()):
            if relationship is None or relationship.shape[0] <= 2:
                overlaps.append(0.0)
                continue
            pri_row = _prepare(relationship[pri_idx, :])
            pri_col = _prepare(relationship[:, pri_idx])
            obj_row = _prepare(relationship[obj_idx, :])
            obj_col = _prepare(relationship[:, obj_idx])

            t1 = float(np.sum(np.sqrt(np.maximum(pri_row * obj_row, 0.0))))
            t2 = float(np.sum(np.sqrt(np.maximum(pri_row * obj_col, 0.0))))
            t3 = float(np.sum(np.sqrt(np.maximum(pri_col * obj_row, 0.0))))
            t4 = float(np.sum(np.sqrt(np.maximum(pri_col * obj_col, 0.0))))
            val = (t1 + t2 + t3 + t4) / 4.0
            if normalize:
                val = float(np.clip(val, 0.0, 1.0))
            overlaps.append(float(val))
        return overlaps

    def _relations_w_normalize(
        self,
        principal: MemberBase,
        object: MemberBase,
        normalize: bool = True,
    ) -> np.ndarray:
        """Compute (optionally tanh-normalized) pairwise relationship matrix entries."""
        pi = principal.surviver_id
        oi = object.surviver_id
        if normalize:
            scales = type(principal)._RELATION_SCALES
            out = []
            for relationship, scale in zip(self.relationship_dict.values(), scales):
                out.append(math.tanh(float(relationship[pi, oi]) * scale))
                out.append(math.tanh(float(relationship[oi, pi]) * scale))
            return np.array(out, dtype=float)

        elements = []
        for relationship in self.relationship_dict.values():
            elements.append(relationship[pi, oi])
            elements.append(relationship[oi, pi])
        return np.array(elements, dtype=float)

    def relationship_modify(
        self,
        relationship_name: str,
        member_1: MemberBase,
        member_2: MemberBase,
        add_value: float,
    ) -> None:
        """Add `add_value` to relationship[member_1.surviver_id, member_2.surviver_id]."""
        assert member_1 is not member_2, "不能修改关系矩阵中的对角元素"
        if relationship_name not in self.relationship_dict:
            self.relationship_dict[relationship_name] = np.full(
                (self.current_member_num, self.current_member_num), np.nan
            )
            self.invalidate_overlap_cache(key=relationship_name)
        relationship = self.relationship_dict[relationship_name]
        r = member_1.surviver_id
        c = member_2.surviver_id
        old_val = float(relationship[r, c])
        relationship[r, c] = old_val + add_value
        self.invalidate_overlap_cache(key=relationship_name, edited_cell=(r, c, old_val))


class GridIslandBase(IslandBase):
    """Shared spatial 2D grid island base for both Evolutionary and LLM Leviathans."""

    _MIN_MAX_INIT_RELATION: Dict[str, List[float]] = {
        "victim": [-500, 1000],
        "benefit": [-500, 1000],
        "benefit_land": [-30, 30],
    }
    _NEIGHBOR_SEARCH_RANGE: int = 1000
    _RECORD_PERIOD: int = 1

    _MEMBER_CLS: Type[IslandMemberBase] = IslandMemberBase
    _LAND_CLS: Type[Land] = Land
    _ACTION_RECORD_KEYS: Tuple[str, ...] = ("attack", "benefit", "benefit_land")

    def __init__(
        self,
        init_member_number: int,
        land_shape: Tuple[int, int],
        save_path: Optional[str] = None,
        random_seed: Optional[int] = None,
        *,
        init_relation_mode: str = "zero",
        init_demographics_mode: str = "balanced",
    ) -> None:
        super().__init__(init_member_number, random_seed=random_seed)
        cls = type(self)
        self._init_relation_mode: str = str(init_relation_mode).strip().lower()
        self._init_demographics_mode: str = str(init_demographics_mode).strip().lower()

        # Logging & optional save path (supports headless in-memory runs when save_path is None)
        self._save_path: Optional[str] = None
        # A class-wide file handler would send every subsequent island's events
        # to previous runs, including temporary directories already removed.
        logger_name = f"{cls.__module__}.{cls.__name__}"
        if save_path:
            logger_name = f"{os.path.abspath(save_path)}:{logger_name}"
        self._logger = logging.getLogger(logger_name)
        self._logger.setLevel(logging.INFO)
        if save_path:
            os.makedirs(save_path, exist_ok=True)
            self._save_path = path_decorator(save_path)
            log_file = os.path.abspath(os.path.join(save_path, "log.txt"))
            already_attached = any(
                isinstance(h, logging.FileHandler) and os.path.abspath(getattr(h, "baseFilename", "")) == log_file
                for h in self._logger.handlers
            )
            if not already_attached:
                handler = logging.FileHandler(log_file)
                handler.setLevel(logging.INFO)
                formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s \n%(message)s")
                handler.setFormatter(formatter)
                self._logger.addHandler(handler)
        elif not self._logger.handlers:
            self._logger.addHandler(logging.NullHandler())

        # Initial members (exact RNG sequence preserved)
        member_cls = cls._MEMBER_CLS
        self.init_members = [
            self._make_initial_member(self._NAME_LIST[i], id=i, surviver_id=i)
            for i in range(self.init_member_num)
        ]
        self.all_members = self._backup_member_list(self.init_members)
        self.current_members = self._backup_member_list(self.init_members)

        # Territory grid & initial tile assignment
        rows, cols = int(land_shape[0]), int(land_shape[1])
        assert rows * cols > init_member_number, "土地面积应该大于初始人口"
        self.land = cls._LAND_CLS((rows, cols))
        loc_idx_list = self._rng.choice(
            a=range(rows * cols),
            size=self.init_member_num,
            replace=False,
        )
        loc_list = [(int(loc_idx // cols), int(loc_idx % cols)) for loc_idx in loc_idx_list]
        for idx in range(self.init_member_num):
            self._acquire_land(self.all_members[idx], loc_list[idx])

        self._after_initial_land_allocation(loc_list)

        # Relationship matrices: organic zero initialization by default (matches newborns);
        # legacy_random preserves historical U(-500, 1000) / U(-30, 30) seeding when requested.
        self.relationship_dict = {
            "victim": None,
            "benefit": None,
            "benefit_land": None,
        }
        use_legacy_rel = self._init_relation_mode == "legacy_random"
        for key in self.relationship_dict:
            if use_legacy_rel:
                min_val, max_val = cls._MIN_MAX_INIT_RELATION[key]
                rela = self._rng.uniform(min_val, max_val, size=(self.init_member_num, self.init_member_num))
            else:
                rela = np.zeros((self.init_member_num, self.init_member_num), dtype=float)
            np.fill_diagonal(rela, np.nan)
            self.relationship_dict[key] = rela

        assert len(self.relationship_dict) == len(member_cls._RELATION_SCALES), (
            "关系矩阵数量和关系矩阵缩放量数量不一致"
        )

        # Round & recording state
        self.current_round: int = 0
        self.record_action_dict: Dict[str, Dict[Tuple[int, int], float]] = {
            k: {} for k in cls._ACTION_RECORD_KEYS
        }
        self.record_born: List[Any] = []
        self.record_death: List[Any] = []
        self.record_total_production: List[float] = [0]
        self.record_total_consumption: List[float] = [0]
        self.record_total_dict: Dict[str, List[float]] = {
            k: [0] for k in cls._ACTION_RECORD_KEYS
        }

    def _make_initial_member(self, name: str, id: int, surviver_id: int) -> IslandMemberBase:
        """Instantiate an initial founder member (override in subclasses to pass extra config)."""
        return type(self)._MEMBER_CLS(name, id=id, surviver_id=surviver_id, rng=self._rng)

    def _after_initial_land_allocation(self, loc_list: List[Tuple[int, int]]) -> None:
        """Hook invoked after initial member tiles are placed (e.g. terrain/landmark generation)."""

    # ── Land & neighbor operations ───────────────────────────────────────────

    def _acquire_land(self, member: IslandMemberBase, location: Tuple[int, int]) -> None:
        assert self.land[location] is None, "获取的土地应该没有主人"
        loc_0, loc_1 = location
        self.land.owner[loc_0][loc_1] = member
        member.acquire_land(location)

    def _discard_land(self, member: IslandMemberBase, location: Tuple[int, int]) -> None:
        assert location in member.owned_land, "只能丢弃拥有的土地"
        assert self.land[location] == member, "只能丢弃自己的土地"
        loc_0, loc_1 = location
        self.land.owner[loc_0][loc_1] = None
        member.discard_land(location)

    def get_neighbors(self) -> None:
        comp_graph = self.land.build_component_graph()
        for member in self.current_members:
            self._get_neighbors(member, backend="inner product", component_graph=comp_graph)

    def _get_neighbors(
        self,
        member: IslandMemberBase,
        backend: Optional[str] = None,
        component_graph: Optional[Dict[str, Any]] = None,
    ) -> None:
        (
            member.current_clear_list,
            member.current_self_blocked_list,
            member.current_neighbor_blocked_list,
            member.current_empty_loc_list,
        ) = self.land.neighbors(
            member,
            self,
            type(self)._NEIGHBOR_SEARCH_RANGE,
            backend,
            component_graph=component_graph,
        )

    def _maintain_neighbor_list(self, member: IslandMemberBase) -> None:
        """Prune dead neighbors and occupied/impassable tiles from cached neighbor lists."""
        all_m = self.all_members
        member.current_clear_list = [
            neighbor
            for neighbor in member.current_clear_list
            if all_m[neighbor].vitality > 0
        ]
        member.current_self_blocked_list = [
            neighbor
            for neighbor in member.current_self_blocked_list
            if all_m[neighbor].vitality > 0
        ]
        member.current_neighbor_blocked_list = [
            neighbor
            for neighbor in member.current_neighbor_blocked_list
            if all_m[neighbor[0]].vitality > 0
            and all_m[neighbor[1]].vitality > 0
        ]
        land_owner = self.land.owner
        land_passable = self.land.passable
        member.current_empty_loc_list = [
            loc
            for loc in member.current_empty_loc_list
            if land_owner[loc] is None and bool(land_passable[loc])
        ]

    def _convert_id_list_to_member_list(
        self,
        id_list: List[Union[int, Tuple[int, int]]],
    ) -> List[Any]:
        member_list: List[Any] = []
        for item in id_list:
            if isinstance(item, tuple):
                land_owner = self.all_members[item[0]]
                obj = self.all_members[item[1]]
                member_list.append((land_owner, obj))
            else:
                member_list.append(self.all_members[item])
        return member_list

    # ── Death & recording ────────────────────────────────────────────────────

    def declare_dead(self, member: IslandMemberBase) -> None:
        if member.surviver_id is None or member not in self.current_members:
            return
        for loc in member.owned_land.copy():
            self._discard_land(member, loc)
        self.member_list_modify(drop=[member])
        self.record_death.append(member)
        self._logger.info(f"{member.name}死了.")

    def _record_actions(
        self,
        record_name: str,
        member_1: IslandMemberBase,
        member_2: IslandMemberBase,
        value_1: float,
        value_2: Optional[float] = None,
    ) -> None:
        record_dict = self.record_action_dict[record_name]
        record_dict[(member_1.id, member_2.id)] = (
            record_dict.get((member_1.id, member_2.id), 0.0) + value_1
        )
        if value_2 is not None:
            record_dict[(member_2.id, member_1.id)] = (
                record_dict.get((member_2.id, member_1.id), 0.0) + value_2
            )
            self.record_total_dict[record_name][-1] += value_1 + value_2
        else:
            self.record_total_dict[record_name][-1] += value_1

    def _record_init_per_period(self) -> None:
        for key in self.record_action_dict.keys():
            self.record_action_dict[key] = {}
        for key in self.record_total_dict.keys():
            self.record_total_dict[key].append(0)
        self.record_total_consumption.append(0)
        self.record_total_production.append(0)
        self.record_born = []
        self.record_death = []

    # ── Persistence & logging ────────────────────────────────────────────────

    def save_current_island(self, path: str) -> None:
        path = path_decorator(path)
        os.makedirs(path, exist_ok=True)
        current_member_df = pd.concat(
            [self.current_members[sur_id].save_to_row() for sur_id in range(self.current_member_num)],
            axis=0,
        )

        info_df = pd.DataFrame(
            {
                "_create_from_file": [self._create_from_file],
                "_file_name": [self._file_name],
                "_seed": [self._random_seed],
                "init_member_num": [self.init_member_num],
                "current_member_num": [self.current_member_num],
                "current_round": [self.current_round],
                "land_shape": [f"{self.land.shape[0]} {self.land.shape[1]}"],
            }
        )

        relationship_df = pd.DataFrame()
        for rela in self.relationship_dict.values():
            rela_df = pd.DataFrame(rela, index=None, columns=None)
            relationship_df = pd.concat([relationship_df, rela_df], axis=0)

        action_list = []
        for action_name, action_dict in self.record_action_dict.items():
            sub_action_info = [[key[0], key[1], value] for key, value in action_dict.items()]
            sub_action_df = pd.DataFrame(
                sub_action_info,
                columns=[f"{action_name}_1", f"{action_name}_2", "value"],
            )
            action_list.append(sub_action_df)
        action_list.append(pd.DataFrame([m.id for m in self.record_born], columns=["born"]))
        action_list.append(pd.DataFrame([m.id for m in self.record_death], columns=["death"]))
        action_df = pd.concat(action_list, axis=1)

        land_df = pd.DataFrame(self.land.owner_id())

        current_member_df.to_csv(path + "members.csv")
        info_df.to_csv(path + "island_info.csv")
        relationship_df.to_csv(path + "relationships.csv")
        action_df.to_csv(path + "action.csv")
        land_df.to_csv(path + "land.csv")

    @classmethod
    def load_island(cls, path: str):
        path = path_decorator(path)
        current_member_df = pd.read_csv(path + "members.csv")
        info_df = pd.read_csv(path + "island_info.csv")
        relationship_df = pd.read_csv(path + "relationships.csv")
        action_df = pd.read_csv(path + "action.csv")
        land_df = pd.read_csv(path + "land.csv")
        return {
            "members": current_member_df,
            "info": info_df,
            "relationships": relationship_df,
            "actions": action_df,
            "land": land_df,
        }

    def save_to_pickle(self, file_name: str) -> None:
        sys.setrecursionlimit(500000)
        with open(file_name, "wb") as handle:
            pickle.dump(self, handle)

    @classmethod
    def load_from_pickle(cls, file_name: str) -> "GridIslandBase":
        with open(file_name, "rb") as handle:
            return pickle.load(handle)

    def log_status(
        self,
        action: bool = False,
        summary: bool = True,
        members: bool = True,
        log_instead_of_print: bool = True,
    ) -> None:
        log_str = "#" * 21 + f" {self.current_round:d} " + "#" * 21 + "\n"

        if action:
            for header, key in (
                ("=" * 21 + " 攻击 " + "=" * 21, "attack"),
                ("=" * 21 + " 给予 " + "=" * 21, "benefit"),
                ("=" * 20 + " 给予土地 " + "=" * 20, "benefit_land"),
            ):
                log_str += header + "\n"
                for (mem_1, mem_2), value in self.record_action_dict.get(key, {}).items():
                    log_str += f"\t{self.all_members[mem_1]} --{value:.1f}-> {self.all_members[mem_2]} \n"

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
            total_tiles = float(np.prod(self.land.shape))
            for member in self.current_members:
                space_after_name = " " * max(1, 10 - len(member.name))
                mem_str = (
                    f"\t[{member.id}, {member.surviver_id}] "
                    f"{member.name}:{space_after_name}"
                    f"   {member.age},"
                    f"   {member.vitality:.1f},"
                    f"   {member.cargo:.1f}"
                    f"   {member.land_num:d}({100 * member.land_num / total_tiles:.1f}%)\n"
                )
                if not log_instead_of_print:
                    mem_str = colored(member._current_color, mem_str)
                log_str += mem_str

        if log_instead_of_print:
            self._logger.info(log_str)
        else:
            print(log_str)
