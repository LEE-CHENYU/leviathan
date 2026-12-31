#!/usr/bin/env python3
"""Shared helper for offloading heavy sweeps to Mononoke/Haku with HDF5 dimension-scale export."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def set_single_thread_blas() -> None:
    """Prevent OpenBLAS/MKL thread explosion inside multiprocessing workers."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(var, "1")


def write_h5_with_scales(
    h5_path: Path,
    arrays: Dict[str, np.ndarray],
    axes: Dict[str, Dict[str, Any]],
    datasets_meta: Dict[str, Dict[str, Any]],
    attrs: Dict[str, Any],
) -> None:
    """Write HDF5 file with explicit /axes dimension scales attached to /results datasets."""
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "w") as fh:
        for k, v in attrs.items():
            fh.attrs[k] = json.dumps(v) if isinstance(v, (dict, list)) else v

        axes_grp = fh.create_group("axes")
        scale_ds: Dict[str, Any] = {}
        for axis_name, info in axes.items():
            vals = np.asarray(info["values"])
            if vals.dtype.kind in ("U", "O"):
                vals = vals.astype("S")
            ds = axes_grp.create_dataset(axis_name, data=vals)
            ds.make_scale(str(info.get("label", axis_name)))
            for ak, av in info.get("attrs", {}).items():
                ds.attrs[ak] = json.dumps(av) if isinstance(av, (dict, list)) else av
            scale_ds[axis_name] = ds

        res_grp = fh.create_group("results")
        for key, arr in arrays.items():
            arr_np = np.asarray(arr)
            if arr_np.dtype.kind in ("U", "O"):
                arr_np = arr_np.astype("S")
            if arr_np.ndim > 0 and arr_np.size > 0:
                ds = res_grp.create_dataset(key, data=arr_np, compression="gzip", compression_opts=4)
            else:
                ds = res_grp.create_dataset(key, data=arr_np)
            meta = datasets_meta.get(key, {})
            for dim_idx, axis_name in enumerate(meta.get("dims", [])):
                if axis_name in scale_ds and dim_idx < arr_np.ndim:
                    ds.dims[dim_idx].attach_scale(scale_ds[axis_name])
                    ds.dims[dim_idx].label = axis_name
            for ak, av in meta.get("attrs", {}).items():
                ds.attrs[ak] = json.dumps(av) if isinstance(av, (dict, list)) else av


def run_remote_and_pull(
    host: str,
    script_rel: str,
    remote_args: List[str],
    output_rel_paths: List[str],
) -> int:
    """Sync script to remote host, execute remotely streaming stdout, and pull output files back."""
    remote_repo = "~/projects/leviathan"
    # Ensure remote directory exists and sync scripts/explore
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"mkdir -p {remote_repo}/scripts/explore {remote_repo}/runs/wave1_q01_q04"],
        check=True,
    )
    subprocess.run(
        [
            "rsync",
            "-az",
            "--exclude",
            "__pycache__/",
            str(REPO_ROOT / "scripts" / "explore") + "/",
            f"{host}:{remote_repo}/scripts/explore/",
        ],
        check=True,
    )

    quoted_args = " ".join(subprocess.list2cmdline([a]) for a in remote_args)
    remote_cmd = (
        f"cd {remote_repo} && "
        "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 "
        f"PYTHONUNBUFFERED=1 .venv/bin/python {script_rel} --local {quoted_args}"
    )
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", host, remote_cmd],
        stdout=sys.stdout,
        stderr=sys.stderr,
    )
    rc = proc.wait()
    if rc != 0:
        return rc

    for rel in output_rel_paths:
        local_dst = REPO_ROOT / rel
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["rsync", "-az", f"{host}:{remote_repo}/{rel}", str(local_dst)],
            check=True,
        )
    return 0
