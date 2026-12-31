#!/usr/bin/env python3
"""Convert a numpy .npz payload plus JSON schema metadata into an HDF5 file with dimension scales."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np


def export_npz_to_h5(npz_path: Path, meta_path: Path, h5_path: Path) -> None:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    data = np.load(npz_path, allow_pickle=False)
    h5_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "w") as fh:
        for k, v in meta.get("attrs", {}).items():
            if isinstance(v, (dict, list)):
                fh.attrs[k] = json.dumps(v)
            else:
                fh.attrs[k] = v

        axes_grp = fh.create_group("axes")
        scale_datasets = {}
        for axis_name, axis_info in meta.get("axes", {}).items():
            vals = data[f"axis__{axis_name}"]
            ds = axes_grp.create_dataset(axis_name, data=vals)
            label = str(axis_info.get("label", axis_name))
            ds.make_scale(label)
            for ak, av in axis_info.get("attrs", {}).items():
                ds.attrs[ak] = json.dumps(av) if isinstance(av, (dict, list)) else av
            scale_datasets[axis_name] = ds

        res_grp = fh.create_group("results")
        for key in data.files:
            if key.startswith("axis__"):
                continue
            arr = data[key]
            ds = res_grp.create_dataset(key, data=arr, compression="gzip", compression_opts=4)
            dims = meta.get("datasets", {}).get(key, {}).get("dims", [])
            for dim_idx, axis_name in enumerate(dims):
                if axis_name in scale_datasets and dim_idx < arr.ndim:
                    ds.dims[dim_idx].attach_scale(scale_datasets[axis_name])
                    ds.dims[dim_idx].label = axis_name
            for ak, av in meta.get("datasets", {}).get(key, {}).get("attrs", {}).items():
                ds.attrs[ak] = json.dumps(av) if isinstance(av, (dict, list)) else av


def main() -> int:
    if len(sys.argv) != 4:
        print("Usage: h5_export.py <in.npz> <meta.json> <out.h5>", file=sys.stderr)
        return 2
    export_npz_to_h5(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
