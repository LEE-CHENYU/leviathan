"""Reactive Marimo notebook starter for inspecting HDF5 physics simulation sweeps.

Launch with:
    uv run marimo edit notebooks/inspect_sweep.py
"""

from __future__ import annotations

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import h5py
    import marimo as mo
    import numpy as np

    return Path, h5py, mo, np


@app.cell
def _(Path, mo):
    runs_dir = Path(__file__).resolve().parent.parent / "runs"
    h5_files = (
        sorted(
            str(p)
            for pat in ("*.h5", "*.hdf5")
            for p in runs_dir.rglob(pat)
        )
        if runs_dir.exists()
        else []
    )
    file_picker = mo.ui.dropdown(
        options=h5_files or ["(no .h5/.hdf5 files found in runs/)"],
        value=h5_files[0] if h5_files else "(no .h5/.hdf5 files found in runs/)",
        label="HDF5 Sweep File",
    )
    complex_mode = mo.ui.dropdown(
        options=["magnitude", "phase", "real", "imag"],
        value="magnitude",
        label="Complex128 View Mode",
    )
    mo.hstack([file_picker, complex_mode])
    return complex_mode, file_picker, h5_files


@app.cell
def _(Path, complex_mode, file_picker, h5py, mo, np):
    MAX_INLINE_BYTES = 64 * 1024 * 1024
    selected = Path(file_picker.value)
    if not selected.is_file():
        summary_view = mo.md(
            "Place `.h5` or `.hdf5` simulation sweeps in `runs/` or serve remote files via `lemmata h5serve`."
        )
    else:
        rows = []
        with h5py.File(selected, "r") as fh:

            def _visit(name: str, obj: object) -> None:
                if not isinstance(obj, h5py.Dataset):
                    return
                dtype_kind = obj.dtype.kind
                is_numeric = dtype_kind in "biufc"
                is_complex = dtype_kind == "c"
                nbytes = int(obj.size) * int(obj.dtype.itemsize)
                if not is_numeric:
                    rows.append(
                        {
                            "dataset": f"/{name}",
                            "shape": str(list(obj.shape)),
                            "dtype": str(obj.dtype),
                            "complex": False,
                            "has_nan": None,
                            "min": None,
                            "max": None,
                            "note": "non-numeric",
                        }
                    )
                    return
                if nbytes > MAX_INLINE_BYTES:
                    rows.append(
                        {
                            "dataset": f"/{name}",
                            "shape": str(list(obj.shape)),
                            "dtype": str(obj.dtype),
                            "complex": is_complex,
                            "has_nan": None,
                            "min": None,
                            "max": None,
                            "note": f"skipped ({nbytes / (1024 * 1024):.1f} MiB > 64 MiB; use h5grove)",
                        }
                    )
                    return
                arr = obj[()]
                if is_complex:
                    mode = complex_mode.value
                    if mode == "magnitude":
                        vals = np.abs(arr)
                    elif mode == "phase":
                        vals = np.angle(arr)
                    elif mode == "real":
                        vals = np.real(arr)
                    else:
                        vals = np.imag(arr)
                else:
                    vals = np.asarray(arr, dtype=float)
                finite = vals[np.isfinite(vals)]
                rows.append(
                    {
                        "dataset": f"/{name}",
                        "shape": str(list(obj.shape)),
                        "dtype": str(obj.dtype),
                        "complex": is_complex,
                        "has_nan": bool(np.isnan(vals).any()),
                        "min": float(np.min(finite)) if finite.size else None,
                        "max": float(np.max(finite)) if finite.size else None,
                        "note": "",
                    }
                )

            fh.visititems(_visit)
        summary_view = mo.ui.table(rows) if rows else mo.md("No datasets found in HDF5 file.")
    mo.output.replace(summary_view)
    return (summary_view,)


if __name__ == "__main__":
    app.run()
