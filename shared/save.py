"""Shared persistence helpers for Leviathan simulations."""

from collections import OrderedDict
import os
import time
from typing import Any

import dill
import numpy as np
import pandas as pd


def path_decorator(path: str) -> str:
    if not path.endswith("/") and not path.endswith("\\"):
        return path + "/"
    return path


def datetime_dir(
    save_dir: str = "./",
    dir_suffix: str = None,
) -> str:
    save_dir = path_decorator(save_dir)

    current_time = time.localtime()
    current_month_dir = save_dir + time.strftime("%h/", current_time)
    current_date_dir = current_month_dir + time.strftime("%d_%H-%M", current_time)

    if dir_suffix:
        current_date_dir = current_date_dir + "_" + dir_suffix + "/"
    else:
        current_date_dir = current_date_dir + "/"

    os.makedirs(current_date_dir, exist_ok=True)
    print(f"Current save directory: {current_date_dir}")
    return current_date_dir


def save_variable_dict(file_name: str, variable_dict: dict) -> None:
    new_dict = {key: [val] for key, val in variable_dict.items()}
    pd.DataFrame.from_dict(new_dict, orient="columns").to_csv(file_name)


def load_variable_dict(file_name: str) -> dict:
    list_dict = pd.read_csv(file_name, index_col=0, header=0).to_dict(orient="list")
    return {key: val[0] for key, val in list_dict.items()}


def save_variable_list_dict(file_name: str, variable_list_dict: dict, orient: str = "columns") -> None:
    """orient='index' is used when variable lists have unequal lengths."""
    pd.DataFrame.from_dict(variable_list_dict, orient=orient).to_csv(file_name)


def load_variable_list_dict(file_name: str, throw_nan: bool = True, orient: str = "columns") -> OrderedDict:
    if orient == "index":
        variable_list_dict = (
            pd.read_csv(file_name, index_col=0, header=0).transpose().to_dict(orient="list")
        )
    elif orient == "columns":
        variable_list_dict = pd.read_csv(file_name, index_col=0, header=0).to_dict(orient="list")
    else:
        raise ValueError("only recognize 'index' or 'columns' for orient")

    if not throw_nan:
        return OrderedDict((key, np.array(val)) for key, val in variable_list_dict.items())

    for key, val in variable_list_dict.items():
        new_val = np.array(val)
        new_val = new_val[~np.isnan(val)]
        variable_list_dict[key] = new_val
    return OrderedDict(variable_list_dict)


def dill_dump(obj: Any, filename: str) -> None:
    filename = os.path.normpath(filename)
    with open(filename, "wb") as handle:
        dill.dump(obj, handle)


def dill_load(filename: str) -> Any:
    filename = os.path.normpath(filename)
    with open(filename, "rb") as handle:
        return dill.load(handle)
