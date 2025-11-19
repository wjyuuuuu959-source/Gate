# experiments/run_hd_sensitivity.py
import sys
import pathlib

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import os
import numpy as np
from sklearn.preprocessing import LabelEncoder  # <--- 新增导入

# --- 更改：导入 load_leukemia ---
from utils.hd_data_loader import (
    load_20newsgroups, load_ALLAML, load_corn, load_leukemia, prepare_data
)
from experiments.run_hd_gatedeepfs import run_gatedeepfs

SAVE_DIR = PROJECT_ROOT / "results" / "hd"
os.makedirs(SAVE_DIR, exist_ok=True)


def run_sensitivity(X_train, X_test, y_train, y_test):
    tau_list = [0.1, 0.3, 0.5, 1.0]
    results = {}

    for tau in tau_list:
        print(f"[Sensitivity] tau = {tau}")
        acc, k = run_gatedeepfs(X_train, X_test, y_train, y_test, tau=tau)
        results[tau] = {"acc": acc, "k": k}

    return results


def run_for_dataset(name, loader):
    print(f"\n==== Sensitivity: {name} ====")

    # --- 更改：路径处理逻辑 ---
    if name == "ALLAML":
        path = PROJECT_ROOT / "data" / "ALLAML.mat"
        X, y = loader(path=path)
    elif name == "CORN":
        path = PROJECT_ROOT / "data" / "corn.mat"
        X, y = loader(path=path)
    elif name == "Leukemia":  # <--- 新增 Leukemia
        path = PROJECT_ROOT / "data" / "leukemia.mat"
        X, y = loader(path=path)
    else:  # 20NG
        X, y = loader()
    # --- 更改结束 ---

    # --- 更改：标签编码 ---
    le = LabelEncoder()
    y = le.fit_transform(y)
    # --- 更改结束 ---

    X_train, X_test, y_train, y_test = prepare_data(X, y)

    res = run_sensitivity(X_train, X_test, y_train, y_test)

    save_path = SAVE_DIR / f"{name}_sensitivity.npy"
    np.save(save_path, res)
    print(f"[Saved]", name, f"sensitivity results to {save_path}")


if __name__ == "__main__":
    run_for_dataset("20NG", load_20newsgroups)
    run_for_dataset("ALLAML", load_ALLAML)
    # run_for_dataset("CORN", load_corn) # 注释掉
    run_for_dataset("Leukemia", load_leukemia)  # 新增
