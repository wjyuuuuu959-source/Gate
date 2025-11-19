# experiments/run_hd_baselines.py
import sys
import pathlib

# 1. 自动找到项目根目录
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
# 2. 修复模块导入路径
sys.path.append(str(PROJECT_ROOT))

import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder  # <--- 新增导入

# --- 更改：导入 load_leukemia ---
from utils.hd_data_loader import (
    load_20newsgroups, load_ALLAML, load_corn, load_leukemia, prepare_data
)

SAVE_DIR = PROJECT_ROOT / "results" / "hd"
os.makedirs(SAVE_DIR, exist_ok=True)


def run_baselines(X_train, X_test, y_train, y_test):
    results = {}

    print("[Baseline] Logistic Regression (L1)")
    lr = LogisticRegression(penalty="l1", solver="liblinear")
    lr.fit(X_train, y_train)
    results["LR_L1"] = accuracy_score(y_test, lr.predict(X_test))

    print("[Baseline] Linear SVM")
    svm = LinearSVC()
    svm.fit(X_train, y_train)
    results["SVM"] = accuracy_score(y_test, svm.predict(X_test))

    print("[Baseline] Random Forest")
    rf = RandomForestClassifier(n_estimators=200)
    rf.fit(X_train, y_train)
    results["RF"] = accuracy_score(y_test, rf.predict(X_test))

    return results


def run_for_dataset(name, loader):
    print(f"\n==== Baseline: {name} ====")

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

    # --- 更改：标签编码 (防止 index out of bounds) ---
    le = LabelEncoder()
    y = le.fit_transform(y)
    # --- 更改结束 ---

    X_train, X_test, y_train, y_test = prepare_data(X, y)

    results = run_baselines(X_train, X_test, y_train, y_test)

    save_path = SAVE_DIR / f"{name}_baseline.npy"
    np.save(save_path, results)
    print(f"[Saved]", name, f"baseline results to {save_path}")


if __name__ == "__main__":
    run_for_dataset("20NG", load_20newsgroups)
    run_for_dataset("ALLAML", load_ALLAML)
    # run_for_dataset("CORN", load_corn) # 注释掉 Corn
    run_for_dataset("Leukemia", load_leukemia)  # 新增 Leukemia
