# experiments/run_hd_ablation.py
import sys
import pathlib

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder  # <--- 新增导入

# --- 更改：导入 load_leukemia ---
from utils.hd_data_loader import (
    load_20newsgroups, load_ALLAML, load_corn, load_leukemia, prepare_data
)
from models.GateDeepFS import GateDeepFS

SAVE_DIR = PROJECT_ROOT / "results" / "hd"
os.makedirs(SAVE_DIR, exist_ok=True)


def plain_mlp(n_features, n_classes):
    return nn.Sequential(
        nn.Linear(n_features, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, n_classes)
    )


def run_ablation_no_gate(X_train, X_test, y_train, y_test):
    """Remove the gate module"""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.long).to(device)

    n_classes = len(np.unique(y_train))  # 动态获取类别数

    model = plain_mlp(X_train.shape[1], n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ce = nn.CrossEntropyLoss()

    for _ in range(40):
        opt.zero_grad()
        logits = model(X_train_t)
        loss = ce(logits, y_train_t)
        loss.backward()
        opt.step()

    preds = model(X_test_t).argmax(dim=1).cpu().numpy()
    return accuracy_score(y_test, preds)


def run_ablation(name, loader):
    print(f"\n==== Ablation: {name} ====")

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

    # (1) remove gating module
    acc_no_gate = run_ablation_no_gate(X_train, X_test, y_train, y_test)

    results = {
        "No_Gate": acc_no_gate,
    }

    save_path = SAVE_DIR / f"{name}_ablation.npy"
    np.save(save_path, results)
    print(f"[Saved]", name, f"ablation results to {save_path}")


if __name__ == "__main__":
    run_ablation("20NG", load_20newsgroups)
    run_ablation("ALLAML", load_ALLAML)
    # run_ablation("CORN", load_corn) # 注释掉
    run_ablation("Leukemia", load_leukemia)  # 新增
