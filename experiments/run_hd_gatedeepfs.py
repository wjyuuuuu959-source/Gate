# experiments/run_hd_gatedeepfs.py
import sys
import pathlib

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score

from models.GateDeepFS import GateDeepFS
# --- 更改：导入 load_leukemia ---
from utils.hd_data_loader import (
    load_20newsgroups, load_ALLAML, load_corn, load_leukemia, prepare_data
)

SAVE_DIR = PROJECT_ROOT / "results" / "hd"
os.makedirs(SAVE_DIR, exist_ok=True)


def run_gatedeepfs(X_train, X_test, y_train, y_test, tau=0.5, epochs=40, lr=1e-3):
    # ... (中间的函数代码保持不变) ...
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.long).to(device)

    # 动态获取类别数
    n_classes = len(np.unique(y_train))

    model = GateDeepFS(
        n_features=X_train.shape[1],
        hidden_dims=(256, 128),
        n_classes=n_classes
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()

    for ep in range(epochs):
        optimizer.zero_grad()
        logits, g = model(X_train_t, sample_gate=True, tau=tau)
        loss = ce(logits, y_train_t) + g.mean() * 1e-3
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        test_logits, g_val = model(X_test_t, sample_gate=False)
        preds = test_logits.argmax(dim=1).cpu().numpy()
        acc = accuracy_score(y_test, preds)
        k = (g_val.cpu().numpy() > 0.5).sum()

    return acc, k


def run_for_dataset(name, loader):
    print(f"\n==== GateDeepFS: {name} ====")

    # 构建绝对路径
    if name == "ALLAML":
        path = PROJECT_ROOT / "data" / "ALLAML.mat"
        X, y = loader(path=path)
    elif name == "CORN":
        path = PROJECT_ROOT / "data" / "corn.mat"
        X, y = loader(path=path)
    elif name == "Leukemia":  # <--- 新增处理
        path = PROJECT_ROOT / "data" / "leukemia.mat"
        X, y = loader(path=path)
    else:  # 20NG
        X, y = loader()

    # 标签编码 (防止 Leukemia 的 [1,2] 导致 IndexError)
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(y)

    X_train, X_test, y_train, y_test = prepare_data(X, y)

    acc, k = run_gatedeepfs(X_train, X_test, y_train, y_test)

    save_path = SAVE_DIR / f"{name}_gatedeepfs.npy"
    np.save(save_path, {"acc": acc, "k": k})
    print("[Saved]", name, f"GateDeepFS results to {save_path}")


if __name__ == "__main__":
    # --- 更改：在这里替换 Corn 为 Leukemia ---
    run_for_dataset("20NG", load_20newsgroups)
    run_for_dataset("ALLAML", load_ALLAML)
    # run_for_dataset("CORN", load_corn) # 注释掉 Corn
    run_for_dataset("Leukemia", load_leukemia)  # 新增 Leukemia
