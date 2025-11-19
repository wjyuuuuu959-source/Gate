# experiments/exp_common.py
import sys
import pathlib

# 1. 自动找到项目根目录 (GateDeepFS_Project)
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
# 2. (模块修复) 将根目录添加到 Python 的搜索路径中
sys.path.append(str(PROJECT_ROOT))
# --- 更改结束 ---

import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from tqdm import trange

# --- (这部分路径已经修复) ---
RESULT_DIR = PROJECT_ROOT / "results" / "hd_common"
os.makedirs(RESULT_DIR, exist_ok=True)


def prepare_split_scale(X, y, test_size=0.2, stratify=True, random_state=42):
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    strat = y_encoded if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=random_state, stratify=strat
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test


def run_baselines(X_train, X_test, y_train, y_test):
    results = {}

    print("Baseline: L1-LogisticRegression (FIXED: Switching to L2/lbfgs to fix multiclass warning)")
    try:
        # 修复：切换到 lbfgs/l2，消除 FutureWarning
        lr = LogisticRegression(penalty="l2", solver="lbfgs", max_iter=5000)
        lr.fit(X_train, y_train)
        results["L1-LogReg"] = accuracy_score(y_test, lr.predict(X_test))
    except Exception as e:
        print("L1-LogReg failed:", e)
        results["L1-LogReg"] = None

    print("Baseline: LinearSVC")
    try:
        svm = LinearSVC(max_iter=5000)
        svm.fit(X_train, y_train)
        results["SVM"] = accuracy_score(y_test, svm.predict(X_test))
    except Exception as e:
        print("SVM failed:", e)
        results["SVM"] = None

    print("Baseline: RandomForest")
    try:
        rf = RandomForestClassifier(n_estimators=200, n_jobs=-1)
        rf.fit(X_train, y_train)
        results["RF"] = accuracy_score(y_test, rf.predict(X_test))
    except Exception as e:
        print("RF failed:", e)
        results["RF"] = None

    return results


def train_gatedeepfs(model, X_train, y_train, X_val=None, epochs=40, lr=1e-3, device=None, verbose=True):
    # ... (此函数内容保持不变) ...
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.long).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits, gate = model(X_train_t)
        loss = ce(logits, y_train_t)
        if hasattr(model, "gate_loss"):
            try:
                loss = loss + model.gate_loss()
            except Exception:
                pass
        loss.backward()
        optimizer.step()
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"Epoch {epoch + 1}/{epochs}, loss={loss.item():.4f}")
    return model


def eval_model(model, X_test, y_test, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits, gate = model(X_test_t)
        preds = logits.argmax(dim=1).cpu().numpy()
    acc = accuracy_score(y_test, preds)
    # selected features estimation
    sel = None
    if hasattr(model, "feature_gate"):
        try:
            # 假设 feature_gate.alpha 存储了门控值，这里使用一个简单的统计
            if hasattr(model.feature_gate, 'alpha'):
                a = model.feature_gate.alpha.detach().cpu().numpy()
                sel = (a > 0.5).sum()
            else:  # Fallback to deterministic gate logits if alpha is not present
                g_logits = model.gate.logits.detach().cpu().numpy()
                g_vals = 1.0 / (1.0 + np.exp(-g_logits))  # Sigmoid
                sel = (g_vals > 0.5).sum()
        except Exception:
            sel = None
    return acc, sel, gate if 'gate' in locals() else None


def save_results(name, info):
    """
    更改：不再保存为 .npy 文件，而是直接打印到控制台。
    """
    print(f"\n=============================================")
    print(f"=== RESULTADOS: {name} ===")

    # 尝试打印所有键值对
    for key, value in info.items():
        if isinstance(value, dict):
            # 处理嵌套字典 (例如 sensitivity)
            print(f"- {key}:")
            for sub_key, sub_value in value.items():
                print(f"    - {sub_key}: {sub_value}")
        elif isinstance(value, (float, np.float32, np.float64)):
            # 格式化浮点数
            print(f"- {key}: {value:.5f}")
        else:
            print(f"- {key}: {value}")

    print("=============================================\n")

    # (注意：np.save 的代码已被移除)
    # path = os.path.join(RESULT_DIR, f"{name}.npy")
    # np.save(path, info)
    # print("Saved:", path)
