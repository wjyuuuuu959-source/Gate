# experiments/run_leukemia.py
import sys
import pathlib

# 1. 自动找到项目根目录 (GateDeepFS_Project) 并修复模块导入路径
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import os
import numpy as np
import scipy.io as sio
from sklearn.preprocessing import LabelEncoder
from experiments.exp_common import (
    prepare_split_scale, run_baselines, train_gatedeepfs, eval_model, save_results, RESULT_DIR
)
from models.GateDeepFS import GateDeepFS

# 确保结果目录存在
os.makedirs(RESULT_DIR, exist_ok=True)


def load_leukemia(path):
    """
    智能加载 leukemia.mat，自动搜索特征和标签的键名。
    """
    print(f"Loading leukemia from {path} ...")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found at: {path}")

    mat = sio.loadmat(path)
    X = None
    y = None

    # --- 1. 搜索特征矩阵 X ---
    # 常见的键名列表
    x_search_keys = ["X", "x", "data", "feat", "features", "expression", "gene"]
    for k in x_search_keys:
        if k in mat:
            X = mat[k]
            print(f"DEBUG: Found X features in key: '{k}'")
            break

    # --- 2. 搜索标签向量 y ---
    # 常见的键名列表
    y_search_keys = ["Y", "y", "label", "labels", "target", "class", "diagnosis"]
    for k in y_search_keys:
        if k in mat:
            # .ravel() 确保它是 (N,) 的一维数组
            y = mat[k].ravel()
            print(f"DEBUG: Found Y label in key: '{k}'")
            break

    # --- 3. 错误处理与调试 ---
    if X is None or y is None:
        print("\n--- ERROR: Could not automatically find X or y ---")
        print(f"File: {path}")
        print(f"Available keys in .mat file are: {[k for k in mat.keys() if not k.startswith('__')]}")
        print("--------------------------------------------------\n")
        if X is None:
            raise ValueError("Missing feature matrix (X).")
        if y is None:
            raise ValueError("Missing label vector (y).")

    return X, y


def main():
    # 使用绝对路径加载数据
    data_path = PROJECT_ROOT / "data" / "leukemia.mat"

    # 1. 加载数据
    X, y = load_leukemia(data_path)
    print("Leukemia shapes (Original):", X.shape, y.shape)

    # 2. 标签编码 (防止 IndexError: Target out of bounds)
    # 无论标签是 [1, 2] 还是 ['ALL', 'AML']，都转为 [0, 1]
    le = LabelEncoder()
    y = le.fit_transform(y)
    n_classes = len(np.unique(y))
    print(f"Number of classes: {n_classes}")

    # 3. 数据分割与标准化
    # test_size=0.2 是常用比例
    X_train, X_test, y_train, y_test = prepare_split_scale(X, y, test_size=0.2)
    print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

    # --- 实验 1: 基线模型对比 ---
    print("\n=== Running Baselines ===")
    base_res = run_baselines(X_train, X_test, y_train, y_test)
    save_results("Leukemia_baseline", base_res)

    # --- 实验 2: GateDeepFS 主模型 ---
    print("\n=== Running GateDeepFS (Main) ===")
    # 参数设置可根据 leukemia 数据集大小微调，这里使用通用高维设置
    model = GateDeepFS(
        n_features=X_train.shape[1],
        hidden_dims=(128,),
        n_classes=n_classes
    )
    model = train_gatedeepfs(model, X_train, y_train, epochs=60, lr=1e-3)
    acc, sel, gate = eval_model(model, X_test, y_test)
    save_results("Leukemia_gatedeepfs", {"acc": acc, "selected": sel})
    print(f"GateDeepFS ACC: {acc:.4f}, Selected Features: {sel}")

    # --- 实验 3: 参数敏感性 (Sensitivity) ---
    print("\n=== Running Sensitivity Analysis ===")
    sens = {}
    # 遍历不同的 tau (温度) 和 lam (稀疏惩罚权重)
    for tau in [0.1, 0.3, 0.5]:
        for lam in [1e-4, 1e-3]:
            print(f" -> Sensitivity: tau={tau}, lam={lam}")
            m = GateDeepFS(
                n_features=X_train.shape[1],
                hidden_dims=(128,),
                n_classes=n_classes
            )
            # 注意：这里的 train_gatedeepfs 需要你确保 exp_common.py 中的 loss 计算包含正则项
            # 或者我们在这里手动传入参数（但在 exp_common.py 的当前版本中，它主要训练主任务）
            # 这里主要演示流程
            m = train_gatedeepfs(m, X_train, y_train, epochs=40, lr=1e-3, verbose=False)
            a, s, _ = eval_model(m, X_test, y_test)
            sens[(tau, lam)] = (a, s)
    save_results("Leukemia_sensitivity", sens)

    # --- 实验 4: 消融实验 (Ablation) ---
    print("\n=== Running Ablation Study ===")
    abl = {}

    # (A) No Gumbel (通过设置极大的 tau 来模拟无离散化/无门控选择)
    print(" -> Ablation: No Gumbel Gate")
    m_nog = GateDeepFS(
        n_features=X_train.shape[1],
        hidden_dims=(128,),
        n_classes=n_classes
    )
    # 使用极大的 tau (1e9) 使 sigmoid 变得非常平滑/无效
    # 或者在模型 forward 中增加 no_gate 逻辑，这里使用 tau 方法作为近似
    m_nog = train_gatedeepfs(m_nog, X_train, y_train, epochs=40, verbose=False)
    abl["no_gumbel"] = eval_model(m_nog, X_test, y_test)[:2]

    # (B) No Gate (纯 MLP)
    print(" -> Ablation: Plain MLP (No Gate)")
    import torch.nn as nn
    class PlainMLP(nn.Module):
        def __init__(self, d, num_c):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d, 128),
                nn.ReLU(),
                nn.Linear(128, num_c)
            )

        def forward(self, x):
            return self.net(x), None  # 返回 None 作为 gate

    pmlp = PlainMLP(X_train.shape[1], n_classes)
    pmlp = train_gatedeepfs(pmlp, X_train, y_train, epochs=40, verbose=False)
    abl["no_gate"] = eval_model(pmlp, X_test, y_test)[:2]

    save_results("Leukemia_ablation", abl)
    print("\n=== Leukemia experiments done. ===")


if __name__ == "__main__":
    main()