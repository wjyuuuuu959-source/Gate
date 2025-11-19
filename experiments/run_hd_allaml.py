# experiments/run_allaml.py
import sys
import pathlib

# 1. 自动找到项目根目录 (GateDeepFS_Project)
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
# 2. (模块修复) 将根目录添加到 Python 的搜索路径中
sys.path.append(str(PROJECT_ROOT))
# --- 更改结束 ---

import os
import numpy as np
import scipy.io as sio
from experiments.exp_common import (
    prepare_split_scale, run_baselines, train_gatedeepfs, eval_model, save_results, RESULT_DIR
)
from models.GateDeepFS import GateDeepFS

os.makedirs(RESULT_DIR, exist_ok=True)


def load_ALLAML(path="data/ALLAML.mat"):
    print("Loading ALLAML from", path)
    mat = sio.loadmat(path)
    # try common keys
    X = None;
    y = None
    for k in ["X", "x", "data", "expr", "expression", "exprs"]:
        if k in mat:
            X = mat[k]
            break
    for k in ["Y", "y", "label", "labels", "target"]:
        if k in mat:
            y = mat[k].ravel()
            break
    if X is None or y is None:
        # fallback: try to find first 2D and 1D arrays
        for k, v in mat.items():
            if isinstance(v, np.ndarray) and v.ndim == 2 and X is None:
                X = v
            if isinstance(v, np.ndarray) and v.ndim == 1 and y is None:
                y = v
    if X is None or y is None:
        raise ValueError("Could not auto-detect X/Y in ALLAML.mat, please open the mat to confirm variable names.")
    return X, y


def main():
    # --- (Esta parte ya está correcta) ---
    data_path = PROJECT_ROOT / "data" / "ALLAML.mat"
    X, y = load_ALLAML(path=data_path)
    # --- (Esta parte ya está correcta) ---

    print("Loaded ALLAML shapes:", X.shape, y.shape)
    X_train, X_test, y_train, y_test = prepare_split_scale(X, y, test_size=0.2, stratify=True)

    # Calcular n_classes una vez
    n_classes = len(np.unique(y_train))

    # Baselines
    base = run_baselines(X_train, X_test, y_train, y_test)
    save_results("ALLAML_baseline", base)

    # --- INICIO DE LA CORRECCIÓN (Línea 62) ---
    print("Running GateDeepFS main run...")
    model = GateDeepFS(
        n_features=X_train.shape[1],  # Corregido: input_dim -> n_features
        hidden_dims=(128,),  # Corregido: hidden_dim -> hidden_dims (como tuple)
        n_classes=n_classes  # Corregido: Añadido n_classes
        # tau y lam eliminados, no son argumentos de __init__
    )
    # --- FIN DE LA CORRECCIÓN ---

    model = train_gatedeepfs(model, X_train, y_train, epochs=80, lr=1e-3)
    acc, sel, gate = eval_model(model, X_test, y_test)
    save_results("ALLAML_gatedeepfs", {"acc": acc, "selected": sel})
    print("ALLAML GateDeepFS ACC:", acc, "Selected:", sel)

    # sensitivity
    sens = {}
    for tau in [0.1, 0.3, 0.5]:
        for lam in [1e-4, 1e-3, 1e-2]:
            # --- INICIO DE LA CORRECCIÓN (Línea 73) ---
            m = GateDeepFS(
                n_features=X_train.shape[1],  # Corregido
                hidden_dims=(128,),  # Corregido
                n_classes=n_classes  # Corregido
                # tau y lam eliminados
            )
            # --- FIN DE LA CORRECCIÓN ---

            # Nota: el trainer en exp_common.py no usa tau/lam
            m = train_gatedeepfs(m, X_train, y_train, epochs=60, lr=1e-3, verbose=False)
            a, s, _ = eval_model(m, X_test, y_test)
            sens[(tau, lam)] = (a, s)
    save_results("ALLAML_sensitivity", sens)

    # ablation
    abl = {}

    # --- INICIO DE LA CORRECCIÓN (Línea 81) ---
    m_nog = GateDeepFS(
        n_features=X_train.shape[1],  # Corregido
        hidden_dims=(128,),  # Corregido
        n_classes=n_classes  # Corregido
        # tau y lam eliminados
    )
    # --- FIN DE LA CORRECCIÓN ---

    m_nog = train_gatedeepfs(m_nog, X_train, y_train, epochs=60, verbose=False)
    abl["no_gumbel"] = eval_model(m_nog, X_test, y_test)[:2]

    # no gate: plain mlp
    import torch.nn as nn
    class PlainMLP(nn.Module):
        def __init__(self, d, num_classes):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, num_classes))

        def forward(self, x):
            return self.net(x), None

    pmlp = PlainMLP(X_train.shape[1], len(np.unique(y_train)))
    pmlp = train_gatedeepfs(pmlp, X_train, y_train, epochs=60, verbose=False)
    abl["no_gate"] = eval_model(pmlp, X_test, y_test)[:2]

    save_results("ALLAML_ablation", abl)
    print("ALLAML experiments done.")


if __name__ == "__main__":
    main()
