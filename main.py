# main.py
# Entry point: trains GateDeepFS on a dataset (defaults to data/breast_cancer.csv)
# K-Fold CV 版本，包含 mRDC Prior 和可视化输出

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
import pandas as pd
import matplotlib.pyplot as plt

from models.GateDeepFS import GateDeepFS
from utils.metrics import evaluate_metrics
from utils.plot_utils import plot_gate_prior_scatter, plot_feature_importance
from utils.mRDC import mrdc

# ----------------------- Config -----------------------

DATA_PATH = "data/breast_cancer.csv"
RESULTS_DIR = "results/cv_results"  # 为 CV 结果创建新目录
os.makedirs(RESULTS_DIR, exist_ok=True)

SEED = 42
BATCH_SIZE = 32
WARM_EPOCHS = 10
EPOCHS = 80
LR = 1e-3
LAMBDA_SPARSE = 1e-3
LAMBDA_PRIOR = 1e-2

INITIAL_TAU = 1.0
FINAL_TAU = 0.3
TAU_DECAY = 0.995
TOP_K = 30

N_SPLITS = 5  # K-Fold 的折数

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
np.random.seed(SEED)
torch.manual_seed(SEED)


# ------------------ Compute mRDC Prior ------------------
def compute_mRDC_prior(X, y):
    import numpy as np
    p = X.shape[1]
    scores = np.zeros(p, dtype=float)
    for j in range(p):
        col = X[:, j]
        if np.std(col) < 1e-8 or np.all(col == col[0]):
            scores[j] = 0.0
            continue
        try:
            r = mrdc(col, y)
            scores[j] = 0.0 if np.isnan(r) else abs(r)
        except Exception as e:
            scores[j] = 0.0
    if scores.max() - scores.min() > 0:
        scores = (scores - scores.min()) / (scores.max() - scores.min())
    return scores


# ------------------ Train GateDeepFS ------------------
def train_gate_deepfs(X_train, y_train, X_val, y_val, prior_scores=None):
    model = GateDeepFS(
        n_features=X_train.shape[1],
        hidden_dims=(256, 128),
        n_classes=len(np.unique(y_train))
    )
    model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss()

    # Warm up
    model.gate.logits.requires_grad = False
    for e in range(WARM_EPOCHS):
        model.train()
        xb = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
        yb = torch.tensor(y_train, dtype=torch.long, device=DEVICE)
        logits, _ = model(xb, sample_gate=False)
        loss = criterion(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.gate.logits.requires_grad = True

    # Full Training
    best_val = -1.0
    best_state = None
    tau = INITIAL_TAU
    for epoch in range(EPOCHS):
        model.train()
        xb = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
        yb = torch.tensor(y_train, dtype=torch.long, device=DEVICE)
        logits, gate_vals = model(xb, sample_gate=True, tau=tau)
        loss_task = criterion(logits, yb)
        sparse_term = LAMBDA_SPARSE * torch.sum(torch.sigmoid(model.gate.logits))
        prior_term = 0.0
        if prior_scores is not None:
            prior_tensor = torch.tensor(prior_scores.astype(np.float32), device=DEVICE)
            prior_term = LAMBDA_PRIOR * torch.sum(
                (1.0 - prior_tensor) * torch.sigmoid(model.gate.logits)
            )
        loss = loss_task + sparse_term + prior_term
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        tau = max(FINAL_TAU, tau * TAU_DECAY)

        # Validation
        model.eval()
        with torch.no_grad():
            logits_v, _ = model(
                torch.tensor(X_val, dtype=torch.float32, device=DEVICE),
                sample_gate=False
            )
            if logits_v.shape[1] == 2:
                from sklearn.metrics import roc_auc_score
                probs = torch.softmax(logits_v, dim=1)[:, 1].cpu().numpy()
                try:
                    val_auc = roc_auc_score(y_val, probs)
                except:
                    val_auc = -1.0
            else:
                val_auc = -1.0
        if val_auc > best_val:
            best_val = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    gate_values = torch.sigmoid(model.gate.logits).detach().cpu().numpy()
    selected_idx = np.argsort(-gate_values)[:TOP_K]
    return model, selected_idx, gate_values


# ---------------- Stacking Ensemble ----------------
def stacking_and_eval(X_train, y_train, X_val, y_val, X_test, y_test, selected_idx):
    X_tr = np.vstack([X_train, X_val])[:, selected_idx]
    y_tr = np.hstack([y_train, y_val])
    X_test_sel = X_test[:, selected_idx]
    estimators = [
        ('rf', RandomForestClassifier(n_estimators=200, random_state=SEED)),
        ('svm', SVC(kernel='rbf', probability=True)),
        ('mlp', MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500))
    ]
    final = LogisticRegression(max_iter=1000)
    stack = StackingClassifier(estimators=estimators, final_estimator=final, cv=5, n_jobs=-1)
    stack.fit(X_tr, y_tr)
    y_pred = stack.predict(X_test_sel)
    y_proba_all = stack.predict_proba(X_test_sel)
    if len(np.unique(y_test)) == 2:
        y_proba = y_proba_all[:, 1]
    else:
        y_proba = y_proba_all
    metrics_dict = evaluate_metrics(y_test, y_pred, y_proba)
    metrics_dict["y_pred"] = y_pred
    metrics_dict["y_proba"] = y_proba
    return metrics_dict


# ------------------------------ Main ------------------------------

def main():
    print("Loading dataset:", DATA_PATH)
    config = {
        "DATA_PATH": DATA_PATH, "SEED": SEED, "BATCH_SIZE": BATCH_SIZE,
        "WARM_EPOCHS": WARM_EPOCHS, "EPOCHS": EPOCHS, "LR": LR,
        "LAMBDA_SPARSE": LAMBDA_SPARSE, "LAMBDA_PRIOR": LAMBDA_PRIOR,
        "INITIAL_TAU": INITIAL_TAU, "FINAL_TAU": FINAL_TAU,
        "TAU_DECAY": TAU_DECAY, "TOP_K": TOP_K, "DEVICE": str(DEVICE),
        "N_SPLITS": N_SPLITS
    }

    df = pd.read_csv(DATA_PATH)
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
    if 'diagnosis' not in df.columns:
        raise ValueError("diagnosis column not found in CSV.")

    y = df['diagnosis'].map({'M': 1, 'B': 0}).values
    X_df = df.drop(columns=['diagnosis'])
    feature_names = X_df.columns.values
    X = X_df.values.astype('float32')

    variances = np.var(X, axis=0)
    kept_indices = np.where(variances > 1e-6)[0]

    if len(kept_indices) < X.shape[1]:
        removed_count = X.shape[1] - len(kept_indices)
        print(f"Warning: Removed {removed_count} constant (or quasi-constant) features before CV.")
        X = X[:, kept_indices]
        feature_names = feature_names[kept_indices]

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    all_fold_metrics = []
    all_gate_vals = []
    all_prior_vals = []
    fold_idx = 1

    print(f"Starting {N_SPLITS}-Fold Cross-Validation...")

    for train_index, test_index in skf.split(X, y):
        print(f"\n--- Fold {fold_idx}/{N_SPLITS} ---")

        X_trval, X_test = X[train_index], X[test_index]
        y_trval, y_test = y[train_index], y[test_index]

        X_train, X_val, y_train, y_val = train_test_split(
            X_trval, y_trval, test_size=0.2, stratify=y_trval, random_state=SEED
        )

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

        print(f"Fold {fold_idx}: Computing mRDC prior...")
        prior = compute_mRDC_prior(X_train, y_train)

        print(f"Fold {fold_idx}: Training GateDeepFS...")
        model, sel_idx, gate_vals = train_gate_deepfs(
            X_train, y_train, X_val, y_val, prior_scores=prior
        )
        print(f"Fold {fold_idx}: Selected {len(sel_idx)} features.")

        print(f"Fold {fold_idx}: Running Stacking evaluation...")
        res = stacking_and_eval(X_train, y_train, X_val, y_val, X_test, y_test, sel_idx)
        print(f"Fold {fold_idx} Test AUC: {res.get('auc', 'N/A')}")

        all_fold_metrics.append(res)
        all_gate_vals.append(gate_vals)
        all_prior_vals.append(prior)
        fold_idx += 1

    print("\n======================================")
    print(f" Cross-Validation Summary ({N_SPLITS}-Folds)")
    print("======================================")

    all_aucs = [m['auc'] for m in all_fold_metrics if 'auc' in m]
    all_accs = [m['accuracy'] for m in all_fold_metrics if 'accuracy' in m]
    all_f1s = [m['f1'] for m in all_fold_metrics if 'f1' in m]

    if all_aucs:
        print(f"Average AUC:      {np.mean(all_aucs):.4f} +/- {np.std(all_aucs):.4f}")
    if all_accs:
        print(f"Average Accuracy: {np.mean(all_accs):.4f} +/- {np.std(all_accs):.4f}")
    if all_f1s:
        print(f"Average F1-Score: {np.mean(all_f1s):.4f} +/- {np.std(all_f1s):.4f}")

    print("\nGenerating cross-validation visualizations...")

    # --- 图 1: 指标箱型图 (Metrics Boxplot) ---
    plt.figure(figsize=(10, 6))
    metric_data = {
        'AUC': all_aucs,
        'Accuracy': all_accs,
        'F1-Score': all_f1s
    }
    labels = [k for k, v in metric_data.items() if v]
    data = [v for k, v in metric_data.items() if v]

    if data:
        # <--- 更改： 'labels' 替换为 'tick_labels'
        plt.boxplot(data, tick_labels=labels)
        plt.title(f'{N_SPLITS}-Fold CV Metric Distribution')
        plt.ylabel('Score')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        save_path = os.path.join(RESULTS_DIR, "cv_metrics_boxplot.png")
        plt.savefig(save_path)
        print(f"Saved metric boxplot to {save_path}")
        plt.close()

    # --- 图 2: 平均特征重要性 (Average Feature Importance) ---
    if all_gate_vals:
        avg_gate_vals = np.mean(all_gate_vals, axis=0)
        save_path = os.path.join(RESULTS_DIR, "cv_avg_feature_importance.png")
        plot_feature_importance(
            avg_gate_vals,
            feature_names,
            top_k=30,
            title=f'Average Feature Importance ({N_SPLITS}-Fold CV)',  # <--- 这个调用现在是正确的
            save_path=save_path
        )
        print(f"Saved average feature importance plot to {save_path}")

    # --- 图 3: 平均门控/先验散点图 (Average Gate vs. Prior) ---
    if all_gate_vals and all_prior_vals:
        avg_gate_vals = np.mean(all_gate_vals, axis=0)
        avg_prior_vals = np.mean(all_prior_vals, axis=0)
        save_path = os.path.join(RESULTS_DIR, "cv_avg_gate_vs_prior.png")
        plot_gate_prior_scatter(
            avg_gate_vals,
            priors=avg_prior_vals,
            topk=50,
            title=f'Average Gate vs. Prior ({N_SPLITS}-Fold CV)',  # <--- 这个调用现在也是正确的
            save_path=save_path
        )
        print(f"Saved average gate vs prior scatter plot to {save_path}")

    # --- 保存配置和最终指标 ---
    final_results = {
        "config": config,
        "metrics_summary": {
            "avg_auc": np.mean(all_aucs),
            "std_auc": np.std(all_aucs),
            "avg_accuracy": np.mean(all_accs),
            "std_accuracy": np.std(all_accs),
            "avg_f1": np.mean(all_f1s),
            "std_f1": np.std(all_f1s)
        },
        "all_fold_metrics": [
            {k: v for k, v in m.items() if isinstance(v, (int, float))}
            for m in all_fold_metrics
        ]  # 清理指标，使其可被 JSON 序列化
    }
    save_path = os.path.join(RESULTS_DIR, "cv_summary_results.json")
    with open(save_path, "w") as f:
        json.dump(final_results, f, indent=2)

    print(f"\nCV experiment finished. All results saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()

