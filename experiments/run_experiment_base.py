import sys
import pathlib

# 1. 自动找到项目根目录 (GateDeepFS_Project)
# __file__ 指的是当前脚本的路径 (例如 .../experiments/run_real_ionosphere.py)
# .parent 指的是 'experiments' 文件夹
# .parent.parent 指的是 'GateDeepFS_Project' 根目录
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent

# 2. (模块修复) 将根目录添加到 Python 的搜索路径中
sys.path.append(str(PROJECT_ROOT))
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

from utils.data_loader import load_dataset
from utils.metrics import evaluate_metrics
from models.GateDeepFS import GateDeepFS
import matplotlib.pyplot as plt
import matplotlib as mpl

font_path = r'C:\Windows\Fonts\simhei.ttf'
font_prop = mpl.font_manager.FontProperties(fname=font_path)
plt.rcParams['font.sans-serif'] = [font_prop.get_name()]
plt.rcParams['axes.unicode_minus'] = False

# 绘图函数
from utils.plot_utils import (
    plot_gate_prior_scatter,
    plot_feature_importance,
)

# 导入 mRDC prior
from main import compute_mRDC_prior, train_gate_deepfs, stacking_and_eval


# ============================================================
#  自动绘图模块 (K-Fold CV 版本)
# ============================================================
def save_all_plots(result_dict, save_dir):
    # (此函数内容不变)
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    print(f"-> 正在 {save_dir} 中生成 K-Fold 聚合图...")
    all_metrics_df = result_dict.get("all_metrics_df")
    avg_gate_vals = result_dict.get("avg_gate_vals")
    avg_prior_vals = result_dict.get("avg_prior_vals")
    feature_names = result_dict.get("feature_names")
    n_splits = result_dict.get("n_splits", "N")
    if all_metrics_df is not None and not all_metrics_df.empty:
        plt.figure(figsize=(10, 6))
        plot_data = all_metrics_df.select_dtypes(include=[np.number])
        if not plot_data.empty:
            plt.boxplot(plot_data.values, tick_labels=plot_data.columns)
            plt.title(f'{n_splits}-Fold CV Metric Distribution')
            plt.ylabel('Score')
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            save_path = os.path.join(save_dir, "cv_metrics_boxplot.png")
            plt.savefig(save_path)
            plt.close()
    if avg_gate_vals is not None and feature_names is not None:
        save_path = os.path.join(save_dir, "cv_avg_feature_importance.png")
        plot_feature_importance(
            avg_gate_vals,
            feature_names,
            top_k=30,
            title=f'Average Feature Importance ({n_splits}-Fold CV)',
            save_path=save_path
        )
    if avg_gate_vals is not None and avg_prior_vals is not None:
        save_path = os.path.join(save_dir, "cv_avg_gate_vs_prior.png")
        plot_gate_prior_scatter(
            avg_gate_vals,
            priors=avg_prior_vals,
            topk=50,
            title=f'Average Gate vs. Prior ({n_splits}-Fold CV)',
            save_path=save_path
        )
    print(f"[可视化已输出] -> {save_dir}")


# ============================================================
#  主实验流程 (K-Fold CV 版本)
# ============================================================

def run_single_experiment(config):
    N_SPLITS = config.get("n_splits", 5)
    DATA_PATH = config["dataset_path"]
    SEED = config.get("seed", 42)

    print(f"Starting {N_SPLITS}-Fold CV for config: {DATA_PATH}")

    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print(f"Error: Data file not found at {DATA_PATH}")
        return {"metrics": {"auc": 0.0, "error": "File not found"}}

    if 'id' in df.columns:
        df = df.drop(columns=['id'])

    label_col = config.get("label_col_hint", "diagnosis")
    if label_col not in df.columns:
        found = False
        for alt_label in ['label', 'target', 'class']:
            if alt_label in df.columns:
                label_col = alt_label
                found = True
                break
        if not found:
            if "column_ai" in df.columns:
                label_col = "column_ai"
                found = True
        if not found:
            if "Target" in df.columns:
                label_col = "Target"
                found = True

        if not found:
            raise ValueError(f"Label column '{label_col}' (or fallbacks) not found in {DATA_PATH}.")

    # 使用 LabelEncoder 修复多分类索引 (1,2,3 -> 0,1,2)
    le = LabelEncoder()
    y = le.fit_transform(df[label_col].values)

    X_df = df.drop(columns=[label_col])
    feature_names = X_df.columns.values
    X = X_df.values.astype('float32')

    variances = np.var(X, axis=0)

    # --- 更改：从这里开始 (修复 TypeError) ---
    #
    # 错误的代码是：kept_indices = np.where(variances > 1e-6)[[0]]
    # (使用列表 [[0]] 索引元组)
    #
    # 正确的代码是：
    kept_indices = np.where(variances > 1e-6)[0]
    # (使用整数 [0] 索引元组)
    #
    # --- 更改结束 ---

    if len(kept_indices) < X.shape[1]:
        X = X[:, kept_indices]
        feature_names = feature_names[kept_indices]

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    all_fold_metrics = []
    all_gate_vals = []
    all_prior_vals = []

    for fold_idx, (train_index, test_index) in enumerate(skf.split(X, y)):
        print(f"  - Fold {fold_idx + 1}/{N_SPLITS}...")

        X_trval, X_test = X[train_index], X[test_index]
        y_trval, y_test = y[train_index], y[test_index]

        X_train, X_val, y_train, y_val = train_test_split(
            X_trval, y_trval, test_size=0.2, stratify=y_trval, random_state=SEED
        )

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

        prior = compute_mRDC_prior(X_train, y_train)

        model, selected_idx, gate_vals = train_gate_deepfs(
            X_train, y_train, X_val, y_val, prior_scores=prior
        )

        metrics = stacking_and_eval(
            X_train, y_train, X_val, y_val, X_test, y_test, selected_idx
        )

        all_fold_metrics.append(metrics)
        all_gate_vals.append(gate_vals)
        all_prior_vals.append(prior)

    print("  - CV finished. Aggregating results...")

    metrics_df = pd.DataFrame(all_fold_metrics)

    avg_metrics = {}
    if not metrics_df.empty:
        for col in metrics_df.select_dtypes(include=[np.number]).columns:
            avg_metrics[col] = metrics_df[col].mean()

    avg_gate_vals = np.mean(all_gate_vals, axis=0) if all_gate_vals else None
    avg_prior_vals = np.mean(all_prior_vals, axis=0) if all_prior_vals else None

    result_dict = {
        "metrics": avg_metrics,
        "all_metrics_df": metrics_df,
        "avg_gate_vals": avg_gate_vals,
        "avg_prior_vals": avg_prior_vals,
        "feature_names": feature_names,
        "n_splits": N_SPLITS,
    }

    return result_dict


# ============================================================
#  外部调用入口
# ============================================================

def run_and_plot(config, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    result = run_single_experiment(config)
    save_all_plots(result, save_dir)
    return result





