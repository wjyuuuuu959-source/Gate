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

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# --- 更改：移除 run_and_plot 和 save_all_plots 的导入 ---
# from experiments.run_experiment_base import run_and_plot, save_all_plots

# --- 更改：添加 data_loader 和 plot_utils 的直接导入 ---
from utils.data_loader import load_raw_data_split
from utils.plot_utils import plot_multi_roc, plot_multi_pr, plot_tsne


# (我们不需要混淆矩阵，因为它只针对单个模型)

def main():
    dataset_path = "data/breast_cancer.csv"
    experiment_name = "baselines_compare"
    save_dir = f"results/{experiment_name}/"
    os.makedirs(save_dir, exist_ok=True)

    X_train, y_train, X_test, y_test = load_raw_data_split(dataset_path)

    models = {
        "Logistic": LogisticRegression(max_iter=1000),
        "SVM": SVC(probability=True),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }

    y_score_dict = {}
    for name, clf in models.items():
        print(f"[Baseline] Training {name}...")
        clf.fit(X_train, y_train)
        # 确保二分类只取正类概率
        score = clf.predict_proba(X_test)[:, 1]
        y_score_dict[name] = score

    # --- 更改：移除旧的 'result' 字典 ---

    # --- 更改：直接调用绘图函数 ---

    print(f"Saving plots to {save_dir}...")

    # 1. 绘制 ROC 曲线
    plot_multi_roc(y_test, y_score_dict, save_path=f"{save_dir}/roc_curves.png")

    # 2. 绘制 PR 曲线
    plot_multi_pr(y_test, y_score_dict, save_path=f"{save_dir}/pr_curves.png")

    # 3. 绘制 t-SNE (使用原始的 X_all 和 y_all)
    X_all = np.concatenate([X_train, X_test], axis=0)
    y_all = np.concatenate([y_train, y_test], axis=0)

    plot_tsne(X_all, y_all,
              title="t-SNE 降维可视化 (基线对比)",
              save_path=f"{save_dir}/tsne_visualization.png"
              )

    print("\n=== baseline 对比实验完成 ===")


if __name__ == "__main__":
    main()
