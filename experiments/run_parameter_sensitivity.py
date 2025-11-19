import sys
import pathlib

# 1. 自动找到项目根目录 (GateDeepFS_Project)
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
# 2. (模块修复) 将根目录添加到 Python 的搜索路径中
sys.path.append(str(PROJECT_ROOT))
# --- 更改结束 ---

import numpy as np
import os
from experiments.run_experiment_base import run_and_plot
from utils.plot_utils import plot_param_heatmap


def main():
    priors = [0.0, 0.1, 0.5, 1.0, 2.0]
    sparsity = [0.0, 0.1, 0.5, 1.0, 2.0]

    A = np.zeros((len(priors), len(sparsity)))

    # --- 更改：确保主保存目录存在 ---
    main_save_dir = PROJECT_ROOT / "results" / "sensitivity"
    os.makedirs(main_save_dir, exist_ok=True)
    # --- 更改结束 ---

    for i, p in enumerate(priors):
        for j, s in enumerate(sparsity):
            print(f"\n--- 正在运行: Prior={p}, Sparsity={s} ---")

            config = {
                # --- 更改：使用 PROJECT_ROOT 构建绝对路径 ---
                "dataset_path": PROJECT_ROOT / "data" / "breast_cancer.csv",
                "prior_strength": p,
                "sparse_strength": s,
            }

            # --- 更改：使用 PROJECT_ROOT 构建绝对路径 ---
            run_save_dir = main_save_dir / f"p{p}_s{s}"

            r = run_and_plot(
                config,
                run_save_dir
            )

            A[i, j] = r["metrics"]["auc"]

    plot_param_heatmap(
        x_vals=sparsity,
        y_vals=priors,
        metric_matrix=A,
        xlabel="Sparse Strength",
        ylabel="Prior Strength",
        # --- 更改：使用 PROJECT_ROOT 构建绝对路径 ---
        save_path=main_save_dir / "sensitivity_heatmap.png"
    )

    print("\n=== 参数敏感性实验完成 ===")


if __name__ == "__main__":
    main()

