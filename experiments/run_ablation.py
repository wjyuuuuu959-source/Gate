import sys
import pathlib

# 1. 自动找到项目根目录 (GateDeepFS_Project)
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
# 2. (模块修复) 将根目录添加到 Python 的搜索路径中
sys.path.append(str(PROJECT_ROOT))
# --- 更改结束 ---

from experiments.run_experiment_base import run_and_plot
from utils.plot_utils import plot_ablation
import os # <--- 更改：导入 os


def main():

    results = {}

    # --- 更改：定义主保存目录 ---
    main_save_dir = PROJECT_ROOT / "results" / "ablation"
    os.makedirs(main_save_dir, exist_ok=True)
    # --- 更改结束 ---

    # 1. Full Model
    config_full = {
        # --- 更改：使用 PROJECT_ROOT 构建绝对路径 ---
        "dataset_path": PROJECT_ROOT / "data" / "breast_cancer.csv",
        "prior_strength": 1.0,
        "sparse_strength": 1.0,
    }
    # --- 更改：使用 PROJECT_ROOT 构建绝对路径 ---
    r = run_and_plot(config_full, main_save_dir / "full")

    # === DEBUG FIX: 打印实际的 metrics 字典内容 ===
    print("\n--- DEBUG: 实际的 Metrics 字典内容 ---")
    print(r["metrics"])
    print("-------------------------------------------\n")

    try:
        results["Full"] = r["metrics"]["auc"]  # <-- 尝试使用小写的 'auc'
    except KeyError:
        print(f"Error: metrics 字典中没有找到 'auc' 键. 现有键名: {list(r['metrics'].keys())}")
        raise  # 重新抛出错误以便我们看到实际的键名

    # 2. No Prior
    config_no_prior = {**config_full, "prior_strength": 0.0}
    # --- 更改：使用 PROJECT_ROOT 构建绝对路径 ---
    r = run_and_plot(config_no_prior, main_save_dir / "no_prior")
    results["- Prior"] = r["metrics"]["auc"]

    # 3. No Sparsity
    config_no_sparse = {**config_full, "sparse_strength": 0.0}
    # --- 更改：使用 PROJECT_ROOT 构建绝对路径 ---
    r = run_and_plot(config_no_sparse, main_save_dir / "no_sparse")
    results["- Sparse"] = r["metrics"]["auc"]

    # 保存消融图
    # --- 更改：使用 PROJECT_ROOT 构建绝对路径 ---
    plot_ablation(results, save_path= main_save_dir / "ablation_comparison.png")

    print("\n=== 消融实验完成 ===")


if __name__ == "__main__":
    main()

