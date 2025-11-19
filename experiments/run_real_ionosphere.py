import sys
import pathlib

# 1. 自动找到项目根目录 (GateDeepFS_Project)
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
# 2. (模块修复) 将根目录添加到 Python 的搜索路径中
sys.path.append(str(PROJECT_ROOT))
# --- 更改结束 ---

from experiments.run_experiment_base import run_and_plot
import os


def main():
    config = {
        # --- 更改：使用 PROJECT_ROOT 构建绝对路径 ---
        "dataset_path": PROJECT_ROOT / "data" / "ionosphere.csv",
        "epochs": 200,
        "lr": 1e-3,
        "label_col_hint": "column_ai",
        "batch_size": 32,
        "hidden_dim": 64,
        "prior_strength": 1.0,
        "sparse_strength": 1.0,
    }

    experiment_name = "ionosphere"

    # --- 更改：使用 PROJECT_ROOT 构建绝对路径 ---
    save_dir = PROJECT_ROOT / "results" / experiment_name

    os.makedirs(save_dir, exist_ok=True)

    result = run_and_plot(config, save_dir)

    print("\n=== 电离层实验完成 ===")
    print(result["metrics"])


if __name__ == "__main__":
    main()

