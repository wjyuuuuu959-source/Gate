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
        "dataset_path": PROJECT_ROOT / "data" / "wine.csv",
        "epochs": 200,
        "lr": 1e-3,
        "batch_size": 32,
        "hidden_dim": 64,
        "prior_strength": 1.0,
        "sparse_strength": 1.0,
        # --- 更改：修复了重复的键，保留正确的 "Target" ---
        "label_col_hint": "Target"
    }

    experiment_name = "wine"

    # --- 更改：使用 PROJECT_ROOT 构建绝对路径 ---
    save_dir = PROJECT_ROOT / "results" / experiment_name

    # 强制创建目录
    os.makedirs(save_dir, exist_ok=True)

    # 🚨 DEBUGGING CODE (您可以保留或删除) 🚨
    print(f"DEBUG: Attempted to create directory: {os.path.abspath(save_dir)}")
    if os.path.isdir(save_dir):
        print("DEBUG: Directory confirmed to exist.")
    else:
        print("DEBUG: Directory creation FAILED!")
        return
    # 🚨 END DEBUGGING 🚨

    # (您在粘贴的代码中重复了这两行，我删除了多余的)
    # experiment_name = "wine"
    # save_dir = f"results/{experiment_name}/"
    # os.makedirs(save_dir, exist_ok=True)

    result = run_and_plot(config, save_dir)

    print("\n=== 葡萄酒实验完成 ===")
    print(result["metrics"])


if __name__ == "__main__":
    main()

