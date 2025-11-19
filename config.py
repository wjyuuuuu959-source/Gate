# config.py

config = {
    "seed": 42,
    "device": "cuda",
    "epochs": 300,
    "batch_size": 64,
    "lr": 1e-5,
    "warm_epochs": 20,
    "top_k": 50,
    "weight_decay": 1e-5,
    "dataset_path": "C:/Users/25985/Desktop/GateDeepFS_Project/data/",
    "save_dir": "C:/Users/25985/Desktop/GateDeepFS_Project/results/",
    # 新增实验相关超参数 (根据论文框架建议)
    "lambda_sparse": 1e-3, # lambda_s
    "lambda_prior": 1e-2,  # lambda_p
    "initial_tau": 1.0,
    "final_tau": 0.3,
}
