# utils/data_loader.py
# Robust CSV loader for common UCI-style datasets (handles id, diagnosis, categorical -> numeric)
import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from pathlib import Path
from sklearn.model_selection import train_test_split

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
DEFAULT_DATA_PATH = Path('data') / 'breast_cancer.csv'

class CSVDataset(Dataset):
    """
    Loads a CSV file where diagnosis is the label column (M/B) and optional 'id' column.
    Returns items as dict: {"features": tensor, "label": tensor}
    """
    def __init__(self, path, label_col_hint=None, drop_id=True):
        if str(path).startswith('data/') or str(path).startswith('data\\'):
            # 如果传入的 path 是像 'data/...' 这样的相对路径，则从项目根目录开始找
            full_path = PROJECT_ROOT / path
        else:
            # 如果是绝对路径或其它格式，则直接使用传入的 path
            full_path = path

            # 确认文件存在
        if not Path(full_path).is_file():
            raise FileNotFoundError(f"Data file not found at: {full_path}")
        df = pd.read_csv(full_path)
        # drop unnamed or index columns
        drop_cols = [c for c in df.columns if 'unnamed' in c.lower()]
        if drop_id:
            drop_cols += [c for c in df.columns if c.lower() == 'id']
        if drop_cols:
            df = df.drop(columns=list(set(drop_cols)), errors='ignore')

        # detect label column
        label_col = None
        if label_col_hint and label_col_hint in df.columns:
            label_col = label_col_hint
        else:
            for c in ['diagnosis', 'label', 'target', 'class']:
                if c in df.columns:
                    label_col = c
                    break
        # fallback: if exactly one non-numeric column, use it as label
        if label_col is None:
            non_numeric = [c for c in df.columns if df[c].dtype == 'object']
            if len(non_numeric) == 1:
                label_col = non_numeric[0]

        if label_col is None:
            raise ValueError("Cannot detect label column automatically. Specify label_col_hint.")

        # extract
        y_ser = df[label_col]
        X_df = df.drop(columns=[label_col])

        # encode categorical features automatically
        for col in X_df.columns:
            if X_df[col].dtype == 'object':
                le = LabelEncoder()
                X_df[col] = le.fit_transform(X_df[col].astype(str))

        # encode label
        if y_ser.dtype == 'object':
            # common mapping for breast_cancer: M/B -> 1/0
            if set(y_ser.unique()) <= {'M', 'B'}:
                y = y_ser.map({'M': 1, 'B': 0}).astype('int64').values
            else:
                le_y = LabelEncoder()
                y = le_y.fit_transform(y_ser.astype(str)).astype('int64')
        else:
            # FIX: 对数字标签（例如 Wine 1, 2, 3）应用 LabelEncoder
            # 确保它们被转换为零基索引 (0, 1, 2) 以兼容 PyTorch CrossEntropyLoss
            le_y = LabelEncoder()
            y = le_y.fit_transform(y_ser.values).astype('int64')

        X = X_df.values.astype('float32')

        # standardize numeric features
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return {"features": self.X[idx], "label": self.y[idx]}

def load_dataset(path, batch_size=64, label_col_hint=None):
    ds = CSVDataset(path, label_col_hint=label_col_hint)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    input_dim = ds.X.shape[1]
    n_classes = int(torch.unique(ds.y).numel())
    return loader, input_dim, n_classes


def load_raw_data_split(path, test_ratio=0.2, label_col_hint=None, random_state=42):
    """
    加载 CSV，处理，并返回 X/y train/test 分割（Numpy 数组）。
    """
    ds = CSVDataset(path, label_col_hint=label_col_hint)

    # 转换为 Numpy 数组进行分割
    X = ds.X.numpy()
    y = ds.y.numpy()

    # 执行训练/测试分割
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=random_state, stratify=y
    )

    return X_train, y_train, X_test, y_test

def load_dataset_from_dir(data_dir, batch_size=64, label_col_hint=None):
    """
    Returns dict: name -> (loader, input_dim, n_classes)
    """
    files = [f for f in os.listdir(data_dir) if f.lower().endswith('.csv') or f.lower().endswith('.mat')]
    results = {}
    for f in files:
        try:
            loader, inp, nc = load_dataset(os.path.join(data_dir, f), batch_size=batch_size, label_col_hint=label_col_hint)
            results[f] = (loader, inp, nc)
        except Exception as e:
            print(f"[load_dataset_from_dir] skip {f}: {e}")
    return results





