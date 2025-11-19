# utils/hd_data_loader.py
import os
import numpy as np
import scipy.io as sio
from sklearn.datasets import fetch_20newsgroups_vectorized
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def load_20newsgroups():
    """Load 20 Newsgroups Bag-of-Words"""
    print("[DATA] Loading 20 Newsgroups BOW ...")
    data = fetch_20newsgroups_vectorized(subset="all")
    X = data.data.toarray()
    y = data.target
    return X, y


def load_ALLAML(path="data/ALLAML.mat"):
    """Load Leukemia ALLAML gene expression"""
    print(f"[DATA] Loading ALLAML form {path}...")
    mat = sio.loadmat(path)
    X = mat["X"]
    y = mat["Y"].ravel()
    return X, y


def load_corn(path="data/corn.mat"):
    """Load Corn NIR spectral dataset"""
    print(f"[DATA] Loading CORN from {path}...")
    mat = sio.loadmat(path)
    X = None;
    y = None

    # 搜索 X
    x_keys = ["mp5spec", "mp6spec", "m5spec", "spec"]
    for k in x_keys:
        if k in mat:
            X = mat[k]
            break

    # 搜索 y
    y_keys = ["m5nbs", "mp5nbs", "mp6nbs", "propvals", "Y", "y"]
    for k in y_keys:
        if k in mat:
            y = mat[k].ravel()
            break

    if X is None or y is None:
        raise ValueError(f"Corn data missing X or y. Available: {list(mat.keys())}")
    return X, y


# --- 新增：Leukemia 加载函数 ---
def load_leukemia(path="data/leukemia.mat"):
    """
    智能加载 leukemia.mat
    """
    print(f"[DATA] Loading Leukemia from {path} ...")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found at: {path}")

    mat = sio.loadmat(path)
    X = None
    y = None

    # 搜索 X
    x_search_keys = ["X", "x", "data", "feat", "features", "expression"]
    for k in x_search_keys:
        if k in mat:
            X = mat[k]
            break

    # 搜索 y
    y_search_keys = ["Y", "y", "label", "labels", "target", "class", "diagnosis"]
    for k in y_search_keys:
        if k in mat:
            y = mat[k].ravel()
            break

    if X is None or y is None:
        raise ValueError(f"Leukemia data missing X or y. Available keys: {list(mat.keys())}")

    return X, y


# -----------------------------

def prepare_data(X, y, test_size=0.2):
    """Standard preprocessing"""
    scaler = StandardScaler()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test
