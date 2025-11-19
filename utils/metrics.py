# utils/metrics.py
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    # 假设您可能也在用这些
    # confusion_matrix,
    # classification_report
)

def evaluate_metrics(y_true, y_pred, y_proba):
    """
    计算所有相关指标，并处理多分类和二分类情况。
    """
    metrics = {}

    # --- 基础指标 (Accuracy) ---
    metrics['accuracy'] = accuracy_score(y_true, y_pred)

    # --- 处理 'average' 参数 ---
    # 检查是二分类还是多分类
    n_classes = len(np.unique(y_true))
    if n_classes > 2:
        avg_strategy = 'macro' # 多分类使用 macro
    else:
        avg_strategy = 'binary' # 二分类使用 binary

    # --- 分类指标 (F1, Precision, Recall) ---
    #
    # 更改：在所有计算中添加 zero_division=0
    # 这是解决 RuntimeWarning 的根源
    #
    metrics['f1'] = f1_score(
        y_true, y_pred, average=avg_strategy, zero_division=0
    )
    metrics['precision'] = precision_score(
        y_true, y_pred, average=avg_strategy, zero_division=0
    )
    metrics['recall'] = recall_score(
        y_true, y_pred, average=avg_strategy, zero_division=0
    )

    # --- AUC 指标 ---
    # AUC 需要特殊处理
    if y_proba is not None:
        try:
            if n_classes > 2:
                # 多分类 AUC
                metrics['auc'] = roc_auc_score(
                    y_true, y_proba, average='macro', multi_class='ovr'
                )
            else:
                # 二分类 AUC
                metrics['auc'] = roc_auc_score(y_true, y_proba)
        except ValueError as e:
            # 例如，如果 y_true 中只有一个类别
            # print(f"Warning: Could not calculate AUC. {e}")
            metrics['auc'] = 0.0 # 无法计算时记为 0
    else:
        metrics['auc'] = 0.0 # 如果没有提供 y_proba

    return metrics
