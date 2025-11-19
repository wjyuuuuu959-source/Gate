import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
# 移除了 'warnings' 模块，因为我们不再忽略警告
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, confusion_matrix
)
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelBinarizer

# ============================================================
#  Matplotlib 字体配置
# ============================================================
font_path = r'C:\Windows\Fonts\simhei.ttf'
try:
    font_prop = mpl.font_manager.FontProperties(fname=font_path)
    font_name = font_prop.get_name()
    plt.rcParams['font.sans-serif'] = [font_name, 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    print(f"Matplotlib Font Config: Using '{font_name}' for Chinese display.")
except Exception as e:
    print(
        f"Matplotlib Font Config WARNING: Could not load font at {font_path}. Chinese characters may display as squares.")


# ============================================================
#  基础工具
# ============================================================
def _safe_mkdir(path):
    os.makedirs(path, exist_ok=True)


# ============================================================
# 1. ROC 多模型
# ============================================================
def plot_multi_roc(y_true, y_score_dict, save_path=None):
    plt.figure(figsize=(6, 5))
    first_scores = next(iter(y_score_dict.values()), None)
    is_multiclass = first_scores is not None and first_scores.ndim == 2 and first_scores.shape[1] > 2

    if is_multiclass:
        lb = LabelBinarizer()
        y_true_onehot = lb.fit_transform(y_true)
        class_labels = lb.classes_
        n_classes = len(class_labels)
        for name, scores_matrix in y_score_dict.items():
            if scores_matrix is None: continue
            for i in range(n_classes):
                fpr, tpr, _ = roc_curve(y_true_onehot[:, i], scores_matrix[:, i])
                auc_val = auc(fpr, tpr)
                plt.plot(fpr, tpr, label=f"{name} (Class {class_labels[i]}, AUC={auc_val:.3f})", linewidth=1.2)
    else:
        for name, scores in y_score_dict.items():
            if scores is None or (isinstance(scores, np.ndarray) and scores.size == 0):
                continue
            fpr, tpr, _ = roc_curve(y_true, scores)
            auc_val = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", linewidth=1.8)

    plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    plt.xlabel("假阳性率 FPR")
    plt.ylabel("真阳性率 TPR")
    plt.title("ROC 曲线对比")
    if plt.gca().get_lines():
        plt.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        _safe_mkdir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


# ============================================================
# 2. PR 曲线
# ============================================================
def plot_multi_pr(y_true, y_score_dict, save_path=None):
    plt.figure(figsize=(6, 5))
    first_scores = next(iter(y_score_dict.values()), None)
    is_multiclass = first_scores is not None and first_scores.ndim == 2 and first_scores.shape[1] > 2

    if is_multiclass:
        lb = LabelBinarizer()
        y_true_onehot = lb.fit_transform(y_true)
        class_labels = lb.classes_
        n_classes = len(class_labels)
        for name, scores_matrix in y_score_dict.items():
            if scores_matrix is None: continue
            for i in range(n_classes):
                precision, recall, _ = precision_recall_curve(y_true_onehot[:, i], scores_matrix[:, i])
                plt.plot(recall, precision, label=f"{name} (Class {class_labels[i]})", linewidth=1.2)
    else:
        for name, scores in y_score_dict.items():
            if scores is None or (isinstance(scores, np.ndarray) and scores.size == 0):
                continue
            precision, recall, _ = precision_recall_curve(y_true, scores)
            plt.plot(recall, precision, label=f"{name}", linewidth=1.8)

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("PR 曲线")
    if plt.gca().get_lines():
        plt.legend()
    plt.tight_layout()
    if save_path:
        _safe_mkdir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


# ============================================================
# 3. 混淆矩阵
# ============================================================
def plot_confusion_matrix(y_true, y_pred, save_path=None, normalize=True):
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.title("混淆矩阵")
    plt.xlabel("预测标签")
    plt.ylabel("真实标签")
    for (i, j), val in np.ndenumerate(cm):
        plt.text(j, i, f"{val:.2f}", ha='center', va='center')
    plt.tight_layout()
    if save_path:
        _safe_mkdir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


# ============================================================
# 4. Gate vs Prior (根源修复版)
# ============================================================
def plot_gate_prior_scatter(gates, priors, topk=50, save_path=None, title=None):
    assert len(gates) == len(priors), "gates 和 priors 长度不一致！"
    idx = np.argsort(-gates)
    gates_top = gates[idx][:topk]
    priors_top = priors[idx][:topk]

    r, p = np.nan, np.nan

    # --- 更改：从根源上修复 ---
    # 仅当两个数组都*不是*恒定值（即标准差 > 0）时，才计算相关性
    # 这是防止除以零警告的根本方法

    # 检查标准差
    priors_std = np.std(priors_top)
    gates_std = np.std(gates_top)

    if priors_std > 0 and gates_std > 0:
        # 只有在两个数组都有方差时，才尝试计算
        try:
            from scipy.stats import pearsonr
            if np.all(np.isfinite(priors_top)) and np.all(np.isfinite(gates_top)):
                r, p = pearsonr(priors_top, gates_top)
        except ValueError:
            # 理论上 if 检查已阻止此情况，但保留是安全的
            pass  # r, p 保持为 nan

    # 如果 priors_std 或 gates_std 为 0, r 和 p 将保持为 nan, 从而避免了警告
    # --- 更改结束 ---

    plt.figure(figsize=(6, 5))
    plt.scatter(priors_top, gates_top, alpha=0.65)
    plt.xlabel("统计先验值（prior）")
    plt.ylabel("Gate Sigmoid 输出")

    if title:
        plt.title(title)
    else:
        if np.isnan(r):
            plt.title(f"Gate vs Prior (Top-{topk})\n(相关性无法计算)")
        else:
            plt.title(f"Gate vs Prior (Top-{topk})\nr={r:.3f}, p={p:.3g}")

    plt.tight_layout()
    if save_path:
        _safe_mkdir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


# ============================================================
# 5. 特征重要性
# ============================================================
def plot_feature_importance(gate_values, feature_names, top_k=20, save_path=None, title=None):
    if not isinstance(gate_values, np.ndarray):
        gate_values = np.array(gate_values)
    if not isinstance(feature_names, np.ndarray):
        feature_names = np.array(feature_names)

    k = min(top_k, len(gate_values))
    idx = np.argsort(gate_values)[::-1][:k]

    plt.figure(figsize=(7, max(k * 0.4, 3)))
    plt.barh(range(k), gate_values[idx][::-1])
    plt.yticks(range(k), feature_names[idx][::-1], fontsize=8)

    if title:
        plt.title(title)
    else:
        plt.title(f"特征重要性 Top-{k}")

    plt.tight_layout()
    if save_path:
        _safe_mkdir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


# ============================================================
# 6. t-SNE
# ============================================================
def plot_tsne(X, y, title, save_path=None):
    ts = TSNE(n_components=2, random_state=42)
    X2 = ts.fit_transform(X)
    plt.figure(figsize=(6, 5))
    for lab in np.unique(y):
        idx = y == lab
        plt.scatter(X2[idx, 0], X2[idx, 1], s=12, alpha=0.7, label=str(lab))
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if save_path:
        _safe_mkdir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


# ============================================================
# 7. 消融实验
# ============================================================
def plot_ablation(results_dict, save_path=None):
    names = list(results_dict.keys())
    vals = list(results_dict.values())
    plt.figure(figsize=(7, 5))
    plt.bar(names, vals)
    plt.xticks(rotation=20)
    plt.ylabel("性能指标")
    plt.title("消融实验对比")
    plt.tight_layout()
    if save_path:
        _safe_mkdir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


# ============================================================
# 8. 参数敏感性热图
# ============================================================
def plot_param_heatmap(x_vals, y_vals, metric_matrix, xlabel, ylabel, save_path=None):
    plt.figure(figsize=(6, 5))
    plt.imshow(metric_matrix, cmap="viridis", aspect="auto")
    plt.colorbar()
    plt.xticks(range(len(x_vals)), x_vals)
    plt.yticks(range(len(y_vals)), y_vals)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title("参数敏感性热图")
    plt.tight_layout()
    if save_path:
        _safe_mkdir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


