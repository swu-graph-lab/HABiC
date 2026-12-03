import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import linear_sum_assignment
from sklearn import metrics
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def _display_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path.name
    return str(path)


def hungarian_match(y_true, y_pred):
    """Align predicted cluster labels to ground-truth labels with Hungarian matching."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    true_labels = np.unique(y_true)
    pred_labels = np.unique(y_pred)
    cost = np.zeros((len(pred_labels), len(true_labels)), dtype=np.int64)
    for i, pred_label in enumerate(pred_labels):
        for j, true_label in enumerate(true_labels):
            cost[i, j] = np.sum((y_pred == pred_label) & (y_true == true_label))
    row_ind, col_ind = linear_sum_assignment(-cost)
    mapping = {pred_labels[row]: true_labels[col] for row, col in zip(row_ind, col_ind)}
    y_pred_aligned = np.array([mapping[label] for label in y_pred])
    return y_pred_aligned, mapping


def purity(labels_true, labels_pred):
    labels_true = np.reshape(labels_true, (-1, 1))
    labels_pred = np.reshape(labels_pred, (-1, 1))
    count = []
    for cluster_id in np.unique(labels_pred):
        idx = np.where(labels_pred == cluster_id)[0]
        labels_tmp = labels_true[idx, :].reshape(-1)
        count.append(np.bincount(labels_tmp).max())
    return np.sum(count) / labels_true.shape[0]


def ARI(labels_true, labels_pred):
    return metrics.adjusted_rand_score(labels_true, labels_pred)


def NMI(labels_true, labels_pred):
    return metrics.adjusted_mutual_info_score(labels_true, labels_pred)


def save_labels(labels, save_path):
    with open(save_path, "w", encoding="utf-8") as f:
        for i, cluster_id in enumerate(labels):
            f.write(f"{i}\t{int(cluster_id)}\n")
    print(f"Clustering results saved to: {_display_path(save_path)}")


def plot_S_block(S, labels, save_path=None):
    S = S.detach().cpu().numpy()
    labels = np.asarray(labels)
    order = np.argsort(labels)
    S_sorted = S[order][:, order]
    colors = ["#aed4df", "white", "#012da7"]
    cmap_custom = LinearSegmentedColormap.from_list("lightblue_blue", colors)
    plt.figure(figsize=(6, 6))
    plt.imshow(S_sorted, cmap=cmap_custom)
    plt.colorbar()
    plt.title("Learned Structure Matrix S")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"S block heatmap saved to: {_display_path(save_path)}")
    plt.show()


def plot_clusters_2d(
    features,
    labels,
    method="tsne",
    title="Cluster Visualization",
    save_path=None,
    random_state=42,
    max_points=None,
):
    if hasattr(features, "detach"):
        X = features.detach().cpu().numpy()
    else:
        X = np.asarray(features)
    y = np.asarray(labels)
    if max_points is not None and X.shape[0] > max_points:
        rng = np.random.RandomState(random_state)
        idx = rng.choice(X.shape[0], size=max_points, replace=False)
        X = X[idx]
        y = y[idx]
    if method.lower() == "pca":
        X2 = PCA(n_components=2, random_state=random_state).fit_transform(X)
    elif method.lower() == "tsne":
        Xp = X
        if X.shape[1] > 50:
            Xp = PCA(n_components=50, random_state=random_state).fit_transform(X)
        X2 = TSNE(
            n_components=2,
            perplexity=30,
            init="pca",
            learning_rate="auto",
            random_state=random_state,
        ).fit_transform(Xp)
    else:
        raise ValueError("method must be 'pca' or 'tsne'")
    plt.figure(figsize=(7, 6))
    sc = plt.scatter(X2[:, 0], X2[:, 1], c=y, s=8, alpha=0.85)
    plt.title(title)
    plt.xlabel("dim-1")
    plt.ylabel("dim-2")
    plt.colorbar(sc, label="cluster id")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"2D cluster plot saved to: {_display_path(save_path)}")
    plt.show()


def plot_pred_vs_true_2d(
    features,
    labels_pred,
    labels_true,
    method="tsne",
    save_path_pred=None,
    save_path_true=None,
):
    plot_clusters_2d(
        features,
        labels_pred,
        method=method,
        title=f"Predicted Clusters ({method.upper()})",
        save_path=save_path_pred,
    )
    plot_clusters_2d(
        features,
        labels_true,
        method=method,
        title=f"Ground Truth ({method.upper()})",
        save_path=save_path_true,
    )


def save_results_to_excel(excel_path, result_dict):
    df_new = pd.DataFrame([result_dict])
    if os.path.exists(excel_path):
        df_old = pd.read_excel(excel_path)
        df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df = df_new
    df.to_excel(excel_path, index=False)
    print(f"Results saved to: {_display_path(excel_path)}")
