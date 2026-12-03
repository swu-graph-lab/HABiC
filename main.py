import argparse
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import yaml

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import f1_score

PACKAGE_ROOT = Path(__file__).resolve().parent
SUPPORTED_DATASETS = (
    "CiteSeer",
    "Cora",
    "Flickr",
    "BlogCatalog",
    "CLASSIC4",
    "REVIEWS",
)

from candidate_graph import (
    build_bipartite_candidate_indices_tfidf,
    candidate_topk_graph_from_embedding,
)
from eval import ARI, NMI, hungarian_match, purity, save_labels


seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


def load_bipartite_edges_csr(edge_path: str, u_id_map: dict = None):
    """
    Load Edge.txt once into a remapped CSR U-V adjacency matrix.

    U and V raw ids are mapped to consecutive ids independently, matching the
    bipartite setting. The CSR matrix is reused both for AHPP preprocessing and
    for the optional bipartite clustering path.
    """
    rows, cols, vals = [], [], []
    u_raw, v_raw = [], []
    with open(edge_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            u_raw.append(int(parts[0]))
            v_raw.append(int(parts[1]))
            vals.append(float(parts[2]) if len(parts) >= 3 else 1.0)

    if u_id_map is None:
        u_id_map = {rid: i for i, rid in enumerate(sorted(set(u_raw)))}
    v_id_map = {rid: i for i, rid in enumerate(sorted(set(v_raw)))}

    edge_vals = []
    for u, v, w in zip(u_raw, v_raw, vals):
        if u not in u_id_map:
            continue
        rows.append(u_id_map[u])
        cols.append(v_id_map[v])
        edge_vals.append(w)

    B = sp.csr_matrix(
        (np.asarray(edge_vals, dtype=np.float64), (rows, cols)),
        shape=(len(u_id_map), len(v_id_map)),
        dtype=np.float64,
    )
    B.sum_duplicates()
    B.eliminate_zeros()
    return B, u_id_map, v_id_map


def load_attribute_edges_csr(feat_path: str, u_id_map: dict):
    feat_path = str(feat_path)
    num_u = len(u_id_map)

    if feat_path.endswith(".npz"):
        loader = np.load(feat_path)
        if {"data", "indices", "indptr", "shape"}.issubset(loader.files):
            X_csr = sp.csr_matrix(
                (loader["data"], loader["indices"], loader["indptr"]),
                shape=tuple(loader["shape"]),
                dtype=np.float64,
            )
        else:
            X_csr = sp.load_npz(feat_path).tocsr().astype(np.float64)

        if X_csr.shape[0] != num_u:
            keep = np.asarray(sorted(u_id_map.keys()), dtype=np.int64)
            X_csr = X_csr[keep]
        X_csr.sum_duplicates()
        X_csr.eliminate_zeros()
        return X_csr

    if feat_path.endswith(".txt"):
        rows, cols, vals = [], [], []
        max_col = -1
        with open(feat_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                u_raw = int(parts[0])
                if u_raw not in u_id_map:
                    continue
                col = int(parts[1])
                rows.append(u_id_map[u_raw])
                cols.append(col)
                vals.append(float(parts[2]) if len(parts) >= 3 else 1.0)
                max_col = max(max_col, col)

        B = sp.csr_matrix(
            (np.asarray(vals, dtype=np.float64), (rows, cols)),
            shape=(num_u, max_col + 1),
            dtype=np.float64,
        )
        B.sum_duplicates()
        B.eliminate_zeros()
        return B

    raise ValueError(f"Unsupported attribute file format: {feat_path}")


def topk_csr_rows(M: sp.csr_matrix, k: int, threshold: float = 0.0):
    M = M.tocsr()
    if k <= 0:
        M.data[M.data <= threshold] = 0.0
        M.eliminate_zeros()
        return M

    rows, cols, vals = [], [], []
    for i in range(M.shape[0]):
        start, end = M.indptr[i], M.indptr[i + 1]
        row_cols = M.indices[start:end]
        row_vals = M.data[start:end]
        if row_vals.size == 0:
            continue

        if row_vals.size > k:
            keep = np.argpartition(row_vals, -k)[-k:]
            row_cols = row_cols[keep]
            row_vals = row_vals[keep]

        mask = row_vals > threshold
        row_cols = row_cols[mask]
        row_vals = row_vals[mask]
        if row_vals.size == 0:
            continue

        order = np.argsort(row_vals)[::-1]
        rows.extend([i] * row_vals.size)
        cols.extend(row_cols[order].tolist())
        vals.extend(row_vals[order].tolist())

    out = sp.csr_matrix((vals, (rows, cols)), shape=M.shape, dtype=np.float64)
    out.sum_duplicates()
    out.eliminate_zeros()
    return out


def row_normalize_csr(M: sp.csr_matrix, eps: float = 1e-12):
    M = M.tocsr()
    row_sum = np.asarray(M.sum(axis=1)).ravel()
    inv = np.zeros_like(row_sum, dtype=np.float64)
    inv[row_sum > eps] = 1.0 / row_sum[row_sum > eps]
    return (sp.diags(inv) @ M).tocsr()


def scipy_csr_to_torch_sparse(M: sp.csr_matrix, device="cpu"):
    M = M.tocoo()
    idx = torch.tensor(np.vstack([M.row, M.col]), dtype=torch.long, device=device)
    val = torch.tensor(M.data, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(idx, val, M.shape, device=device).coalesce()


def two_step_direct_propagate(
    B_sp: torch.Tensor,
    Z: torch.Tensor,
    deg_u: torch.Tensor,
    deg_x: torch.Tensor,
    eps: float = 1e-12,
):
    """
    Compute D_u^{-1} B D_x^{-1} B^T Z without materializing the U-U matrix.

    B_sp is sparse COO with shape [num_u, num_x]; Z is dense [num_u, d].
    """
    if not B_sp.is_sparse:
        raise ValueError("B_sp must be a sparse COO tensor.")
    B_sp = B_sp.coalesce()
    inv_deg_u = torch.where(deg_u > eps, 1.0 / deg_u, torch.zeros_like(deg_u))
    inv_deg_x = torch.where(deg_x > eps, 1.0 / deg_x, torch.zeros_like(deg_x))

    B_t = B_sp.transpose(0, 1).coalesce()
    T = torch.sparse.mm(B_t, Z)
    T = T * inv_deg_x.view(-1, 1)
    out = torch.sparse.mm(B_sp, T)
    out = out * inv_deg_u.view(-1, 1)
    return out


def direct_ppr_propagate(
    B_sp: torch.Tensor,
    H0: torch.Tensor,
    deg_u: torch.Tensor,
    deg_x: torch.Tensor,
    restart: float,
    steps: int,
):
    Z = H0
    for _ in range(steps):
        PZ = two_step_direct_propagate(B_sp, Z, deg_u, deg_x)
        Z = restart * H0 + (1.0 - restart) * PZ
    return Z


def build_raw_feature_svd_target(
    X_csr: sp.csr_matrix,
    target_dim: int,
    device: str = "cpu",
):
    X_csr = X_csr.tocsr().astype(np.float32)
    d_eff = min(int(target_dim), min(X_csr.shape) - 1)
    if d_eff <= 0:
        raise ValueError(
            f"Cannot build SVD target with target_dim={target_dim} "
            f"and X shape={X_csr.shape}"
        )

    svd = TruncatedSVD(n_components=d_eff, random_state=42)
    X_hat = torch.tensor(
        svd.fit_transform(X_csr),
        dtype=torch.float32,
        device=device,
    )
    if X_hat.size(1) < target_dim:
        pad = torch.zeros(
            X_hat.size(0),
            target_dim - X_hat.size(1),
            device=device,
        )
        X_hat = torch.cat([X_hat, pad], dim=1)
    return X_hat

class DualPPREmbeddingNet(nn.Module):
    """
    Dual-channel direct two-step PPR embedding learner for U-side clustering.

    The structure and attribute channels compute PZ as
    D_u^{-1} B D_x^{-1} B^T Z directly from sparse bipartite graphs.
    """
    def __init__(
        self,
        in_dim_u: int,
        hidden_dim: int,
        out_dim: int,
        ppr_restart: float = 0.2,
        ppr_steps: int = 10,
        dropout: float = 0.1,
        topk_graph: int = 300,
        candidate_chunk_size: int = 1024,
    ):
        super().__init__()
        self.lin_in = nn.Linear(in_dim_u, hidden_dim)
        # Keep historical experiment reproducibility after removing two unused
        # Linear layers that used to be allocated before lin_out.
        nn.Linear(hidden_dim, hidden_dim)
        nn.Linear(hidden_dim, hidden_dim)
        self.lin_out = nn.Linear(hidden_dim, out_dim)
        self.ppr_restart = ppr_restart
        self.ppr_steps = ppr_steps
        self.dropout = dropout
        self.topk_graph = topk_graph
        self.candidate_chunk_size = candidate_chunk_size

    def encode_features(self, X_u):
        if X_u.is_sparse:
            H = torch.sparse.mm(X_u, self.lin_in.weight.t()) + self.lin_in.bias
        else:
            H = self.lin_in(X_u)
        H = F.relu(H)
        return F.dropout(H, p=self.dropout, training=self.training)

    def forward(
        self,
        X_u,
        B_s_sp: torch.Tensor,
        B_a_sp: torch.Tensor,
        deg_u_s: torch.Tensor,
        deg_x_s: torch.Tensor,
        deg_u_a: torch.Tensor,
        deg_x_a: torch.Tensor,
        candidate_idx: torch.Tensor,
        beta: float = 0.5,
    ):
        H0 = self.encode_features(X_u)

        Z_s = direct_ppr_propagate(
            B_s_sp,
            H0,
            deg_u_s,
            deg_x_s,
            restart=self.ppr_restart,
            steps=self.ppr_steps,
        )
        Z_a = direct_ppr_propagate(
            B_a_sp,
            H0,
            deg_u_a,
            deg_x_a,
            restart=self.ppr_restart,
            steps=self.ppr_steps,
        )
        beta = min(max(float(beta), 0.0), 1.0)
        Z = (1.0 - beta) * Z_s + beta * Z_a
        Z_ppr = self.lin_out(Z)
        Z_ppr = F.normalize(Z_ppr, p=2, dim=1)

        A_learn = candidate_topk_graph_from_embedding(
            Z_ppr,
            candidate_idx=candidate_idx,
            k=self.topk_graph,
            chunk_size=self.candidate_chunk_size,
        )
        return A_learn, Z_ppr, Z,Z_s, Z_a


def normalize_adjacency_for_message_passing(A_sp: torch.Tensor, eps: float = 1e-12):
    A_sp = A_sp.coalesce()
    raw_degree = torch.sparse.sum(A_sp, dim=1).to_dense()
    deg_inv_sqrt = torch.pow(torch.clamp(raw_degree, min=eps), -0.5)

    idx = A_sp.indices()
    val = A_sp.values()
    val = val * deg_inv_sqrt[idx[0]] * deg_inv_sqrt[idx[1]]
    S_tilde = torch.sparse_coo_tensor(idx, val, A_sp.shape, device=A_sp.device).coalesce()
    message_degree = torch.sparse.sum(S_tilde, dim=1).to_dense()
    return S_tilde, message_degree


def spmm(A_sp: torch.Tensor, X: torch.Tensor):
    return torch.sparse.mm(A_sp, X)


class MPLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.theta_m = nn.Linear(in_dim, out_dim, bias=False)
        self.theta_s = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, X: torch.Tensor, S_tilde: torch.Tensor):
        AXm = spmm(S_tilde, self.theta_m(X))
        Xs = self.theta_s(X)
        return F.relu(AXm + Xs)


class SpectralClusteringGNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        K: int,
        num_mp: int = 1,
        temp: float = 1.0,
    ):
        super().__init__()
        self.temp = temp
        self.mp = nn.ModuleList()
        d = in_dim
        for _ in range(num_mp):
            self.mp.append(MPLayer(d, hidden_dim))
            d = hidden_dim
        mlp_in = hidden_dim if num_mp > 0 else in_dim
        self.mlp = nn.Sequential(
            nn.Linear(mlp_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, K),
        )

    def forward(self, X: torch.Tensor, S_tilde: torch.Tensor):
        H = X
        for layer in self.mp:
            H = layer(H, S_tilde)
        logits = self.mlp(H) / max(self.temp, 1e-8)
        return F.softmax(logits, dim=1)


def normalized_laplacian(S, eps=1e-3):
    if not S.is_sparse:
        d = torch.clamp(S.sum(dim=1), min=eps)
        D_inv_sqrt = torch.diag(1.0 / torch.sqrt(d))
        I = torch.eye(S.size(0), device=S.device)
        L = I - D_inv_sqrt @ S @ D_inv_sqrt
        return L + eps * I

    S = S.coalesce()
    idx = S.indices()
    val = S.values()
    n = S.size(0)

    degree = torch.sparse.sum(S, dim=1).to_dense().clamp_min(eps)
    deg_inv_sqrt = degree.rsqrt()
    off_val = -val * deg_inv_sqrt[idx[0]] * deg_inv_sqrt[idx[1]]

    diag = torch.arange(n, device=S.device)
    diag_idx = torch.stack([diag, diag], dim=0)
    diag_val = torch.ones(n, dtype=val.dtype, device=S.device) * (1.0 + eps)

    lap_idx = torch.cat([idx, diag_idx], dim=1)
    lap_val = torch.cat([off_val, diag_val], dim=0)
    return torch.sparse_coo_tensor(lap_idx, lap_val, S.shape, device=S.device).coalesce()


class _SparseSpectralCutLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, indices, values, n, k, eps):
        with torch.no_grad():
            rows = indices[0]
            cols = indices[1]
            degree = torch.zeros(n, dtype=values.dtype, device=values.device)
            degree.index_add_(0, rows, values)
            degree = degree.clamp_min(float(eps))
            deg_inv_sqrt = degree.rsqrt()

            off_val = -values * deg_inv_sqrt[rows] * deg_inv_sqrt[cols]
            diag = torch.arange(n, device=values.device)
            diag_idx = torch.stack([diag, diag], dim=0)
            diag_val = torch.ones(n, dtype=values.dtype, device=values.device) * (1.0 + float(eps))

            lap_idx = torch.cat([indices, diag_idx], dim=1)
            lap_val = torch.cat([off_val, diag_val], dim=0)
            L = torch.sparse_coo_tensor(lap_idx, lap_val, (n, n), device=values.device).coalesce()

            eigvals, eigvecs = torch.lobpcg(L, k=int(k), largest=False)
            order = torch.argsort(eigvals)
            eigvals = eigvals[order]
            eigvecs = eigvecs[:, order]

        ctx.save_for_backward(indices, values, degree, deg_inv_sqrt, eigvecs)
        ctx.n = n
        ctx.eps = float(eps)
        return eigvals.sum()

    @staticmethod
    def backward(ctx, grad_output):
        indices, values, degree, deg_inv_sqrt, eigvecs = ctx.saved_tensors
        rows = indices[0]
        cols = indices[1]

        edge_grad_l = (eigvecs[rows] * eigvecs[cols]).sum(dim=1)
        direct = -edge_grad_l * deg_inv_sqrt[rows] * deg_inv_sqrt[cols]

        row_neighbor = edge_grad_l * values * deg_inv_sqrt[cols]
        col_neighbor = edge_grad_l * values * deg_inv_sqrt[rows]
        degree_term = torch.zeros(ctx.n, dtype=values.dtype, device=values.device)
        degree_term.index_add_(0, rows, row_neighbor)
        degree_term.index_add_(0, cols, col_neighbor)
        degree_grad = 0.5 * degree.pow(-1.5) * degree_term

        grad_values = direct + degree_grad[rows]
        return None, grad_output * grad_values, None, None, None


class _PartialEigenvalueSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, L, k):
        with torch.no_grad():
            eigvals, eigvecs = torch.lobpcg(L, k=int(k), largest=False)
            order = torch.argsort(eigvals)
            eigvals = eigvals[order]
            eigvecs = eigvecs[:, order]
        ctx.save_for_backward(eigvecs)
        return eigvals.sum()

    @staticmethod
    def backward(ctx, grad_output):
        (eigvecs,) = ctx.saved_tensors
        grad_L = eigvecs @ eigvecs.t()
        grad_L = 0.5 * (grad_L + grad_L.t())
        return grad_output * grad_L, None

"""
Normalized-cut spectral relaxation.

Let A denote the learned symmetric affinity graph, D_A its degree
matrix, and L_A = I - D_A^{-1/2} A D_A^{-1/2} its normalized
Laplacian. The relaxed K-way normalized-cut objective is
    min_{Q^T Q = I_K} Tr(Q^T L_A Q).
By Ky Fan's theorem, its optimal value equals the sum of the K
smallest eigenvalues of L_A:
    min_{Q^T Q = I_K} Tr(Q^T L_A Q)
        = sum_{i=1}^K lambda_i(L_A).
Therefore, this implementation evaluates the normalized-cut loss
through its equivalent Ky Fan spectral form. Q is an auxiliary
spectral relaxation variable and is not the soft assignment matrix C.
The sparse LOBPCG implementation computes only the required smallest
eigenpairs, while the custom backward pass propagates gradients to
the learned affinity weights.
"""


def cut_loss(S, k):
    n = S.size(0)
    k = int(min(max(1, k), max(1, n - 1)))

    if k >= n - 1:
        L = normalized_laplacian(S)
        if L.is_sparse:
            L = L.to_dense()
        L = 0.5 * (L + L.t())
        eigvals = torch.linalg.eigvalsh(L)
        return torch.sum(eigvals[:k])

    if S.is_sparse:
        S = S.coalesce()
        try:
            return _SparseSpectralCutLoss.apply(S.indices(), S.values(), n, k, 1e-3)
        except RuntimeError:
            L = normalized_laplacian(S).to_dense()
            L = 0.5 * (L + L.t())
            return _PartialEigenvalueSum.apply(L, k)

    L = normalized_laplacian(S)
    L = 0.5 * (L + L.t())
    try:
        return _PartialEigenvalueSum.apply(L, k)
    except RuntimeError:
        eigvals = torch.linalg.eigvalsh(L)
        return torch.sum(eigvals[:k])


def ortho_loss(C: torch.Tensor, eps: float = 1e-12):
    K = C.size(1)
    CtC = C.t() @ C
    CtC = CtC / (torch.norm(CtC, p="fro") + eps)
    I = torch.eye(K, device=C.device) / math.sqrt(K)
    return torch.norm(CtC - I, p="fro")


def feature_reconstruction_loss(Z, X_hat):
    if Z.shape != X_hat.shape:
        raise ValueError(
            f"Z and X_hat shape mismatch: Z={tuple(Z.shape)}, X_hat={tuple(X_hat.shape)}"
        )
    Z = F.normalize(Z, p=2, dim=1)
    X_hat = F.normalize(X_hat, p=2, dim=1)
    return torch.mean(1.0 - torch.sum(Z * X_hat, dim=1))


# def entropy_loss(C: torch.Tensor, eps: float = 1e-12):
#     return -(C * torch.log(C + eps)).sum(dim=1).mean()


def total_loss(
    A_graph,
    C,
    num_clusters,
    lambda_ortho=1.0,
    lambda_cut=0.5,
    Z_rec=None,
    X_hat_rec=None,
    lambda_rec=0.0,
):
    zero = C.new_tensor(0.0)
    loss_o = ortho_loss(C)
    loss_cut = cut_loss(A_graph, num_clusters) if lambda_cut != 0 else zero
    if lambda_rec > 0 and Z_rec is not None and X_hat_rec is not None:
        loss_rec = feature_reconstruction_loss(Z_rec, X_hat_rec)
    else:
        loss_rec = zero

    loss = lambda_ortho * loss_o + lambda_cut * loss_cut + lambda_rec * loss_rec

    return loss, {
        "ortho": float(loss_o.detach().cpu()),
        "cut": float(loss_cut.detach().cpu()),
        "rec": float(loss_rec.detach().cpu()),
    }


def dense_to_sparse(S: torch.Tensor):
    if S.is_sparse:
        return S.coalesce()
    indices = S.nonzero(as_tuple=False).t()
    values = S[indices[0], indices[1]]
    return torch.sparse_coo_tensor(indices, values, S.shape, device=S.device).coalesce()


def build_bipartite_block_adjacency(A_uv: torch.Tensor):
    A_uv = A_uv.coalesce()
    idx = A_uv.indices()
    val = A_uv.values()
    num_u, num_v = A_uv.shape

    rows = torch.cat([idx[0], idx[1] + num_u])
    cols = torch.cat([idx[1] + num_u, idx[0]])
    vals = torch.cat([val, val])
    block_idx = torch.stack([rows, cols], dim=0)
    return torch.sparse_coo_tensor(
        block_idx,
        vals,
        (num_u + num_v, num_u + num_v),
        device=A_uv.device,
    ).coalesce()


def build_bipartite_node_features(Z_u: torch.Tensor, A_uv: torch.Tensor, eps: float = 1e-12):
    A_uv = A_uv.coalesce()
    idx = A_uv.indices()
    val = A_uv.values()
    num_v = A_uv.size(1)

    deg_v = torch.zeros(num_v, dtype=val.dtype, device=val.device)
    deg_v.index_add_(0, idx[1], val)
    Z_v = torch.sparse.mm(A_uv.transpose(0, 1), Z_u)
    Z_v = Z_v / deg_v.clamp_min(eps).view(-1, 1)
    return torch.cat([Z_u, Z_v], dim=0)


def train(
    attr_path,
    edge_path,
    num_clusters,
    hidden_dim_e=512,
    hidden_dim_c=128,
    num_mp=1,
    temp=1.0,
    topk_graph=300,
    ppr_restart=0.2,
    ppr_steps=10,
    beta=0.5,
    lr=1e-3,
    epochs=300,
    device="cuda",
    lambda_ortho=5.0,
    lambda_cut=1.0,
    lambda_rec=1e-3,
    candidate_size=1024,
    max_col_degree=200,
    candidate_chunk_size=1024,
    candidate_source="both",
    structure_candidate_weight=1.0,
    attribute_candidate_weight=1.0,
    candidate_score_mode="tfidf",
    col_truncation_mode="degree_aware",
):
    start_time = time.time()
    if candidate_score_mode != "tfidf":
        raise ValueError(f"Unsupported candidate_score_mode: {candidate_score_mode}")
    if col_truncation_mode != "degree_aware":
        raise ValueError(f"Unsupported col_truncation_mode: {col_truncation_mode}")

    print("[Info] Using direct two-step propagation:")
    print("PZ = D_u^{-1} B D_x^{-1} B^T Z")
    print("No explicit U-U transition matrix is materialized.")
    print("Per propagation step complexity: O(nnz(B) * hidden_dim).")
    print("[Info] Using candidate top-k graph construction.")
    print("A_learn is built only over bipartite-induced candidate sets.")
    print("No full ZZT is computed.")
    print("A_learn construction complexity: O(num_U * candidate_size * hidden_dim).")
    print(f"candidate_size = {candidate_size}")
    print(f"topk_graph = {topk_graph}")
    print(f"candidate_source = {candidate_source}")
    print(f"max_col_degree = {max_col_degree}")
    print(f"candidate_score_mode = {candidate_score_mode}")
    print(f"col_truncation_mode = {col_truncation_mode}")
    print(f"structure_candidate_weight = {structure_candidate_weight}")
    print(f"attribute_candidate_weight = {attribute_candidate_weight}")
    print("Loading raw bipartite graph and U-side attributes...")
    B_s, u_map, _ = load_bipartite_edges_csr(edge_path)
    B_a = load_attribute_edges_csr(attr_path, u_map)

    source_name = {
        "structure": "structure",
        "attribute": "attribute",
        "both": "structure + attribute",
    }.get(candidate_source, candidate_source)
    print(f"candidate_source_name = {source_name}")

    candidate_idx_np = build_bipartite_candidate_indices_tfidf(
        B_s=B_s if candidate_source in ["structure", "both"] else None,
        B_a=B_a if candidate_source in ["attribute", "both"] else None,
        max_candidates=candidate_size,
        max_col_degree=max_col_degree,
        structure_weight=structure_candidate_weight,
        attribute_weight=attribute_candidate_weight,
    )

    if candidate_idx_np.shape != (B_s.shape[0], int(candidate_size)):
        raise ValueError(
            f"candidate_idx shape mismatch: {candidate_idx_np.shape} "
            f"!= {(B_s.shape[0], int(candidate_size))}"
        )
    if not np.any(candidate_idx_np == -1):
        print("[Info] candidate_idx has no -1 padding; all rows reached candidate_size.")
    self_hits = np.where(candidate_idx_np == np.arange(B_s.shape[0])[:, None])[0]
    if self_hits.size > 0:
        print(
            f"[Warning] candidate_idx contains {self_hits.size} self entries; "
            "graph builder will mask them."
        )
    candidate_idx = torch.tensor(candidate_idx_np, dtype=torch.long, device=device)

    B_s_sp = scipy_csr_to_torch_sparse(B_s, device=device)
    B_a_sp = scipy_csr_to_torch_sparse(B_a, device=device)
    A_uv = B_s_sp
    X_u = scipy_csr_to_torch_sparse(B_a, device=device)
    print(f"number of nodes in the U set: {A_uv.size(0)}")
    print(f"U feature shape: {tuple(X_u.shape)}")
    print(f"B_s sparse COO shape={tuple(B_s_sp.shape)}, nnz={B_s_sp._nnz()}")
    print(f"B_a sparse COO shape={tuple(B_a_sp.shape)}, nnz={B_a_sp._nnz()}")
    print(f"B_s nnz={B_s_sp._nnz()}, B_a nnz={B_a_sp._nnz()}")
    print("Direct propagation cost proxy: (B_s nnz + B_a nnz) * hidden_dim_e")
    print("transition = direct_two_step_propagation")

    deg_u_s = torch.sparse.sum(B_s_sp, dim=1).to_dense()
    deg_x_s = torch.sparse.sum(B_s_sp, dim=0).to_dense()
    deg_u_a = torch.sparse.sum(B_a_sp, dim=1).to_dense()
    deg_x_a = torch.sparse.sum(B_a_sp, dim=0).to_dense()

    X_hat_rec = build_raw_feature_svd_target(
        X_csr=B_a,
        target_dim=hidden_dim_e,
        device=device,
    )
    print(f"Z reconstruction SVD target shape: {tuple(X_hat_rec.shape)}")

    modelS = DualPPREmbeddingNet(
        in_dim_u=X_u.size(1),
        hidden_dim=hidden_dim_e,
        out_dim=hidden_dim_e,
        ppr_restart=ppr_restart,
        ppr_steps=ppr_steps,
        dropout=0.1,
        topk_graph=topk_graph,
        candidate_chunk_size=candidate_chunk_size,
    ).to(device)
    modelC = SpectralClusteringGNN(
        in_dim=hidden_dim_e,
        hidden_dim=hidden_dim_c,
        K=num_clusters,
        num_mp=num_mp,
        temp=temp,
    ).to(device)

    optimizer = torch.optim.Adam(list(modelS.parameters()) + list(modelC.parameters()), lr=lr)

    for epoch in range(epochs):
        modelS.train()
        modelC.train()
        optimizer.zero_grad()

        A_learn_sp, Z, Z_fuse,Z_s, Z_a = modelS(
            X_u,
            B_s_sp,
            B_a_sp,
            deg_u_s,
            deg_x_s,
            deg_u_a,
            deg_x_a,
            candidate_idx,
            beta=beta,
        )
        S_tilde, _ = normalize_adjacency_for_message_passing(A_learn_sp)
        C = modelC(Z, S_tilde)
        if Z_s.shape != (X_u.size(0), hidden_dim_e):
            raise ValueError(f"Z_s shape mismatch: {tuple(Z_s.shape)}")
        if Z_a.shape != (X_u.size(0), hidden_dim_e):
            raise ValueError(f"Z_a shape mismatch: {tuple(Z_a.shape)}")
        if Z.shape != (X_u.size(0), hidden_dim_e):
            raise ValueError(f"Z shape mismatch: {tuple(Z.shape)}")
        if X_hat_rec.shape != Z.shape:
            raise ValueError(
                f"X_hat_rec shape mismatch: {tuple(X_hat_rec.shape)} "
                f"vs {tuple(Z.shape)}"
            )
        if not A_learn_sp.is_sparse:
            raise ValueError("A_learn_sp must be sparse.")
        if A_learn_sp._nnz() > X_u.size(0) * max(1, topk_graph) * 4:
            raise ValueError(
                f"A_learn_sp nnz {A_learn_sp._nnz()} unexpectedly high for candidate top-k."
            )
        if not S_tilde.is_sparse:
            raise ValueError("S_tilde must be sparse.")
        if C.shape != (X_u.size(0), num_clusters):
            raise ValueError(f"C shape mismatch: {tuple(C.shape)}")

        loss, logs = total_loss(
            A_learn_sp,
            C=C,
            num_clusters=num_clusters,
            lambda_ortho=lambda_ortho,
            lambda_cut=lambda_cut,
            Z_rec=Z_fuse,
            X_hat_rec=X_hat_rec,
            lambda_rec=lambda_rec,
        )
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite loss at epoch {epoch}: {logs}")

        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(
                f"[{epoch}] Loss={loss.item():.4f} | "
                f"Ortho={logs['ortho']:.4f} | Cut={logs['cut']:.4f} | "
                f"ZRec={logs['rec']:.4f}"
            )

    runtime_seconds = time.time() - start_time
    return (
        modelS,
        modelC,
        X_u,
        B_s_sp,
        B_a_sp,
        deg_u_s,
        deg_x_s,
        deg_u_a,
        deg_x_a,
        A_uv,
        u_map,
        candidate_idx,
        runtime_seconds,
    )


DEFAULT_ARGS = {
    "dataset": None,
    "data_root": "./datasets",
    "num_clusters": None,
    "hidden_dim_e": 512,
    "hidden_dim_c": 128,
    "num_mp": 1,
    "temp": 1.0,
    "topk_graph": 300,
    "candidate_size": 1024,
    "max_col_degree": 200,
    "candidate_chunk_size": 1024,
    "candidate_source": "both",
    "structure_candidate_weight": 1.0,
    "attribute_candidate_weight": 1.0,
    "candidate_score_mode": "tfidf",
    "col_truncation_mode": "degree_aware",
    "ppr_restart": 0.2,
    "ppr_steps": 10,
    "beta": 0.5,
    "lr": 1e-3,
    "epochs": 200,
    "device": None,
    "lambda_ortho": 5.0,
    "lambda_cut": 1.0,
    "lambda_rec": 1e-3,
    "save_root": "./outputs",
    "run_id": 1,
    "seed": 42,
}


def canonical_dataset_name(name):
    if name is None:
        return None
    lookup = {dataset.casefold(): dataset for dataset in SUPPORTED_DATASETS}
    key = str(name).strip().casefold()
    if key not in lookup:
        allowed = ", ".join(SUPPORTED_DATASETS)
        raise ValueError(
            f"Unsupported dataset '{name}'. Supported datasets: {allowed}"
        )
    return lookup[key]


def load_yaml_config(config_path):
    if config_path is None:
        return {}
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path.name}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("Configuration file must contain a YAML mapping.")

    unknown = sorted(set(data) - set(DEFAULT_ARGS))
    if unknown:
        raise ValueError(f"Unknown configuration key(s): {', '.join(unknown)}")
    if "dataset" in data:
        data = dict(data)
        data["dataset"] = canonical_dataset_name(data["dataset"])
    return data


def add_arg(parser, *flags, **kwargs):
    parser.add_argument(*flags, **kwargs)


def build_parser(defaults):
    parser = argparse.ArgumentParser(
        description="HABiC training for attributed bipartite graph clustering"
    )
    add_arg(parser, "--config", type=str, default=None)
    add_arg(parser, "--dataset", type=str, default=defaults["dataset"])
    add_arg(parser, "--data-root", "--data_root", dest="data_root",
            type=str, default=defaults["data_root"])
    add_arg(parser, "--num-clusters", "--num_clusters", dest="num_clusters",
            type=int, default=defaults["num_clusters"])
    add_arg(parser, "--hidden-dim-e", "--hidden_dim_e", dest="hidden_dim_e",
            type=int, default=defaults["hidden_dim_e"])
    add_arg(parser, "--hidden-dim-c", "--hidden_dim_c", dest="hidden_dim_c",
            type=int, default=defaults["hidden_dim_c"])
    add_arg(parser, "--num-mp", "--num_mp", dest="num_mp",
            type=int, default=defaults["num_mp"])
    add_arg(parser, "--temp", type=float, default=defaults["temp"])
    add_arg(parser, "--topk-graph", "--topk_graph", dest="topk_graph",
            type=int, default=defaults["topk_graph"])
    add_arg(parser, "--candidate-size", "--candidate_size",
            dest="candidate_size", type=int,
            default=defaults["candidate_size"])
    add_arg(parser, "--max-col-degree", "--max_col_degree",
            dest="max_col_degree", type=int,
            default=defaults["max_col_degree"])
    add_arg(parser, "--candidate-chunk-size", "--candidate_chunk_size",
            dest="candidate_chunk_size", type=int,
            default=defaults["candidate_chunk_size"])
    add_arg(parser, "--candidate-source", "--candidate_source",
            dest="candidate_source", choices=["structure", "attribute", "both"],
            default=defaults["candidate_source"])
    add_arg(parser, "--structure-candidate-weight",
            "--structure_candidate_weight", dest="structure_candidate_weight",
            type=float, default=defaults["structure_candidate_weight"])
    add_arg(parser, "--attribute-candidate-weight",
            "--attribute_candidate_weight", dest="attribute_candidate_weight",
            type=float, default=defaults["attribute_candidate_weight"])
    add_arg(parser, "--candidate-score-mode", "--candidate_score_mode",
            dest="candidate_score_mode", choices=["tfidf"],
            default=defaults["candidate_score_mode"])
    add_arg(parser, "--col-truncation-mode", "--col_truncation_mode",
            dest="col_truncation_mode", choices=["degree_aware"],
            default=defaults["col_truncation_mode"])
    add_arg(parser, "--ppr-restart", "--ppr_restart", dest="ppr_restart",
            type=float, default=defaults["ppr_restart"])
    add_arg(parser, "--ppr-steps", "--ppr_steps", dest="ppr_steps",
            type=int, default=defaults["ppr_steps"])
    add_arg(parser, "--beta", type=float, default=defaults["beta"])
    add_arg(parser, "--lr", type=float, default=defaults["lr"])
    add_arg(parser, "--epochs", type=int, default=defaults["epochs"])
    add_arg(parser, "--device", type=str, default=defaults["device"])
    add_arg(parser, "--lambda-ortho", "--lambda_ortho",
            dest="lambda_ortho", type=float,
            default=defaults["lambda_ortho"])
    add_arg(parser, "--lambda-cut", "--lambda_cut", dest="lambda_cut",
            type=float, default=defaults["lambda_cut"])
    add_arg(parser, "--lambda-rec", "--lambda_rec", dest="lambda_rec",
            type=float, default=defaults["lambda_rec"])
    add_arg(parser, "--save-root", "--save_root", dest="save_root",
            type=str, default=defaults["save_root"])
    add_arg(parser, "--run-id", "--run_id", dest="run_id",
            type=int, default=defaults["run_id"])
    add_arg(parser, "--seed", type=int, default=defaults["seed"])
    return parser

def parse_args():
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=str, default=None)
    config_args, _ = bootstrap.parse_known_args()
    config = load_yaml_config(config_args.config)
    defaults = dict(DEFAULT_ARGS)
    defaults.update(config)
    parser = build_parser(defaults)
    args = parser.parse_args()
    args.dataset = canonical_dataset_name(args.dataset)
    if args.dataset is None:
        raise ValueError("Dataset must be specified by --dataset or the YAML configuration.")
    return args


def display_path(path_value):
    if path_value is None:
        return None
    path = Path(path_value)
    if path.is_absolute():
        return f"<external>/{path.name}"
    return str(path)


def print_effective_config(args, device, num_clusters):
    config = {
        key: getattr(args, key)
        for key in DEFAULT_ARGS
        if key not in {"data_root", "save_root", "device"}
    }
    config["data_root"] = display_path(args.data_root)
    config["save_root"] = display_path(args.save_root)
    config["device"] = str(device)
    config["num_clusters"] = num_clusters
    print("Effective configuration:")
    print(json.dumps(config, indent=2, sort_keys=True))


def clamp_beta(args):
    beta = min(max(float(args.beta), 0.0), 1.0)
    args.beta = beta
    args.structure_candidate_weight = 1.0 - beta
    args.attribute_candidate_weight = beta
    return args


def resolve_dataset_dir(data_root, dataset):
    root = Path(data_root)
    exact = root / dataset
    if exact.exists():
        return exact
    target = dataset.casefold()
    if root.exists():
        for child in root.iterdir():
            if child.is_dir() and child.name.casefold() == target:
                return child
    raise FileNotFoundError(
        f"Dataset directory for '{dataset}' was not found under the configured data root."
    )


def build_dataset_paths(args):
    dataset_dir = resolve_dataset_dir(args.data_root, args.dataset)
    attr_npz = dataset_dir / "Attribute_U.npz"
    attr_txt = dataset_dir / "Attribute_U.txt"
    attr_path = attr_npz if attr_npz.exists() else attr_txt
    edge_path = dataset_dir / "Edge.txt"
    label_path = dataset_dir / "Label_U.txt"
    if not attr_path.exists():
        raise FileNotFoundError(
            f"Cannot find Attribute_U.npz or Attribute_U.txt for dataset '{args.dataset}'."
        )
    if not edge_path.exists():
        raise FileNotFoundError(f"Cannot find Edge.txt for dataset '{args.dataset}'.")
    if not label_path.exists():
        raise FileNotFoundError(f"Cannot find Label_U.txt for dataset '{args.dataset}'.")
    return {
        "dataset_dir": str(dataset_dir),
        "attr_path": str(attr_path),
        "edge_path": str(edge_path),
        "label_path": str(label_path),
    }


def load_labels(label_path, u_id_map: dict = None):
    labels = {}
    with open(label_path, "r", encoding="utf-8") as f:
        for row_idx, line in enumerate(f):
            if not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) == 1:
                labels[row_idx] = int(parts[0])
            elif len(parts) >= 2:
                labels[int(parts[0])] = int(parts[1])
            else:
                continue

    if u_id_map is None:
        return np.array([labels[k] for k in sorted(labels)], dtype=np.int64)

    missing = [raw_id for raw_id in u_id_map if raw_id not in labels]
    if missing:
        raise ValueError(f"Label file is missing {len(missing)} U ids, e.g. {missing[:5]}")

    ordered = np.empty(len(u_id_map), dtype=np.int64)
    for raw_id, mapped_id in u_id_map.items():
        ordered[mapped_id] = labels[raw_id]
    return ordered


def infer_num_clusters(label_path):
    labels = load_labels(label_path)
    return int(len(np.unique(labels)))


def prepare_save_dir(save_root, dataset):
    if save_root is None:
        save_root = Path(__file__).resolve().parent / "final_opt_results"
    save_dir = Path(save_root) / dataset
    save_dir.mkdir(parents=True, exist_ok=True)
    return str(save_dir)


if __name__ == "__main__":
    args = parse_args()
    args = clamp_beta(args)

    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        print("[Warning] CUDA requested but unavailable; falling back to CPU.")
        device = "cpu"

    paths = build_dataset_paths(args)
    effective_save_root = (
        Path(args.save_root)
        if args.save_root
        else Path(__file__).resolve().parent / "final_opt_results"
    )
    save_dir = prepare_save_dir(effective_save_root, args.dataset)

    attr_path = paths["attr_path"]
    edge_path = paths["edge_path"]
    path_true = paths["label_path"]

    num_clusters = args.num_clusters
    if num_clusters is None:
        num_clusters = infer_num_clusters(path_true)
        print(f"[Info] inferred num_clusters from Label_U.txt: {num_clusters}")

    print("=" * 60)
    print("Method: HABiC")
    print(
        f"Dataset files: {args.dataset}/Attribute_U.*, "
        f"{args.dataset}/Edge.txt, {args.dataset}/Label_U.txt"
    )
    print_effective_config(args, device, num_clusters)
    print("transition: direct_two_step_propagation")
    print("graph_construction: candidate_topk")
    print("=" * 60)

    main_start_time = time.time()
    (
        modelS,
        modelC,
        X_u,
        B_s_sp,
        B_a_sp,
        deg_u_s,
        deg_x_s,
        deg_u_a,
        deg_x_a,
        A_uv,
        u_map,
        candidate_idx,
        train_runtime_seconds,
    ) = train(
        attr_path=attr_path,
        edge_path=edge_path,
        num_clusters=num_clusters,
        hidden_dim_e=args.hidden_dim_e,
        hidden_dim_c=args.hidden_dim_c,
        num_mp=args.num_mp,
        temp=args.temp,
        topk_graph=args.topk_graph,
        ppr_restart=args.ppr_restart,
        ppr_steps=args.ppr_steps,
        beta=args.beta,
        lr=args.lr,
        epochs=args.epochs,
        device=device,
        lambda_ortho=args.lambda_ortho,
        lambda_cut=args.lambda_cut,
        lambda_rec=args.lambda_rec,
        candidate_size=args.candidate_size,
        max_col_degree=args.max_col_degree,
        candidate_chunk_size=args.candidate_chunk_size,
        candidate_source=args.candidate_source,
        structure_candidate_weight=args.structure_candidate_weight,
        attribute_candidate_weight=args.attribute_candidate_weight,
        candidate_score_mode=args.candidate_score_mode,
        col_truncation_mode=args.col_truncation_mode,
    )

    modelS.eval()
    modelC.eval()
    with torch.no_grad():
        A_learn_sp, Z, Z_fuse, Z_s, Z_a = modelS(
            X_u,
            B_s_sp,
            B_a_sp,
            deg_u_s,
            deg_x_s,
            deg_u_a,
            deg_x_a,
            candidate_idx,
            beta=args.beta,
        )
        S_tilde, _ = normalize_adjacency_for_message_passing(A_learn_sp)
        C = modelC(Z, S_tilde)
        labels = torch.argmax(C, dim=1).cpu().numpy()
    runtime_seconds = time.time() - main_start_time

    print("Clustering labels:")
    print(labels)

    run_id = args.run_id
    path_pred = Path(save_dir) / f"{args.dataset}_labels_run{run_id}.txt"
    save_labels(labels, path_pred)
    label_dir = effective_save_root / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    save_labels(labels, str(label_dir / f"{args.dataset}_labels_run{run_id}.txt"))

    labels_true = load_labels(path_true, u_map)
    labels_pred = load_labels(path_pred)
    if labels_true.shape[0] != X_u.size(0):
        raise ValueError(f"True labels count {labels_true.shape[0]} != num_U {X_u.size(0)}")
    if labels_pred.shape[0] != X_u.size(0):
        raise ValueError(f"Pred labels count {labels_pred.shape[0]} != num_U {X_u.size(0)}")

    labels_aligned, mapping = hungarian_match(labels_true, labels_pred)
    print("mapping:", mapping)

    acc = np.mean(labels_aligned == labels_true)
    purity_num = purity(labels_true, labels_pred)
    nmi_num = NMI(labels_true, labels_pred)
    ari_num = ARI(labels_true, labels_pred)
    f1_macro = f1_score(labels_true, labels_aligned, average="macro")
    f1_micro = f1_score(labels_true, labels_aligned, average="micro")

    print(f"ACC: {acc:.4f}", end=" | ")
    print(f"Purity: {purity_num:.4f}", end=" | ")
    print(f"NMI: {nmi_num:.4f}", end=" | ")
    print(f"ARI: {ari_num:.4f}", end=" | ")
    print(f"F1-macro: {f1_macro:.4f}", end=" | ")
    print(f"F1-micro: {f1_micro:.4f}")

    result = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": "DirectPZ dual-channel PPR embedding + BGNcut clustering",
        "run": f"run_{run_id}",
        "dataset": args.dataset,
        "hidden_dim_e": args.hidden_dim_e,
        "hidden_dim_c": args.hidden_dim_c,
        "num_mp": args.num_mp,
        "temp": args.temp,
        "k": num_clusters,
        "topk_graph": args.topk_graph,
        "beta": args.beta,
        "ahpp_beta": args.beta,
        "transition": "direct_two_step_propagation",
        "explicit_u_u_transition": False,
        "graph_construction": "candidate_topk",
        "full_ZZT": False,
        "candidate_size": args.candidate_size,
        "max_col_degree": args.max_col_degree,
        "candidate_source": args.candidate_source,
        "candidate_source_name": (
            "structure + attribute"
            if args.candidate_source == "both"
            else args.candidate_source
        ),
        "candidate_chunk_size": args.candidate_chunk_size,
        "candidate_score_mode": args.candidate_score_mode,
        "col_truncation_mode": args.col_truncation_mode,
        "structure_candidate_weight": args.structure_candidate_weight,
        "attribute_candidate_weight": args.attribute_candidate_weight,
        "random_candidate_sampling": False,
        "candidate_formula": "(1-beta)*score_s + beta*score_a",
        "column_priority": "B_jx / d_j",
        "A_learn_nnz": int(A_learn_sp._nnz()),
        "candidate_graph_cost_proxy": (
            int(X_u.size(0))
            * int(args.candidate_size)
            * int(args.hidden_dim_e)
        ),
        "B_s_nnz": int(B_s_sp._nnz()),
        "B_a_nnz": int(B_a_sp._nnz()),
        "direct_cost_proxy": int(B_s_sp._nnz() + B_a_sp._nnz()) * int(args.hidden_dim_e),
        "ppr_restart": args.ppr_restart,
        "ppr_steps": args.ppr_steps,
        "lr": args.lr,
        "epochs": args.epochs,
        "lambda_ortho": args.lambda_ortho,
        "lambda_cut": args.lambda_cut,
        "lambda_rec": args.lambda_rec,
        "feature_rec_target": "PPR_Z",
        "ACC": round(float(acc), 4),
        "Purity": round(float(purity_num), 4),
        "NMI": round(float(nmi_num), 4),
        "ARI": round(float(ari_num), 4),
        "F1_macro": round(float(f1_macro), 4),
        "F1_micro": round(float(f1_micro), 4),
        "runtime_seconds": round(float(runtime_seconds), 4),
        "train_runtime_seconds": round(float(train_runtime_seconds), 4),
        "status": "success",
        "error_message": "",
        "seed": seed,
    }

    metrics_dir = effective_save_root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / f"{args.dataset}_metrics_run{run_id}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=True)
