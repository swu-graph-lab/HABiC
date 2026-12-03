import argparse
import json
import math
import os
import random
import time
from collections import Counter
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
SUPPORTED_DATASETS = ("CiteSeer", "Cora", "Flickr", "BlogCatalog", "CLASSIC4", "REVIEWS")

from eval import (
    ARI,
    NMI,
    hungarian_match,
    plot_S_block,
    plot_pred_vs_true_2d,
    purity,
    save_labels,
    save_results_to_excel,
)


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
    cache_path: str = None,
):
    if cache_path is not None and os.path.exists(cache_path):
        X_hat_np = np.load(cache_path)
    else:
        X_csr = X_csr.tocsr().astype(np.float32)
        d_eff = min(int(target_dim), min(X_csr.shape) - 1)

        if d_eff <= 0:
            raise ValueError(
                f"Cannot build SVD target with target_dim={target_dim} "
                f"and X shape={X_csr.shape}"
            )

        svd = TruncatedSVD(n_components=d_eff, random_state=42)
        X_hat_np = svd.fit_transform(X_csr)

        if cache_path is not None:
            cache_dir = os.path.dirname(cache_path)
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
            np.save(cache_path, X_hat_np)

    X_hat = torch.tensor(X_hat_np, dtype=torch.float32, device=device)
    if X_hat.size(1) > target_dim:
        raise ValueError(
            f"Cached SVD target dimension {X_hat.size(1)} exceeds target_dim={target_dim}: "
            f"{cache_path}"
        )
    if X_hat.size(1) < target_dim:
        pad = torch.zeros(X_hat.size(0), target_dim - X_hat.size(1), device=device)
        X_hat = torch.cat([X_hat, pad], dim=1)
    return X_hat


def sparse_topk_graph_from_embedding(Z: torch.Tensor, k: int, chunk_size: int = 2048):
    raise RuntimeError(
        "Full ZZT top-k graph construction is disabled in the candidateTopK version. "
        "Use candidate_topk_graph_from_embedding instead."
    )


def candidate_topk_graph_from_embedding(
    Z: torch.Tensor,
    candidate_idx: torch.Tensor,
    k: int,
    chunk_size: int = 1024,
    eps: float = 1e-12,
):
    """
    Build sparse A_learn by computing similarities only within candidate sets.

    Z: [n, d] dense embedding
    candidate_idx: [n, M] long tensor. Invalid positions are -1.
    k: top-k neighbors retained per node
    """
    if candidate_idx.dtype != torch.long:
        raise ValueError("candidate_idx must be a torch.long tensor.")

    Z = F.normalize(Z, p=2, dim=1)
    n = Z.size(0)
    if candidate_idx.dim() != 2 or candidate_idx.size(0) != n:
        raise ValueError(
            f"candidate_idx shape mismatch: expected [{n}, M], got {tuple(candidate_idx.shape)}"
        )

    M = candidate_idx.size(1)
    k_eff = min(max(int(k), 1), M)
    if M == 0 or k_eff <= 0:
        idx = torch.empty((2, 0), dtype=torch.long, device=Z.device)
        vals = torch.empty((0,), dtype=Z.dtype, device=Z.device)
        return torch.sparse_coo_tensor(idx, vals, (n, n), device=Z.device).coalesce()

    rows_parts = []
    cols_parts = []
    vals_parts = []
    chunk_size = max(1, int(chunk_size))

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        cand = candidate_idx[start:end]
        rows_base = torch.arange(start, end, device=Z.device).view(-1, 1)
        valid = (cand >= 0) & (cand != rows_base)
        safe_idx = cand.clamp_min(0)

        Zi = Z[start:end].unsqueeze(1)
        Zj = Z[safe_idx]
        sim = torch.relu((Zi * Zj).sum(dim=-1))
        sim = sim.masked_fill(~valid, 0.0)

        vals, pos = torch.topk(sim, k=k_eff, dim=1)
        cols = safe_idx.gather(1, pos)
        rows = rows_base.expand(-1, k_eff)

        mask = vals > eps
        if mask.any():
            rows_parts.append(rows[mask])
            cols_parts.append(cols[mask])
            vals_parts.append(vals[mask])

    if not vals_parts:
        idx = torch.empty((2, 0), dtype=torch.long, device=Z.device)
        vals = torch.empty((0,), dtype=Z.dtype, device=Z.device)
        return torch.sparse_coo_tensor(idx, vals, (n, n), device=Z.device).coalesce()

    rows = torch.cat(rows_parts)
    cols = torch.cat(cols_parts)
    vals = torch.cat(vals_parts)
    idx = torch.stack([rows, cols], dim=0)
    A = torch.sparse_coo_tensor(idx, vals, (n, n), device=Z.device).coalesce()
    A = ((A + A.transpose(0, 1)) * 0.5).coalesce()
    if not A.is_sparse:
        raise ValueError("A_learn_sp must be sparse.")
    return A


def _format_cache_float(value: float) -> str:
    return f"{float(value):g}".replace("-", "m").replace("+", "")


def _degree_aware_column_neighbors(
    B: sp.csr_matrix,
    max_col_degree: int,
    row_degree: np.ndarray,
    eps: float = 1e-12,
):
    """
    For each column x, return at most max_col_degree U-neighbors.
    No random sampling is used.

    priority(u, x) = B[u, x] / (deg_u + eps)
    """
    B_csc = B.tocsc()
    col_neighbors = []
    col_values = []
    max_col_degree = max(1, int(max_col_degree))

    for col in range(B_csc.shape[1]):
        start, end = B_csc.indptr[col], B_csc.indptr[col + 1]
        neigh = B_csc.indices[start:end].astype(np.int64)
        vals = B_csc.data[start:end].astype(np.float64)

        if neigh.size > max_col_degree:
            priority = vals / (row_degree[neigh] + eps)
            order = np.lexsort((neigh, -priority))
            keep = order[:max_col_degree]
            neigh = neigh[keep]
            vals = vals[keep]

        col_neighbors.append(neigh)
        col_values.append(vals)

    return col_neighbors, col_values


def build_bipartite_candidate_indices_tfidf(
    B_s: sp.csr_matrix = None,
    B_a: sp.csr_matrix = None,
    max_candidates: int = 1024,
    max_col_degree: int = 200,
    structure_weight: float = 1.0,
    attribute_weight: float = 1.0,
    eps: float = 1e-12,
):
    """
    Build candidate U-node sets using TF-IDF-like weighted co-occurrence.

    score(i,j) = lambda_s * score_s(i,j) + lambda_a * score_a(i,j)

    score_c(i,j) += B[i,x] * B[j,x] / (deg_x * sqrt(deg_i * deg_j))

    High-frequency columns are truncated deterministically by:
        priority(u_j, x) = B[j,x] / deg_j

    No random sampling.
    No full U-U matrix materialization.
    Invalid positions are -1.
    """
    if B_s is None and B_a is None:
        raise ValueError("At least one of B_s or B_a must be provided.")

    matrices = []
    if B_s is not None:
        matrices.append(("structure", B_s.tocsr().astype(np.float64), float(structure_weight)))
    if B_a is not None:
        matrices.append(("attribute", B_a.tocsr().astype(np.float64), float(attribute_weight)))

    n = matrices[0][1].shape[0]
    for name, B, _ in matrices:
        if B.shape[0] != n:
            raise ValueError(f"{name} row count {B.shape[0]} != expected num_U {n}")

    max_candidates = max(1, int(max_candidates))
    scores = [Counter() for _ in range(n)]

    for _, B, channel_weight in matrices:
        B = B.tocsr()
        row_degree = np.asarray(B.sum(axis=1)).ravel().astype(np.float64)
        col_degree = np.asarray(B.sum(axis=0)).ravel().astype(np.float64)
        row_degree = np.maximum(row_degree, eps)
        col_degree = np.maximum(col_degree, eps)
        col_neighbors, col_values = _degree_aware_column_neighbors(
            B=B,
            max_col_degree=max_col_degree,
            row_degree=row_degree,
            eps=eps,
        )

        for i in range(n):
            row_start, row_end = B.indptr[i], B.indptr[i + 1]
            cols_i = B.indices[row_start:row_end]
            vals_i = B.data[row_start:row_end]
            if cols_i.size == 0:
                continue

            score_i = scores[i]
            inv_sqrt_di = 1.0 / np.sqrt(row_degree[i] + eps)
            for x, b_ix in zip(cols_i, vals_i):
                x = int(x)
                neigh = col_neighbors[x]
                neigh_vals = col_values[x]
                if neigh.size == 0:
                    continue

                base = channel_weight * float(b_ix) * inv_sqrt_di / (col_degree[x] + eps)
                for j, b_jx in zip(neigh, neigh_vals):
                    j = int(j)
                    if j == i:
                        continue
                    contrib = base * float(b_jx) / np.sqrt(row_degree[j] + eps)
                    if contrib > 0:
                        score_i[j] += contrib

    candidate_idx = np.full((n, max_candidates), -1, dtype=np.int64)
    for i, score_i in enumerate(scores):
        if not score_i:
            continue
        ranked = sorted(score_i.items(), key=lambda item: (-item[1], item[0]))
        keep = [j for j, _ in ranked[:max_candidates]]
        candidate_idx[i, : len(keep)] = np.asarray(keep, dtype=np.int64)

    return candidate_idx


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


class _SparseKyFanLoss(torch.autograd.Function):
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
            return _SparseKyFanLoss.apply(S.indices(), S.values(), n, k, 1e-3)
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
    svd_cache_path=None,
    candidate_size=1024,
    max_col_degree=200,
    candidate_chunk_size=1024,
    candidate_source="both",
    candidate_cache=False,
    candidate_cache_dir=None,
    dataset_name=None,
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

    candidate_idx_np = None
    cache_path = None
    if candidate_cache:
        if candidate_cache_dir is None:
            candidate_cache_dir = Path(__file__).resolve().parent / "final_opt_results" / "candidate_cache"
        candidate_cache_dir = Path(candidate_cache_dir)
        candidate_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_dataset = dataset_name or Path(edge_path).parent.name
        sw = _format_cache_float(structure_candidate_weight)
        aw = _format_cache_float(attribute_candidate_weight)
        cache_path = candidate_cache_dir / (
            f"{cache_dataset}_M{candidate_size}_col{max_col_degree}_"
            f"{candidate_source}_tfidf_sw{sw}_aw{aw}_degreeaware.npy"
        )
        if cache_path.exists():
            candidate_idx_np = np.load(cache_path)
            print(f"[Info] loaded candidate cache: {cache_path}")

    if candidate_idx_np is None:
        candidate_idx_np = build_bipartite_candidate_indices_tfidf(
            B_s=B_s if candidate_source in ["structure", "both"] else None,
            B_a=B_a if candidate_source in ["attribute", "both"] else None,
            max_candidates=candidate_size,
            max_col_degree=max_col_degree,
            structure_weight=structure_candidate_weight,
            attribute_weight=attribute_candidate_weight,
        )
        if cache_path is not None:
            np.save(cache_path, candidate_idx_np)
            print(f"[Info] saved candidate cache: {cache_path}")

    if candidate_idx_np.shape != (B_s.shape[0], int(candidate_size)):
        raise ValueError(
            f"candidate_idx shape mismatch: {candidate_idx_np.shape} != {(B_s.shape[0], int(candidate_size))}"
        )
    if not np.any(candidate_idx_np == -1):
        print("[Info] candidate_idx has no -1 padding; all rows reached candidate_size.")
    self_hits = np.where(candidate_idx_np == np.arange(B_s.shape[0])[:, None])[0]
    if self_hits.size > 0:
        print(f"[Warning] candidate_idx contains {self_hits.size} self entries; graph builder will mask them.")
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
        cache_path=svd_cache_path,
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
            raise ValueError(f"X_hat_rec shape mismatch: {tuple(X_hat_rec.shape)} vs {tuple(Z.shape)}")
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
    "candidate_cache": False,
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
    "use_svd_cache": False,
    "save_root": "./outputs",
    "run_id": 1,
    "seed": 42,
    "save_excel": False,
    "plot": False,
}

CONFIG_ALIASES = {}


def canonical_dataset_name(name):
    if name is None:
        return None
    lookup = {dataset.casefold(): dataset for dataset in SUPPORTED_DATASETS}
    key = str(name).strip().casefold()
    if key not in lookup:
        allowed = ", ".join(SUPPORTED_DATASETS)
        raise ValueError(f"Unsupported dataset '{name}'. Supported datasets: {allowed}")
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
    accepted = set(DEFAULT_ARGS) | set(CONFIG_ALIASES)
    unknown = sorted(set(data) - accepted)
    if unknown:
        raise ValueError(f"Unknown configuration key(s): {', '.join(unknown)}")
    normalized = {}
    for key, value in data.items():
        mapped = CONFIG_ALIASES.get(key, key)
        if mapped in normalized and normalized[mapped] != value:
            raise ValueError(f"Conflicting values for configuration key '{mapped}'.")
        normalized[mapped] = value
    if "dataset" in normalized:
        normalized["dataset"] = canonical_dataset_name(normalized["dataset"])
    return normalized


def build_parser(defaults):
    parser = argparse.ArgumentParser(description="HABiC training for attributed bipartite graph clustering")
    parser.add_argument("--config", type=str, default=None, help="Path to a YAML configuration file.")
    parser.add_argument("--dataset", type=str, default=defaults["dataset"])
    parser.add_argument("--data-root", "--data_root", dest="data_root", type=str, default=defaults["data_root"])
    parser.add_argument("--num-clusters", "--num_clusters", dest="num_clusters", type=int, default=defaults["num_clusters"])
    parser.add_argument("--hidden-dim-e", "--hidden_dim_e", dest="hidden_dim_e", type=int, default=defaults["hidden_dim_e"])
    parser.add_argument("--hidden-dim-c", "--hidden_dim_c", dest="hidden_dim_c", type=int, default=defaults["hidden_dim_c"])
    parser.add_argument("--num-mp", "--num_mp", dest="num_mp", type=int, default=defaults["num_mp"])
    parser.add_argument("--temp", type=float, default=defaults["temp"])
    parser.add_argument("--topk-graph", "--topk_graph", dest="topk_graph", type=int, default=defaults["topk_graph"])
    parser.add_argument("--candidate-size", "--candidate_size", dest="candidate_size", type=int, default=defaults["candidate_size"])
    parser.add_argument("--max-col-degree", "--max_col_degree", dest="max_col_degree", type=int, default=defaults["max_col_degree"])
    parser.add_argument("--candidate-chunk-size", "--candidate_chunk_size", dest="candidate_chunk_size", type=int, default=defaults["candidate_chunk_size"])
    parser.add_argument("--candidate-source", "--candidate_source", dest="candidate_source", type=str, default=defaults["candidate_source"], choices=["structure", "attribute", "both"])
    parser.add_argument("--candidate-cache", "--candidate_cache", dest="candidate_cache", action="store_true", default=defaults["candidate_cache"])
    parser.add_argument("--no-candidate-cache", dest="candidate_cache", action="store_false")
    parser.add_argument("--structure-candidate-weight", "--structure_candidate_weight", dest="structure_candidate_weight", type=float, default=defaults["structure_candidate_weight"])
    parser.add_argument("--attribute-candidate-weight", "--attribute_candidate_weight", dest="attribute_candidate_weight", type=float, default=defaults["attribute_candidate_weight"])
    parser.add_argument("--candidate-score-mode", "--candidate_score_mode", dest="candidate_score_mode", type=str, default=defaults["candidate_score_mode"], choices=["tfidf"])
    parser.add_argument("--col-truncation-mode", "--col_truncation_mode", dest="col_truncation_mode", type=str, default=defaults["col_truncation_mode"], choices=["degree_aware"])
    parser.add_argument("--ppr-restart", "--ppr_restart", dest="ppr_restart", type=float, default=defaults["ppr_restart"])
    parser.add_argument("--ppr-steps", "--ppr_steps", dest="ppr_steps", type=int, default=defaults["ppr_steps"])
    parser.add_argument("--beta", type=float, default=defaults["beta"], help="Attribute-channel embedding weight in Z=(1-beta)Z_s+betaZ_a.")
    parser.add_argument("--lr", type=float, default=defaults["lr"])
    parser.add_argument("--epochs", type=int, default=defaults["epochs"])
    parser.add_argument("--device", type=str, default=defaults["device"])
    parser.add_argument("--lambda-ortho", "--lambda_ortho", dest="lambda_ortho", type=float, default=defaults["lambda_ortho"])
    parser.add_argument("--lambda-cut", "--lambda_cut", dest="lambda_cut", type=float, default=defaults["lambda_cut"])
    parser.add_argument("--lambda-rec", "--lambda_rec", dest="lambda_rec", type=float, default=defaults["lambda_rec"])
    parser.add_argument("--use-svd-cache", "--use_svd_cache", dest="use_svd_cache", action="store_true", default=defaults["use_svd_cache"])
    parser.add_argument("--no-use-svd-cache", dest="use_svd_cache", action="store_false")
    parser.add_argument("--save-root", "--save_root", dest="save_root", type=str, default=defaults["save_root"])
    parser.add_argument("--run-id", "--run_id", dest="run_id", type=int, default=defaults["run_id"])
    parser.add_argument("--seed", type=int, default=defaults["seed"])
    parser.add_argument("--save-excel", "--save_excel", dest="save_excel", action="store_true", default=defaults["save_excel"])
    parser.add_argument("--no-save-excel", dest="save_excel", action="store_false")
    parser.add_argument("--plot", action="store_true", default=defaults["plot"])
    parser.add_argument("--no-plot", dest="plot", action="store_false")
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
    config = {key: getattr(args, key) for key in DEFAULT_ARGS if key not in {"data_root", "save_root", "device"}}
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
    raise FileNotFoundError(f"Dataset directory for '{dataset}' was not found under the configured data root.")


def build_dataset_paths(args):
    dataset_dir = resolve_dataset_dir(args.data_root, args.dataset)
    attr_npz = dataset_dir / "Attribute_U.npz"
    attr_txt = dataset_dir / "Attribute_U.txt"
    attr_path = attr_npz if attr_npz.exists() else attr_txt
    edge_path = dataset_dir / "Edge.txt"
    label_path = dataset_dir / "Label_U.txt"
    if not attr_path.exists():
        raise FileNotFoundError(f"Cannot find Attribute_U.npz or Attribute_U.txt for dataset '{args.dataset}'.")
    if not edge_path.exists():
        raise FileNotFoundError(f"Cannot find Edge.txt for dataset '{args.dataset}'.")
    if not label_path.exists():
        raise FileNotFoundError(f"Cannot find Label_U.txt for dataset '{args.dataset}'.")
    return {"dataset_dir": str(dataset_dir), "attr_path": str(attr_path), "edge_path": str(edge_path), "label_path": str(label_path)}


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
    print(f"Dataset files: {args.dataset}/Attribute_U.*, {args.dataset}/Edge.txt, {args.dataset}/Label_U.txt")
    print_effective_config(args, device, num_clusters)
    print("transition: direct_two_step_propagation")
    print("graph_construction: candidate_topk")
    print("=" * 60)

    svd_cache_path = None
    if args.use_svd_cache:
        svd_dir = effective_save_root / "svd_cache"
        svd_dir.mkdir(parents=True, exist_ok=True)
        svd_cache_path = str(
            svd_dir / f"{args.dataset}_rawX_zsvd_dim{args.hidden_dim_e}.npy"
        )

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
        svd_cache_path=svd_cache_path,
        candidate_size=args.candidate_size,
        max_col_degree=args.max_col_degree,
        candidate_chunk_size=args.candidate_chunk_size,
        candidate_source=args.candidate_source,
        candidate_cache=args.candidate_cache,
        candidate_cache_dir=effective_save_root / "candidate_cache",
        dataset_name=args.dataset,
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
    path_pred = os.path.join(save_dir, f"{args.dataset}_labels_run{run_id}.txt")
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

    if args.plot:
        plot_S_block(
            A_learn_sp.to_dense(),
            labels,
            save_path=os.path.join(save_dir, f"{args.dataset}_s_block_run{run_id}.png"),
        )

        plot_pred_vs_true_2d(
            C,
            labels_pred=labels_pred,
            labels_true=labels_true,
            method="tsne",
            save_path_pred=os.path.join(save_dir, f"{args.dataset}_pred_tsne_run{run_id}.png"),
            save_path_true=os.path.join(save_dir, f"{args.dataset}_true_tsne_run{run_id}.png"),
        )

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
        "candidate_source_name": "structure + attribute" if args.candidate_source == "both" else args.candidate_source,
        "candidate_chunk_size": args.candidate_chunk_size,
        "candidate_cache": args.candidate_cache,
        "candidate_score_mode": args.candidate_score_mode,
        "col_truncation_mode": args.col_truncation_mode,
        "structure_candidate_weight": args.structure_candidate_weight,
        "attribute_candidate_weight": args.attribute_candidate_weight,
        "random_candidate_sampling": False,
        "candidate_formula": "(1-beta)*score_s + beta*score_a",
        "column_priority": "B_jx / d_j",
        "A_learn_nnz": int(A_learn_sp._nnz()),
        "candidate_graph_cost_proxy": int(X_u.size(0)) * int(args.candidate_size) * int(args.hidden_dim_e),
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
        "use_svd_cache": args.use_svd_cache,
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

    if args.save_excel:
        excel_path = os.path.join(save_dir, f"{args.dataset}_results.xlsx")
        save_results_to_excel(excel_path, result)

    metrics_dir = effective_save_root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / f"{args.dataset}_metrics_run{run_id}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=True)
