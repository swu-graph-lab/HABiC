from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F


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
            f"candidate_idx shape mismatch: expected [{n}, M], "
            f"got {tuple(candidate_idx.shape)}"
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
        matrices.append((
            "structure",
            B_s.tocsr().astype(np.float64),
            float(structure_weight),
        ))
    if B_a is not None:
        matrices.append((
            "attribute",
            B_a.tocsr().astype(np.float64),
            float(attribute_weight),
        ))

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
