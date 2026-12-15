"""
Purity Score — measures semantic cluster agreement between two model responses
relative to a reference (GT) anchor in a shared embedding space.

Formula:
    Delta_i = ||v1_i - v2_i||^2
    S_i     = max(||g_i - v1_i||^2, ||g_i - v2_i||^2) + eps
    p_i     = 1 / (1 + Delta_i / S_i)
    Purity  = mean(p_i)

Purity = 0.710 means 71% of data points share a cluster assignment with
the GT reference. No evaluated model in this study exceeded 0.730.
"""

import numpy as np
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer


def compute_purity(
    responses_m1: list[str],
    responses_m2: list[str],
    references: list[str],
    n_clusters: int = 10,
    model_name: str = "all-MiniLM-L6-v2",
    eps: float = 1e-8,
) -> dict:
    """
    Compute pairwise Purity between two model response lists.

    Args:
        responses_m1:  Responses from model 1 (one per prompt).
        responses_m2:  Responses from model 2 (one per prompt).
        references:    Ground-truth / reference responses (same length).
        n_clusters:    Number of KMeans clusters (hyperparameter; keep fixed
                       across models for comparable absolute values).
        model_name:    Sentence-BERT model for embedding.
        eps:           Small constant to avoid division by zero.

    Returns:
        dict with 'purity' (float), 'per_prompt' (list[float]),
        and 'n_clusters' (int).
    """
    encoder = SentenceTransformer(model_name)

    all_texts = responses_m1 + responses_m2 + references
    all_embs = encoder.encode(all_texts, batch_size=64, show_progress_bar=False)

    n = len(references)
    embs_m1  = all_embs[:n]
    embs_m2  = all_embs[n:2*n]
    embs_ref = all_embs[2*n:]

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    kmeans.fit(embs_ref)
    centroids = kmeans.cluster_centers_  # (K, d)

    def nearest_centroid(emb):
        dists = np.linalg.norm(centroids - emb, axis=1) ** 2
        return centroids[np.argmin(dists)]

    scores = []
    for e1, e2, eg in zip(embs_m1, embs_m2, embs_ref):
        v1 = nearest_centroid(e1)
        v2 = nearest_centroid(e2)
        g  = nearest_centroid(eg)

        delta = np.sum((v1 - v2) ** 2)
        s     = max(np.sum((g - v1) ** 2), np.sum((g - v2) ** 2)) + eps
        p_i   = 1.0 / (1.0 + delta / s)
        scores.append(p_i)

    return {
        "purity": float(np.mean(scores)),
        "per_prompt": scores,
        "n_clusters": n_clusters,
    }
