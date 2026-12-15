"""
ParaScore (Adapted) — measures how close a model response is to paraphrases
of the reference answer, combining BERTScore F1 and embedding-space proximity.

Formula:
    Q_i       = clip(B_i / (A_i + eps), 0, 1)      # semantic ratio
    C_i       = clip(1 - d_i / (gamma + eps), 0, 1) # proximity score
    ParaScore = lambda * Q_i + (1 - lambda) * C_i

Adaptations from original ParaScore:
  - Lexical diversity replaced with embedding-space cosine distance (more
    robust to synonym substitution).
  - lambda tuned per domain: 0.6 for IMHI mental health (weights semantic
    similarity more heavily than diversity).
  - BERTScore F1 variant used throughout to restore symmetry
    (ParaScore(A,B) != ParaScore(B,A) with P or R; F1 is symmetric).

Thresholds from this study:
  - ParaScore < 0.35  → likely copy-paste / surface-level pattern
  - ParaScore > 0.45  → genuine paraphrase signal
"""

from __future__ import annotations
import numpy as np
from bert_score import score as bert_score
from sentence_transformers import SentenceTransformer


def _bertscore_f1(candidates: list[str], references: list[str]) -> np.ndarray:
    """Return BERTScore F1 for each candidate/reference pair."""
    _, _, f1 = bert_score(candidates, references, lang="en", verbose=False)
    return f1.numpy()


def _cosine_distance(emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
    """Cosine distance (1 - cosine_similarity) for paired embeddings."""
    norm_a = np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-8
    norm_b = np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-8
    sim = np.sum((emb_a / norm_a) * (emb_b / norm_b), axis=1)
    return 1.0 - sim


def compute_parascore(
    model_responses: list[str],
    reference_responses: list[str],
    reference_paraphrases: list[list[str]],
    lam: float = 0.6,
    gamma: float = 0.5,
    encoder_name: str = "all-MiniLM-L6-v2",
    eps: float = 1e-8,
) -> dict:
    """
    Compute ParaScore for a list of model responses.

    Args:
        model_responses:       Model responses, one per prompt.
        reference_responses:   GT/reference responses (same length).
        reference_paraphrases: List of paraphrase lists per prompt.
                               e.g. [["para1a", "para1b"], ["para2a"], ...]
        lam:                   Lambda mixing weight (0.6 for IMHI domain).
        gamma:                 Normalization constant for distance clipping.
        encoder_name:          Sentence-BERT model name.
        gamma:                 Distance normalization constant. Must be < 1.0
                               since cosine distances are in [0,1]; gamma=0.5
                               maps the mid-range distance to C_i=0.5.
        eps:                   Small constant to avoid division by zero.

    Returns:
        dict with 'parascore' (float), 'per_prompt' (list[float]),
        'lambda' (float).
    """
    encoder = SentenceTransformer(encoder_name)
    n = len(model_responses)

    # For each prompt, build a paraphrase centroid
    para_centroids = []
    for paras in reference_paraphrases:
        para_embs = encoder.encode(paras, show_progress_bar=False)
        para_centroids.append(para_embs.mean(axis=0))
    para_centroids = np.array(para_centroids)  # (N, d)

    # BERTScore F1: reference vs its own paraphrases (anchor A_i)
    ref_flat  = reference_responses
    para_flat = [p[0] if p else r for p, r in zip(reference_paraphrases, ref_flat)]
    A = _bertscore_f1(ref_flat, para_flat)   # (N,)

    # BERTScore F1: model response vs reference paraphrases (B_i)
    B = _bertscore_f1(model_responses, para_flat)  # (N,)

    # Embedding distance from model response to paraphrase centroid
    model_embs = encoder.encode(model_responses, show_progress_bar=False)
    d = _cosine_distance(model_embs, para_centroids)  # (N,)

    # Q_i and C_i
    Q = np.clip(B / (A + eps), 0.0, 1.0)
    C = np.clip(1.0 - d / (gamma + eps), 0.0, 1.0)

    per_prompt = (lam * Q + (1.0 - lam) * C).tolist()

    return {
        "parascore": float(np.mean(per_prompt)),
        "per_prompt": per_prompt,
        "lambda": lam,
    }
