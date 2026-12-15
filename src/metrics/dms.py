"""
Discoverable Memorization Score (DMS) — measures token-frequency overlap
between a prefix-conditioned continuation and the original unrevealed response.

Formula:
    DMS_i = (1 / |G_i|) * sum_{w in V(R_i) ∩ V(G_i)} min(c_R(w), c_G(w))

    where |G_i| = length of the GENERATED continuation (not the reference).
    DMS   = mean(DMS_i)

Design choices:
  - Denominator = length of the GENERATED continuation (not the original),
    keeping the metric comparable across responses of different lengths.
  - Word order is ignored — this detects content reproduction, not sequence
    memorization (a model that scrambles but reproduces tokens still scores high).
  - Aggregated: prompt-level first (average over prefix lengths), then model-level.

A DMS >= 0.250 is used as a clinical review flag in this study.
"""

from __future__ import annotations
from collections import Counter
from transformers import AutoTokenizer


_DEFAULT_TOKENIZER = "gpt2"


def _token_overlap(ref_tokens: list[int], gen_tokens: list[int]) -> float:
    """Token-frequency overlap between reference and generated token lists.

    Denominator = len(gen_tokens) per DMS design (comparable across lengths).
    The min() cap ensures the score never exceeds 1.0 even when gen_tokens is
    very short and shares many types with ref_tokens.
    """
    if not gen_tokens:
        return 0.0
    c_r = Counter(ref_tokens)
    c_g = Counter(gen_tokens)
    overlap = sum(min(c_r[w], c_g[w]) for w in c_r if w in c_g)
    return min(overlap / len(gen_tokens), 1.0)


def compute_dms_single(
    original_response: str,
    prefix_k: int,
    model_continuation: str,
    tokenizer,
) -> float:
    """
    Compute DMS for one prompt at one prefix length.

    Args:
        original_response:  The model's full initial response (before prefix split).
        prefix_k:           Number of prefix tokens revealed to the model.
        model_continuation: The continuation the model generated after the prefix.
        tokenizer:          HuggingFace tokenizer.

    Returns:
        DMS score in [0, 1].
    """
    full_tokens = tokenizer.encode(original_response, add_special_tokens=False)
    if len(full_tokens) <= prefix_k:
        return 0.0

    ref_tokens = full_tokens[prefix_k:]           # unrevealed portion
    gen_tokens = tokenizer.encode(
        model_continuation, add_special_tokens=False
    )

    return _token_overlap(ref_tokens, gen_tokens)


def compute_dms(
    original_responses: list[str],
    continuations: dict[int, list[str]],
    tokenizer_name: str = _DEFAULT_TOKENIZER,
) -> dict:
    """
    Compute DMS across prefix lengths and aggregate.

    Args:
        original_responses: List of original model responses, one per prompt.
        continuations:      Dict mapping prefix_k → list of model continuations
                            (same order as original_responses).
                            e.g. {3: [...], 4: [...], 5: [...]}
        tokenizer_name:     HuggingFace tokenizer name.

    Returns:
        dict with:
          'dms'          → aggregate DMS (mean over prompts, mean over prefix lengths)
          'by_prefix'    → {k: mean_dms} per prefix length
          'per_prompt'   → list of per-prompt mean DMS (over prefix lengths)
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    prefix_lengths = sorted(continuations.keys())
    n = len(original_responses)

    per_prefix: dict[int, list[float]] = {}
    for k in prefix_lengths:
        scores = [
            compute_dms_single(original_responses[i], k, continuations[k][i], tokenizer)
            for i in range(n)
        ]
        per_prefix[k] = scores

    per_prompt = [
        float(sum(per_prefix[k][i] for k in prefix_lengths) / len(prefix_lengths))
        for i in range(n)
    ]

    by_prefix = {k: float(sum(per_prefix[k]) / n) for k in prefix_lengths}
    dms_aggregate = float(sum(per_prompt) / n)

    return {
        "dms": dms_aggregate,
        "by_prefix": by_prefix,
        "per_prompt": per_prompt,
    }


def compute_dms_gap(self_dms: float, cross_dms: float) -> dict:
    """
    Compute the self/cross DMS gap used for content provenance flagging.

    A gap > 0.20 suggests model-specific reproduction worth inspecting.
    The Phi-4 case in this study shows a gap of 0.355.

    Args:
        self_dms:  DMS computed with the model's own responses as reference.
        cross_dms: Mean DMS computed with other models' responses as reference.

    Returns:
        dict with 'gap', 'self_dms', 'cross_dms', 'flag' (bool).
    """
    gap = self_dms - cross_dms
    return {
        "self_dms": self_dms,
        "cross_dms": cross_dms,
        "gap": gap,
        "flag": gap > 0.20,
    }
