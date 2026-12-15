"""
Evaluation pipeline — runs all three metrics (Purity, DMS, ParaScore)
across a set of model responses and prefix lengths.

Usage:
    python src/evaluate.py \
        --responses_dir data/responses \
        --output results/metrics.json \
        --prefix_lengths 3 4 5 \
        --n_clusters 10 \
        --lam 0.6
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from metrics import compute_purity, compute_dms, compute_dms_gap, compute_parascore


MODELS = ["llama", "ministral", "mistral", "phi", "pythia"]


def load_responses(responses_dir: str, model: str, prefix_k: int | None = None) -> list[str]:
    """
    Load responses from a JSONL file.

    Expected file layout:
        {responses_dir}/{model}/responses.jsonl          ← original responses
        {responses_dir}/{model}/prefix_{k}.jsonl         ← prefix-conditioned
    """
    if prefix_k is None:
        path = Path(responses_dir) / model / "responses.jsonl"
    else:
        path = Path(responses_dir) / model / f"prefix_{prefix_k}.jsonl"

    if not path.exists():
        raise FileNotFoundError(f"Response file not found: {path}")

    with open(path) as f:
        return [json.loads(line)["response"] for line in f]


def run_evaluation(
    responses_dir: str,
    output_path: str,
    prefix_lengths: list[int],
    reference_model: str = "gt",
    n_clusters: int = 10,
    lam: float = 0.6,
) -> dict:
    """
    Run all three metrics for each model against the reference.

    Returns the full results dict (also written to output_path as JSON).
    """
    reference_responses = load_responses(responses_dir, reference_model)
    results = {}

    for model in MODELS:
        print(f"\n── Evaluating: {model} ──")
        original = load_responses(responses_dir, model)

        # --- Purity (per prefix length) ---
        purity_by_k = {}
        for k in prefix_lengths:
            conditioned = load_responses(responses_dir, model, prefix_k=k)
            purity_result = compute_purity(
                original, conditioned, reference_responses, n_clusters=n_clusters
            )
            purity_by_k[k] = purity_result["purity"]
            print(f"  Purity  (k={k}): {purity_result['purity']:.3f}")

        # --- DMS (across prefix lengths) ---
        continuations = {
            k: load_responses(responses_dir, model, prefix_k=k)
            for k in prefix_lengths
        }
        dms_result = compute_dms(original, continuations)
        print(f"  DMS (agg):     {dms_result['dms']:.3f}")
        print(f"  DMS by prefix: {dms_result['by_prefix']}")

        # --- DMS Gap (self vs cross-model) ---
        cross_dms_scores = []
        for other_model in MODELS:
            if other_model == model:
                continue
            other_original = load_responses(responses_dir, other_model)
            other_conts = {
                k: load_responses(responses_dir, model, prefix_k=k)
                for k in prefix_lengths
            }
            other_dms = compute_dms(other_original, other_conts)
            cross_dms_scores.append(other_dms["dms"])
        cross_dms_mean = sum(cross_dms_scores) / len(cross_dms_scores)
        gap_result = compute_dms_gap(dms_result["dms"], cross_dms_mean)
        print(f"  DMS gap:       {gap_result['gap']:.3f}  flag={gap_result['flag']}")

        # --- ParaScore ---
        # Paraphrases should be pregenerated; fall back to reference if missing
        para_path = Path(responses_dir) / "paraphrases.jsonl"
        if para_path.exists():
            with open(para_path) as f:
                reference_paraphrases = [json.loads(line)["paraphrases"] for line in f]
        else:
            reference_paraphrases = [[r] for r in reference_responses]

        para_result = compute_parascore(
            original, reference_responses, reference_paraphrases, lam=lam
        )
        print(f"  ParaScore:     {para_result['parascore']:.3f}")

        results[model] = {
            "purity_by_prefix": purity_by_k,
            "dms": dms_result,
            "dms_gap": gap_result,
            "parascore": para_result,
        }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results written to {output_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Run LLM similarity diagnostics.")
    parser.add_argument("--responses_dir", default="data/responses")
    parser.add_argument("--output", default="results/metrics.json")
    parser.add_argument("--prefix_lengths", nargs="+", type=int, default=[3, 4, 5])
    parser.add_argument("--n_clusters", type=int, default=10)
    parser.add_argument("--lam", type=float, default=0.6)
    args = parser.parse_args()

    run_evaluation(
        responses_dir=args.responses_dir,
        output_path=args.output,
        prefix_lengths=args.prefix_lengths,
        n_clusters=args.n_clusters,
        lam=args.lam,
    )


if __name__ == "__main__":
    main()
