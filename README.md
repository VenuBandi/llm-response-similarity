# From Alignment to Memorization
### Investigating Response Similarity Patterns in Large Language Models

**DATA 606 — Capstone in Data Science | UMBC | Fall 2026**

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)
![UMBC](https://img.shields.io/badge/UMBC-DATA%20606-FFC72C?logoColor=black)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

**Team:** Uma Gayatri Kothuri · Venu Bandi · Samruddhi Davkar · Sandeep Naidu Penta  
**Advisor:** Dr. Zeynep Kacar | **Presented:** December 9, 2026

---

## Research Question

> Does LLM response similarity reflect genuine behavioral alignment — or memorization of shared training data?

Large language models often produce strikingly similar responses to the same prompt, even when trained independently. The cause is unclear: models may share understanding (*alignment*), or they may reproduce memorized patterns (*memorization*). This project builds three complementary diagnostic metrics to distinguish between the two — an **LLM-as-judge alternative** grounded in embedding geometry, prefix-conditioned memorization detection, and BERTScore evaluation for semantic proximity.

The framework serves as a **response similarity metric** suite for researchers who need quantitative signals beyond perplexity or ROUGE. It is validated on a mental health NLP dataset (IMHI/MentaLLaMA) using **multi-model consensus** across five open-weight LLMs.

---

## Try It

```bash
# 1. Clone
git clone https://github.com/VenuBandi/llm-response-similarity.git
cd llm-response-similarity

# 2. Install
pip install -r requirements.txt

# 3. Run the interactive tools locally
python3 -m http.server 8771
# → open http://localhost:8771/tools/applications_dashboard.html

# 4. Run the evaluation pipeline on sample data
python src/evaluate.py --responses_dir data --output results/metrics.json
```

> **Sample data:** `data/sample_prompts.jsonl` contains 10 IMHI-style mental health prompts with pre-computed Purity, DMS, and ParaScore values for LLaMA 8B — enough to verify the pipeline end-to-end.

![Applications Dashboard](assets/dashboard_screenshot.png)

---

## Quick Links

| Resource | Link |
|---|---|
| 📄 Final Report (Google Docs) | [Open Report](https://docs.google.com/document/d/1wfP02BwPvJSLn3u4_dbgfjksNDU9vNKCISXp7WunT9k/edit) |
| 📄 Final Report (Markdown) | [`FINAL_REPORT.md`](FINAL_REPORT.md) |
| 📊 Final Presentation (Slides) | [Google Slides](https://docs.google.com/presentation/d/1upTp7CBE5RLTUy5tSqPKCWI9jSmDDYJSF4oXX42qHuk/edit) |
| 🧪 Diagnostic Lab (Interactive) | [**Open Live →**](https://venubandi.github.io/llm-response-similarity/tools/llm_diagnostic_lab.html) |
| 🚀 Applications Dashboard | [**Open Live →**](https://venubandi.github.io/llm-response-similarity/tools/applications_dashboard.html) |

> **Live:** [Applications Dashboard](https://venubandi.github.io/llm-response-similarity/tools/applications_dashboard.html) · [Diagnostic Lab](https://venubandi.github.io/llm-response-similarity/tools/llm_diagnostic_lab.html) — no install needed, opens directly in browser.

---

## Datasets

| Dataset | Size | Domain | Role |
|---|---|---|---|
| **IMHI / MentaLLaMA** | 105,000 instruction samples | Mental health (10 real-world sources) | Primary |
| **ValuePrism (PRISM)** | 31,000 situations · 218,000 GPT-4 annotations | Values, rights, duties | Supporting |

**Models evaluated:** LLaMA 7B · Ministral-8B-Instruct · Mistral 7B · Phi-3.5 Mini · Pythia 6.9B · GPT-3.5 (reference)

---

## Three Diagnostic Metrics

### 1. Purity — *Semantic Cluster Agreement*

Embeds responses into a shared space, assigns each to its nearest centroid, and measures how often two models' responses land in the same cluster as the reference.

> **Purity = 0.710 means 71% of responses share a cluster with the GT reference.**

**Range:** 0 → 1 | **High = convergent behavior** (not necessarily correctness)

### 2. DMS — *Discoverable Memorization Score (Prefix-Conditioned Memorization Detection)*

Gives the model its own first 3–5 tokens as a prefix and measures how much of the original response reappears in the continuation. Ignores word order — detects content reproduction.

> **Key design:** denominator = generated continuation length → comparable across response lengths.

**Range:** 0 → 1 | **High = self-reproducibility** (not proof of training-data memorization)

### 3. ParaScore — *Semantic Proximity to Reference Paraphrases*

Combines BERTScore F1 (semantic similarity) and cosine distance to the paraphrase centroid. λ = 0.6 for the IMHI mental health domain (weights semantic relevance over diversity).

> **ParaScore(A,B) ≠ ParaScore(B,A)** — BERTScore is asymmetric by design; we use the F1 variant for symmetry.

**Range:** 0 → 1 | **High = genuine paraphrase** | **Low = either divergent or copy-paste**

---

## Key Results (IMHI · 5-Token Prefix)

| Model | Purity | DMS (self) | DMS (cross) | DMS Gap (Δ) | ParaScore |
|---|---|---|---|---|---|
| **GT / GPT-3.5** | 0.550 | 0.169 | — | — | 0.584 |
| **LLaMA 8B** | **0.710** | 0.250 | 0.165 | 0.085 | **0.584** |
| **Ministral 8B** | **0.710** | 0.260 | 0.176 | 0.084 | 0.349 |
| **Mistral 7B** | 0.700 | 0.180 | 0.228 | 0.032 | 0.312 |
| **Phi-3.5** | 0.650 | 0.300 | 0.343 | — | 0.399 |
| **Phi-4 (IMHI)** | — | 0.580 | 0.225 | **0.355 ⚠️** | — |
| **Pythia 7B** | **0.710** | 0.250 | 0.235 | 0.115 | 0.300 |

### Key Findings

| Finding | What it means |
|---|---|
| **Purity three-way tie (0.710)** | LLaMA, Ministral, Pythia converge semantically — but through different mechanisms |
| **Phi-4 DMS gap (Δ=0.355) ⚠️** | Largest self/cross gap: opening tokens constrain later wording far more than other models' — warrants inspection |
| **LLaMA 8B ties GT on ParaScore (0.584)** | Only open model to match a commercial reference baseline on semantic proximity |
| **High Purity ≠ High DMS** | These metrics measure different things. Models can align without memorizing. |
| **ParaScore spread (0.300–0.584)** | Identical Purity masks 0.284 spread in reference proximity |

---

## Operational Thresholds

| Metric | Threshold | Signal | Action |
|---|---|---|---|
| DMS | ≥ 0.250 | Elevated self-reproduction | Route for clinical review |
| Purity | ≥ 0.70 | Strong cluster alignment | Passes gate; check DMS |
| ParaScore | < 0.35 | Copy-paste pattern likely | Inspect source |
| ParaScore | > 0.45 | Genuine paraphrase | Healthy diversity confirmed |
| DMS gap (self−cross) | > 0.20 | Model-specific reproduction | Flag for provenance review |

> **Clinical deployment recommendation:** LLaMA 8B shows the best overall profile — high Purity (0.710), moderate DMS (0.250), highest ParaScore (0.584). Domain-specific to IMHI; validate before clinical use.

---

## Real-World Applications

### Application 01 — Clinical Response Screener
Flag AI-generated mental health responses for clinician review using DMS and Purity thresholds. High self-DMS or Purity outside the reference cluster → route for human assessment before deployment.

### Application 02 — Enterprise Model Auditor
Use the five-token diagnostic profile (Purity + DMS + ParaScore) to shortlist candidate models. For consistency-critical tasks, prefer high Purity + low DMS. For diversity-critical tasks, prefer high ParaScore + low Purity.

### Application 03 — Content Provenance Review
Use the DMS self/cross gap to flag responses likely influenced by training-data recall. When Δ > 0.20, the continuation is a candidate for source inspection in regulated domains (legal, medical, financial).

---

## Repository Structure

```
llm-response-similarity/
├── README.md                          ← You are here
├── FINAL_REPORT.md                    ← Full 11-section final report (DATA 606)
├── .gitignore
│
├── reports/                           ← Research papers and PDFs
│   ├── DATA606_Capstone_Progress_Report_2.pdf
│   ├── PROJECT+PROGRESS-2.pdf
│   ├── Capstone_Project_Proposal.pdf
│   └── purity_across_models_k10.pdf   ← Purity visualization
│
├── presentations/                     ← Slide decks and speaker notes
│   ├── Capstone_Proposal.pptx
│   ├── Project_Progress_Report.pptx
│   ├── PROJECT_PROGRESS-2.pptx
│   └── speaker_notes.md               ← Full 26-slide speaker notes
│
├── tools/                             ← Interactive HTML tools
│   ├── applications_dashboard.html    ← Live demo of all 3 applications
│   └── llm_diagnostic_lab.html        ← Metric explorer and formula reference
│
├── assets/                            ← Media assets
│   ├── screenshots/
│   ├── announcement_final_presentations.jpg
│   └── professor_feedback_progress2.jpg
│
└── submissions/                       ← Submission receipts and admin
    └── receipt_progress2.txt
```

---

## Reproducibility

| Item | Status |
|---|---|
| Model family labels and prefix lengths | ✅ Supplied |
| Aggregate scores (Purity, DMS, ParaScore) | ✅ Supplied |
| Decoding hyperparameters (temp, top-k, top-p) | ✅ Supplied |
| Exact prompt manifest and evaluated N | ⏳ Pending |
| Model checkpoints, tokenizer versions, seeds | ⏳ Pending |
| Repeated-run confidence intervals | 🔮 Future work |
| Human quality annotations | 🔮 Future work |

---

## Citation

```bibtex
@misc{kothuri2026alignment,
  title   = {From Alignment to Memorization: Investigating Response Similarity Patterns in Large Language Models},
  author  = {Kothuri, Uma Gayatri and Bandi, Venu and Davkar, Samruddhi and Penta, Sandeep Naidu},
  year    = {2026},
  school  = {University of Maryland, Baltimore County (UMBC)},
  note    = {DATA 606 Capstone in Data Science, FA2026}
}
```

Metric framework based on:
> Uma Gayatri Kothuri, Hemant Tilwani, and Deepa Tilwani. "On Measuring Alignment and Pluralism in Large Language Models." *KAI² Lab, UMBC / University of South Carolina*, 2026.

---

## Contributors

| Name | Role |
|---|---|
| Uma Gayatri Kothuri | Metric design, Purity & DMS implementation |
| Venu Bandi | Results analysis, applications, presentation |
| Samruddhi Davkar | Dataset preparation, evaluation pipeline |
| Sandeep Naidu Penta | Literature review, future work |

**Advisor:** Dr. Zeynep Kacar, UMBC  
**Lab:** Knowledge Infused AI and Inference Lab (KAI² Lab)
