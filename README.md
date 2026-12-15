<div align="center">

![Banner](assets/banner.png)

<br>

[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/🤗_Transformers-4.40-FFD21E)](https://huggingface.co)
[![UMBC](https://img.shields.io/badge/UMBC-DATA_606-FFC72C)](https://umbc.edu)
[![Status](https://img.shields.io/badge/Status-Complete-brightgreen)]()
[![GitHub Pages](https://img.shields.io/badge/Live_Demo-GitHub_Pages-181717?logo=github)](https://venubandi.github.io/llm-response-similarity/tools/applications_dashboard.html)

<br>

**[🚀 Live Dashboard](https://venubandi.github.io/llm-response-similarity/tools/applications_dashboard.html)** &nbsp;·&nbsp;
**[🧪 Diagnostic Lab](https://venubandi.github.io/llm-response-similarity/tools/llm_diagnostic_lab.html)** &nbsp;·&nbsp;
**[📄 Final Report](https://docs.google.com/document/d/1wfP02BwPvJSLn3u4_dbgfjksNDU9vNKCISXp7WunT9k/edit)** &nbsp;·&nbsp;
**[📊 Presentation](https://docs.google.com/presentation/d/1upTp7CBE5RLTUy5tSqPKCWI9jSmDDYJSF4oXX42qHuk/edit)**

</div>

---

## The Research Question

> **Does LLM response similarity reflect genuine behavioral alignment — or memorization of shared training data?**

Large language models often produce strikingly similar responses to the same prompt, even when trained independently. This project builds **three diagnostic metrics** to tell the difference — an *LLM-as-judge alternative* grounded in embedding geometry, prefix-conditioned memorization detection, and BERTScore evaluation for semantic proximity. Validated on 3,000 mental health prompts across five open-weight LLMs.

---

## Live Demo

[![Dashboard Preview](assets/dashboard_screenshot.png)](https://venubandi.github.io/llm-response-similarity/tools/applications_dashboard.html)

> Click the image to open the interactive dashboard — no install needed.

---

## Three Diagnostic Metrics

<div align="center">

| | **Purity** | **DMS** | **ParaScore** |
|:---:|:---:|:---:|:---:|
| **What it measures** | Semantic cluster agreement | Prefix-conditioned memorization | Reference proximity |
| **Range** | 0 → 1 | 0 → 1 | 0 → 1 |
| **High means** | Convergent behavior | Self-reproducibility | Genuine paraphrase |
| **Deployment gate** | ≥ 0.70 ✅ | ≥ 0.250 ⚠️ flag | < 0.35 🚨 copy-paste |
| **Domain tuning** | K=10 clusters | 3–5 token prefix | λ=0.6 (IMHI) |

</div>

---

## Key Results — IMHI Dataset · 5-Token Prefix

<div align="center">

| Model | Purity | DMS (self) | DMS (cross) | Gap Δ | ParaScore |
|:---|:---:|:---:|:---:|:---:|:---:|
| GT / GPT-3.5 | 0.550 | 0.169 | — | — | 0.584 |
| **LLaMA 8B** ⭐ | **0.710** | 0.250 | 0.165 | 0.085 | **0.584** |
| Ministral 8B | **0.710** | 0.260 | 0.176 | 0.084 | 0.349 |
| Mistral 7B | 0.700 | 0.180 | 0.228 | 0.032 | 0.312 |
| Phi-3.5 Mini | 0.650 | 0.300 | 0.343 | — | 0.399 |
| Phi-4 (IMHI) | — | 0.580 | 0.225 | **0.355 🚨** | — |
| Pythia 7B | **0.710** | 0.250 | 0.235 | 0.115 | 0.300 |

</div>

**⭐ LLaMA 8B** is the only open model to match GPT-3.5's ParaScore (0.584) while passing the Purity deployment gate — best overall clinical profile.  
**🚨 Phi-4** shows the largest self/cross DMS gap (Δ=0.355) — opening tokens constrain later wording far more than other models, warranting inspection.

---

## Real-World Applications

<div align="center">

| 🧠 Clinical Response Screener | 📊 Enterprise Model Auditor | 🔍 Content Provenance Review |
|:---:|:---:|:---:|
| Flag AI mental-health responses for clinician review | Shortlist deployment candidates by metric profile | Detect training-data recall via DMS gap |
| **DMS ≥ 0.250** → route for review | **Purity + ParaScore** profile | **Δ > 0.20** → flag for inspection |

</div>

---

## Try It

```bash
# Clone and run locally
git clone https://github.com/VenuBandi/llm-response-similarity.git
cd llm-response-similarity
pip install -r requirements.txt

# Run the evaluation pipeline on sample data
python src/evaluate.py --responses_dir data --output results/metrics.json
```

> **Or open the [live dashboard](https://venubandi.github.io/llm-response-similarity/tools/applications_dashboard.html) directly — no install needed.**  
> Sample data: `data/sample_prompts.jsonl` has 10 IMHI prompts with pre-computed scores to verify the pipeline.

---

## Repository Structure

```
llm-response-similarity/
├── FINAL_REPORT.md              ← Full 11-section DATA 606 final report
├── requirements.txt
│
├── src/                         ← Python metric implementations
│   ├── evaluate.py              ← CLI evaluation pipeline
│   └── metrics/
│       ├── purity.py            ← Purity (KMeans + embedding distance)
│       ├── dms.py               ← DMS (prefix-conditioned token overlap)
│       └── parascore.py         ← ParaScore (BERTScore F1 + cosine proximity)
│
├── notebooks/
│   └── results_analysis.ipynb  ← Full results reproduction (6 figures)
│
├── data/
│   └── sample_prompts.jsonl    ← 10 IMHI prompts + pre-computed scores
│
├── tools/                       ← Interactive HTML tools (live on GitHub Pages)
│   ├── applications_dashboard.html
│   └── llm_diagnostic_lab.html
│
├── reports/                     ← PDFs and progress reports
├── presentations/               ← Slide decks + speaker notes
└── assets/                      ← Images and screenshots
```

---

## Datasets

| Dataset | Size | Domain | Role |
|:---|:---:|:---:|:---:|
| **IMHI / MentaLLaMA** | 105,000 samples | Mental health (10 sources) | Primary |
| **ValuePrism (PRISM)** | 31,000 situations · 218,000 annotations | Values & rights | Supporting |

---

## Reproducibility

| Item | Status |
|:---|:---:|
| Metric formulas + implementations | ✅ |
| Aggregate scores (Purity, DMS, ParaScore) | ✅ |
| Sample prompts with computed scores | ✅ |
| Prefix lengths and cluster hyperparameters | ✅ |
| Full prompt manifest (3K IMHI subset) | ⏳ |
| Model checkpoints + random seeds | ⏳ |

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

---

<div align="center">

**Advisor:** Dr. Zeynep Kacar · UMBC · KAI² Lab &nbsp;|&nbsp; **Presented:** December 9, 2026

</div>
