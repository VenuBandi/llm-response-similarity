# From Alignment to Memorization
### Investigating Response Similarity Patterns in Large Language Models

**DATA 606 — Capstone in Data Science | UMBC | Fall 2026**

**Team:** Uma Gayatri Kothuri · Venu Bandi · Samruddhi Davkar · Sandeep Naidu Penta
**Advisor:** Dr. Zeynep Kacar | **Presentation:** December 9, 2026

---

## Research Question

> Does LLM response similarity reflect genuine alignment — or memorization of shared training data?

Large language models often produce strikingly similar responses to the same prompt, even when trained independently. The cause is unclear: models may share understanding (*alignment*), or they may reproduce memorized patterns (*memorization*). This project builds three complementary diagnostic metrics to distinguish between the two.

---

## Datasets

| Dataset | Size | Domain |
|---|---|---|
| **IMHI / MentaLLaMA** | 105,000 instruction samples | Mental health (10 real-world sources) |
| **ValuePrism (PRISM)** | 31,000 situations · 218,000 GPT-4 annotations | Values, rights, duties |

Models evaluated: **LLaMA 7B, Ministral-8B-Instruct, Mistral 7B, Phi-3.5, Pythia 6.9B**

---

## Three Diagnostic Metrics

### 1. Purity
*Measures semantic agreement between two model responses in a shared cluster space.*

Embeds reference responses into a shared space, assigns each model response to its nearest centroid, then compares how close two models' centroids are relative to an anchor. A score of **1** means both responses share the same centroid. High Purity indicates convergent behavior — but agreement does not imply correctness.

**Range:** 0 → 1 (higher = more agreement)

### 2. Discoverable Memorization Score (DMS)
*Measures how much of a model's initial response reappears when given its opening tokens as a prefix.*

The model is given its own first 3–5 tokens as a prompt and asked to continue. If the continuation closely matches the original response, the model is self-reproducing. High DMS signals reproducibility — not necessarily training-data memorization, since shared phrasing and prefix conditioning can also produce it.

**Range:** 0 → 1 (higher = more self-reproduction)

### 3. ParaScore
*Measures how close a model response is to paraphrases of a reference answer.*

Combines BERTScore F1 (semantic similarity to reference paraphrases) and cosine proximity in embedding space. High ParaScore means the response stays semantically near the reference. A low score may reflect a valid but different answer — ParaScore alone cannot distinguish the two.

**Range:** 0 → 1 (higher = closer to reference paraphrases)

---

## Key Results (IMHI · 5-Token Prefix)

| Model | Purity | DMS (self) | DMS (cross) | ParaScore |
|---|---|---|---|---|
| **GT (reference)** | 0.550 | 0.169 | — | 0.584 |
| **LLaMA 7B** | 0.710 | 0.250 | 0.165 | 0.336 |
| **Ministral-8B** | 0.710 | 0.260 | 0.176 | 0.349 |
| **Mistral 7B** | 0.700 | 0.180 | 0.228 | 0.312 |
| **Phi-3.5** | 0.650 | 0.300 | 0.343 | 0.399 |
| **Pythia 6.9B** | 0.710 | 0.250 | 0.235 | 0.300 |

### Key Findings

- **Purity three-way tie (0.710):** LLaMA, Ministral, and Pythia converge on similar responses — but through different mechanisms
- **Phi-3.5 DMS gap (self=0.580 vs cross=0.225, Δ=0.355):** Largest self/cross-model divergence in the study — a memorization signal worth inspecting
- **ParaScore spread (GT 0.584 → Pythia 0.300):** Models vary substantially in how close they stay to the reference meaning
- **High similarity ≠ alignment:** The three metrics expose patterns that a single similarity score hides entirely

---

## Real-World Applications

### Application 01 — Clinical Response Review
Flag AI-generated mental health responses for qualified clinician review using DMS and Purity thresholds. Responses with high DMS (self-reproduction above threshold) or low Purity (divergence from reference cluster) are routed for human assessment before deployment.

### Application 02 — Enterprise Model Audit
Use combined response profiles (Purity + DMS + ParaScore) to shortlist candidate models for a specific task. Models whose diagnostic fingerprint best matches task requirements advance to task-specific evaluation, reducing evaluation cost.

### Application 03 — Content Provenance Review
Use the DMS self/cross gap to flag responses likely influenced by training-data recall. When self-DMS substantially exceeds cross-model DMS (as with Phi-3.5: Δ=0.355), the continuation is a candidate for source inspection.

---

## Interactive Tools

| Tool | Description |
|---|---|
| [`applications_dashboard.html`](applications_dashboard.html) | Live dashboard demonstrating all three real-world applications with the capstone data |
| [`llm_diagnostic_lab.html`](llm_diagnostic_lab.html) | Interactive lab for exploring Purity, DMS, and ParaScore definitions and formulas |

> **To run locally:** `python3 -m http.server 8771` from this directory, then open `http://localhost:8771`

---

## Screenshots

### Applications Dashboard

![Applications Dashboard](assets/screenshots/dashboard_full.png)

<!-- Add individual panel screenshots below -->
<!-- ![Clinical Review Application](assets/screenshots/app_clinical.png) -->
<!-- ![Enterprise Audit Application](assets/screenshots/app_enterprise.png) -->
<!-- ![Provenance Review Application](assets/screenshots/app_provenance.png) -->

---

## Repository Contents

| File / Folder | Description |
|---|---|
| `trustmore_final_submitted.pdf` | Final research paper |
| `DATA606_Capstone_Progress_Report_2.pdf` | Progress Report 2 |
| `PROJECT+PROGRESS-2.pdf` | Progress 2 full report |
| `Capstone_Project_Proposal.pdf` | Original project proposal |
| `purity_across_models_k10.pdf` | Purity visualization (K=10 clusters) |
| `applications_dashboard.html` | Interactive 3-application demo |
| `llm_diagnostic_lab.html` | Diagnostic metric explorer |
| `speaker_notes.md` | Full speaker notes for the final presentation |
| `assets/screenshots/` | Dashboard and tool screenshots |

---

## Presentation

**Google Slides (Final Deck):**
[DATA606 Capstone Final — LLM Response Similarity](https://docs.google.com/presentation/d/1upTp7CBE5RLTUy5tSqPKCWI9jSmDDYJSF4oXX42qHuk/edit)

---

## Citation

Uma Gayatri Kothuri, Hemant Tilwani, and Deepa Tilwani. "On Measuring Alignment and Pluralism in Large Language Models." *Knowledge Infused AI and Inference Lab (KAI² Lab), UMBC / University of South Carolina*, 2026.

---

## Contributors

*Contributors will be added after the presentation.*
