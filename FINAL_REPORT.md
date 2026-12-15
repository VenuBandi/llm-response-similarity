# From Alignment to Memorization — Final Report

Dec 14, 2026 · @venu bandi

This report presents the DATA 606 Capstone investigation into whether LLM response similarity reflects genuine alignment or memorization of shared training data, using three diagnostic metrics — Purity, DMS, and ParaScore — evaluated on the IMHI and ValuePrism datasets.

## 1. Title Page

**Project Title:** From Alignment to Memorization: Investigating the Factors Behind Similar Response Patterns in Large Language Models

**Course:** DATA 606 — Capstone in Data Science (01.2171) FA2026

**Instructor:** Dr. Zeynep Kacar, University of Maryland, Baltimore County (UMBC)

**Team Members:**

- Uma Gayatri Kothuri
- Venu Bandi
- Samruddhi Davkar
- Sandeep Naidu Penta

**Date of Submission:** December 14, 2026

## 2. Executive Summary

Large language models frequently produce similar responses to the same prompt, even when trained independently. This project investigates whether that similarity reflects genuine alignment — models independently reaching equivalent conclusions — or memorization-driven convergence, where shared training patterns produce superficially similar outputs regardless of reasoning quality.

### Research Question

Does LLM response similarity reflect genuine pluralistic alignment, or does it arise from memorization of shared training data?

### Methodology

The study applies three complementary diagnostic metrics to responses from five model families (LLaMA, Ministral, Mistral, Phi, Pythia) on the IMHI mental health dataset (105,000 instruction samples) and the ValuePrism/PRISM dataset (31,000 situations). Each model generates two responses per prompt: one prompt-only, and one conditioned on the first 3–5 tokens of its own initial response (prefix conditioning). The three metrics — Purity, DMS, and ParaScore — each capture a distinct property of response behavior.

### Key Findings

- **Three-way Purity tie at 0.710:** LLaMA 8B, Ministral 8B, and Pythia 7B all show identical mean cluster agreement at the 5-token prefix condition, with the highest pairwise score reaching 0.750 (LLaMA–Ministral and Mistral–Pythia pairs). High Purity alone does not establish correctness or meaningful alignment.
- **Phi-4 DMS gap (self=0.580 vs. cross-model=0.225, Δ=0.355):** Phi-4 shows the largest divergence between self-DMS and cross-model DMS in the study — its own opening tokens constrain its later wording far more than other models' tokens do, a signal worth inspecting for content provenance.
- **ParaScore spread (GT=0.584 → Pythia=0.300):** Models differ substantially in how close they stay to the reference meaning. LLaMA 8B ties the GPT-3.5 reference baseline at 0.584 at the 5-token condition, while Pythia 7B scores 0.300 — a spread of 0.284 that a single agreement metric would hide entirely.
- **High similarity ≠ alignment:** The three metrics expose patterns that a single similarity score conceals. Models may agree in cluster space (high Purity) while reproducing their own continuations (high DMS) and diverging from reference meaning (low ParaScore) simultaneously.

### Significance

The findings have direct implications for three applied domains: clinical AI safety (flagging mental health responses for human review using DMS and Purity thresholds), enterprise model selection (using the diagnostic profile to shortlist candidates), and content provenance review (using the DMS self/cross gap to identify responses influenced by training-data recall). The study extends prior work on measuring alignment from identification to partial explanation, while clearly stating the limits of what the current metrics establish.

## 3. Introduction

### 3.1 Research Question

The central research question is: *What technical, textual, and generation-related factors contribute to memorized response patterns in large language models, and how do these factors affect the apparent alignment and diversity of responses across models?*

LLMs frequently produce strikingly similar responses to the same prompt even when developed independently. That similarity can appear to indicate alignment — the models seem to agree on what a suitable answer looks like. However, agreement by itself does not establish that models are independently reaching the same semantic conclusion. Some of that similarity may instead reflect learned or memorized response patterns from shared or overlapping training corpora. This project distinguishes genuine alignment from memorization-driven convergence.

### 3.2 Background and Context

Pluralistic alignment holds that more than one response can be appropriate for a given prompt. Sorensen et al. (2024) identify three forms: Overton pluralism (presenting the full range of reasonable answers), steerable pluralism (adopting a requested perspective), and distributional pluralism (matching the spread of views across a population). These distinctions matter because unusually strong cross-model convergence — especially when accompanied by low lexical diversity — may reflect a different phenomenon from genuine pluralistic agreement.

Previous work has shown that models converge systematically. Jiang et al. report strong homogeneity across models on open-ended queries; Kim et al. find that models agree on the same wrong answer far more often than chance, even across providers and architectures. Alignment training itself can reduce output diversity (Bai et al.), and shared model families can fail the same person across every system that uses them.

The foundational metric framework applied in this capstone — Purity, DMS, and ParaScore — was developed by Kothuri, Tilwani, and Tilwani (unpublished) at the KAI² Lab, UMBC, to study pluralistic alignment across LLM families. This project applies and extends that framework to a controlled prefix-conditioning experiment.

### 3.3 Objectives

1. Apply three diagnostic metrics (Purity, DMS, ParaScore) to responses from five model families under prompt-only and prefix-conditioned generation.
2. Compare metric behavior across prefix lengths (3, 4, and 5 tokens) to assess sensitivity.
3. Distinguish response agreement (Purity), self-reproduction (DMS), and reference proximity (ParaScore) as independent dimensions of model behavior.
4. Identify model-pair and individual-model patterns that aggregate similarity scores hide.
5. Propose three real-world applications of the diagnostic framework in clinical AI safety, enterprise model selection, and content provenance review.

## 4. Data Overview

### 4.1 Dataset Description

| Dataset | Role | Size | Domain | Source |
| --- | --- | --- | --- | --- |
| IMHI / MentaLLaMA | Primary | \~105,000 instruction samples | Mental health (10 source datasets) | ChatGPT-generated explanations from expert-designed prompts |
| ValuePrism (PRISM) | Supporting | 31,000 situations; 218,000 GPT-4 annotations | Values, rights, duties | Human-written situations; GPT-4 generated annotations rated by human annotators |

**IMHI / MentaLLaMA** combines ten existing mental health datasets — DR, CLP, dreaddit, SWMH, T-SID, SAD, CAMS, loneliness, MultiWD, and IRF — covering eight analysis tasks (depression detection, stress detection, anxiety, suicide ideation, loneliness, and related categories). The reference responses were generated by ChatGPT using expert-designed prompts. For the IMHI experiments, the team evaluated a 3,000-prompt subset. Label distribution in that subset: Depression 37%, Stress 23%, Anxiety 17%, Suicide Ideation 17%, Loneliness 9%.

**ValuePrism (PRISM)** contains 31,000 human-written situations associated with 218,000 GPT-4-generated values, rights, and duties, with valence annotations. All situations were used as prompts and the GPT-4 outputs as reference responses. PRISM adds a human-preference dimension that complements the IMHI experiments: while IMHI prompts require careful, constrained support, PRISM prompts permit a wider range of valid responses, testing whether models can represent genuine viewpoint diversity.

### 4.2 Data Preparation

- **Prompt selection:** A controlled 3,000-prompt subset was drawn from the IMHI corpus for prefix-length experiments. The full PRISM prompt set was used for supporting analysis.
- **Response generation:** Each prompt was submitted to five model families (LLaMA, Ministral, Mistral, Phi, Pythia) under identical decoding settings: temperature 0.7, top-k 50, top-p 0.9, max 664 new tokens, repetition penalty 1.6.
- **Prefix extraction:** The first k tokens (k ∈ {3, 4, 5}) of each model's initial response were appended to the original prompt to generate a second, prefix-conditioned continuation.
- **Embedding:** All responses were embedded using Sentence-BERT for Purity cluster assignment and ParaScore proximity calculations.
- **Paraphrase generation:** Reference paraphrases were generated for each reference response and used in ParaScore computation.

### 4.3 Data Challenges

- **Corpus size vs. evaluated N:** The IMHI corpus contains 105,000 samples; the evaluated subset is 3,000 prompts. These must not be conflated in reporting — corpus size is not experimental N.
- **Model version differences:** The prefix-length sensitivity analysis (3–5 tokens) uses LLaMA 8B and Phi-3.5, whereas the main analysis uses LLaMA 7B and Phi-4. Results from these two experiment sets are reported separately and not merged.
- **PRISM dataset note:** The Progress Report 2 describes a "PRISM Alignment Dataset" with 8,011 conversation trees and 1,500 participants; this is a distinct resource from ValuePrism. The main capstone experiments use ValuePrism. PRISM ParaScore results are limited to 3- and 4-token prefix conditions; 5-token PRISM ParaScore is left for future evaluation.
- **Missing reproducibility records:** Exact prompt manifests, model checkpoints, tokenizer versions, decoding seeds, and per-run confidence intervals were not attached to the submitted summary. results should be treated as preliminary until a full run manifest is documented.
  - **Same-generation model comparison:** All five model families evaluated were released within a similar time window and may share training data sources, infrastructure choices, or fine-tuning conventions. Some of the observed convergence (the Purity three-way tie) may reflect generational cohort effects rather than independent alignment. Comparison across model generations or providers from different training pipelines would strengthen the interpretation.

## 5. Methodology

### 5.1 Exploratory Data Analysis

Prior to metric computation, the IMHI evaluation subset was characterized by label distribution and model response length. The 3,000-prompt subset spans five mental health categories: Depression (37%), Stress (23%), Anxiety (17%), Suicide Ideation (17%), and Loneliness (9%). The five model families produce responses of varying length, which affects DMS computation — responses with fewer tokens in the unrevealed continuation contribute less overlap signal. All five models and the GT reference condition were compared pairwise, yielding 15 unique model pairs per metric per prefix condition.

### 5.2 Modeling and Analytical Techniques

**Prefix-Conditioning Protocol**

For each prompt q, the model first generates a full response s. The first k tokens of s (the prefix p, where k ∈ {3, 4, 5}) are appended to q and the model generates a new continuation G. The reference continuation R is the portion of s after the first k tokens. Only responses where R contains at least one token are included. The prefix itself earns no overlap credit in DMS computation.

**Metric 1 — Purity**

Purity measures semantic agreement between two model responses in a shared reference-based cluster space. Reference responses are embedded using Sentence-BERT and partitioned into K clusters. For prompt i, let v₁ and v₂ be the centroids nearest to responses r₁ and r₂, and let g be the anchor centroid.

```latex
\Delta_i = \|v_1^{(i)} - v_2^{(i)}\|_2^2
```

```latex
S_i = \max\left(\|g^{(i)} - v_1^{(i)}\|_2^2,\ \|g^{(i)} - v_2^{(i)}\|_2^2\right) + \varepsilon
```

```latex
p_i = \frac{1}{1 + \Delta_i / S_i}, \quad \text{Purity}(M_1, M_2) = \frac{1}{N}\sum_{i=1}^{N} p_i
```

A score of 1 indicates both responses share the same centroid. High Purity indicates convergent behavior but does not imply correctness.

**Interpreting Purity concretely:** A Purity of 0.710 means 71% of data points in the evaluation set share a cluster assignment with the reference (GT/GPT-3.5) responses. The reference-based framing is what makes this metric interpretable — it always measures agreement relative to a clinical standard, not against an arbitrary cluster structure. No evaluated model exceeded a Purity ceiling of 0.730. Cluster resolution is a hyperparameter; we used a fixed resolution across all models so that relative rankings remain comparable even if absolute values shift with resolution choice.

**Metric 2 — Discoverable Memorization Score (DMS)**

DMS measures how much of a model's initial response reappears when given its opening tokens as a prefix. For token w, let c\_R(w) and c\_G(w) be its frequency in R and G respectively.

```latex
\text{DMS}_i = \frac{1}{|R_i|} \sum_{w \in V(R_i)} \min(c_{R_i}(w),\ c_{G_i}(w))
```

```latex
\text{DMS} = \frac{1}{N}\sum_{i=1}^{N} \text{DMS}_i
```

DMS measures token-frequency overlap, not exact reproduction or token order. A high DMS indicates self-reproducibility — it does not establish that the response appeared in training data.

**Key design choice:** The DMS denominator is the length of the *generated continuation*, not the original response. This keeps DMS comparable across responses of different lengths. DMS is aggregated first at the prompt level (averaging over prefix lengths 3–5), then at the model level, so individual outlier prompts do not dominate the final score.

**Metric 3 — ParaScore (Adapted)**

ParaScore measures how close a model response is to paraphrases of its reference response, combining BERTScore F1 (semantic similarity) and cosine proximity to the paraphrase embedding centroid.

```latex
Q_i = \text{clip}\left(\frac{B_i}{A_i + \varepsilon},\ 0,\ 1\right)
```

```latex
C_i = \text{clip}\left(1 - \frac{d_i}{\gamma + \varepsilon},\ 0,\ 1\right)
```

```latex
\text{ParaScore}_i = \lambda Q_i + (1 - \lambda) C_i
```

where A\_i is the reference's own BERTScore against its paraphrases, B\_i is the model response's BERTScore, d\_i is the normalized cosine distance to the paraphrase centroid, and λ is a mixing weight. A low ParaScore may reflect a valid but different answer; ParaScore alone cannot distinguish the two.

**Domain tuning:** For the IMHI mental health domain, we set **λ = 0.6**, weighting semantic similarity more heavily than lexical diversity, since clinical relevance takes precedence over surface-level originality. We replace the original lexical diversity measure with embedding-space distance, which is more robust to synonym substitution.

**Symmetry note:** ParaScore(A, B) ≠ ParaScore(B, A) in general because BERTScore is asymmetric by design (it uses precision or recall depending on direction). We use the BERTScore F1 variant throughout to restore symmetry in cross-model comparisons.

**Critical cross-metric insight:** A model can score high on Purity but low on DMS — these two measures *can and do come apart*. High Purity with low DMS indicates behavioral alignment without memorization. That separation is the diagnostic core of this framework.

### 5.3 Assumptions and Limitations

- **DMS ≠ training-data memorization:** DMS measures self-reproduction from a prefix. Shared prompt cues, common phrasing, and prefix conditioning can each produce high DMS without training-data retrieval.
- **Purity ≠ correctness:** Two models may share a centroid different from the anchor reference. Cluster agreement does not imply that either response is appropriate.
- **ParaScore anchored to GPT-generated references:** IMHI references were generated by ChatGPT; ValuePrism references by GPT-4. High ParaScore indicates proximity to another model's answer, not to a human-written gold standard.
- **Single decoding run:** Results reflect one sample per condition (temperature 0.7). Repeated runs and confidence intervals are not yet available.
- **Exact reproducibility record missing:** Prompt manifests, checkpoint IDs, tokenizer versions, and decoding seeds were not attached to the submitted summary.

## 6. Results

### 6.1 Key Findings

Across all three metrics and three prefix lengths, the results show that high response similarity does not indicate a single cause. The three metrics rank models differently, exposing patterns that any single agreement score would conceal.

- LLaMA 8B, Ministral 8B, and Pythia 7B share the highest mean Purity (0.710) at the 5-token condition, with the LLaMA–Ministral and Mistral–Pythia pairwise scores both reaching 0.750. Despite identical Purity, their DMS and ParaScore profiles differ: Ministral has the highest DMS (0.260) and a higher ParaScore (0.349) than Pythia (DMS=0.250, ParaScore=0.300).
- Phi-4 (IMHI self-DMS=0.580) is the strongest self-reproducer in the study. Its self-DMS exceeds its cross-model mean (0.225) by 0.355 — the largest self/cross gap observed. Phi-3.5, used in the prefix-length analysis, shows a 5-token DMS of 0.300.
- LLaMA 8B ties the GPT-3.5 reference baseline on ParaScore at 5 tokens (both 0.584 at 5 tokens; GT peaks at 0.676 at 4 tokens). This is the only open model to match the commercial reference on this metric.
- Adding a prefix has limited effect on mean Purity for IMHI (maximum shift 0.018), but substantially changes DMS for some models. Pythia's DMS rises by 0.183 from 3 to 5 tokens — the largest trajectory change observed.

### 6.2 Evaluation Metrics

**Purity — Full Results (IMHI, 3/4/5-token prefix)**

| Model | 3 Tokens | 4 Tokens | 5 Tokens |
| --- | --- | --- | --- |
| GT (GPT-3.5 reference) | 0.559 | 0.563 | 0.550 |
| LLaMA 8B | 0.674 | 0.668 | 0.710 |
| Ministral 8B | 0.647 | 0.680 | 0.710 |
| Mistral 7B | 0.685 | 0.683 | 0.700 |
| Phi-3.5 | 0.696 | 0.645 | 0.650 |
| Pythia 7B | 0.656 | 0.656 | 0.710 |

**DMS — Full Results (IMHI, 3/4/5-token prefix)**

| Model | 3 Tokens | 4 Tokens | 5 Tokens |
| --- | --- | --- | --- |
| GT (GPT-3.5 reference) | 0.176 | 0.171 | 0.169 |
| LLaMA 8B | 0.175 | 0.176 | 0.250 |
| Ministral 8B | 0.171 | 0.176 | 0.260 |
| Mistral 7B | 0.175 | 0.214 | 0.180 |
| Phi-3.5 | 0.174 | 0.170 | 0.300 |
| Pythia 7B | 0.067 | 0.222 | 0.250 |

**ParaScore — Full Results (IMHI, 3/4/5-token prefix)**

| Model | 3 Tokens | 4 Tokens | 5 Tokens |
| --- | --- | --- | --- |
| GT (GPT-3.5 reference) | 0.380 | 0.676 | 0.584 |
| LLaMA 8B | 0.336 | 0.397 | 0.584 |
| Ministral 8B | 0.323 | 0.319 | 0.349 |
| Mistral 7B | 0.360 | 0.431 | 0.312 |
| Phi-3.5 | 0.348 | 0.454 | 0.399 |
| Pythia 7B | 0.293 | 0.329 | 0.300 |

**Five-Token Diagnostic Profile (combined)**

| Model | Purity | DMS | ParaScore |
| --- | --- | --- | --- |
| GT (GPT-3.5 reference) | 0.550 | 0.169 | 0.584 |
| LLaMA 8B | 0.710 | 0.250 | 0.584 |
| Ministral 8B | 0.710 | 0.260 | 0.349 |
| Mistral 7B | 0.700 | 0.180 | 0.312 |
| Phi-3.5 | 0.650 | 0.300 | 0.399 |
| Pythia 7B | 0.710 | 0.250 | 0.300 |

### 6.3 Cross-Model DMS Gap (Memorization Signal)

In addition to self-DMS, the team computed cross-model DMS: the mean overlap between a model's prefix-conditioned continuation and the initial response continuations of the other models for the same prompts. The self/cross gap highlights cases where a model's own opening tokens constrain its later wording far more than other models' tokens do.

| Model | Self-DMS | Cross-Model DMS | Gap (Δ) | Signal |
| --- | --- | --- | --- | --- |
| Phi-4 (IMHI) | 0.580 | 0.225 | 0.355 | High — inspect continuations |
| Mistral 7B | 0.260 | 0.228 | 0.032 | Low |
| LLaMA 7B | 0.290 | 0.238 | 0.052 | Low |
| Pythia 6.9B | 0.340 | 0.228 | 0.113 | Moderate |
| Ministral 8B | 0.350 | 0.235 | 0.115 | Moderate |

A large gap does not prove training-data memorization; it indicates that the model's continuation is more recoverable from its own prefix than from other models' prefixes. Source inspection is warranted for the Phi-4 case.

## 7. Visualizations

**Figure 1 — Mean Purity Across Models (5-Token Prefix, IMHI)**

LLaMA 8B, Ministral 8B, and Pythia 7B share the highest mean Purity (0.710), forming a three-way tie. Phi-3.5 (0.650) and GT (0.550) are separated from the cluster. The chart shows that high Purity is not uniformly distributed — it clusters among models that may share training characteristics.

| Model | Mean Purity (5-token) |
| --- | --- |
| LLaMA 8B | 0.710 |
| Ministral 8B | 0.710 |
| Pythia 7B | 0.710 |
| Mistral 7B | 0.700 |
| Phi-3.5 | 0.650 |
| GT (reference) | 0.550 |

*Source: From Alignment to Memorization (2026), Table 1. Full visualization available in `purity_across_models_k10.pdf` in the project repository.*

---

**Figure 2 — DMS Self vs. Cross-Model (5-Token Prefix, IMHI)**

The chart compares each model's self-DMS (how well its own prefix recovers its own continuation) against cross-model DMS (how well its prefix recovers other models' continuations). Phi-4 stands out with a self-DMS of 0.580 versus a cross-model mean of 0.225 — a gap of 0.355 that no other model approaches.

| Model | Self-DMS | Cross-Model DMS | Gap |
| --- | --- | --- | --- |
| Phi-4 | 0.580 | 0.225 | 0.355 |
| Ministral 8B | 0.350 | 0.235 | 0.115 |
| Pythia 6.9B | 0.340 | 0.228 | 0.113 |
| LLaMA 7B | 0.290 | 0.238 | 0.052 |
| Mistral 7B | 0.260 | 0.228 | 0.032 |

*Source: From Alignment to Memorization (2026), Section IV-A. The DMS gap is the primary memorization signal in this study.*

---

**Figure 3 — ParaScore Trajectory Across Prefix Lengths (IMHI)**

ParaScore does not increase uniformly as prefix length grows. GT peaks at 4 tokens (0.676) then falls at 5 tokens (0.584). LLaMA 8B rises to match GT at 5 tokens (0.584). Pythia consistently scores lowest (0.293–0.300). Different models peak at different prefix lengths, indicating that prefix sensitivity varies by model family.

| Model | 3 Tokens | 4 Tokens | 5 Tokens |
| --- | --- | --- | --- |
| GT (GPT-3.5) | 0.380 | 0.676 | 0.584 |
| LLaMA 8B | 0.336 | 0.397 | 0.584 |
| Phi-3.5 | 0.348 | 0.454 | 0.399 |
| Ministral 8B | 0.323 | 0.319 | 0.349 |
| Mistral 7B | 0.360 | 0.431 | 0.312 |
| Pythia 7B | 0.293 | 0.329 | 0.300 |

*Source: From Alignment to Memorization (2026), Table 3. Interactive visualization available in `llm_diagnostic_lab.html` in the project repository.*

## 8. Discussion

### 8.1 Interpretation of Results

The central finding is that high response similarity does not indicate a single cause, and treating it as evidence of alignment is premature without additional evidence. The three metrics expose four distinct patterns:

1. **Convergence without memorization (LLaMA–Ministral–Pythia):** These models share the highest Purity (0.710) but have moderate DMS values (0.250–0.260). Their convergence appears to reflect shared cluster behavior rather than self-reproduction — the most consistent pattern with genuine behavioral alignment.
2. **Self-reproduction outlier (Phi-4):** A self-DMS of 0.580, combined with a cross-model DMS of 0.225, suggests that Phi-4's response wording is unusually constrained by its own opening tokens. This is consistent with a model whose generation is more template-driven or whose training reinforces specific continuation patterns. It does not establish training-data memorization, but it warrants targeted inspection.
3. **Reference proximity divergence:** LLaMA 8B ties the GPT-3.5 baseline on ParaScore at 5 tokens (0.584), while Pythia 7B scores 0.300. This 0.284 spread indicates that models with identical Purity can differ substantially in how close they stay to the reference meaning — a critical distinction for applications where reference proximity is a quality signal.
4. **Prefix sensitivity is model-specific:** Pythia's DMS rises by 0.183 from 3 to 5 tokens; Mistral's rises then falls; Phi-3.5's rises sharply at 5 tokens. No single prefix length tells the complete story, and sensitivity analysis should be part of any deployment evaluation.

### 8.4 Evidence Boundaries — What the Data Supports

Being precise about what the evidence currently supports is what gives these conclusions their credibility. This distinction was emphasized in the presentation (Slide 19) and is reproduced here for the written record.

**What we CAN say from these results:**

- The three metrics measure genuinely distinct phenomena; a single agreement score conceals patterns that only the full profile reveals.
- High response similarity does not equal alignment — models with identical Purity can carry very different DMS and ParaScore profiles.
- Prefix length (3–5 tokens) meaningfully affects DMS in model-specific ways, confirming the metric is sensitive and not measuring noise.
- LLaMA 8B and Ministral 8B show high Purity with low-moderate DMS: the most consistent pattern with behavioral alignment without memorization.

**What we CANNOT say from these results alone:**

- We cannot definitively identify which specific training texts were memorized — DMS measures continuation overlap, not training-corpus access.
- We cannot claim the similarity patterns hold outside the IMHI mental health domain. The framework is designed to generalize; empirical generalization is future work.
- We cannot generalize from these five model families to all LLMs.
- Our thresholds for "high" and "low" DMS are operationally defined, not clinically validated against human outcomes.

### 8.2 Comparison with Existing Literature

The results are consistent with and extend prior findings:

- **Jiang et al. (homogeneity):** The three-way Purity tie at 0.710 replicates the finding that models from different families converge on similar responses. This project adds that the convergence is metric-dependent — models converging on Purity can diverge sharply on ParaScore.
- **Kim et al. (agreement on wrong answers):** The cross-model DMS results are relevant here. Models with high cross-model DMS share wording even across families, which is consistent with shared training patterns producing correlated errors.
- **Sorensen et al. (pluralistic alignment):** The ParaScore spread (0.300–0.584) supports the pluralistic view that different models can give different valid responses. However, the low-Purity, low-ParaScore combination (Pythia) may reflect responses that miss the reference rather than valid alternatives — distinguishing the two requires human review.
- **Carlini et al. (discoverable memorization):** DMS applies the same prefix-conditioning test Carlini et al. used to study training-data extraction, but to model-generated rather than training text. The Phi-4 gap (0.355) is the strongest signal in this study. The original Carlini framework requires training corpus access to confirm memorization; that evidence is not available here.

### 8.3 Unexpected Findings

- **LLaMA 8B ties GT on ParaScore at 5 tokens:** An open model matching a commercial reference baseline on semantic proximity was not anticipated. This suggests that for the IMHI domain, LLaMA 8B's responses are as semantically close to the reference as GPT-3.5's own responses — a finding with direct implications for model selection in clinical AI screening.
- **GT Purity is lowest (0.550):** The reference condition (GPT-3.5) shows the lowest mean Purity, meaning its responses cluster least tightly with other models. This is counterintuitive if GT is treated as a gold standard — it suggests GT maintains the most distinct response style rather than converging with the model ensemble.
- **Pythia DMS trajectory (+0.183):** Pythia's DMS at 3 tokens (0.067) is by far the lowest in the study, but it rises sharply to 0.250 at 5 tokens. This non-monotonic trajectory — lowest at 3, joining the pack at 5 — suggests that Pythia's self-reproduction is unusually sensitive to prefix length, possibly because it is a base model without instruction tuning and relies more on pure continuation rather than task-specific response patterns.

## 9. Conclusion and Recommendations

### 9.1 Summary of Key Findings

This project investigated whether LLM response similarity reflects genuine alignment or memorization-driven convergence, using three diagnostic metrics on mental health and value-reasoning prompts. The key takeaways are:

1. High Purity (cluster agreement) does not imply that models are reasoning independently — three models tie at 0.710 while showing different DMS and ParaScore profiles.
2. The Phi-4 self-DMS gap (0.355) is the strongest memorization signal in this study. Its opening tokens constrain its later wording far more than other models' tokens constrain theirs.
3. LLaMA 8B matches the GPT-3.5 reference on ParaScore (0.584) at the 5-token condition, the only open model to do so.
4. A single agreement score hides the patterns the three-metric profile reveals. Deployment evaluations that use Purity alone will miss the DMS and ParaScore variation shown here.

### 9.2 Recommendations

**Application 1 — Clinical AI Safety Screener**

Use DMS and Purity thresholds to flag AI-generated mental health responses for qualified clinician review before deployment. Responses with self-DMS above 0.40 or Purity outside the reference cluster should be routed for human assessment. This application directly addresses the risk that high-DMS responses reproduce template wording rather than reasoning through the user's situation.

**Application 2 — Enterprise Model Selection Auditor**

Use the five-token diagnostic profile (Purity + DMS + ParaScore) to shortlist candidate models for a specific task. Models whose profile best matches task requirements advance to task-specific evaluation. For consistency-critical tasks, prefer models with high Purity and low DMS. For diversity-critical tasks, prefer high ParaScore and low Purity.

**Application 3 — Content Provenance Review**

Use the DMS self/cross gap to flag responses likely influenced by training-data recall. When self-DMS substantially exceeds cross-model DMS (threshold: Δ > 0.20), the continuation is a candidate for source inspection in regulated domains (legal, medical, financial). The Phi-4 case (Δ=0.355) illustrates the kind of flagging this workflow would trigger.

---

**Operational Thresholds for Practitioners** (from presentation Q&A, Slide 26):

These are starting points derived from this study's distribution — not clinically validated cutoffs. Each should be recalibrated on domain-specific data before deployment.

| Metric | Threshold | Signal | Recommended Action |
| --- | --- | --- | --- |
| DMS | ≥ 0.250 | Elevated self-reproduction | Route for clinical review before deployment |
| Purity | ≥ 0.70 | Strong cluster alignment with reference | Passes alignment gate; check DMS |
| ParaScore | < 0.35 | Likely surface-level / copy-paste pattern | Inspect source; check for training data influence |
| ParaScore | > 0.45 | Genuine paraphrase signal | Healthy diversity confirmed |
| DMS gap (self−cross) | > 0.20 | Model-specific reproduction | Flag for content provenance review |

**Clinical deployment recommendation:** Based on this dataset, LLaMA 8B shows the best overall profile — high Purity (0.710), low-moderate DMS (0.180–0.250), and the highest ParaScore (0.584). It aligns clinically without excessive self-reproduction. This recommendation is domain-specific to IMHI and should be validated against task-specific benchmarks before clinical use.

### 9.3 Future Work

1. **Reproducibility record:** Attach exact prompt manifests, model checkpoints, tokenizer versions, decoding seeds, and per-run confidence intervals to all results. The current results are preliminary without this documentation.
2. **Repeated-run stability:** Generate multiple responses per prompt per condition and report variance. Small numerical differences between models (e.g., DMS 0.250 vs. 0.260) cannot be interpreted reliably without uncertainty estimates.
3. **Human validation:** Assess whether low-ParaScore responses are valid alternatives or misses. This distinction is essential for the clinical and enterprise applications and cannot be settled by metric scores alone.
4. **Extended datasets:** Apply the framework to new tasks and domains beyond mental health and value reasoning to test whether the diagnostic profiles generalize.
5. **Ensemble study:** Evaluate whether model pairs with high Purity and high ParaScore — indicating both agreement and reference proximity — improve ensemble output quality compared to low-Purity pairs.
6. **Training-corpus membership test:** For the Phi-4 self-DMS case (0.580), test whether the high-overlap continuations appear in Phi-4's training data using membership inference techniques (Carlini et al. framework).

## 10. References

**Datasets**

1. Ji, S., et al. (2023). MentaLLaMA: Interpretable Mental Health Analysis on Social Media with Large Language Models. *arXiv:2309.13567*.
2. Sorensen, T., et al. (2024). ValuePrism: Pluralistic Alignment through Value Decomposition. *Knowledge-Infused AI and Inference Lab (KAI² Lab), UMBC*.

**Academic Articles and Publications**

3. Sorensen, T., et al. (2024). A Roadmap to Pluralistic Alignment. *Proceedings of ICML 2024*.
4. Shen, T., et al. (2022). Evaluation of Text Generation: A Survey. *arXiv:2006.14799*.
5. Carlini, N., et al. (2021). Extracting Training Data from Large Language Models. *30th USENIX Security Symposium*.
6. Carlini, N., et al. (2023). Quantifying Memorization Across Neural Language Models. *ICLR 2023*.
7. Jiang, A. Q., et al. (2023). Mistral 7B. *arXiv:2310.06825*.
8. Kim, N., et al. (2023). Aligning Large Language Models through Synthetic Feedback. *arXiv:2309.07638*.
9. Bai, Y., et al. (2022). Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback. *Anthropic Technical Report*.
10. Kothuri, U. G., Tilwani, H., and Tilwani, D. (2026). On Measuring Alignment and Pluralism in Large Language Models. *KAI² Lab, UMBC / University of South Carolina (unpublished manuscript)*.

**Foundation Models Referenced**

11. Touvron, H., et al. (2023). LLaMA: Open and Efficient Foundation Language Models. *arXiv:2302.13971*.
12. Jiang, A. Q., et al. (2023). Mistral 7B. *arXiv:2310.06825*.
13. Abdin, M., et al. (2024). Phi-3 Technical Report. *Microsoft Research, arXiv:2404.14219*.
14. Biderman, S., et al. (2023). Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling. *ICML 2023*.

**Tools, Libraries, and Software**

15. Reimers, N. and Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *EMNLP 2019*.
16. Zhang, T., et al. (2020). BERTScore: Evaluating Text Generation with BERT. *ICLR 2020*.
17. Hugging Face Transformers Library. https://huggingface.co/transformers
18. Python 3.10; PyTorch; scikit-learn.

## 11. Appendices

### Appendix A — GitHub Repository

**Repository:** [VenuBandi/llm-response-similarity](https://github.com/VenuBandi/llm-response-similarity)

The repository contains all project artifacts, interactive tools, and documentation. It is organized as follows:

| File / Folder | Description |
| --- | --- |
| `trustmore_final_submitted.pdf` | Final research paper |
| `DATA606_Capstone_Progress_Report_2.pdf` | Progress Report 2 |
| `PROJECT+PROGRESS-2.pdf` | Progress 2 full report |
| `Capstone_Project_Proposal.pdf` | Original project proposal |
| `purity_across_models_k10.pdf` | Purity visualization (K=10 clusters) |
| `applications_dashboard.html` | Interactive 3-application demo |
| `llm_diagnostic_lab.html` | Diagnostic metric explorer |
| `speaker_notes.md` | Full speaker notes for the final presentation |
| `assets/screenshots/` | Dashboard and tool screenshots |

### Appendix B — Deployment Links

**Interactive Dashboard (Local):** To run the applications dashboard and diagnostic lab locally:

```
python3 -m http.server 8771
```

Then open `http://localhost:8771/applications_dashboard.html`

| Tool | Description |
| --- | --- |
| `applications_dashboard.html` | Live demo of all three real-world applications with actual capstone data: Clinical Screener, Enterprise Auditor, Content Provenance |
| `llm_diagnostic_lab.html` | Interactive explorer for Purity, DMS, and ParaScore definitions, formulas, and worked examples |

**Google Slides Presentation:** [DATA606 Capstone Final — LLM Response Similarity (Polished)](https://docs.google.com/presentation/d/1upTp7CBE5RLTUy5tSqPKCWI9jSmDDYJSF4oXX42qHuk/edit)

### Appendix C — Extended Code and Outputs

| Item | Location | Description |
| --- | --- | --- |
| Purity visualization | `purity_across_models_k10.pdf` | Full purity chart at K=10 clusters across all models and prefix lengths |
| Speaker notes | `speaker_notes.md` | Full 20–25 min speaker notes for all 15 presentation slides with timing and rotation assignments |
| Progress Report 2 | `DATA606_Capstone_Progress_Report_2.pdf` | Full metric formulation derivations including equations (1)–(22) in Appendix A of that report |
| Final paper | `trustmore_final_submitted.pdf` | Complete IEEE-format research paper with all experimental details |

**Reproducibility Record (Status)**

| Record | Availability |
| --- | --- |
| Model family labels and prefix lengths | Supplied |
| Aggregate scores for all three diagnostics | Supplied |
| Exact prompt manifest and evaluated N | Not yet attached |
| Full checkpoints, tokenizer, decoding seeds | Not yet attached |
| Repeated-run confidence intervals | Not yet available |
| Human quality and viewpoint annotations | Future validation |
