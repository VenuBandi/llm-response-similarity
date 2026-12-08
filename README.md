# From Alignment to Memorization: Investigating the Factors Behind Similar Response Patterns in Large Language Models

**DATA 606 — Capstone in Data Science | UMBC | Fall 2026**

**Team:** Uma Gayatri Kothuri · Venu Bandi · Samruddhi Davkar · Sandeep Naidu Penta  
**Advisor:** Dr. Zeynep Kacar

---

## Overview

Large language models (LLMs) often produce strikingly similar responses to the same prompt — even when trained independently. This project investigates *why*: is it genuine alignment (models that truly "think alike"), or memorization of shared training data?

We build and validate three diagnostic metrics to distinguish between these two fundamentally different causes of response similarity.

---

## Research Question

> What technical and behavioral factors lead large language models to produce similar responses — and can we determine whether this stems from genuine alignment, memorization, or something else?

---

## Datasets

| Dataset | Description |
|---|---|
| **IMHI / MentaLLaMA** | 105,000 mental health instruction samples from 10 real-world datasets |
| **PRISM Alignment Dataset** | 8,011 conversation trees from 1,500+ participants across 75 countries and 21 LLMs |

---

## Our 3 Metrics

### 1. Purity Score
*"How similarly do two AI models think?"*  
Embeds all responses into a shared semantic space and measures how closely two models cluster around the same ideas. High purity = they think in similar ways.

### 2. Discoverable Memorization Score (DMS)
*"Is the model just copying?"*  
Reveals the first 3–5 tokens of a response as a prefix hint. If the model can recreate the rest — it memorized it. Scale: 0 (no memorization) to 1 (perfect recall).

### 3. ParaScore
*"Same meaning, different words?"*  
Combines semantic similarity (BERTScore) + response diversity (embedding distance). Separates genuine paraphrase from copy-paste similarity.

---

## Key Findings

- Agreement between LLMs can come from alignment **OR** memorization — our 3 metrics can now distinguish them
- **Ministral-Pythia** pair shows the strongest behavioral alignment (not just copying) — Purity ★ 0.710
- **Phi-3.5** shows the highest memorization (DMS = 0.300), suggesting heavy reliance on training data recall
- High Purity ≠ High Memorization: different mechanisms can produce similar-looking responses

---

## Use Case

A hospital wants to deploy an AI chatbot for mental health support. Our toolkit helps them determine: *which model truly understands — versus just copying from training data?*

By running all candidate models through our 3-metric pipeline, hospital teams can make evidence-based, safety-conscious model selection decisions.

---

## Repository Contents

| File | Description |
|---|---|
| `Capstone_Project_Proposal.pdf` | Original project proposal |
| `DATA606_Capstone_Progress_Report_2.pdf` | Progress Report 2 |
| `PROJECT+PROGRESS-2.pdf` | Project Progress 2 (full report) |
| `trustmore_final_submitted.pdf` | Final submitted report |
| `Capstone proposal.pptx` | Proposal presentation |
| `PROJECT PROGRESS-2.pptx` | Progress 2 presentation |
| `Project_Progress_Report.pptx` | Progress Report presentation |

---

## Google Slides Presentation

Final presentation deck (UMBC theme, Dec 9 2026):  
[View on Google Slides](https://docs.google.com/presentation/d/1hSlsL79bsOA1ni6YyG9hJseBY6rqSv_Cho2j7GnX9Dw/edit)
