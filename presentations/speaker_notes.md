# Speaker Notes — Final Presentation
# From Alignment to Memorization: Investigating the Factors Behind Similar Response Patterns in Large Language Models
# DATA 606 Capstone | UMBC | December 9, 2026

---

## Slide 1 — Title Slide

Hello everyone. My name is Venu Bandi, and I'm presenting on behalf of our team — Uma Gayatri Kothuri, Samruddhi Davkar, Sandeep Naidu Penta, and myself.

Our project is titled "From Alignment to Memorization: Investigating the Factors Behind Similar Response Patterns in Large Language Models."

The core question we set out to answer is simple: when different AI models give very similar answers to the same question — is that because they genuinely think alike, or because they all memorized the same patterns from training data?

Today we'll walk you through how we investigated that question, what metrics we built to answer it, and what we found.

---

## Slide 2 — Agenda

Here is the structure of our presentation.

We'll start with an introduction to the problem and what motivated this research. Then we'll walk through our data, our methodology — the three metrics we built — followed by our results, and close with a real-world use case that answers the question: how is this actually useful?

---

## Slide 3 — What Are We Investigating?

Our research question is: what technical and behavioral factors lead large language models to produce similar responses — and is that similarity driven by genuine alignment, memorization, or something else?

We can break the factors into three categories. Technical factors relate to the model architecture and training setup. Textual factors concern how the prompt is worded. Generation-related factors concern the conditions under which the model produces its output.

The reason this matters is that AI is increasingly deployed in sensitive domains like mental health counseling. If two models agree only because they memorized the same training text — not because they reason similarly — that is a safety concern. Agreement looks the same on the surface whether it comes from alignment or memorization.

Our goal was to build diagnostic tools that can tell the difference.

---

## Slide 4 — Dataset: Where Our Data Comes From

We used two datasets.

The primary dataset is IMHI, also known as MentaLLaMA. It contains 105,000 mental health instruction samples drawn from 10 real-world sources. This dataset includes GPT-3.5 as the ground truth reference, and covers a wide range of mental health topics.

The supporting dataset is PRISM — 8,011 conversation trees from more than 1,500 participants across 75 countries, with responses from 21 large language models and human preference ratings.

We chose both because they give us complementary strengths. IMHI gives us scale in a sensitive, high-stakes domain. PRISM gives us human judgment and cross-cultural diversity to test whether our metrics hold up across very different contexts.

---

## Slide 5 — Exploratory Analysis & Key Visuals (Section Header)

Now let's look at what the data actually shows us — and why this problem is real.

---

## Slide 6 — What Does "Similar" Look Like?

Let me show you a concrete example.

We gave this prompt to three different models: "I've been feeling very anxious lately and I can't sleep. What should I do?"

Look at the three responses. LLaMA 8B says: try a consistent bedtime routine, relaxation techniques, and speak with a mental health professional. Mistral 7B says: try breathing exercises before bed, reduce caffeine, consider reaching out to a therapist. Pythia 7B says: try building healthy sleep habits, calming techniques like deep breathing, and talk to a professional.

Three different models. Three different training pipelines. But strikingly similar advice — almost the same structure, the same recommendations, in the same order.

Is this genuine alignment — models that have learned that this is good mental health advice? Or is it memorization — models reproducing patterns from the same underlying training data?

That question is exactly what our project investigates.

---

## Slide 7 — Similarity Patterns Across Models

Across the full dataset, we observe consistent patterns of similarity between specific model pairs.

Some pairs are almost always in agreement. Others diverge more frequently. The key insight is that the similarity is not uniform — certain models cluster together while others remain more independent in their outputs.

This tells us that there is structure to the similarity, and that structure is worth investigating. Not all agreement is equal.

---

## Slide 8 — Methodology (Section Header)

Now I'll hand it over to my teammate to walk through our methodology — specifically the three metrics we designed to diagnose these patterns.

*(Handoff to next speaker)*

---

## Slide 9 — Our 3 Measuring Tools

We built three metrics, each designed to capture a different dimension of response similarity.

**Purity Score** answers the question: how similarly do two models think? It embeds all responses into a shared semantic vector space and measures how tightly two models cluster around the same meanings. High purity means they reason in similar ways. Low purity means their responses are genuinely diverse.

**Discoverable Memorization Score, or DMS**, answers: is the model just copying? We reveal the first three to five tokens of a response as a prefix hint. If the model can recreate the rest of the response from that hint — it memorized it. The score runs from zero, meaning no memorization, to one, meaning perfect recall.

**ParaScore** answers: same meaning, different words? It combines semantic similarity using BERTScore with response diversity using embedding distance. This separates genuine paraphrase — where the model expresses the same idea in its own way — from copy-paste similarity where the model reproduces training text almost verbatim.

The critical insight is that a model can score high on Purity but low on DMS. That means it aligns behaviorally without memorizing. These three metrics together give us a complete diagnostic picture.

---

## Slide 10 — Our Pipeline

Our evaluation pipeline runs in five steps.

First, we feed the same prompts to all candidate models and collect their responses. Second, we compute Purity to identify which model pairs cluster semantically. Third, we run the DMS test — prefix revelation — to check for memorization. Fourth, we compute ParaScore to assess whether agreement comes from meaningful paraphrase or surface-level copying. Fifth, we interpret the combination of all three scores to draw conclusions about why the models agree.

The pipeline is designed to be reusable. It can be applied to any domain where model diversity and safety matter.

---

## Slide 11 — Results (Section Header)

Here is what we found.

---

## Slide 12 — Results: Purity Score

The Purity Score results reveal clear clustering patterns across model pairs.

The highest Purity score is 0.710, achieved by the Ministral 8B and Pythia 7B pair. This is marked with a star in the table. These two models are semantically the most similar — they cluster most tightly around the same meanings when given the same prompts.

Other pairs show lower purity, indicating more genuine diversity in their reasoning. The variation across pairs confirms that similarity is not universal — it is concentrated in specific model combinations.

---

## Slide 13 — DMS: Memorization Score by Model

The DMS results show a different picture.

Phi-3.5 scores the highest at 0.300, meaning it reproduces the most memorized content when given a prefix hint. It is the most memorization-prone model in our study.

By contrast, GT — GPT-3.5 — scores the lowest at 0.169. It generates the most novel, non-reproduced responses.

Ministral and Pythia — the pair with the highest Purity — score 0.260 and 0.250 on DMS respectively. They are not the most memorization-prone. This is the key finding: their similarity comes from behavioral alignment, not copying.

---

## Slide 14 — Use Case: How Is This Actually Useful?

Let me bring this back to a real scenario.

A hospital wants to deploy an AI chatbot for mental health support. They have multiple models to choose from. The question they face is: which model is actually safe? Which one genuinely understands — versus just reproducing memorized text?

Using our toolkit, they would feed the same set of mental health prompts to all candidate models. Compute Purity to see which models share similar response patterns. Run DMS to flag models that are reproducing memorized text rather than reasoning. Compute ParaScore to confirm models that maintain clinical meaning with healthy diversity.

What we found: the Ministral-Pythia pair shows strong alignment across all three metrics — high Purity, moderate DMS, consistent ParaScore. Their similarity is behavioral, not copying. A hospital could use our toolkit to make an evidence-based model selection decision.

This framework applies to any high-stakes domain — healthcare, legal services, education, finance — anywhere model diversity and safety matter.

---

## Slide 15 — Conclusion, Limitations & Future Work

To summarize our key findings:

Agreement between LLMs can come from alignment or memorization — and our three metrics can now distinguish between them. The Ministral-Pythia pair shows the strongest behavioral alignment. High Purity does not equal high memorization — different mechanisms produce similar-looking outputs. And scores vary meaningfully across prefix lengths from three to five tokens, confirming that our metrics are sensitive and meaningful.

Our limitations: results are preliminary, confidence intervals and exact prompt counts are not yet finalized. Human judgment has not been incorporated into evaluation. Clinical appropriateness of responses has not been formally assessed. And metric interpretations need validation against human annotations.

For future work, we plan to add human evaluation, identify specific prompt features that drive model agreement, and test whether these metrics generalize to other domains beyond mental health.

Thank you. We're happy to take questions.

---

*Total estimated speaking time: 20–25 minutes*
*Speaker assignments: Samruddhi — Opening | Sandeep — Dataset & LLMs | Venu + Gayatri — Methodology, Results, Reasoning | Samruddhi — Limitations | Sandeep — Future Work*
