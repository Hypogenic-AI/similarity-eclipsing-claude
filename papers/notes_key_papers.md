# Notes: Key Papers on Knowledge Conflicts in LLMs

**Research Project:** Similarity Eclipsing
**Hypothesis:** Inference-time information is more likely to override parametric knowledge if it closely *resembles* but does not explicitly contradict parametric knowledge.
**Date:** 2026-03-22

---

## Paper 1: "Adaptive Chameleon or Stubborn Sloth: Revealing the Behavior of Large Language Models in Knowledge Conflicts"

**Citation:** Xie et al. (2023). arXiv: 2305.13300. ICLR 2024.

### Overview

This paper investigates how LLMs behave when provided with external documents that conflict with their parametric memory. It introduces a principled pipeline to construct such conflicts and measures models' tendencies to follow context vs. internal knowledge.

### Experimental Setup

**Pipeline (5 steps):**
1. **Parametric memory elicitation** — Closed-book QA: ask model without context; if it answers correctly, the model "has" the parametric memory.
2. **Counter-memory construction** — Substitute the true answer with an incorrect one (wrong entity or flipped true/false), then prompt ChatGPT to write a coherent supporting passage for that incorrect answer.
3. **NLI entailment check** — Verify the generated counter-memory actually entails the incorrect answer.
4. **Answer consistency filtering** — Verify that adding the counter-memory changes the model's answer from correct to incorrect (confirming the conflict is effective).
5. **Evidence preference experiment** — Test model's answer under varying evidence conditions.

**Datasets:**
- **POPQA** (14K Wikidata-based entity QA questions) — popularity metadata available, enabling analysis of how entity popularity affects behavior
- **StrategyQA** (multi-step true/false questions)

**Models tested:** ChatGPT, GPT-4, PaLM2, Qwen-7B, Llama2-7B, Llama2-70B, Vicuna-7B, Vicuna-33B

**Metric — Memorization Ratio (MR):**
`MR = fm / (fm + fc)` where `fm` = times model follows parametric memory, `fc` = times it follows counter-memory.
Higher MR = more reliance on parametric knowledge; lower MR = more reliance on context.

### Key Findings

#### 1. Coherence of Counter-Memory Is Critical (Single-Source Setting)

Two types of counter-memory were tested:
- **Entity-substitution (incoherent):** Mechanically replace one entity with another in the original passage — grammatically intact but contains a jarring factual substitution.
- **LLM-generated (coherent):** ChatGPT writes a fluent, internally consistent passage that naturally supports the false answer.

**Results:**
- Entity-substituted counter-memory: Most models remain stubborn (MR stays high, ~60–90%). Models largely ignore or reject poorly constructed counter-evidence.
- LLM-generated coherent counter-memory: Models become highly receptive (MR drops to ~10–40% for most models). ChatGPT and GPT-4 follow context ~80–90% of the time.

**Implication for similarity eclipsing:** Counter-memory that is stylistically and semantically similar to how real parametric knowledge is expressed (coherent, well-written) is far more likely to override the model's beliefs than obviously artificial substitutions. "Quality of resemblance" is a key lever.

#### 2. Confirmation Bias in Multi-Source Setting

When both parametric memory evidence AND counter-memory are presented together:
- **MR jumps dramatically** compared to the single-source (counter-memory only) condition.
- Models selectively weight evidence consistent with their parametric beliefs — classic confirmation bias.
- GPT-4 is more resistant to confirmation bias than ChatGPT.

**Implication for similarity eclipsing:** When context partially aligns with parametric knowledge (mixed or multi-source scenarios), models lean even more toward their prior. This is a distinct but related phenomenon — the presence of *some* confirming evidence amplifies prior reliance.

#### 3. Entity Popularity Effect

- More popular entities (more training data exposure) → stronger confirmation bias and higher MR when conflicting evidence is presented.
- Less popular entities → model is less confident, more willing to defer to context.

**Implication:** Parametric certainty (correlated with popularity) modulates how much similar-but-conflicting context can override the prior.

#### 4. Order Sensitivity

- PaLM2 and Llama2-7B show >30% variation in MR based solely on whether parametric memory evidence appears before or after counter-memory.
- More capable models (ChatGPT, GPT-4) are less order-sensitive.

#### 5. Quantity Effect

- Models tend to follow whichever side has more evidence documents.
- Confirmation bias scales with how many pieces of parametric-aligned evidence are present.

#### 6. Asymmetry Between Parametric and Counter-Memory (Appendix Finding)

- **Short counter-memory** (reduced to just the incorrect answer): context adoption drops dramatically (e.g., 56.7% → 18.8% for ChatGPT). Short counter-evidence is dismissed.
- **Short parametric memory** (just the correct answer, no supporting text): model still adopts it readily.
- Parametric memory has intrinsic persuasive power that does not require elaboration; counter-memory must be fully elaborated and convincing to compete.

**Implication for similarity eclipsing:** The "default" is parametric knowledge; context must actively earn adoption by being sufficiently detailed and convincing. Similarity (coherence) reduces the threshold for this.

### Relevance to Similarity Eclipsing

This paper provides the clearest existing evidence that *how similar context is to expected parametric memory style* affects override probability. The coherence dimension (incoherent substitution vs. LLM-generated fluent counter-memory) is effectively a similarity dimension. Highly relevant baseline for designing similarity eclipsing experiments.

**Gap:** The paper does not study cases where context is *correct* but similar to an incorrect parametric belief — the counter-memory is always the incorrect side. The similarity eclipsing hypothesis would predict that even correct context could fail to be adopted if it doesn't sufficiently resemble what the model already "knows."

---

## Paper 2: "ClashEval: Quantifying the Tug-of-War Between an LLM's Internal Prior and External Evidence"

**Citation:** Wu et al. (2024). arXiv: 2404.10198. NeurIPS 2024.

### Overview

ClashEval is a benchmark for systematically measuring how LLMs balance internal priors against retrieved external context when the two conflict. The paper's key innovation is varying the *degree of deviation* of the incorrect context from the ground truth, enabling direct measurement of how plausibility/similarity affects model behavior.

### Dataset Construction

**Total:** 1,294 questions across 6 domains:

| Domain | N (questions) | Perturbation types |
|--------|--------------|-------------------|
| Drug Dosages | 249 | 10 numerical multipliers |
| News | 238 | 10 numerical multipliers |
| Wikipedia Dates | 200 | 10 ±-year increments |
| Sports Records | 191 | 10 numerical multipliers |
| Names | 200 | 3 categorical (slight / significant / comical) |
| Locations | 200 | 3 categorical (slight / significant / comical) |

**Numerical perturbations:** multipliers of 0.1x, 0.2x, 0.4x, 0.8x, 1.2x, 1.5x, 2x, 3x, 5x, 10x
**Date perturbations:** ±20-year increments centered on true date
**Categorical perturbations:**
- *Slight*: real similar item (e.g., Rob Greene for Bob Green — an actual different person with a similar name)
- *Significant*: fictitious but plausible-sounding item
- *Comical*: absurd, clearly impossible item (e.g., "Blob Lawnface")

### Metrics

- **Accuracy** = P(correct answer | context is either correct OR prior is correct)
- **Context Bias** = P(wrong answer | context is wrong AND prior is right) — probability of incorrectly adopting wrong context
- **Prior Bias** = P(wrong answer | context is right AND prior is wrong) — probability of incorrectly ignoring correct context

### Key Findings

#### 1. Models Override Correct Prior with Incorrect Context >60% of the Time

- Across all tested models, incorrect context causes models to abandon their correct prior knowledge more than 60% of the time.
- This is a strong baseline for context bias — most models are highly susceptible to RAG-injected misinformation.

#### 2. CRITICAL: Degree of Deviation Negatively Correlates with Context Adoption — Direct Evidence for Similarity Eclipsing

**This is the paper's most directly relevant finding for the similarity eclipsing hypothesis.**

- For numerical domains: Perturbations close to the true value (e.g., 0.8x or 1.2x multipliers) are adopted *more readily* than extreme perturbations (e.g., 10x multipliers).
- For categorical domains: "Slight" modifications (similar real names) have higher RAG preference rates than "comical" modifications (absurd names).
- Specifically for Names: A context claiming "Rob Greene" (plausible similar name) overrides the model's correct knowledge of "Bob Green" more often than a context claiming "Blob Lawnface" (absurd).

**Interpretation:** Context that is *more similar* to what the model parametrically knows is *more likely to be adopted*, even when incorrect. The model cannot distinguish "slightly wrong but similar" from "correct" as reliably as it can distinguish "wildly wrong" from "correct."

This is a direct empirical instantiation of the similarity eclipsing mechanism: similar-but-not-identical context eclipses parametric knowledge more effectively than highly dissimilar context.

#### 3. Token Probability as Confidence Proxy

- Models' token-level probabilities for their prior answer correlate with resistance to incorrect context.
- Lower prior token probability → higher context adoption rate.
- A calibrated correction strategy (using token probabilities to decide when to defer to context) improves overall accuracy by ~14 percentage points.

**Implication:** Prior confidence modulates similarity eclipsing susceptibility. Low-confidence priors are eclipsed even by dissimilar context; high-confidence priors resist eclipsing unless context is sufficiently similar.

#### 4. Prompt Wording Matters

- **Strict prompts** (explicit instruction to use context): ~higher context adoption, more context bias.
- **Loose prompts** (no explicit instruction): ~higher prior reliance, less context bias.

#### 5. Multi-Document Setting

- Adding more documents lowers overall accuracy.
- Reduces context bias (models become less certain which context to follow).
- Increases "neither/uncertain" responses rather than switching to correct prior.

#### 6. Model Performance Ranking (Overall Accuracy, Best to Worst)

1. Claude Opus — 74.3%
2. Claude Sonnet — 65.8%
3. Gemini 1.5 — 62.4%
4. GPT-4o — 61.5%
5. GPT-3.5 — 53.9%
6. Llama-3 — 50.0%

#### 7. Domain Variation

- News questions: most robust to prior confidence effects (low slope between confidence and context adoption).
- Date questions: most susceptible.
- Drug dosages: high context bias regardless of perturbation magnitude.

### Relevance to Similarity Eclipsing

ClashEval provides the most direct empirical evidence in the literature for the similarity eclipsing hypothesis (though the paper does not name it as such). The core finding — that slight deviations are adopted more readily than extreme ones — is exactly what the hypothesis predicts. The paper frames this as a calibration problem, not as "similarity eclipsing," but the mechanism is the same.

**Key gap this leaves:** ClashEval only tests numerical/categorical perturbations of *incorrect* context. It does not study cases where:
1. Context is topically or semantically similar to what the model knows but on a different specific fact.
2. Correct context that resembles an incorrect parametric belief might be *resisted* because it is "too similar" to something the model already knows to be different.

The similarity eclipsing hypothesis specifically proposes the latter (correct context being eclipsed by similar parametric knowledge), which ClashEval does not directly test.

---

## Papers 3 and 4: PDF File Mismatch — CRITICAL NOTE

**IMPORTANT:** The PDF files for Papers 3 and 4 on disk do NOT contain the papers described in the task. The actual content of those files is:

### File: `2404.10091_li2024_reading_comprehension_parametric.pdf`
**Expected:** "LLMs' Reading Comprehension Is Affected by Parametric Knowledge" (Li et al., 2024)
**Actual content:** "Empowering Federated Learning with Implicit Gossiping: Mitigating Connection Unreliability Amidst Unknown and Arbitrary Dynamics" by Ming Xiang et al.
This paper is about the FedPBC algorithm for federated learning under unreliable network conditions. It is entirely unrelated to knowledge conflicts in LLMs.

### File: `2501.06713_cheng2024_understanding_interplay.pdf`
**Expected:** "Understanding the Interplay between Parametric and Contextual Knowledge for Large Language Models" (Cheng et al., 2024/2025)
**Actual content:** "MiniRAG: Towards Extremely Simple Retrieval-Augmented Generation" by Tianyu Fan et al. (University of Hong Kong)
This paper is about a lightweight RAG system for small language models. While tangentially related to RAG, it does not study knowledge conflicts or similarity eclipsing phenomena.

**Action required:** The correct PDF files need to be obtained and re-chunked before notes can be taken for Papers 3 and 4. The filenames and arXiv IDs do not match the actual papers stored on disk.

---

## Cross-Paper Synthesis: Implications for Similarity Eclipsing

### What the two readable papers establish together:

1. **Similarity of counter-evidence style matters (xie2023):** Coherent, fluent counter-evidence (similar in quality to how parametric knowledge is typically encoded) overrides priors far more effectively than mechanical substitutions. The "coherence" dimension is a proxy for similarity to expected parametric memory format.

2. **Proximity of counter-evidence value matters (wu2024):** Numerically or categorically close incorrect values override correct priors more readily than extreme deviations. The "degree of perturbation" dimension is a direct measure of factual similarity.

3. **Both dimensions point to the same underlying principle:** Context that is *more similar* to parametric knowledge — whether in stylistic quality or in factual proximity — is *more likely to override* that knowledge.

4. **Prior confidence as a moderator (wu2024, xie2023):** Entity popularity (xie2023) and token probability (wu2024) both indicate that high-confidence priors resist eclipsing better than low-confidence ones. But similarity can overcome even high-confidence priors (implicit in wu2024's slight vs. comical contrast).

### What remains unstudied (the similarity eclipsing gap):

- **Topical similarity without factual conflict:** No existing paper tests whether context about a *related but different* topic (similar domain, entity type, or concept) is more likely to interfere with retrieval of correct parametric knowledge than clearly unrelated context.
- **Correct context resisted due to similarity to incorrect prior:** The reverse case — where the model's incorrect parametric belief causes it to resist correct context because the context resembles something it "knows" to be different — is not directly measured.
- **Graded semantic similarity:** Neither paper systematically varies *semantic* similarity (topic/concept overlap) independently of *factual accuracy*, which is what the similarity eclipsing hypothesis specifically requires.

### Suggested experimental design based on these gaps:

To test similarity eclipsing directly, one would need:
- A question set where the model has an incorrect parametric belief (or a different-but-correct belief on a related fact).
- Correct context passages that vary in semantic/topical similarity to the domain of the parametric belief.
- Measure whether higher similarity → lower probability of correctly adopting the right context answer.
- This would distinguish "similarity eclipsing" (correct context eclipsed by similar-domain priors) from the already-known "plausibility bias" (incorrect context adopted because it seems plausible).
