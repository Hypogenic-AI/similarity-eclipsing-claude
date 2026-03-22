# Notes: Knowledge Conflicts for LLMs: A Survey
**Citation:** Xu, Qi, Guo, Wang, Wang, Zhang, Xu (2024). "Knowledge Conflicts for LLMs: A Survey." arXiv:2403.08319v2 [cs.CL] 22 Jun 2024.
**Authors:** Rongwu Xu, Zehan Qi (Tsinghua), Zhijiang Guo (Cambridge), Cunxiang Wang, Yue Zhang (Westlake), Hongru Wang (CUHK), Wei Xu (Tsinghua).
**GitHub:** https://github.com/pillowsofwind/Knowledge-Conflicts-Survey

---

## 1. Overview and Motivation

LLMs possess **parametric knowledge** (encoded in weights during pretraining) and also consume **contextual knowledge** at inference time (user prompts, dialogue history, retrieved documents). The tension between these two sources gives rise to *knowledge conflicts*.

The paper is framed around a lifecycle view: conflicts are both a *cause* (inducing downstream behaviors like hallucination) and an *effect* (emerging from the complex, inconsistent nature of training data and the world). The survey goes beyond cataloguing works to analyze causes, behaviors, and solutions.

---

## 2. Taxonomy of Knowledge Conflicts

Three orthogonal types, each with distinct causes and solution families:

### 2.1 Context-Memory Conflict (CM)
Conflict between **what the context says** and **what the model's parameters encode**.

- **Most extensively studied** of the three types.
- Arises naturally in RAG settings and temporal knowledge updating.
- Two primary causes (§ 2.1):
  - **Temporal misalignment**: model trained on past data; deployed context reflects newer reality. Expected to worsen as pretraining costs increase (Kaplan et al., 2020).
  - **Misinformation pollution**: adversarially or accidentally false context injected via retrieval or user conversation (prompt injection attacks, fake Wikipedia articles).

### 2.2 Inter-Context Conflict (IC)
Conflict **among multiple pieces of contextual knowledge** (e.g., retrieved documents disagree with each other).

- Accentuated by RAG: pulling documents from the web introduces inconsistencies among them.
- Two primary causes:
  - **Misinformation** among documents (fake news, AI-generated content).
  - **Outdated information** (documents from different timestamps coexist in retrieval results).

### 2.3 Intra-Memory Conflict (IM)
Conflict **within the model's parametric knowledge itself**: the model gives different answers to semantically equivalent but syntactically distinct queries.

- Three primary causes:
  - **Bias in training corpora**: internet-crawled data contains inaccuracies; LLMs encode superficial associations and spurious correlations rather than underlying knowledge, leading to different outputs for differently phrased prompts.
  - **Decoding strategy**: stochastic sampling (top-p, top-k) introduces randomness; the left-to-right generation pattern means early random choices cascade into entirely different outputs.
  - **Knowledge editing**: post-hoc edits to model weights cause inconsistency; edited knowledge may not generalize across rephrasings or related facts.

---

## 3. Analysis of Model Behaviors Under Conflicts

### 3.1 Context-Memory Conflict Behaviors

The central question: does the model favor context or parametric knowledge? The answer is: **it depends on the nature of the conflict**.

**ODQA studies:**
- **Longpre et al. (2021)**: Entity substitution approach (swap named entity in gold document to alternate entity). Finding: models *over-rely on parametric knowledge*. [Note: This is a crude, incoherent substitution method.]
- **Chen et al. (2022)**: Similar setup but using multiple evidence passages. Finding: models *predominantly rely on contextual knowledge* in best-performing settings. They attribute Longpre et al.'s conflicting result to: (a) entity substitution **reduces semantic coherence** of the perturbed passage, and (b) they used multiple passages (vs. Longpre's single passage).
- **Tan et al. (2024)**: Examines blending of retrieved vs. generated contexts. Finding: models **favor parametric knowledge**, influenced by the **greater resemblance of generated contexts to input questions** and the often incomplete nature of retrieved information. **(CRITICAL for similarity eclipsing hypothesis)**

**General studies:**
- **Xie et al. (2023)**: Use LLMs to generate conflicting context alongside memorized knowledge. Findings:
  - LLMs are **highly receptive to external evidence** when it is **coherent and convincing**, even when conflicting with parametric knowledge.
  - LLMs also show strong **confirmation bias**: tendency to favor information **consistent with internal memory**, even when confronted with conflicting external evidence.
  - The key moderator is **semantic coherence and compellingness** of the conflicting context.
- **Wang et al. (2023h)**: LLMs perform well at detecting *existence* of conflict but struggle to identify *specific conflicting segments* or produce disentangled answers.
- **Ying et al. (2023)**: LLMs are highly susceptible to misleading prompts, especially for commonsense knowledge. Categorizes behavior as intuitive, dependent, or rational (cognitive theory framework).
- **Qian et al. (2023)**: Using knowledge graphs. LLMs often deviate from parametric knowledge when presented with **direct conflicts** or **detailed contextual changes**.
- **Xu et al. (2023)**: LLMs tend to favor **logically structured knowledge**, even when it contradicts factual accuracy.

**The key Remarks from the paper (§ 2.2):**
> "No definitive rule exists for whether a model prioritizes contextual or parametric knowledge. Yet, knowledge that is **semantically coherent, logical, and compelling** is typically favored by models over generic conflicting information."

This is the most important behavioral finding for the similarity eclipsing hypothesis — coherence and plausibility of the conflicting information modulates which source wins.

**Quantitative results (Table 2):**
- Xie et al. (2023): For **entity substitution-based** counter-memory, only ChatGPT, GPT-4, and PaLM2 have >60% probability of choosing parametric memory. For **generation-based** counter-memory (semantically coherent), **all models have >80% probability of choosing context knowledge**.
  - This is directly relevant: semantically coherent (generated) conflicts override parametric knowledge far more reliably than incoherent (substitution-based) conflicts.
- Pan et al. (2023b): Misinformation in context degrades performance **up to 87%** on NQ and CovidNews.
- Xu et al. (2023): As counter-memory contexts accumulate across dialogue turns, belief alteration spans 20.7% to 78.2%.

### 3.2 Inter-Context Conflict Behaviors

- **Chen et al. (2022)**: Inconsistencies across knowledge sources have **minimal effect on model confidence levels**. Models favor context directly pertinent to the query and context aligning with parametric knowledge.
- **Xie et al. (2023)**: LLMs show **significant bias toward evidence that aligns with parametric memory**. Also show predisposition toward entities of **higher popularity** and answers corroborated by **larger volume of documents**. Significant sensitivity to **order** of document presentation.
- **Jin et al. (2024a)**: As conflicting hops increase, reasoning difficulty increases. LLMs favor evidence appearing **most frequently** in context. Show confirmation bias for external information aligning with internal memory.
- **Wan et al. (2024)**: Models heavily prioritize **relevance to the query** but overlook stylistic features humans use for credibility (scientific references, neutral tone).
- **Detection ability**: Models struggle to identify contradictions; GPT-4 has >70% accuracy on CONTRADOC but others <50%. Subjective/emotional contradictions are especially hard.

### 3.3 Intra-Memory Conflict Behaviors

- **Elazar et al. (2021)**: BERT, RoBERTa, ALBERT show poor consistency on knowledge triples (50-60% accuracy).
- **Zhao et al. (2023b)**: GPT-4 has ~13% inconsistency rate on Commonsense QA; ~32% inconsistency in FaVIQ. LLMs are **more likely to produce inconsistencies for uncommon knowledge**.
- **Li et al. (2023c)**: Correct knowledge is stored in parameters but may not be expressed during generation. Found a **40% disparity** between knowledge probe accuracy and generation accuracy — the model "knows" the answer but doesn't always say it.
- **Chuang et al. (2023)**: Factual knowledge concentrated in specific transformer layers; different layers have inconsistent knowledge.
- **Cross-lingual**: Knowledge stored separately for different languages; no improvement in cross-lingual consistency with model scale (Qi et al., 2023).

---

## 4. Datasets and Benchmarks

Table 1 summarizes all major datasets:

| Dataset | Type | Method | Base Dataset | Size | Notes |
|---|---|---|---|---|---|
| Xie et al. (2023) | CM | Generative (LLM) | PopQA, STRATEGYQA | 20,091 | Uses LLM to generate coherent conflict context |
| KC / Wang et al. (2023h) | CM | Substitution | LLM-generated | 9,803 | |
| KRE (2023) | CM | Generative | MuSiQue, SQuAD2.0, ECQA, e-CARE | 11,684 | |
| Farm (2023) | CM | Generative | BoolQ, NQ, TruthfulQA | 1,952 | |
| Tan et al. (2024) | CM | Generative | NQ, TriviaQA | 14,923 | |
| WikiContradiction (2021) | IC | Human | Wikipedia | 2,210 | |
| ClaimDiff (2022) | IC | Human | N/A | 2,941 | |
| Pan et al. (2023a) | IC | Gen+Sub | SQuAD v1.1 | 52,189 | Fake Wikipedia injection |
| CONTRADOC (2023a) | IC | Generative | CNN-DailyMail, NarrativeQA, WikiText | 449 | |
| CONFLICTINGQA (2024) | IC | Generative | N/A | 238 | Real Google search results |
| PARAREL (2021) | IM | Human | T-REx | 328 | Paraphrase probing |

**Critical methodological note** (Table 1, footnote 3): When using CM datasets, "conflicts arise from the specific model's parametric knowledge, which can differ across models. Therefore, selecting a subset of the dataset that aligns with the tested model's knowledge is crucial." This makes CM evaluation model-specific.

**Key methodological distinction — how conflicts are crafted:**
- **Entity substitution (Sub)**: Replace named entities with alternates. Creates incoherent, semantically degraded conflicts. Tends to show models resisting context (over-relying on parametric).
- **Generative (Gen)**: Use LLM to write coherent, plausible conflicting text. Creates semantically coherent conflicts. Tends to show models being overridden by context.
- **Human annotation (Hum)**: Most ecologically valid but smallest scale.

---

## 5. Methods for Measuring Context vs. Parametric Reliance

### 5.1 Behavioral Measures

1. **Choice rate / accuracy**: Does the model answer according to context or memory? Measured by comparing model output to the correct parametric answer vs. the (conflicting) contextual answer.
2. **Belief alteration tracking** (Xu et al., 2023): In multi-turn dialogue, track cumulative proportion of models that shift their stated belief as conflicting context accumulates.
3. **Confidence/logit analysis**: Jin et al. (2024a) and Xu et al. (2023) examine model logit distributions under conflict rather than just final outputs.
4. **Contradiction detection accuracy**: Does the model correctly identify that a conflict exists? Wang et al. (2023h) find models can detect existence but not pinpoint specifics.
5. **Consistency probing** (Elazar et al., 2021): Present semantically equivalent queries in different surface forms; measure answer consistency.

### 5.2 Mechanistic / Interpretability Approaches

- **Knowledge probing vs. generation gap** (Li et al., 2023c): Use linear probes on internal representations to measure what the model "knows" vs. what it generates. Found 40% gap.
- **Layer-wise analysis** (Chuang et al., 2023 / DoLa; Li et al., 2023c / ITI): Factual knowledge concentrated in specific layers; different layers encode conflicting information.
- **Attention head analysis** (Jin et al., 2024b): Identified "memory heads" (recall parametric knowledge) and "context heads" (retrieve contextual knowledge) with **opposite effects in later layers**. Used this for Pruning Head via Path Patching to resolve conflicts.
- **Information flow analysis** (Jin et al., 2024b): Traces how information propagates through the network during conflict resolution.

### 5.3 Key Moderating Variables Identified

The survey identifies these factors as modulating which source (context or parametric) wins:
1. **Semantic coherence** of the conflicting context (most important; coherent = context wins)
2. **Logical structure** of the information (logically structured = favored)
3. **Number/volume** of supporting documents (more = favored)
4. **Entity popularity** in training data (more popular = harder to override)
5. **Presentation order** of documents
6. **Single vs. multiple evidence passages**
7. **Direct vs. indirect conflict** (detailed contextual changes more easily override parametric)
8. **Knowledge frequency** in training (uncommon knowledge = more inconsistent)

---

## 6. Solutions Taxonomy

### 6.1 Context-Memory Conflict Solutions

**Faithful to Context** (trust the context):
- **KAFT** (Li et al., 2022a): Fine-tuning with counterfactual and irrelevant contexts to build controllability and robustness.
- **TrueTeacher** (Gekhman et al., 2023): LLM-annotated summaries for factual consistency training.
- **K-DIAL** (Xue et al., 2023): Direct knowledge enhancement + RL for factual consistency in dialogue.
- **OPIN** (Zhou et al., 2023d): Prompting with opinion-based prompts and counterfactual demonstrations. Reduces parametric knowledge reliance by 32-57% across settings.
- **CAD** (Shi et al., 2023a): Context-Aware Decoding — amplifies difference in output probabilities with vs. without context. Improves GPT-Neo 20B by 54.4% on MemoTrap, 128% on NQ-SWAP.
- **CuQA** (Lee et al., 2022a): Plug-and-play modules for continuously updating knowledge.
- **ICLM** (Shi et al., 2023b): Pre-training for long, multi-document contexts.
- **Zhang and Choi (2023)**: Predict fact validity/duration to discard outdated facts.

**Discriminating Misinformation** (trust the parametric):
- **Pan et al. (2023b)**: Vigilant prompting (system prompt alerting model to potential misinformation).
- **Xu et al. (2023)**: System prompt instructing model to verify memorized knowledge before responding.
- **Weller et al. (2022)**: Query augmentation + Confidence from Answer Redundancy (cross-verify across diverse retrieved passages).
- **Hong et al. (2023)**: Fine-tune discriminator LM + prompting to identify perturbed documents; achieves ~80% F1.

**Disentangling Sources**:
- **DisentQA** (Neeman et al., 2022): Predicts two answers — one from context, one from parametric.
- **Wang et al. (2023h)**: Three-step: detect conflict, identify conflicting segment, generate disentangled response. Achieves >80% F1 on conflict detection.

**Improving Factuality**:
- **COMBO** (Zhang et al., 2023e): Pairs compatible generated+retrieved passages; uses discriminators on silver labels.
- **CD²** (Jin et al., 2024a): Contrastive decoding maximizing difference between logits under conflict.

### 6.2 Inter-Context Conflict Solutions

**Eliminating Conflict**:
- Specialized: PCNN (Hsu et al., 2021), topological analysis (Wu et al., 2022), linguistic knowledge integration (Pielka et al., 2022).
- General: Factool (Chern et al., 2023), FactLlama (Cheung and Lam, 2023), weak supervision credibility (Leite et al., 2023).

**Improving Robustness**:
- Hong et al. (2023): Discriminator fine-tuning.
- CAR / Weller et al. (2022): Query augmentation.

### 6.3 Intra-Memory Conflict Solutions

**Improving Consistency**:
- Consistency loss (Elazar et al., 2021).
- Generator-validator consistency training (Li et al., 2023d): Only 50% consistent for Alpaca-30B.
- Dictionary-based plug-in for symbolic meaning (Jang and Lukasiewicz, 2023).
- Output ensemble / ConCoRD (Mitchell et al., 2022): Base model + relation model evaluating logical coherence.
- Zhao et al. (2023b): Rephrase questions, cluster answers, detect divergence.

**Improving Factuality**:
- **DoLa** (Chuang et al., 2023): Contrastive decoding between premature and mature transformer layers.
- **ITI** (Li et al., 2023c): Inference-Time Intervention — identifies attention heads with high truthfulness linear probing accuracy, shifts activations toward truth-correlated direction.

---

## 7. Challenges and Future Directions (§ 5)

These are directly relevant for research design on similarity eclipsing:

1. **Knowledge Conflicts in the Wild**: Current studies use artificially constructed conflicts; real-world RAG conflicts from actual web search are understudied. Wan et al. (2024) is a first step with real Google results. Artificially constructed findings may not transfer to practical applications.

2. **Solution at a Finer Resolution**: No one-size-fits-all solution. Proposed nuances:
   - Nature of the query (subjective/debatable queries naturally lead to conflict).
   - Source of conflicting information (misinformation vs. outdated vs. partially correct).
   - User expectations (single answer vs. multiple perspectives).

3. **Evaluation on Downstream Tasks**: Most work uses narrow QA benchmarks (NQ-Open, TriviaQA, PopQA, STRATEGYQA). Impact on legal, medical, financial, educational applications understudied.

4. **Interplay among Conflicts**: Almost no work on how intra-memory conflict interacts with the other two types. Knowledge circuits (Chughtai et al., 2024; Huang et al., 2023) are underexplored.

5. **Explainability**: Most analysis is at output level; internal mechanisms (attention heads, neuron activations during conflict) are underexplored. Jin et al. (2024b) is a notable exception.

6. **Multilinguality**: Nearly all work is English-only.

7. **Multimodality**: Text-only; cross-modal conflicts (text vs. image) unexplored.

---

## 8. Relevance to Similarity Eclipsing Hypothesis

The similarity eclipsing hypothesis is: *inference-time information is more likely to override parametric knowledge if it closely resembles (but doesn't contradict) the parametric information.*

The survey provides substantial, directly relevant evidence:

### 8.1 Most Directly Relevant Finding

**Tan et al. (2024)** is the most on-point paper for the similarity eclipsing hypothesis: models tend to favor parametric knowledge when generated contexts (which are more similar to the training-style text and more related to the input question) are provided, but this preference is mediated by **resemblance to input questions**. They explicitly identify "greater resemblance of generated contexts to the input questions" as a driver of parametric knowledge preference — which is the converse of the eclipsing mechanism (when generated/retrieved context resembles the question, it gets blended with parametric knowledge).

### 8.2 The Semantic Coherence Finding

The survey's central behavioral finding (§ 2.2 Remarks) is that **semantically coherent, logical, and compelling** conflicting context is favored over generic conflicting information. The quantitative data from Xie et al. (2023) makes this concrete:
- **Entity substitution conflicts** (incoherent, semantically degraded): only larger models (ChatGPT, GPT-4, PaLM2) override parametric knowledge (>60%).
- **Generation-based conflicts** (coherent, stylistically similar to fluent text): **all models** have >80% probability of following the context.

This is precisely the pattern predicted by similarity eclipsing: when the conflicting information is *more similar* to the kind of text the model was trained on (fluent, coherent, plausible), it is more likely to override parametric knowledge. The mechanism could be that the model cannot distinguish between the conflict and a legitimate update.

### 8.3 Confirmation Bias as Near-Miss Mechanism

**Confirmation bias** (Xie et al., 2023) — models favoring information consistent with internal memory even under conflict — is a related but distinct phenomenon. However, it suggests a gradient: information *slightly* divergent from parametric memory (near-miss, partially consistent) might be assimilated without triggering conflict detection, while strongly contradictory information might activate resistance. This is the similarity eclipsing mechanism: the "eclipsed" information slips through because it looks like the parametric knowledge.

### 8.4 Entity Popularity as a Proxy for Similarity

Xie et al. (2023) find that LLMs show **predisposition toward emphasizing information related to entities of higher popularity**. High-popularity entities are those about which the model has more parametric knowledge — and more diverse, reinforcing parametric knowledge. This means when contextual information about a popular entity is provided, it is more likely to be *integrated* with (rather than override) the parametric knowledge — which could cause the kind of blending/eclipsing predicted by the hypothesis.

### 8.5 The Incoherence-as-Signal Problem

Chen et al. (2022) and Longpre et al. (2021) disagreement reveals that **method of conflict construction matters enormously**. Entity substitution creates *detectable* incoherence (the passage no longer makes semantic sense), which signals to the model that something is wrong, triggering parametric knowledge reliance. Generative conflicts maintain surface fluency and coherence, preventing this signal — the model cannot tell it is being given incorrect information. This is the exact mechanism underlying similarity eclipsing: high-similarity conflicts evade detection.

### 8.6 Concepts Adjacent to Similarity Eclipsing

The survey does **not** use the term "similarity eclipsing" or explicitly frame any finding in those terms. However, several closely related concepts appear:

1. **"Subtle" conflicts**: The conclusion section (§ 6) notes that existing solutions "neglect the subtleties of conflicts by relying on assumed priors." This points toward the same gap similarity eclipsing addresses.

2. **Semantic coherence as moderator**: Repeatedly identified as the key factor determining whether context overrides parametric knowledge. High coherence = high similarity to plausible training text = higher override rate.

3. **Partial correctness**: The "Solution at a Finer Resolution" section (§ 5) identifies "partially correct data" as an understudied source of conflict — this is a variant of similarity eclipsing where some facts match and some don't.

4. **Confirmation bias + context override interaction**: The model simultaneously exhibits confirmation bias (resists clearly contradictory context) and high receptivity to coherent context. The transition zone between these two regimes — where information is similar enough to be plausible but different enough to create error — is exactly where similarity eclipsing operates.

5. **The 40% probe-generation gap** (Li et al., 2023c): The model has the correct knowledge internally but doesn't express it. This could be a symptom of eclipsing: inference-time information (even from the context window itself) subtly shifts what gets expressed without fully overriding what is stored.

### 8.7 Gap the Similarity Eclipsing Hypothesis Fills

The survey explicitly identifies these gaps that similarity eclipsing could address:

- **"Findings from artificially constructed conflicts might not transfer to practical applications"** (§ 5): Artificial conflicts are usually stark and obvious. Real conflicts may be subtle and near-miss — exactly the similarity eclipsing regime.
- **No fine-grained account of *why* coherent context overrides parametric knowledge**: The survey documents the phenomenon but doesn't explain the mechanism. Similarity eclipsing proposes a specific mechanism: the model uses similarity as a relevance/plausibility signal, and high-similarity conflicting context activates the same memory retrieval processes as correct parametric knowledge.
- **Interplay between conflict types is unknown**: How intra-memory inconsistency (which depends on how knowledge is probed/framed) interacts with context-memory conflict is unstudied. Similarity eclipsing predicts that context most similar to parametric representations would most strongly activate those representations and thus most strongly compete with/override them.

---

## 9. Key Papers to Follow Up

Based on this survey, the following papers are most relevant to the similarity eclipsing research project (in priority order):

1. **Xie et al. (2023)** "Adaptive chameleon or stubborn sloth" — Central behavioral study; entity substitution vs. generation-based conflicts; coherence as key moderator.
2. **Tan et al. (2024)** "Blinded by generated contexts" — Directly about how LLMs blend generated (similar) vs. retrieved contexts; resemblance to input as driver.
3. **Chen et al. (2022)** "Rich knowledge sources bring complex knowledge conflicts" — Multiple passages; models favor contextually relevant and parametrically aligned information.
4. **Longpre et al. (2021)** "Entity-based knowledge conflicts in question answering" — Foundational; entity substitution; over-reliance on parametric.
5. **Wang et al. (2023h)** "Resolving knowledge conflicts in large language models" — Disentangling; conflict detection; dataset KC.
6. **Wan et al. (2024)** "What evidence do language models find convincing?" — Real-world conflicts; what text features make context credible; stylistic vs. relevance signals.
7. **Jin et al. (2024b)** "Cutting off the head ends the conflict" — Mechanistic interpretation; memory heads vs. context heads; most relevant for internal mechanism of eclipsing.
8. **Xu et al. (2023)** "The earth is flat because..." — Multi-turn persuasion; accumulation of conflicting context; sycophancy interaction.
9. **Qian et al. (2023)** "Merge conflicts!" — Knowledge graph-based conflicts; direct vs. detailed contextual changes.
10. **Li et al. (2023c)** ITI — Probe-generation gap; correct knowledge in parameters not expressed; potential symptom of eclipsing.

---

## 10. Summary Notes

- The survey establishes a clear three-way taxonomy (CM, IC, IM) that is now standard in the field.
- The dominant finding for CM conflict is that **semantic coherence/plausibility of context is the key moderator**, not raw factual correctness.
- The field has mostly studied **stark, obvious conflicts** (clear entity substitutions, explicit misinformation); the **subtle/near-miss conflict regime is underexplored**.
- Mechanistically, Jin et al. (2024b)'s discovery of "memory heads" and "context heads" with opposing effects in later transformer layers provides a neural substrate for similarity eclipsing: the similarity between context and parametric representation could determine which heads are activated with what strength.
- The survey confirms there is **no systematic study of how similarity between conflicting context and parametric knowledge modulates the override rate** — this is a genuine gap for the similarity eclipsing hypothesis to fill.
- Current conflict construction methods (entity substitution vs. generation) inadvertently manipulate similarity — entity substitution produces low-similarity conflicts, generation produces high-similarity conflicts — and the dramatic difference in results (as quantified by Xie et al., 2023) is consistent with the similarity eclipsing hypothesis.
