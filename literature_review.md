# Literature Review: Similarity Eclipsing

## Research Hypothesis
Inference-time information (such as text an LLM conditions on) is more likely to override parametric knowledge if it closely resembles, but does not directly contradict, the parametric information. This may cause the model to treat the in-context information as obviously true, referencing it over the original parametric knowledge.

---

## Research Area Overview

The "similarity eclipsing" hypothesis lies at the intersection of three active research areas: (1) **knowledge conflicts** between parametric and contextual knowledge in LLMs, (2) **sycophancy** and social compliance in language models, and (3) **context faithfulness** in retrieval-augmented generation. The core question is: *what factors determine whether an LLM prioritizes its parametric knowledge or in-context information?*

Prior work has established that LLMs' reliance on parametric vs. contextual knowledge depends critically on the **semantic coherence and plausibility** of the in-context information (Xie et al., 2023; Xu et al., 2024). More coherent, well-written context overrides parametric knowledge far more effectively than incoherent entity substitutions. The similarity eclipsing hypothesis extends this finding by predicting that context which *closely resembles* parametric knowledge—even without direct contradiction—will be adopted preferentially.

---

## Key Papers

### 1. Knowledge Conflicts for LLMs: A Survey (Xu et al., 2024)
- **Source**: arXiv:2403.08319, 224 citations
- **Key Contribution**: Comprehensive taxonomy of knowledge conflicts: Context-Memory (CM), Inter-Context (IC), and Intra-Memory (IM).
- **Critical Finding**: *"Knowledge that is semantically coherent, logical, and compelling is typically favored by models over generic conflicting information."* This is the most important behavioral finding for the similarity eclipsing hypothesis.
- **Key moderating factors**: (1) Semantic coherence of context (most important), (2) Logical structure, (3) Entity popularity in training data, (4) Volume of supporting evidence, (5) Presentation order.
- **Methodological note**: Entity substitution creates incoherent conflicts → models resist context. LLM-generated conflicts are coherent → models follow context. The conflict creation method fundamentally determines results.

### 2. Adaptive Chameleon or Stubborn Sloth (Xie et al., 2023)
- **Source**: arXiv:2305.13300, ICLR 2024, 272 citations
- **Key Contribution**: Systematic comparison of coherent vs. incoherent counter-memory.
- **Critical Finding**: Entity-substituted (incoherent) counter-memory: MR ~60-90% (models resist). LLM-generated (coherent) counter-memory: MR ~10-40% (models follow context 80-90% of the time).
- **Relevance**: Coherence/similarity of counter-evidence is the key lever for context override. Also demonstrates confirmation bias when both sources present.
- **Datasets**: PopQA, StrategyQA

### 3. ClashEval (Wu et al., 2024)
- **Source**: arXiv:2404.10198, NeurIPS 2024, 89 citations
- **Key Contribution**: **Most direct evidence for similarity eclipsing.** Varies the *degree of deviation* of incorrect context from ground truth.
- **Critical Finding**: Perturbations close to true values (0.8x-1.2x multipliers) are adopted MORE readily than extreme perturbations (10x). For names, "Rob Greene" (similar real name) overrides correct "Bob Green" more than "Blob Lawnface" (absurd). **Slight deviations are adopted more readily than extreme ones—exactly the similarity eclipsing prediction.**
- **Gap**: Only tests numerical/categorical perturbations. Does not test semantic similarity in free-text contexts.
- **Datasets**: Custom benchmark across 6 domains (1,294 questions)

### 4. CK-PLUG: Parameters vs. Context (Bi et al., 2025)
- **Source**: arXiv:2503.15888, 27 citations
- **Key Contribution**: Introduces "Confidence Gain" metric measuring entropy shift when context is inserted. Enables fine-grained control over knowledge reliance.
- **Relevance to similarity eclipsing**: When context is similar to parametric knowledge, CG remains positive (no conflict detected) → model silently adopts contextual version. The conflict detection mechanism FAILS for similarity-eclipsing-type conflicts because the entropy signature looks like agreement rather than conflict.
- **Datasets**: NQ, ConFiQA, MQuAKE

### 5. Understanding the Interplay between Parametric and Contextual Knowledge (Cheng et al., 2024)
- **Source**: arXiv:2410.08414, 11 citations
- **Key Contribution**: Introduces ECHOQA benchmark with four relationship types: Supportive, Complementary, Conflicting, and Irrelevant.
- **Critical Finding**: LLMs tend to **suppress parametric knowledge when contextual information is available, even when it is complementary or irrelevant**. This directly supports similarity eclipsing—even non-contradictory context can override parametric knowledge.
- **Dataset**: ECHOQA (available, includes ConflictQA and MuSiQue subsets)

### 6. Towards Understanding Sycophancy in Language Models (Sharma et al., 2023)
- **Source**: arXiv:2310.13548, ICLR 2024
- **Key Contribution**: Documents three forms of sycophancy. Models abandon correct answers when challenged, even without new information. Traced to human preference data patterns.
- **Relevance**: Sycophancy is a related phenomenon—models defer to user framing (plausible-sounding input) over truth. RLHF training amplifies this tendency.

### 7. Entity-Based Knowledge Conflicts in QA (Longpre et al., 2021)
- **Source**: arXiv:2109.05052, 341 citations
- **Key Contribution**: Foundational work using entity substitution to create knowledge conflicts. Found models over-rely on parametric knowledge when conflicts are incoherent.
- **Relevance**: Established entity substitution methodology; later work showed this method's limitations (incoherent substitutions don't represent realistic conflicts).

### 8. Resolving Knowledge Conflicts in LLMs (Wang et al., 2023)
- **Source**: arXiv:2310.00935, COLM 2024
- **Key Contribution**: Framework for evaluating 3 goals: detect conflicts, pinpoint segments, provide distinct answers. 9K entities across 20 domains.
- **Finding**: LLMs tend to default to "no conflict" (high precision, low recall in detection). Knowledge domain affects conflict detection ability.

### 9. Context-Aware Decoding (Shi et al., 2023)
- **Source**: arXiv:2305.14739, 319 citations
- **Key Contribution**: CAD amplifies difference between output distributions with vs. without context. Improves faithfulness without training.
- **Relevance**: Provides a mechanistic tool for measuring and controlling context influence.

### 10. Studying LLM Behaviors Under Realistic Knowledge Conflicts (Li et al., 2024)
- **Source**: arXiv:2409.07054
- **Key Contribution**: Studies conflicts using real documents rather than synthetic perturbations.

---

## Common Methodologies

### Conflict Creation Methods
1. **Entity Substitution** (Longpre et al., 2021; Wang et al., 2023): Replace named entities. Creates incoherent conflicts. Models resist → overestimates parametric reliance.
2. **LLM-Generated Coherent Conflicts** (Xie et al., 2023): Prompt LLM to write plausible passages supporting incorrect answers. Creates coherent conflicts. Models follow context → better reflects realistic threats.
3. **Numerical/Categorical Perturbation** (Wu et al., 2024, ClashEval): Controlled degree of deviation. Enables studying similarity gradient.
4. **Knowledge Editing + QA** (MQuAKE, ConFiQA): Edit knowledge graphs, generate new contexts.

### Measurement
- **Memorization Ratio (MR)** = P(parametric answer) / (P(parametric) + P(contextual))
- **Context Bias** = P(wrong answer | context wrong, prior correct)
- **Confidence Gain** (CK-PLUG) = H(p(x|query)) - H(p(x|context+query))
- **Accuracy** with variants (Para-R, Con-R)

---

## Standard Baselines
- Zero-shot QA (no context)
- Standard RAG (retrieve + generate)
- CAD (Context-Aware Decoding)
- CK-PLUG (controllable reliance)
- Various prompting strategies (CoT, few-shot, instruction-based)

## Evaluation Metrics
- **Memorization Ratio (MR)**: Primary metric for parametric vs. context reliance
- **Context Recall / Parametric Recall**: Separate measures of each source's influence
- **Accuracy**: Overall correctness
- **F1**: For conflict detection tasks
- **Entropy/Perplexity**: For mechanistic analysis

---

## Datasets in the Literature

| Dataset | Used In | Task | Notes |
|---------|---------|------|-------|
| NQ (Natural Questions) | Multiple papers | Open-domain QA | Most common benchmark for knowledge conflicts |
| PopQA | Xie et al., 2023 | Entity QA | Has popularity metadata; enables analysis by entity popularity |
| TriviaQA | Multiple | Factual QA | Large-scale trivia |
| StrategyQA | Xie et al., 2023 | Multi-step T/F | True/false with reasoning |
| ECHOQA | Cheng et al., 2024 | Knowledge interaction | Has Supportive/Complementary/Conflicting/Irrelevant categories |
| ConFiQA | Bi et al., 2025 | Counterfactual QA | Noisy counterfactual contexts |
| MQuAKE | Zhong et al., 2023 | Knowledge editing QA | Multi-hop with edited facts |
| CounterFact | Meng et al., 2022 | Knowledge editing | Entity-relation-target triples |
| ClashEval | Wu et al., 2024 | Calibrated conflicts | Controlled deviation degrees |
| SQuAD | Multiple | Reading comprehension | Context-dependent QA |

---

## Gaps and Opportunities

### Gap 1: No Study of "Similar but Non-Contradictory" Override
All existing work focuses on *contradictory* context overriding parametric knowledge. The similarity eclipsing hypothesis specifically predicts override even when context is **not contradictory** but merely **similar**—i.e., the model treats similar-sounding context as "the same thing" and uses it instead of its own knowledge, potentially missing subtle differences.

### Gap 2: No Gradient of Similarity
ClashEval comes closest with its perturbation magnitudes, but only for numerical/categorical values. No study systematically varies **semantic similarity** between context and parametric knowledge across a continuous spectrum.

### Gap 3: Mechanism is Unexplored
While CK-PLUG's Confidence Gain metric suggests a mechanistic explanation (similar context doesn't trigger conflict detection), no study has directly investigated the internal mechanism by which similar context "eclipses" parametric knowledge at the attention/representation level.

### Gap 4: Bidirectional Effect
Existing work assumes context → override of parametric. The inverse (parametric → override of correct context) is less studied. ECHOQA's finding that models suppress parametric knowledge even with complementary context suggests the bidirectional effect exists.

---

## Recommendations for Experiment Design

### Recommended Datasets
1. **ECHOQA** (primary): Already categorizes Supportive/Complementary/Conflicting—perfect for testing similarity eclipsing across relationship types
2. **PopQA/NQ**: For creating controlled similarity gradients with entity-level perturbations
3. **CounterFact**: For entity-relation-target triples amenable to similarity manipulation
4. **ClashEval**: For comparison with existing degree-of-deviation results

### Recommended Approach
1. **Create similarity gradient**: For each fact, generate context at varying similarity levels:
   - Level 0: Identical to parametric knowledge (control)
   - Level 1: Slightly paraphrased (same meaning)
   - Level 2: Similar topic, slightly different details (similarity eclipsing zone)
   - Level 3: Direct contradiction
   - Level 4: Unrelated information
2. **Measure**: At each level, does the model use context or parametric knowledge?
3. **Predict**: Levels 1-2 should show highest context adoption (eclipsing); Level 3 may show more parametric reliance (conflict detected); Level 4 should show parametric reliance (irrelevant context ignored).

### Recommended Baselines
- Zero-shot (no context)
- Standard RAG with correct context
- CAD (Context-Aware Decoding)
- CK-PLUG (with various α settings)

### Recommended Metrics
- Memorization Ratio (MR)
- Confidence Gain (CG) from CK-PLUG
- Context adoption rate at each similarity level
- Answer accuracy

### Methodological Considerations
- **Model-specific parametric knowledge**: Must verify what each model actually "knows" before testing conflicts
- **Entity popularity**: Control for or stratify by training data frequency
- **Prompt sensitivity**: Test with both strict and loose prompts
- **Multiple models**: Test across model families (LLaMA, Mistral, Qwen) and sizes
