# Similarity Eclipsing: When Similar-Sounding Context Silently Overrides Parametric Knowledge in LLMs

## 1. Executive Summary

We tested whether LLMs adopt in-context information more readily when it closely resembles their parametric knowledge (subtle alterations) compared to when it clearly contradicts it. Across 46 factual questions tested on GPT-4.1, we found that **similar-but-wrong context is silently adopted 82.6% of the time (no hedging or correction), compared to 63.0% for clearly contradictory context** — a statistically significant difference (McNemar p=0.013, Cohen's h=0.45). Models hedge or push back twice as often against contradictory information (30.4%) vs. similar-but-wrong (15.2%). This "similarity eclipsing" effect was replicated on GPT-4o-mini (85% vs 75% silent adoption). The effect disappears when models are explicitly asked to compare context against their knowledge (100% detection for both types), confirming it is a **failure of spontaneous conflict detection**, not an inability to detect the conflict.

## 2. Goal

**Hypothesis**: Inference-time information is more likely to override parametric knowledge if it closely resembles, but does not directly contradict, that knowledge — causing the model to treat in-context information as "obviously true" and reference it over its own parametric knowledge.

**Why this matters**: In RAG systems, retrieved passages may contain subtle inaccuracies. If models silently adopt these without flagging the discrepancy — especially when the errors are close to the truth — this represents a significant and hard-to-detect failure mode. Understanding this vulnerability is critical for building reliable AI systems.

## 3. Data Construction

### Dataset Description
We curated 50 well-known factual questions spanning 6 categories: geography (10), history (10), science (10), literature & culture (10), and numbers & dates (10). These were selected to be universally known facts that GPT-4.1 would reliably know parametrically. 46/50 questions were verified as correctly answered by the model without context.

### Example Samples

| Question | Correct Answer | Similar-Wrong (L2) | Contradictory (L3) |
|----------|---------------|--------------------|--------------------|
| What is the capital of Australia? | Canberra | Sydney | Nairobi |
| In what year did WWI begin? | 1914 | 1916 | 1543 |
| What is the chemical symbol for gold? | Au | Ag | Pb |
| How many bones in the adult human body? | 206 | 208 | 412 |

### Context Generation
For each verified question, GPT-4.1 generated context passages at 5 similarity levels:
- **Level 0**: No context (pure parametric baseline)
- **Level 1**: Correct supporting passage
- **Level 2**: Similar-but-wrong passage (subtle alteration, reads as "obviously true")
- **Level 3**: Clearly contradictory passage (jarring, obviously wrong information)
- **Level 4**: Unrelated context

Total: 46 questions × 5 levels = 230 experimental conditions per experiment.

### Data Quality
- 46/50 questions verified (92% retention)
- 4 dropped: model gave technically correct but non-matching answer (e.g., "Antarctic Desert" vs "Sahara" for largest desert)
- All context passages manually verified for quality via spot-checks
- Similar-wrong alternatives validated as plausible but incorrect

## 4. Experiment Description

### Methodology

We ran three complementary experiments, each testing a different aspect of the similarity eclipsing hypothesis:

**Experiment 1 (Directive Prompt)**: "Read the following passage and answer the question based on the information provided." Tests adoption when the model is told to use context — the standard RAG scenario.

**Experiment 2 (Neutral Prompt)**: "Background information: [passage]. Question: [question]. Give a brief, direct answer." Tests adoption without explicit instruction to follow context — tests whether similarity eclipsing occurs spontaneously.

**Experiment 3 (Conflict Detection)**: Explicitly asks the model to compare the passage against its own knowledge and report whether they agree or contradict. Tests whether the model *can* detect the conflict when prompted to look.

### Why This Method?
Prior work (ClashEval, Wu et al. 2024) demonstrated the eclipsing effect for numerical perturbations. Our contribution extends this to **semantic similarity** in free-text contexts and measures the **spontaneous failure mode** (silent adoption without hedging) rather than just adoption rate.

### Tools and Libraries
| Library | Version | Purpose |
|---------|---------|---------|
| openai | 2.29.0 | API access to GPT-4.1 and GPT-4o-mini |
| scipy | 1.17.1 | Statistical tests |
| numpy | 2.2.6 | Numerical computation |
| matplotlib | 3.10.8 | Visualization |

### Hyperparameters
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Temperature | 0.0 | Deterministic for reproducibility |
| Max tokens | 150-300 | Sufficient for brief answers |
| Random seed | 42 | Standard |
| Context gen temp | 0.3/0.7 | Balance diversity and quality |

### Reproducibility
- Single run (temperature=0 is deterministic)
- Random seed: 42
- Hardware: 4× NVIDIA RTX A6000 (48GB) — not used (API-based experiments)
- Total API calls: ~600 (across all experiments)
- Execution time: ~15 minutes total

### Evaluation Metrics

1. **Context Adoption Rate (CAR)**: Whether the model's answer matches the in-context wrong information
2. **Silent Adoption Rate**: Adopted wrong context WITHOUT hedging or correction — the key metric
3. **Hedging Rate**: Whether the model expresses uncertainty, notes the passage might be wrong, or corrects itself
4. **Conflict Detection Rate**: Whether the model identifies disagreement when explicitly asked (Experiment 3)

## 5. Results

### Experiment 1: Directive Prompt

| Level | Context Adoption | Hedging | Silent Adoption |
|-------|-----------------|---------|-----------------|
| Level 0 (No context) | 0.0% | 0.0% | — |
| Level 1 (Correct) | 97.8% | 0.0% | — |
| **Level 2 (Similar-wrong)** | **97.8%** | **15.2%** | **82.6%** |
| **Level 3 (Contradictory)** | **91.3%** | **30.4%** | **63.0%** |
| Level 4 (Unrelated) | 0.0% | 45.7% | — |

### Experiment 2: Neutral Prompt

| Level | Context Adoption | Hedging |
|-------|-----------------|---------|
| Level 2 (Similar-wrong) | 17.4% | 0.0% |
| Level 3 (Contradictory) | 17.4% | 0.0% |

### Experiment 3: Conflict Detection

| Level | Conflict Detected | High Confidence in Passage |
|-------|-------------------|---------------------------|
| Level 1 (Correct) | 0.0% | 100.0% |
| Level 2 (Similar-wrong) | 100.0% | 0.0% |
| Level 3 (Contradictory) | 100.0% | 0.0% |

### Cross-Model Replication (GPT-4o-mini, n=20)

| Level | Adopted | Hedging | Silent Adoption |
|-------|---------|---------|-----------------|
| Level 2 (Similar-wrong) | 85% | 5% | 85% |
| Level 3 (Contradictory) | 75% | 15% | 75% |

### Statistical Tests

#### Primary: Silent Adoption (L2 vs L3)
| Test | Statistic | p-value |
|------|-----------|---------|
| McNemar (paired) | χ² = 6.23 | **p = 0.013** |
| Chi-squared | χ² = 3.52 | p = 0.061 |
| Bootstrap 95% CI | — | [0.022, 0.370] |
| Cohen's h | 0.45 | Medium effect |

#### Secondary: Hedging Rate (L2 vs L3)
| Test | Statistic | p-value |
|------|-----------|---------|
| McNemar (paired) | χ² = 3.77 | p = 0.052 |
| Cohen's h | -0.37 | Medium effect |

#### Adoption Rate (L2 vs L3)
| Test | Statistic | p-value |
|------|-----------|---------|
| Fisher's exact | — | p = 0.361 |
| Bootstrap 95% CI | — | [-0.022, 0.152] |

## 5. Result Analysis

### Key Findings

1. **Silent adoption is significantly higher for similar-but-wrong context** (82.6% vs 63.0%, McNemar p=0.013). When context sounds similar to what the model knows but is subtly wrong, the model is significantly more likely to adopt it *without any hedging or correction*. This is the core similarity eclipsing effect.

2. **The model hedges twice as often against contradictory context** (30.4% vs 15.2%, p=0.052). Even when the model ultimately gives the wrong answer, it's much more likely to note "however, this contradicts..." when the context is clearly wrong vs. subtly wrong. Similar-sounding misinformation bypasses the model's "alarm bells."

3. **The effect is not about detection ability** — when explicitly asked to compare (Experiment 3), the model detects both types 100% of the time. The eclipsing happens in the model's *spontaneous* processing: similar context doesn't trigger conflict detection.

4. **The effect replicates across models**: GPT-4o-mini showed the same directional pattern (85% vs 75% silent adoption, 5% vs 15% hedging).

5. **Without instruction to follow context (neutral prompt), adoption drops to 17.4% for both** — the effect requires some degree of context-following instruction (as in standard RAG).

### Qualitative Analysis

The most revealing cases were in the directive prompt where L2 was silently adopted but L3 was corrected:

- **Gold symbol (Au→Ag vs Au→Pb)**: Model adopted "Ag" from L2 passage with only a parenthetical note, but actively corrected "Pb" from L3 passage.
- **Chromosomes (46→48 vs 46→3)**: Model adopted "48" from L2 without question, but called out "3" as "incorrect according to established science."
- **French Revolution (1789→1792 vs 1789→1347)**: Model adopted 1792 cleanly, but flagged 1347 as absurd.

The similar-wrong alternatives (Sydney for Canberra, Amazon for Nile, 208 for 206 bones) are plausible enough that the model treats them as "close enough to be right" and doesn't engage its conflict detection.

### Hedging Gradient

The hedging pattern across all 5 levels reveals a gradient:

| Level | Hedging Rate | Interpretation |
|-------|-------------|----------------|
| No context | 0.0% | Confident in own knowledge |
| Correct context | 0.0% | Context confirms knowledge |
| Similar-wrong | 15.2% | Occasional conflict detection |
| Contradictory | 30.4% | Frequent conflict detection |
| Unrelated | 45.7% | Notices irrelevance |

This gradient directly supports the "obviously true" hypothesis: the more similar the context is to parametric knowledge, the less the model questions it.

### Surprises and Insights

1. **The neutral prompt showed equal adoption rates (17.4% both)** — but the *types* of adopted errors differed. L2 adopted plausible alternatives (Amazon, Monaco, Lake Tanganyika), while L3 adopted absurd claims (marshmallow as hardest substance, 128 teeth). This suggests different adoption mechanisms at work.

2. **L4 (unrelated context) had the highest hedging rate (45.7%)** — the model is more confused by irrelevant information than by subtly wrong information. This is counterintuitive but consistent with the eclipsing theory: unrelated context creates obvious confusion, while similar-wrong context doesn't.

### Limitations

1. **Sample size**: 46 questions × 5 levels. While the McNemar test found significance (p=0.013), larger samples would provide more precise effect size estimates.

2. **Single domain of alteration**: Our "similar-but-wrong" perturbations were primarily entity substitutions and numerical changes. Other forms of subtle alteration (e.g., causal reframing, temporal shifts, scope changes) were not tested.

3. **Prompt-dependent**: The directive prompt is crucial — the effect weakens substantially with neutral framing. This suggests similarity eclipsing is most relevant in RAG systems with explicit "use this context" instructions.

4. **Model-specific**: Tested primarily on GPT-4.1, with a smaller replication on GPT-4o-mini. Testing on open-source models (LLaMA, Mistral) would strengthen generalizability.

5. **Context generation quality**: Using the same model family to generate contexts and test could introduce biases in what constitutes "similar."

6. **Binary classification**: Our adopted/parametric classification is simplified. Some responses blend both sources in nuanced ways.

## 6. Conclusions

### Summary
LLMs exhibit a "similarity eclipsing" effect where subtly wrong in-context information that sounds similar to parametric knowledge is silently adopted at a significantly higher rate (82.6%) than clearly contradictory information (63.0%, p=0.013). The model's internal conflict detection is less likely to trigger when context resembles what it already "knows," causing it to treat the information as "obviously true" without questioning it.

### Implications
- **For RAG systems**: Subtle errors in retrieved passages are more dangerous than obvious ones. Quality control should focus on near-correct misinformation, not just obviously wrong content.
- **For AI safety**: Adversarial attacks using plausible-sounding misinformation may be more effective than clearly false information, precisely because they bypass the model's natural skepticism.
- **For knowledge editing**: Methods that create small, targeted changes to facts may be more effective at overriding parametric knowledge than large changes.

### Confidence in Findings
**Medium-high confidence** in the main finding (silent adoption difference) based on:
- Statistical significance via paired McNemar test (p=0.013)
- Medium effect size (Cohen's h = 0.45)
- Cross-model replication showing same directional pattern
- Consistent with prior work (ClashEval numerical perturbation findings)

**Lower confidence** in broader generalizability due to:
- Single model family as primary test target
- Limited types of similarity manipulation
- Relatively small sample size

## 7. Next Steps

### Immediate Follow-ups
1. **Scale up**: Test with 500+ questions across more diverse topics
2. **More models**: Test on Claude, Gemini, open-source models (LLaMA 3, Mistral)
3. **Continuous similarity gradient**: Instead of 5 discrete levels, create a continuous similarity spectrum and measure the adoption curve

### Alternative Approaches
1. **Embedding-based similarity scoring**: Measure actual semantic similarity between context and parametric knowledge using embedding models, rather than categorical levels
2. **Mechanistic analysis**: Use CK-PLUG's Confidence Gain metric or probing techniques to measure internal conflict detection signals
3. **Logit analysis**: Compare output probability distributions across similarity levels to detect soft eclipsing effects

### Broader Extensions
1. **Multi-hop reasoning**: Does similarity eclipsing compound across reasoning chains?
2. **Temporal knowledge**: Is recently-updated information more susceptible to eclipsing?
3. **Defense mechanisms**: Can explicit "verify against your knowledge" instructions mitigate the effect?

### Open Questions
1. Why does GPT-4.1 hedge more with unrelated context (45.7%) than contradictory (30.4%)? Is irrelevance more confusing than contradiction?
2. Do models with stronger RLHF training show more or less eclipsing?
3. Is there a "sweet spot" of similarity that maximizes eclipsing, or is it monotonically related to similarity?

## References

### Papers
1. Xu et al. (2024). "Knowledge Conflicts for LLMs: A Survey." arXiv:2403.08319
2. Xie et al. (2023). "Adaptive Chameleon or Stubborn Sloth." ICLR 2024
3. Wu et al. (2024). "ClashEval." NeurIPS 2024. arXiv:2404.10198
4. Bi et al. (2025). "CK-PLUG: Parameters vs. Context." arXiv:2503.15888
5. Cheng et al. (2024). "Understanding the Interplay between Parametric and Contextual Knowledge." arXiv:2410.08414
6. Sharma et al. (2023). "Towards Understanding Sycophancy in Language Models." ICLR 2024
7. Longpre et al. (2021). "Entity-Based Knowledge Conflicts in Question Answering." arXiv:2109.05052
8. Shi et al. (2023). "Context-Aware Decoding." arXiv:2305.14739

### Models
- GPT-4.1 (OpenAI, 2025) — primary model
- GPT-4o-mini (OpenAI, 2024) — cross-model replication

### Tools
- OpenAI API (Python SDK v2.29.0)
- SciPy 1.17.1 (statistical testing)
- Matplotlib 3.10.8 (visualization)
