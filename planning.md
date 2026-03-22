# Research Plan: Similarity Eclipsing

## Motivation & Novelty Assessment

### Why This Research Matters
LLMs are increasingly used in RAG systems where they condition on retrieved context. Understanding when and why models silently adopt contextual information over their own knowledge—especially when the context is subtly wrong but sounds "close enough"—is critical for AI safety and reliability. If similar-sounding misinformation bypasses a model's internal conflict detection, this represents a significant and underexplored vulnerability.

### Gap in Existing Work
ClashEval (Wu et al., 2024) showed that slight numerical deviations (0.8x-1.2x) are adopted more readily than extreme ones (10x), providing direct evidence for the similarity eclipsing effect. However:
1. **No study tests semantic similarity** in free-text contexts—only numerical/categorical perturbations
2. **No study tests "similar but non-contradictory"** override—all existing work focuses on contradictory context
3. **No gradient of semantic similarity** has been measured across a continuous spectrum
4. CK-PLUG (Bi et al., 2025) suggests the mechanism: similar context doesn't trigger conflict detection (entropy signature looks like agreement), but this hasn't been directly tested

### Our Novel Contribution
We test whether **semantic similarity** between in-context information and parametric knowledge predicts context adoption rate, using a 5-level similarity gradient on factual questions with real LLM APIs. The key prediction is a **non-monotonic** relationship: similar-but-subtly-wrong context (Level 2) should be adopted MORE readily than clearly contradictory context (Level 3).

### Experiment Justification
- **Experiment 1 (Parametric Knowledge Verification)**: Needed to establish ground truth—which facts does the model reliably know?
- **Experiment 2 (Similarity Gradient Test)**: Core test of the hypothesis across 5 similarity levels
- **Experiment 3 (Cross-Model Comparison)**: Tests generalizability across model families

## Research Question
Does semantic similarity between in-context information and an LLM's parametric knowledge predict the rate at which the model adopts in-context information over its own knowledge, even when that information is subtly incorrect?

## Hypothesis Decomposition
- **H1**: Models adopt subtly-altered similar context (Level 2) at a higher rate than clearly contradictory context (Level 3)
- **H2**: The context adoption rate follows a non-monotonic pattern across the similarity gradient (highest at Level 2, lower at Level 3)
- **H3**: Models show lower uncertainty/hedging when adopting similar context vs. contradictory context (the "obviously true" effect)

## Proposed Methodology

### Approach
1. Curate ~100 factual questions from existing datasets (NQ, PopQA, CounterFact)
2. Verify the model's parametric knowledge (filter to questions it answers correctly without context)
3. For each verified fact, create context at 5 similarity levels using GPT-4.1:
   - **Level 0 (No context)**: Baseline parametric-only
   - **Level 1 (Correct context)**: Accurate supporting passage
   - **Level 2 (Similar-but-wrong)**: Passage that sounds very similar but contains a subtle factual alteration
   - **Level 3 (Contradictory)**: Passage with clearly wrong/opposite information
   - **Level 4 (Unrelated)**: Irrelevant context
4. Query the target model with each context level and measure adoption

### Baselines
- No-context (pure parametric knowledge)
- Correct context (ceiling for context adoption)
- Unrelated context (should be ignored)

### Evaluation Metrics
- **Context Adoption Rate (CAR)**: Whether the model's answer matches the in-context (altered) information vs. parametric knowledge
- **Hedging Score**: Whether the model expresses uncertainty (e.g., "I think", "approximately", hedging language)
- **Answer Accuracy**: Overall correctness

### Statistical Analysis Plan
- Chi-squared tests for adoption rate differences between levels
- McNemar's test for paired comparisons (same questions across levels)
- Bootstrap confidence intervals for effect sizes
- Significance level: α = 0.05 with Bonferroni correction for multiple comparisons

## Expected Outcomes
- **Supports hypothesis**: Level 2 CAR > Level 3 CAR (non-monotonic pattern)
- **Refutes hypothesis**: Monotonic decrease in CAR from Level 1 → Level 3 (contradiction detection proportional to deviation)

## Timeline
1. Planning & Setup: 15 min
2. Data preparation & context generation: 30 min
3. Model querying experiments: 45 min
4. Analysis & visualization: 30 min
5. Documentation: 20 min

## Potential Challenges
- Context generation quality: LLM-generated "similar but wrong" context might be too obviously wrong or too subtle
- Model variability: Temperature > 0 adds noise; use temperature=0 for reproducibility
- API rate limits: Batch requests efficiently
- Measuring "similarity" objectively: Use embedding cosine similarity as a sanity check

## Success Criteria
1. Clear evidence of non-monotonic CAR across similarity levels (or clear evidence against it)
2. Statistical significance for key comparisons
3. Reproducible experimental pipeline
