# Resources Catalog

## Summary
This document catalogs all resources gathered for the Similarity Eclipsing research project. The project investigates whether LLMs are more likely to override parametric knowledge when in-context information closely resembles (but does not directly contradict) that knowledge.

## Papers
Total papers downloaded: 35

| Title | Authors | Year | File | Key Info |
|-------|---------|------|------|----------|
| Knowledge Conflicts for LLMs: A Survey | Xu et al. | 2024 | `2403.08319_xu2024_knowledge_conflicts_survey.pdf` | Comprehensive survey; coherence is key factor |
| Adaptive Chameleon or Stubborn Sloth | Xie et al. | 2023 | `2305.13300_xie2023_adaptive_chameleon.pdf` | Coherent counter-memory overrides 80-90% |
| ClashEval | Wu et al. | 2024 | `2404.10198_wu2024_clasheval.pdf` | **Direct evidence**: slight deviations adopted more |
| CK-PLUG: Parameters vs. Context | Bi et al. | 2025 | `2503.15888_wu2025_parameters_vs_context.pdf` | Confidence Gain metric; conflict detection fails for similar context |
| Understanding Interplay (ECHOQA) | Cheng et al. | 2024 | `2410.08414_cheng2024_understanding_interplay_v2.pdf` | Models suppress PK even with complementary context |
| Context-Aware Decoding | Shi et al. | 2023 | `2305.14739_shi2023_context_aware_decoding.pdf` | CAD baseline method |
| Entity-Based Knowledge Conflicts | Longpre et al. | 2021 | `2109.05052_longpre2021_entity_based_knowledge_conflicts.pdf` | Foundational entity substitution work |
| Resolving Knowledge Conflicts | Wang et al. | 2023 | `2310.00935_shi2023_resolving_knowledge_conflicts.pdf` | Conflict detection framework |
| Understanding Sycophancy | Sharma et al. | 2023 | `2310.13548_sharma2023_understanding_sycophancy.pdf` | Sycophancy as related phenomenon |

See `papers/README.md` for the full list of 35 papers.

## Datasets
Total datasets downloaded: 6

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| NQ-Open | HuggingFace | 500 val | Open-domain QA | `datasets/nq_open_val_500/` | Most used knowledge conflict benchmark |
| PopQA | HuggingFace | 500 test | Entity QA | `datasets/popqa_500/` | Has popularity metadata |
| TriviaQA | HuggingFace | 500 val | Trivia QA | `datasets/triviaqa_val_500/` | Factual trivia |
| CounterFact | HuggingFace | 500 | Knowledge editing | `datasets/counterfact_500/` | Entity-relation-target triples |
| ECHOQA | GitHub | ~2,299/cat | Knowledge interaction | `datasets/echoqa_conflictqa/` | **Primary**: Complementary/Conflicting/Noise |
| SQuAD v2 | HuggingFace | 500 val | Reading comprehension | `datasets/squad_v2_500/` | Baseline RC |

See `datasets/README.md` for download instructions and detailed descriptions.

## Code Repositories
Total repositories cloned: 4

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| CK-PLUG | github.com/byronBBL/CK-PLUG | Knowledge reliance control | `code/ck-plug/` | Confidence Gain metric |
| CAD | github.com/xhan77/context-aware-decoding | Contrastive decoding | `code/context-aware-decoding/` | Baseline method |
| Knowledge Conflict | github.com/yikee/Knowledge_Conflict | Conflict evaluation | `code/knowledge-conflict/` | 9K entity framework |
| Knowledge Interplay | github.com/sitaocheng/Knowledge_Interplay | ECHOQA benchmark | `code/knowledge-interplay/` | Primary dataset source |

See `code/README.md` for detailed descriptions.

---

## Resource Gathering Notes

### Search Strategy
1. Used paper-finder service with diligent mode for "knowledge conflicts in large language models context vs parametric knowledge" (101 results)
2. Supplementary search for "sycophancy bias large language models" (73 results)
3. Manual search for specific papers mentioned in the survey
4. Semantic Scholar API for finding correct arXiv IDs
5. HuggingFace Datasets hub for dataset discovery

### Selection Criteria
- Prioritized papers with relevance score 3 (highest) from paper-finder
- Focused on papers studying factors that modulate context vs. parametric knowledge reliance
- Selected datasets used across multiple knowledge conflict papers
- Chose code repositories with implementations of key methods

### Challenges Encountered
- Several arXiv PDFs had mismatched content (wrong papers for given IDs)
- CounterFact and MQuAKE required searching for correct HuggingFace dataset names
- FEVER dataset script-based loading no longer supported by HuggingFace

### Gaps and Workarounds
- ClashEval custom dataset not available for direct download (would need to contact authors)
- ConFiQA dataset available via CK-PLUG repo evaluation scripts
- Some papers' PDFs contained wrong content; noted in `papers/README.md`

---

## Recommendations for Experiment Design

### 1. Primary Dataset: ECHOQA + Custom Similarity Gradient
- Use ECHOQA's Complementary/Conflicting/Noise categories as the foundation
- Extend with a custom **similarity gradient**: for each fact, generate context at 5 levels of similarity to parametric knowledge
- This directly tests the "similarity eclipsing" hypothesis

### 2. Baseline Methods
- **Zero-shot**: Model answers from parametric knowledge alone
- **Standard RAG**: Model answers with retrieved context
- **CAD**: Context-Aware Decoding (amplifies context signal)
- **CK-PLUG**: With Confidence Gain analysis to detect when eclipsing bypasses conflict detection

### 3. Evaluation Metrics
- **Memorization Ratio (MR)**: Primary metric for parametric vs. context reliance
- **Context Adoption Rate**: At each similarity level
- **Confidence Gain (CG)**: To analyze whether eclipsing bypasses conflict detection
- **Accuracy**: Overall correctness of answers
- **Semantic similarity score**: Between context and parametric knowledge (measured via embeddings)

### 4. Code to Adapt/Reuse
- **CK-PLUG** (`code/ck-plug/ck.py`): For Confidence Gain computation and knowledge reliance analysis
- **Knowledge Interplay** (`code/knowledge-interplay/`): For ECHOQA evaluation pipeline
- **Knowledge Conflict** (`code/knowledge-conflict/`): For entity substitution methodology
- **CAD** (`code/context-aware-decoding/`): For contrastive decoding baseline

### 5. Experimental Prediction
Based on literature review, we predict:
- **Level 1-2 similarity** (paraphrase/similar details): Highest context adoption rate (similarity eclipsing)
- **Level 3 similarity** (direct contradiction): Lower context adoption (conflict detection triggers)
- **Level 4** (unrelated): Parametric knowledge maintained
- This non-monotonic relationship between similarity and context adoption is the key testable prediction
