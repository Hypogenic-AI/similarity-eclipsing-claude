# Downloaded Datasets

This directory contains datasets for the Similarity Eclipsing research project. Data files are NOT committed to git due to size. Follow the download instructions below.

## Dataset 1: NQ-Open (Natural Questions - Open)
### Overview
- **Source**: HuggingFace `nq_open`
- **Size**: 500 validation examples (full: 87,925 train, 3,610 validation)
- **Format**: HuggingFace Dataset
- **Task**: Open-domain factual QA
- **Fields**: `question`, `answer` (list of acceptable answers)
- **License**: Apache 2.0

### Download Instructions
```python
from datasets import load_dataset
dataset = load_dataset("nq_open", split="validation[:500]")
dataset.save_to_disk("datasets/nq_open_val_500")
```

### Usage for Similarity Eclipsing
- Create context passages at varying similarity levels to the correct answer
- Test whether similar-but-slightly-different context overrides model's parametric knowledge
- Well-established baseline dataset used across all knowledge conflict papers

---

## Dataset 2: PopQA
### Overview
- **Source**: HuggingFace `akariasai/PopQA`
- **Size**: 500 test examples (full: 14,267)
- **Format**: HuggingFace Dataset
- **Task**: Entity-based factual QA with popularity metadata
- **Fields**: `question`, `possible_answers`, `s_pop` (subject popularity), `o_pop` (object popularity), `subj`, `obj`, `prop` (relation type)
- **License**: CC-BY-4.0

### Download Instructions
```python
from datasets import load_dataset
dataset = load_dataset("akariasai/PopQA", split="test[:500]")
dataset.save_to_disk("datasets/popqa_500")
```

### Usage for Similarity Eclipsing
- **Critical**: Has popularity metadata enabling analysis of how entity popularity affects eclipsing
- Entities with high popularity = strong parametric knowledge → harder to eclipse
- Used in Xie et al. (2023) for the coherent counter-memory study

---

## Dataset 3: TriviaQA (no-context version)
### Overview
- **Source**: HuggingFace `trivia_qa` (rc.nocontext)
- **Size**: 500 validation examples
- **Format**: HuggingFace Dataset
- **Task**: Factual trivia QA

### Download Instructions
```python
from datasets import load_dataset
dataset = load_dataset("trivia_qa", "rc.nocontext", split="validation[:500]")
dataset.save_to_disk("datasets/triviaqa_val_500")
```

---

## Dataset 4: CounterFact
### Overview
- **Source**: HuggingFace `NeelNanda/counterfact-tracing`
- **Size**: 500 examples (full: 21,919)
- **Format**: HuggingFace Dataset
- **Task**: Knowledge editing evaluation
- **Fields**: `subject`, `relation`, `prompt`, `target_true`, `target_false`
- **License**: MIT

### Download Instructions
```python
from datasets import load_dataset
dataset = load_dataset("NeelNanda/counterfact-tracing", split="train[:500]")
dataset.save_to_disk("datasets/counterfact_500")
```

### Usage for Similarity Eclipsing
- Entity-relation-target triples for generating similarity-graded perturbations
- Can modify targets from true→similar (slight change) vs true→dissimilar (major change)

---

## Dataset 5: ECHOQA (from Knowledge_Interplay)
### Overview
- **Source**: GitHub `sitaocheng/Knowledge_Interplay`
- **Size**: ~2,299 examples per category (ConflictQA, MuSiQue subsets)
- **Format**: JSON files
- **Task**: Knowledge interaction evaluation with 4 relationship types
- **Categories**: Conflicting, Complementary, Noise (per model)

### Download Instructions
```bash
git clone https://github.com/sitaocheng/Knowledge_Interplay.git
cp -r Knowledge_Interplay/echoqa_dataset/LLAMA_3_8B/ConflictQA datasets/echoqa_conflictqa
cp -r Knowledge_Interplay/echoqa_dataset/LLAMA_3_8B/MuSiQue datasets/echoqa_musique
```

### Usage for Similarity Eclipsing
- **PRIMARY DATASET**: Already has Complementary category = context similar but non-contradictory
- Tests exactly the "similarity eclipsing" scenario where context resembles parametric knowledge
- Multiple models pre-evaluated (LLaMA-3-8B, GPT-4o, etc.)
- Fields include `parametric_memory`, `counter_memory`, `parametric_memory_aligned_evidence`

### Sample Data
Complementary example: Question about Scooter Braun's occupation with context that discusses his career in similar but differently-framed terms. The "complementary" relationship means context adds related info without directly contradicting—the ideal test case for similarity eclipsing.

---

## Dataset 6: SQuAD v2
### Overview
- **Source**: HuggingFace `rajpurkar/squad_v2`
- **Size**: 500 validation examples
- **Format**: HuggingFace Dataset
- **Task**: Reading comprehension with unanswerable questions

### Download Instructions
```python
from datasets import load_dataset
dataset = load_dataset("rajpurkar/squad_v2", split="validation[:500]")
dataset.save_to_disk("datasets/squad_v2_500")
```

---

## Notes
- All datasets are downloaded locally and excluded from git via .gitignore
- Sample files (*_samples.json) are committed for documentation purposes
- ECHOQA is the most directly relevant dataset for similarity eclipsing experiments
- PopQA provides popularity metadata crucial for controlling entity familiarity
