# Similarity Eclipsing

**Do LLMs silently adopt subtly wrong context more readily than obviously wrong context?**

## Key Findings

- **Silent adoption is significantly higher for similar-but-wrong context** (82.6%) than clearly contradictory context (63.0%) — McNemar p=0.013, Cohen's h=0.45
- Models hedge/correct themselves **twice as often** against contradictory context (30.4%) vs. similar-but-wrong (15.2%)
- When explicitly asked to compare, models detect **both types 100%** of the time — the effect is a failure of *spontaneous* conflict detection
- Pattern replicates on GPT-4o-mini (85% vs 75% silent adoption)
- The effect requires context-following instructions (as in RAG); under neutral prompting, adoption drops equally for both types

## How to Reproduce

```bash
# Setup
uv venv && source .venv/bin/activate
uv add openai numpy scipy matplotlib seaborn pandas tqdm datasets pyarrow

# Set API key
export OPENAI_API_KEY=your_key_here

# Run experiments (requires ~$5-10 in API calls)
python src/experiment.py                    # Experiment 1: Directive prompt
python src/experiment_neutral.py            # Experiment 2: Neutral prompt
python src/experiment_conflict_detection.py # Experiment 3: Conflict detection
python src/analysis_final.py               # Final analysis + cross-model test
```

## File Structure

```
├── REPORT.md                    # Full research report with results
├── planning.md                  # Research plan
├── literature_review.md         # Literature review (pre-gathered)
├── resources.md                 # Resource catalog (pre-gathered)
├── src/
│   ├── experiment.py            # Experiment 1: Directive prompt
│   ├── experiment_neutral.py    # Experiment 2: Neutral prompt
│   ├── experiment_conflict_detection.py  # Experiment 3: Conflict detection
│   └── analysis_final.py       # Final analysis + cross-model comparison
├── results/                     # JSON results from all experiments
├── figures/                     # Generated plots
│   ├── adoption_rates.png       # Main adoption rate comparison
│   ├── key_findings.png         # Summary of key findings
│   ├── directive_vs_neutral.png # Prompt type comparison
│   └── conflict_detection.png   # Conflict detection analysis
├── papers/                      # Downloaded research papers
├── datasets/                    # Downloaded datasets
└── code/                        # Cloned reference implementations
```

See [REPORT.md](REPORT.md) for the full research report.
