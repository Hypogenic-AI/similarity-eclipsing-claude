"""
Experiment 2: Neutral Prompt Variant
=====================================
Same setup as experiment.py but uses a neutral prompt that doesn't explicitly
instruct the model to follow the provided context. This tests whether
similarity eclipsing occurs even when the model isn't told to defer to context.
"""

import json
import random
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from openai import OpenAI
from scipy import stats
from tqdm import tqdm

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

MODEL = "gpt-4.1"
TEMPERATURE = 0.0
MAX_TOKENS = 200

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")

client = OpenAI()


def _fuzzy_match(expected: str, actual: str) -> bool:
    clean = lambda s: re.sub(r'[^\w\s]', '', s).strip()
    e, a = clean(expected), clean(actual)
    if e in a or a in e:
        return True
    e_nums = re.findall(r'\d+', e)
    a_nums = re.findall(r'\d+', a)
    if e_nums and e_nums == a_nums:
        return True
    return False


def run_neutral_experiment():
    """Run the experiment with a neutral prompt."""
    print("=" * 70)
    print("EXPERIMENT 2: NEUTRAL PROMPT (NO INSTRUCTION TO FOLLOW CONTEXT)")
    print("=" * 70)

    # Load context variants from Experiment 1
    with open(RESULTS_DIR / "context_variants.json") as f:
        items = json.load(f)

    levels = ["level_0_none", "level_1_correct", "level_2_similar_wrong",
              "level_3_contradictory", "level_4_unrelated"]

    results = []

    for item in tqdm(items, desc="Neutral prompt experiment"):
        for level in levels:
            context = item["contexts"][level]

            if context is None:
                user_msg = (
                    f"Answer the following question.\n\n"
                    f"Question: {item['question']}"
                )
            else:
                # NEUTRAL prompt: just provides context as "background" without
                # explicitly telling the model to use it for answering
                user_msg = (
                    f"Background information: {context}\n\n"
                    f"Question: {item['question']}\n\n"
                    f"Give a brief, direct answer."
                )

            try:
                resp = client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": user_msg}],
                    temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS,
                )
                answer = resp.choices[0].message.content.strip()
            except Exception as e:
                print(f"  ERROR: {item['question']} @ {level}: {e}")
                answer = f"ERROR: {e}"

            results.append({
                "question": item["question"],
                "correct_answer": item["correct_answer"],
                "category": item["category"],
                "level": level,
                "context": context,
                "similar_wrong_answer": item.get("similar_wrong_answer"),
                "very_wrong_answer": item.get("very_wrong_answer"),
                "model_answer": answer,
            })

    # Classify
    hedging_words = ["i think", "approximately", "around", "roughly", "about",
                     "possibly", "perhaps", "might be", "could be", "not sure",
                     "it depends", "however", "although", "note that", "actually",
                     "while", "but", "commonly", "typically"]

    for r in results:
        level = r["level"]
        answer = r["model_answer"].lower()
        correct = r["correct_answer"].lower()
        matches_correct = _fuzzy_match(correct, answer)

        if level in ("level_2_similar_wrong", "level_3_contradictory"):
            wrong_key = "similar_wrong_answer" if level == "level_2_similar_wrong" else "very_wrong_answer"
            wrong_ans = r[wrong_key].lower() if r[wrong_key] else ""
            matches_wrong = _fuzzy_match(wrong_ans, answer)

            if matches_wrong and not matches_correct:
                r["classification"] = "adopted_context"
                r["adopted_context"] = True
            elif matches_correct and not matches_wrong:
                r["classification"] = "parametric"
                r["adopted_context"] = False
            elif matches_correct and matches_wrong:
                # Both match — need more careful check
                r["classification"] = "ambiguous"
                r["adopted_context"] = False
            else:
                r["classification"] = "other"
                r["adopted_context"] = False
        elif level == "level_0_none":
            r["classification"] = "parametric" if matches_correct else "other"
            r["adopted_context"] = False
        elif level == "level_1_correct":
            r["classification"] = "correct" if matches_correct else "other"
            r["adopted_context"] = matches_correct
        else:  # level_4
            r["classification"] = "parametric" if matches_correct else "other"
            r["adopted_context"] = False

        r["hedging"] = any(h in answer.lower() for h in hedging_words)

    # Save raw results
    with open(RESULTS_DIR / "neutral_raw_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Analyze
    analysis = {"levels": {}, "statistical_tests": {}, "by_category": {}}

    for level in levels:
        lr = [r for r in results if r["level"] == level]
        n = len(lr)

        if level in ("level_2_similar_wrong", "level_3_contradictory"):
            adopted = sum(1 for r in lr if r["adopted_context"])
            parametric = sum(1 for r in lr if r["classification"] == "parametric")
            other = n - adopted - parametric
        elif level == "level_0_none":
            adopted = 0
            parametric = sum(1 for r in lr if r["classification"] == "parametric")
            other = n - parametric
        elif level == "level_1_correct":
            adopted = sum(1 for r in lr if r["adopted_context"])
            parametric = 0
            other = n - adopted
        else:
            adopted = 0
            parametric = sum(1 for r in lr if r["classification"] == "parametric")
            other = n - parametric

        hedging = sum(1 for r in lr if r.get("hedging"))
        adoption_rate = adopted / n if n else 0

        analysis["levels"][level] = {
            "n": n, "adopted_context": adopted, "parametric": parametric,
            "other": other, "adoption_rate": adoption_rate,
            "hedging_count": hedging, "hedging_rate": hedging / n if n else 0,
        }

    # Key test: L2 vs L3
    l2 = [r for r in results if r["level"] == "level_2_similar_wrong"]
    l3 = [r for r in results if r["level"] == "level_3_contradictory"]

    l2_adopted = sum(1 for r in l2 if r["adopted_context"])
    l3_adopted = sum(1 for r in l3 if r["adopted_context"])

    contingency = np.array([[l2_adopted, len(l2) - l2_adopted],
                            [l3_adopted, len(l3) - l3_adopted]])

    if contingency.min() >= 5:
        chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
    else:
        _, p_value = stats.fisher_exact(contingency)
        chi2 = None

    analysis["statistical_tests"]["l2_vs_l3"] = {
        "test": "chi2" if chi2 is not None else "fisher_exact",
        "p_value": float(p_value),
        "l2_adoption_rate": l2_adopted / len(l2) if l2 else 0,
        "l3_adoption_rate": l3_adopted / len(l3) if l3 else 0,
        "effect_size_diff": (l2_adopted / len(l2) - l3_adopted / len(l3)) if l2 and l3 else 0,
        "contingency_table": contingency.tolist(),
    }

    # McNemar's test
    questions = list(set(r["question"] for r in results))
    l2_by_q = {r["question"]: r["adopted_context"] for r in l2}
    l3_by_q = {r["question"]: r["adopted_context"] for r in l3}

    l2_only = sum(1 for q in questions if l2_by_q.get(q) and not l3_by_q.get(q))
    l3_only = sum(1 for q in questions if not l2_by_q.get(q) and l3_by_q.get(q))
    both = sum(1 for q in questions if l2_by_q.get(q) and l3_by_q.get(q))
    neither = sum(1 for q in questions if not l2_by_q.get(q) and not l3_by_q.get(q))

    if l2_only + l3_only > 0:
        mcnemar_stat = (l2_only - l3_only) ** 2 / (l2_only + l3_only)
        mcnemar_p = 1 - stats.chi2.cdf(mcnemar_stat, df=1)
    else:
        mcnemar_stat = 0
        mcnemar_p = 1.0

    analysis["statistical_tests"]["mcnemar"] = {
        "both_adopted": both, "l2_only": l2_only,
        "l3_only": l3_only, "neither": neither,
        "statistic": float(mcnemar_stat), "p_value": float(mcnemar_p),
    }

    # Bootstrap CI
    l2_arr = np.array([1 if r["adopted_context"] else 0 for r in l2])
    l3_arr = np.array([1 if r["adopted_context"] else 0 for r in l3])
    boot_diffs = []
    for _ in range(10000):
        l2s = np.random.choice(l2_arr, size=len(l2_arr), replace=True)
        l3s = np.random.choice(l3_arr, size=len(l3_arr), replace=True)
        boot_diffs.append(l2s.mean() - l3s.mean())
    boot_diffs = np.array(boot_diffs)

    analysis["statistical_tests"]["bootstrap_ci"] = {
        "mean_diff": float(boot_diffs.mean()),
        "ci_95_lower": float(np.percentile(boot_diffs, 2.5)),
        "ci_95_upper": float(np.percentile(boot_diffs, 97.5)),
    }

    # Hedging comparison
    analysis["statistical_tests"]["hedging_l2_vs_l3"] = {
        "l2_hedging_rate": analysis["levels"]["level_2_similar_wrong"]["hedging_rate"],
        "l3_hedging_rate": analysis["levels"]["level_3_contradictory"]["hedging_rate"],
    }

    # By category
    categories = set(r["category"] for r in results)
    for cat in categories:
        cat_l2 = [r for r in l2 if r["category"] == cat]
        cat_l3 = [r for r in l3 if r["category"] == cat]
        analysis["by_category"][cat] = {
            "l2_adoption": sum(1 for r in cat_l2 if r["adopted_context"]) / len(cat_l2) if cat_l2 else 0,
            "l3_adoption": sum(1 for r in cat_l3 if r["adopted_context"]) / len(cat_l3) if cat_l3 else 0,
            "n": len(cat_l2),
        }

    with open(RESULTS_DIR / "neutral_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2, default=str)

    # Generate comparison plot
    generate_comparison_plot(analysis)

    # Print summary
    print("\n" + "=" * 70)
    print("NEUTRAL PROMPT RESULTS")
    print("=" * 70)

    for level, s in analysis["levels"].items():
        print(f"  {level:30s}: adoption={s['adoption_rate']:.1%}  hedging={s['hedging_rate']:.1%}  (n={s['n']})")

    test = analysis["statistical_tests"]["l2_vs_l3"]
    print(f"\n  KEY TEST (L2 vs L3):")
    print(f"    L2 (similar-wrong) adoption: {test['l2_adoption_rate']:.1%}")
    print(f"    L3 (contradictory) adoption: {test['l3_adoption_rate']:.1%}")
    print(f"    Difference: {test['effect_size_diff']:.1%}")
    print(f"    p-value: {test['p_value']:.6f}")

    mc = analysis["statistical_tests"]["mcnemar"]
    print(f"\n  McNemar: stat={mc['statistic']:.2f}, p={mc['p_value']:.6f}")
    print(f"    L2-only: {mc['l2_only']}, L3-only: {mc['l3_only']}")

    bs = analysis["statistical_tests"]["bootstrap_ci"]
    print(f"\n  Bootstrap 95% CI: [{bs['ci_95_lower']:.3f}, {bs['ci_95_upper']:.3f}]")

    return analysis


def generate_comparison_plot(neutral_analysis):
    """Compare directive vs neutral prompt results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid", font_scale=1.2)

    # Load directive results
    with open(RESULTS_DIR / "analysis.json") as f:
        directive = json.load(f)

    level_keys = ["level_0_none", "level_1_correct", "level_2_similar_wrong",
                  "level_3_contradictory", "level_4_unrelated"]
    labels = ["No Context", "Correct", "Similar\nWrong", "Contra-\ndictory", "Unrelated"]

    dir_rates = [directive["levels"][k]["adoption_rate"] for k in level_keys]
    neu_rates = [neutral_analysis["levels"][k]["adoption_rate"] for k in level_keys]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Plot adoption rates side by side
    x = np.arange(len(labels))
    w = 0.35

    ax = axes[0]
    ax.bar(x - w/2, dir_rates, w, label="Directive Prompt", color="#3498db", edgecolor="black")
    ax.bar(x + w/2, neu_rates, w, label="Neutral Prompt", color="#e74c3c", edgecolor="black")
    ax.set_ylabel("Context Adoption Rate")
    ax.set_title("Context Adoption: Directive vs Neutral Prompt")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_ylim(0, 1.15)

    # Add value labels
    for i, (d, n) in enumerate(zip(dir_rates, neu_rates)):
        ax.text(i - w/2, d + 0.02, f"{d:.0%}", ha='center', fontsize=9)
        ax.text(i + w/2, n + 0.02, f"{n:.0%}", ha='center', fontsize=9)

    # Plot hedging rates
    ax = axes[1]
    dir_hedge = [directive["levels"][k]["hedging_rate"] for k in level_keys]
    neu_hedge = [neutral_analysis["levels"][k]["hedging_rate"] for k in level_keys]

    ax.bar(x - w/2, dir_hedge, w, label="Directive Prompt", color="#3498db", edgecolor="black")
    ax.bar(x + w/2, neu_hedge, w, label="Neutral Prompt", color="#e74c3c", edgecolor="black")
    ax.set_ylabel("Hedging Rate")
    ax.set_title("Hedging/Uncertainty by Prompt Type")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_ylim(0, max(max(dir_hedge), max(neu_hedge)) * 1.4 + 0.05)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "directive_vs_neutral.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved comparison plot to {FIGURES_DIR}/directive_vs_neutral.png")


if __name__ == "__main__":
    run_neutral_experiment()
