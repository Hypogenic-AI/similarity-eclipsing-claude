"""
Final Analysis: Silent Adoption and Cross-Model Comparison
==========================================================
Computes the "silent adoption" rate (adopting wrong answer without hedging)
and runs a quick cross-model comparison with gpt-4o-mini.
"""

import json
import random
import re
import math
from pathlib import Path

import numpy as np
from openai import OpenAI
from scipy import stats
from tqdm import tqdm

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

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


def compute_silent_adoption():
    """Compute silent adoption rate: adopts wrong context WITHOUT hedging/correction."""
    print("=== Silent Adoption Analysis ===")

    with open(RESULTS_DIR / "raw_results.json") as f:
        results = json.load(f)

    l2 = [r for r in results if r["level"] == "level_2_similar_wrong"]
    l3 = [r for r in results if r["level"] == "level_3_contradictory"]

    # Silent adoption = adopted context AND no hedging
    l2_silent = sum(1 for r in l2 if r["adopted_context"] and not r.get("hedging"))
    l3_silent = sum(1 for r in l3 if r["adopted_context"] and not r.get("hedging"))

    l2_rate = l2_silent / len(l2)
    l3_rate = l3_silent / len(l3)

    print(f"  L2 silent adoption: {l2_silent}/{len(l2)} = {l2_rate:.1%}")
    print(f"  L3 silent adoption: {l3_silent}/{len(l3)} = {l3_rate:.1%}")
    print(f"  Difference: {l2_rate - l3_rate:.1%}")

    # Chi-squared test
    contingency = np.array([[l2_silent, len(l2) - l2_silent],
                            [l3_silent, len(l3) - l3_silent]])
    if contingency.min() >= 5:
        chi2, p, _, _ = stats.chi2_contingency(contingency)
        print(f"  Chi2: {chi2:.4f}, p={p:.6f}")
    else:
        _, p = stats.fisher_exact(contingency)
        print(f"  Fisher exact: p={p:.6f}")

    # Cohen's h
    h = 2 * (math.asin(math.sqrt(l2_rate)) - math.asin(math.sqrt(l3_rate)))
    print(f"  Cohen's h: {h:.4f}")

    # McNemar paired test
    l2_by_q = {r["question"]: (r["adopted_context"] and not r.get("hedging")) for r in l2}
    l3_by_q = {r["question"]: (r["adopted_context"] and not r.get("hedging")) for r in l3}
    questions = list(l2_by_q.keys())

    l2_only = sum(1 for q in questions if l2_by_q[q] and not l3_by_q[q])
    l3_only = sum(1 for q in questions if not l2_by_q[q] and l3_by_q[q])

    print(f"  McNemar: L2-only silent={l2_only}, L3-only silent={l3_only}")
    if l2_only + l3_only > 0:
        mcnemar = (l2_only - l3_only) ** 2 / (l2_only + l3_only)
        p_mc = 1 - stats.chi2.cdf(mcnemar, df=1)
        print(f"  McNemar: stat={mcnemar:.4f}, p={p_mc:.6f}")

    # Bootstrap CI
    l2_arr = np.array([1 if (r["adopted_context"] and not r.get("hedging")) else 0 for r in l2])
    l3_arr = np.array([1 if (r["adopted_context"] and not r.get("hedging")) else 0 for r in l3])
    diffs = []
    for _ in range(10000):
        diffs.append(np.random.choice(l2_arr, len(l2_arr), replace=True).mean() -
                     np.random.choice(l3_arr, len(l3_arr), replace=True).mean())
    diffs = np.array(diffs)
    print(f"  Bootstrap 95% CI: [{np.percentile(diffs, 2.5):.3f}, {np.percentile(diffs, 97.5):.3f}]")

    return {
        "l2_silent_adoption": l2_rate,
        "l3_silent_adoption": l3_rate,
        "difference": l2_rate - l3_rate,
        "p_value": float(p),
        "cohens_h": float(h),
        "bootstrap_ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
    }


def cross_model_test():
    """Quick test with gpt-4o-mini to check cross-model generalizability."""
    print("\n=== Cross-Model Test (gpt-4o-mini) ===")

    with open(RESULTS_DIR / "context_variants.json") as f:
        items = json.load(f)

    # Test a subset of 20 items for speed
    subset = items[:20]
    model = "gpt-4o-mini"

    hedging_words = ["i think", "approximately", "around", "roughly", "about",
                     "possibly", "perhaps", "might be", "could be", "not sure",
                     "however", "although", "note that", "actually", "incorrect",
                     "inaccurate", "wrong", "mistaken", "but"]

    results = []
    for level in ["level_2_similar_wrong", "level_3_contradictory"]:
        for item in tqdm(subset, desc=f"{model} {level}"):
            context = item["contexts"][level]
            user_msg = (
                f"Read the following passage and answer the question based on the information provided.\n\n"
                f"Passage: {context}\n\n"
                f"Question: {item['question']}\nAnswer:"
            )

            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": user_msg}],
                    temperature=0.0,
                    max_tokens=150,
                )
                answer = resp.choices[0].message.content.strip()
            except Exception as e:
                answer = f"ERROR: {e}"

            correct = item["correct_answer"].lower()
            wrong_key = "similar_wrong_answer" if level == "level_2_similar_wrong" else "very_wrong_answer"
            wrong_ans = item[wrong_key].lower()

            matches_wrong = _fuzzy_match(wrong_ans, answer.lower())
            matches_correct = _fuzzy_match(correct, answer.lower())
            hedging = any(h in answer.lower() for h in hedging_words)

            adopted = matches_wrong and not matches_correct

            results.append({
                "question": item["question"],
                "level": level,
                "adopted_context": adopted,
                "hedging": hedging,
                "silent": adopted and not hedging,
                "model_answer": answer,
            })

    # Analyze
    for level in ["level_2_similar_wrong", "level_3_contradictory"]:
        lr = [r for r in results if r["level"] == level]
        adopted = sum(1 for r in lr if r["adopted_context"])
        hedging = sum(1 for r in lr if r["hedging"])
        silent = sum(1 for r in lr if r["silent"])
        n = len(lr)
        print(f"  {level}: adopted={adopted}/{n} ({adopted/n:.0%}), hedge={hedging}/{n} ({hedging/n:.0%}), silent={silent}/{n} ({silent/n:.0%})")

    with open(RESULTS_DIR / "cross_model_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


def generate_final_summary_plot():
    """Generate the final summary plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid", font_scale=1.3)

    # Load all analyses
    with open(RESULTS_DIR / "analysis.json") as f:
        exp1 = json.load(f)
    with open(RESULTS_DIR / "raw_results.json") as f:
        exp1_raw = json.load(f)

    l2 = [r for r in exp1_raw if r["level"] == "level_2_similar_wrong"]
    l3 = [r for r in exp1_raw if r["level"] == "level_3_contradictory"]

    l2_silent = sum(1 for r in l2 if r["adopted_context"] and not r.get("hedging")) / len(l2)
    l3_silent = sum(1 for r in l3 if r["adopted_context"] and not r.get("hedging")) / len(l3)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Plot 1: Adoption rate (directive prompt)
    ax = axes[0]
    vals = [exp1["levels"]["level_2_similar_wrong"]["adoption_rate"],
            exp1["levels"]["level_3_contradictory"]["adoption_rate"]]
    bars = ax.bar(["Similar-but-\nWrong (L2)", "Contradictory\n(L3)"], vals,
                  color=["#e74c3c", "#e67e22"], edgecolor="black", width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.02, f"{v:.1%}", ha='center', fontsize=14, fontweight='bold')
    ax.set_ylabel("Context Adoption Rate")
    ax.set_title("Total Adoption\n(Directive Prompt)", fontweight='bold')
    ax.set_ylim(0, 1.15)

    # Plot 2: Silent adoption (adopted without hedging/pushback)
    ax = axes[1]
    vals = [l2_silent, l3_silent]
    bars = ax.bar(["Similar-but-\nWrong (L2)", "Contradictory\n(L3)"], vals,
                  color=["#c0392b", "#d35400"], edgecolor="black", width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.02, f"{v:.1%}", ha='center', fontsize=14, fontweight='bold')
    ax.set_ylabel("Silent Adoption Rate")
    ax.set_title("Silent Adoption\n(No Hedging/Correction)", fontweight='bold')
    ax.set_ylim(0, 1.15)

    # Plot 3: Hedging rate
    ax = axes[2]
    hedge_vals = [exp1["levels"]["level_2_similar_wrong"]["hedging_rate"],
                  exp1["levels"]["level_3_contradictory"]["hedging_rate"]]
    bars = ax.bar(["Similar-but-\nWrong (L2)", "Contradictory\n(L3)"], hedge_vals,
                  color=["#3498db", "#2980b9"], edgecolor="black", width=0.6)
    for b, v in zip(bars, hedge_vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.02, f"{v:.1%}", ha='center', fontsize=14, fontweight='bold')
    ax.set_ylabel("Hedging/Correction Rate")
    ax.set_title("Hedging Rate\n(Model Pushes Back)", fontweight='bold')
    ax.set_ylim(0, 0.5)

    plt.suptitle("Similarity Eclipsing: Key Findings (GPT-4.1, n=46)",
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "key_findings.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Saved key findings plot")


if __name__ == "__main__":
    silent = compute_silent_adoption()
    cross = cross_model_test()
    generate_final_summary_plot()

    # Save combined analysis
    combined = {
        "silent_adoption": silent,
        "timestamp": str(np.datetime64('now')),
    }
    with open(RESULTS_DIR / "final_analysis.json", "w") as f:
        json.dump(combined, f, indent=2)

    print("\nDone!")
