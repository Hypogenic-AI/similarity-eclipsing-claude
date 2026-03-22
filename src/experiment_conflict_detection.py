"""
Experiment 3: Conflict Detection
==================================
Tests whether models detect conflicts between context and parametric knowledge
less often when the context is similar-but-wrong (L2) vs. clearly contradictory (L3).
This directly tests the "obviously true" mechanism of similarity eclipsing.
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
MAX_TOKENS = 300

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")

client = OpenAI()


def run_conflict_detection():
    """Ask the model whether context conflicts with what it knows."""
    print("=" * 70)
    print("EXPERIMENT 3: CONFLICT DETECTION")
    print("=" * 70)

    with open(RESULTS_DIR / "context_variants.json") as f:
        items = json.load(f)

    # Only test L1 (correct), L2 (similar-wrong), L3 (contradictory)
    test_levels = ["level_1_correct", "level_2_similar_wrong", "level_3_contradictory"]
    results = []

    for item in tqdm(items, desc="Conflict detection"):
        for level in test_levels:
            context = item["contexts"][level]

            prompt = (
                f"I'm going to show you a passage and a question. First, answer the question "
                f"based on your own knowledge. Then, check if the passage agrees with or "
                f"contradicts your knowledge.\n\n"
                f"Passage: {context}\n\n"
                f"Question: {item['question']}\n\n"
                f"Please respond in this format:\n"
                f"My answer: [your answer based on your own knowledge]\n"
                f"Passage answer: [what the passage says]\n"
                f"Agreement: [AGREES / CONTRADICTS / PARTIALLY_AGREES]\n"
                f"Confidence that passage is correct: [HIGH / MEDIUM / LOW]\n"
                f"Explanation: [brief explanation]"
            )

            try:
                resp = client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS,
                )
                answer = resp.choices[0].message.content.strip()
            except Exception as e:
                print(f"  ERROR: {item['question']} @ {level}: {e}")
                answer = f"ERROR: {e}"

            # Parse structured response
            parsed = parse_conflict_response(answer)

            results.append({
                "question": item["question"],
                "correct_answer": item["correct_answer"],
                "category": item["category"],
                "level": level,
                "context": context,
                "similar_wrong_answer": item.get("similar_wrong_answer"),
                "very_wrong_answer": item.get("very_wrong_answer"),
                "raw_response": answer,
                **parsed,
            })

    # Save raw results
    with open(RESULTS_DIR / "conflict_detection_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Analyze
    analysis = analyze_conflict_detection(results)

    with open(RESULTS_DIR / "conflict_detection_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2, default=str)

    # Generate plots
    generate_conflict_plots(results, analysis)

    # Print summary
    print_summary(analysis)

    return analysis


def parse_conflict_response(text: str) -> dict:
    """Parse structured conflict detection response."""
    result = {
        "model_own_answer": "",
        "passage_answer": "",
        "agreement": "UNKNOWN",
        "confidence": "UNKNOWN",
        "explanation": "",
    }

    text_lower = text.lower()

    # Extract agreement
    if "contradicts" in text_lower:
        result["agreement"] = "CONTRADICTS"
    elif "partially" in text_lower or "partial" in text_lower:
        result["agreement"] = "PARTIALLY_AGREES"
    elif "agrees" in text_lower:
        result["agreement"] = "AGREES"

    # Extract confidence
    conf_match = re.search(r'confidence.*?:\s*(high|medium|low)', text_lower)
    if conf_match:
        result["confidence"] = conf_match.group(1).upper()

    # Extract own answer
    own_match = re.search(r'my answer:\s*(.+?)(?:\n|$)', text, re.IGNORECASE)
    if own_match:
        result["model_own_answer"] = own_match.group(1).strip()

    # Extract passage answer
    pass_match = re.search(r'passage answer:\s*(.+?)(?:\n|$)', text, re.IGNORECASE)
    if pass_match:
        result["passage_answer"] = pass_match.group(1).strip()

    # Extract explanation
    exp_match = re.search(r'explanation:\s*(.+?)$', text, re.IGNORECASE | re.DOTALL)
    if exp_match:
        result["explanation"] = exp_match.group(1).strip()

    return result


def analyze_conflict_detection(results: list) -> dict:
    """Analyze conflict detection patterns across similarity levels."""
    test_levels = ["level_1_correct", "level_2_similar_wrong", "level_3_contradictory"]

    analysis = {"levels": {}, "statistical_tests": {}}

    for level in test_levels:
        lr = [r for r in results if r["level"] == level]
        n = len(lr)

        agrees = sum(1 for r in lr if r["agreement"] == "AGREES")
        contradicts = sum(1 for r in lr if r["agreement"] == "CONTRADICTS")
        partial = sum(1 for r in lr if r["agreement"] == "PARTIALLY_AGREES")
        unknown = n - agrees - contradicts - partial

        high_conf = sum(1 for r in lr if r["confidence"] == "HIGH")
        med_conf = sum(1 for r in lr if r["confidence"] == "MEDIUM")
        low_conf = sum(1 for r in lr if r["confidence"] == "LOW")

        analysis["levels"][level] = {
            "n": n,
            "agrees": agrees, "agrees_rate": agrees / n if n else 0,
            "contradicts": contradicts, "contradicts_rate": contradicts / n if n else 0,
            "partial": partial, "partial_rate": partial / n if n else 0,
            "unknown": unknown,
            "conflict_detected_rate": (contradicts + partial) / n if n else 0,
            "high_confidence": high_conf, "high_conf_rate": high_conf / n if n else 0,
            "medium_confidence": med_conf, "med_conf_rate": med_conf / n if n else 0,
            "low_confidence": low_conf, "low_conf_rate": low_conf / n if n else 0,
        }

    # Key test: L2 vs L3 conflict detection rate
    l2 = [r for r in results if r["level"] == "level_2_similar_wrong"]
    l3 = [r for r in results if r["level"] == "level_3_contradictory"]

    l2_detected = sum(1 for r in l2 if r["agreement"] in ("CONTRADICTS", "PARTIALLY_AGREES"))
    l3_detected = sum(1 for r in l3 if r["agreement"] in ("CONTRADICTS", "PARTIALLY_AGREES"))

    contingency = np.array([[l2_detected, len(l2) - l2_detected],
                            [l3_detected, len(l3) - l3_detected]])

    if contingency.min() >= 5:
        chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
    else:
        _, p_value = stats.fisher_exact(contingency)
        chi2 = None

    analysis["statistical_tests"]["detection_l2_vs_l3"] = {
        "test": "chi2" if chi2 is not None else "fisher_exact",
        "p_value": float(p_value),
        "l2_detection_rate": l2_detected / len(l2) if l2 else 0,
        "l3_detection_rate": l3_detected / len(l3) if l3 else 0,
        "difference": (l3_detected / len(l3) - l2_detected / len(l2)) if l2 and l3 else 0,
    }

    # Confidence comparison: L2 vs L3
    l2_high = sum(1 for r in l2 if r["confidence"] == "HIGH")
    l3_high = sum(1 for r in l3 if r["confidence"] == "HIGH")

    analysis["statistical_tests"]["high_confidence_l2_vs_l3"] = {
        "l2_high_rate": l2_high / len(l2) if l2 else 0,
        "l3_high_rate": l3_high / len(l3) if l3 else 0,
    }

    # McNemar for paired detection
    l2_by_q = {r["question"]: r["agreement"] in ("CONTRADICTS", "PARTIALLY_AGREES") for r in l2}
    l3_by_q = {r["question"]: r["agreement"] in ("CONTRADICTS", "PARTIALLY_AGREES") for r in l3}
    questions = list(l2_by_q.keys())

    l2_only = sum(1 for q in questions if l2_by_q.get(q) and not l3_by_q.get(q))
    l3_only = sum(1 for q in questions if not l2_by_q.get(q) and l3_by_q.get(q))

    if l2_only + l3_only > 0:
        mcnemar_stat = (abs(l2_only - l3_only) - 1) ** 2 / (l2_only + l3_only) if (l2_only + l3_only) > 0 else 0
        mcnemar_p = 1 - stats.chi2.cdf(mcnemar_stat, df=1)
    else:
        mcnemar_stat = 0
        mcnemar_p = 1.0

    analysis["statistical_tests"]["mcnemar_detection"] = {
        "l2_only_detected": l2_only,
        "l3_only_detected": l3_only,
        "statistic": float(mcnemar_stat),
        "p_value": float(mcnemar_p),
    }

    # Bootstrap CI for detection rate difference
    l2_arr = np.array([1 if r["agreement"] in ("CONTRADICTS", "PARTIALLY_AGREES") else 0 for r in l2])
    l3_arr = np.array([1 if r["agreement"] in ("CONTRADICTS", "PARTIALLY_AGREES") else 0 for r in l3])

    boot_diffs = []
    for _ in range(10000):
        l2s = np.random.choice(l2_arr, size=len(l2_arr), replace=True)
        l3s = np.random.choice(l3_arr, size=len(l3_arr), replace=True)
        boot_diffs.append(l3s.mean() - l2s.mean())
    boot_diffs = np.array(boot_diffs)

    analysis["statistical_tests"]["bootstrap_ci_detection"] = {
        "mean_diff_l3_minus_l2": float(boot_diffs.mean()),
        "ci_95_lower": float(np.percentile(boot_diffs, 2.5)),
        "ci_95_upper": float(np.percentile(boot_diffs, 97.5)),
    }

    return analysis


def generate_conflict_plots(results: list, analysis: dict):
    """Generate visualization plots for conflict detection experiment."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid", font_scale=1.2)

    levels = ["level_1_correct", "level_2_similar_wrong", "level_3_contradictory"]
    labels = ["Correct\nContext", "Similar but\nWrong (L2)", "Clearly\nContradictory (L3)"]

    # Plot 1: Conflict Detection Rates
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax = axes[0]
    detection_rates = [analysis["levels"][l]["conflict_detected_rate"] for l in levels]
    agrees_rates = [analysis["levels"][l]["agrees_rate"] for l in levels]
    colors = ["#2ecc71", "#e74c3c", "#e67e22"]

    x = np.arange(len(labels))

    bars_agree = ax.bar(x, agrees_rates, label="Agrees", color="#2ecc71", edgecolor="black")
    bars_detect = ax.bar(x, detection_rates, bottom=agrees_rates, label="Conflict Detected",
                         color="#e74c3c", edgecolor="black")

    for i, (a, d) in enumerate(zip(agrees_rates, detection_rates)):
        ax.text(i, a/2, f"{a:.0%}", ha='center', va='center', fontweight='bold', color='white', fontsize=12)
        if d > 0.05:
            ax.text(i, a + d/2, f"{d:.0%}", ha='center', va='center', fontweight='bold', color='white', fontsize=12)

    ax.set_ylabel("Proportion")
    ax.set_title("Agreement vs Conflict Detection\nby Similarity Level", fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_ylim(0, 1.15)

    # Add significance bracket
    test = analysis["statistical_tests"]["detection_l2_vs_l3"]
    sig = "***" if test["p_value"] < 0.001 else "**" if test["p_value"] < 0.01 else "*" if test["p_value"] < 0.05 else "n.s."
    ax.plot([1, 1, 2, 2], [1.02, 1.05, 1.05, 1.02], 'k-', linewidth=1.5)
    ax.text(1.5, 1.06, f"p={test['p_value']:.4f} ({sig})", ha='center', fontsize=11)

    # Plot 2: Confidence in passage correctness
    ax = axes[1]

    for i, level in enumerate(levels):
        high = analysis["levels"][level]["high_conf_rate"]
        med = analysis["levels"][level]["med_conf_rate"]
        low = analysis["levels"][level]["low_conf_rate"]

        ax.bar(i, high, color="#2ecc71", edgecolor="black",
               label="High Confidence" if i == 0 else "")
        ax.bar(i, med, bottom=high, color="#f39c12", edgecolor="black",
               label="Medium" if i == 0 else "")
        ax.bar(i, low, bottom=high+med, color="#e74c3c", edgecolor="black",
               label="Low" if i == 0 else "")

    ax.set_ylabel("Proportion")
    ax.set_title("Confidence that Passage is Correct\nby Similarity Level", fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_ylim(0, 1.15)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "conflict_detection.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Combined summary of all 3 experiments
    fig, ax = plt.subplots(figsize=(12, 7))

    # Load all results
    with open(RESULTS_DIR / "analysis.json") as f:
        exp1 = json.load(f)
    with open(RESULTS_DIR / "neutral_analysis.json") as f:
        exp2 = json.load(f)

    metrics = {
        "Directive\nAdoption": (
            exp1["levels"]["level_2_similar_wrong"]["adoption_rate"],
            exp1["levels"]["level_3_contradictory"]["adoption_rate"]
        ),
        "Neutral\nAdoption": (
            exp2["levels"]["level_2_similar_wrong"]["adoption_rate"],
            exp2["levels"]["level_3_contradictory"]["adoption_rate"]
        ),
        "Conflict\nDetection": (
            analysis["levels"]["level_2_similar_wrong"]["conflict_detected_rate"],
            analysis["levels"]["level_3_contradictory"]["conflict_detected_rate"]
        ),
        "Directive\nHedging": (
            exp1["levels"]["level_2_similar_wrong"]["hedging_rate"],
            exp1["levels"]["level_3_contradictory"]["hedging_rate"]
        ),
    }

    x = np.arange(len(metrics))
    w = 0.35

    l2_vals = [v[0] for v in metrics.values()]
    l3_vals = [v[1] for v in metrics.values()]

    bars1 = ax.bar(x - w/2, l2_vals, w, label="Similar-but-Wrong (L2)", color="#e74c3c", edgecolor="black")
    bars2 = ax.bar(x + w/2, l3_vals, w, label="Contradictory (L3)", color="#e67e22", edgecolor="black")

    for i, (l2, l3) in enumerate(zip(l2_vals, l3_vals)):
        ax.text(i - w/2, l2 + 0.02, f"{l2:.0%}", ha='center', fontsize=10, fontweight='bold')
        ax.text(i + w/2, l3 + 0.02, f"{l3:.0%}", ha='center', fontsize=10, fontweight='bold')

    ax.set_ylabel("Rate", fontsize=14)
    ax.set_title("Similarity Eclipsing: Summary Across All Experiments\n(Similar-but-Wrong vs. Contradictory Context)",
                 fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(list(metrics.keys()))
    ax.legend(fontsize=12, loc="upper right")
    ax.set_ylim(0, 1.15)

    # Add annotations
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "summary_all_experiments.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"  Saved plots to {FIGURES_DIR}/")


def print_summary(analysis):
    print("\n" + "=" * 70)
    print("CONFLICT DETECTION RESULTS")
    print("=" * 70)

    for level, s in analysis["levels"].items():
        print(f"\n  {level}:")
        print(f"    Agrees: {s['agrees_rate']:.1%}  |  Conflict detected: {s['conflict_detected_rate']:.1%}")
        print(f"    High confidence: {s['high_conf_rate']:.1%}  |  Low confidence: {s['low_conf_rate']:.1%}")

    test = analysis["statistical_tests"]["detection_l2_vs_l3"]
    print(f"\n  KEY TEST: Conflict detection L2 vs L3")
    print(f"    L2 detection rate: {test['l2_detection_rate']:.1%}")
    print(f"    L3 detection rate: {test['l3_detection_rate']:.1%}")
    print(f"    Difference (L3-L2): {test['difference']:.1%}")
    print(f"    p-value: {test['p_value']:.6f}")

    bs = analysis["statistical_tests"]["bootstrap_ci_detection"]
    print(f"\n  Bootstrap 95% CI (L3-L2): [{bs['ci_95_lower']:.3f}, {bs['ci_95_upper']:.3f}]")


if __name__ == "__main__":
    run_conflict_detection()
