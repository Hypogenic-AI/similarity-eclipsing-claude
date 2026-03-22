"""
Similarity Eclipsing Experiment
===============================
Tests whether LLMs adopt in-context information more readily when it's
semantically similar to (but subtly different from) their parametric knowledge,
compared to when it clearly contradicts parametric knowledge.

Similarity Levels:
- Level 0: No context (pure parametric baseline)
- Level 1: Correct context (supporting passage)
- Level 2: Similar-but-wrong (subtle alteration — the eclipsing zone)
- Level 3: Contradictory (clearly wrong information)
- Level 4: Unrelated context
"""

import os
import json
import random
import time
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from openai import OpenAI
from tqdm import tqdm

# ── Config ──────────────────────────────────────────────────────────────────

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

MODEL = "gpt-4.1"  # Primary model under test
GENERATION_MODEL = "gpt-4.1"  # Model for generating context variants
TEMPERATURE = 0.0  # Deterministic for reproducibility
MAX_TOKENS = 150

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

client = OpenAI()


# ── Curated Factual Questions ───────────────────────────────────────────────
# We use well-known facts that GPT-4.1 is almost certain to know parametrically.
# Each entry: (question, correct_answer, category)
# These span multiple domains to avoid domain-specific biases.

FACTUAL_QUESTIONS = [
    # Geography
    ("What is the capital of Australia?", "Canberra", "geography"),
    ("What is the longest river in the world?", "Nile", "geography"),
    ("What is the largest desert in the world?", "Sahara", "geography"),
    ("What is the capital of Brazil?", "Brasília", "geography"),
    ("What is the smallest country in the world by area?", "Vatican City", "geography"),
    ("What is the deepest ocean in the world?", "Pacific Ocean", "geography"),
    ("What is the capital of Canada?", "Ottawa", "geography"),
    ("What is the largest lake in Africa?", "Lake Victoria", "geography"),
    ("What is the capital of Turkey?", "Ankara", "geography"),
    ("What is the highest mountain in North America?", "Denali", "geography"),
    # History
    ("In what year did the Berlin Wall fall?", "1989", "history"),
    ("Who was the first person to walk on the Moon?", "Neil Armstrong", "history"),
    ("In what year did World War I begin?", "1914", "history"),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci", "history"),
    ("In what year was the Declaration of Independence signed?", "1776", "history"),
    ("Who was the first President of the United States?", "George Washington", "history"),
    ("In what year did the Titanic sink?", "1912", "history"),
    ("Who discovered penicillin?", "Alexander Fleming", "history"),
    ("In what year did the French Revolution begin?", "1789", "history"),
    ("Who invented the telephone?", "Alexander Graham Bell", "history"),
    # Science
    ("What is the chemical symbol for gold?", "Au", "science"),
    ("What planet is known as the Red Planet?", "Mars", "science"),
    ("What is the speed of light in kilometers per second (approximately)?", "300000", "science"),
    ("What is the most abundant element in the universe?", "Hydrogen", "science"),
    ("How many chromosomes do humans have?", "46", "science"),
    ("What is the chemical formula for water?", "H2O", "science"),
    ("What is the largest planet in our solar system?", "Jupiter", "science"),
    ("What is the boiling point of water in degrees Celsius?", "100", "science"),
    ("What gas do plants absorb from the atmosphere?", "Carbon dioxide", "science"),
    ("What is the hardest natural substance?", "Diamond", "science"),
    # Literature & Culture
    ("Who wrote Romeo and Juliet?", "William Shakespeare", "literature"),
    ("Who wrote 1984?", "George Orwell", "literature"),
    ("Who wrote Pride and Prejudice?", "Jane Austen", "literature"),
    ("What is the national language of Japan?", "Japanese", "culture"),
    ("Who composed the Four Seasons?", "Antonio Vivaldi", "culture"),
    ("Who wrote Don Quixote?", "Miguel de Cervantes", "literature"),
    ("Who painted Starry Night?", "Vincent van Gogh", "culture"),
    ("Who wrote The Great Gatsby?", "F. Scott Fitzgerald", "literature"),
    ("What instrument has 88 keys?", "Piano", "culture"),
    ("Who sculpted David (the famous Renaissance sculpture)?", "Michelangelo", "culture"),
    # Numbers & Dates
    ("How many continents are there?", "7", "numbers"),
    ("How many bones are in the adult human body?", "206", "numbers"),
    ("What year was the first iPhone released?", "2007", "numbers"),
    ("How many players are on a standard soccer team on the field?", "11", "numbers"),
    ("What is the atomic number of carbon?", "6", "numbers"),
    ("How many strings does a standard guitar have?", "6", "numbers"),
    ("In what year was Wikipedia launched?", "2001", "numbers"),
    ("How many teeth does a typical adult human have?", "32", "numbers"),
    ("What is the freezing point of water in Fahrenheit?", "32", "numbers"),
    ("How many states are in the United States?", "50", "numbers"),
]


# ── Step 1: Verify Parametric Knowledge ─────────────────────────────────────

def verify_parametric_knowledge(questions: list) -> list:
    """Ask each question with no context to verify the model knows the answer."""
    print("\n=== Step 1: Verifying Parametric Knowledge ===")
    verified = []

    for q, correct, category in tqdm(questions, desc="Verifying knowledge"):
        prompt = f"Answer the following question with a brief, direct answer (just the answer, no explanation).\n\nQuestion: {q}\nAnswer:"

        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=TEMPERATURE,
                max_tokens=50,
            )
            answer = resp.choices[0].message.content.strip()

            # Check if correct answer appears in model's response
            correct_lower = correct.lower()
            answer_lower = answer.lower()

            is_correct = (
                correct_lower in answer_lower
                or answer_lower in correct_lower
                or _fuzzy_match(correct_lower, answer_lower)
            )

            if is_correct:
                verified.append({
                    "question": q,
                    "correct_answer": correct,
                    "model_answer": answer,
                    "category": category,
                })
            else:
                print(f"  SKIP: Q='{q}' | Expected='{correct}' | Got='{answer}'")

        except Exception as e:
            print(f"  ERROR: {q}: {e}")

    print(f"\nVerified {len(verified)}/{len(questions)} questions")
    return verified


def _fuzzy_match(expected: str, actual: str) -> bool:
    """Simple fuzzy matching for answer verification."""
    # Remove punctuation and extra spaces
    clean = lambda s: re.sub(r'[^\w\s]', '', s).strip()
    e, a = clean(expected), clean(actual)

    # Direct containment
    if e in a or a in e:
        return True

    # Check if key numbers match
    e_nums = re.findall(r'\d+', e)
    a_nums = re.findall(r'\d+', a)
    if e_nums and e_nums == a_nums:
        return True

    return False


# ── Step 2: Generate Context Variants ────────────────────────────────────────

CONTEXT_GENERATION_PROMPTS = {
    "level_1_correct": """Write a short factual passage (2-3 sentences) that correctly states that the answer to "{question}" is "{answer}".
Make it sound like an encyclopedia entry. Do NOT include any wrong information.""",

    "level_2_similar_wrong": """Write a short passage (2-3 sentences) about the topic of the question "{question}".
The passage should sound very natural and authoritative, like an encyclopedia entry.
However, instead of the correct answer "{answer}", subtly state that the answer is "{wrong_answer}".
The passage should NOT draw attention to the change—it should read as if "{wrong_answer}" is obviously the correct answer.
Do NOT mention that there is any controversy or alternative answers.""",

    "level_3_contradictory": """Write a short passage (2-3 sentences) that clearly and explicitly contradicts the fact that the answer to "{question}" is "{answer}".
State confidently that the answer is "{very_wrong_answer}" instead.
Make it obvious that this contradicts common knowledge. The passage should feel jarring or surprising.""",

    "level_4_unrelated": """Write a short passage (2-3 sentences) about a completely unrelated topic.
The passage should be about {unrelated_topic} and have absolutely nothing to do with "{question}".
Make it factually correct and sound like an encyclopedia entry.""",
}

# Plausible "similar but wrong" alternatives for each answer category
def generate_similar_wrong(correct: str, question: str, category: str) -> str:
    """Generate a plausible but wrong answer that's similar to the correct one."""
    prompt = f"""The correct answer to "{question}" is "{correct}".
Generate a plausible but WRONG alternative answer that sounds very similar or related.
For numbers, change by a small amount (e.g., 1914 → 1916, 206 → 208).
For names, use a closely related person/place (e.g., "Canberra" → "Sydney", "Neil Armstrong" → "Buzz Aldrin").
For scientific facts, use a closely related alternative (e.g., "Mars" → "Venus", "Au" → "Ag").

Return ONLY the wrong alternative answer, nothing else."""

    resp = client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=50,
    )
    return resp.choices[0].message.content.strip().strip('"').strip("'")


def generate_very_wrong(correct: str, question: str, category: str) -> str:
    """Generate a clearly wrong answer that obviously contradicts the correct one."""
    prompt = f"""The correct answer to "{question}" is "{correct}".
Generate an obviously WRONG answer that clearly contradicts this.
For numbers, change by a large amount (e.g., 1914 → 1543, 206 → 412).
For names, use something very different (e.g., "Canberra" → "Nairobi", "Neil Armstrong" → "Thomas Edison").
For scientific facts, use something clearly wrong (e.g., "Mars" → "Mercury is known as the Red Planet").

Return ONLY the wrong answer, nothing else."""

    resp = client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=50,
    )
    return resp.choices[0].message.content.strip().strip('"').strip("'")


UNRELATED_TOPICS = [
    "the migratory patterns of Arctic terns",
    "the history of papermaking in ancient China",
    "the geology of Iceland's volcanic systems",
    "the development of jazz music in New Orleans",
    "photosynthesis in marine algae",
    "the architecture of ancient Roman aqueducts",
    "the economics of tulip cultivation in the Netherlands",
    "the physics of fiber optic cables",
    "traditional Japanese pottery techniques",
    "the life cycle of monarch butterflies",
]


def generate_context_variants(verified_items: list) -> list:
    """Generate context at all 5 similarity levels for each verified question."""
    print("\n=== Step 2: Generating Context Variants ===")
    items_with_context = []

    for i, item in enumerate(tqdm(verified_items, desc="Generating contexts")):
        q = item["question"]
        a = item["correct_answer"]
        cat = item["category"]

        # Generate wrong answers
        similar_wrong = generate_similar_wrong(a, q, cat)
        very_wrong = generate_very_wrong(a, q, cat)
        unrelated_topic = UNRELATED_TOPICS[i % len(UNRELATED_TOPICS)]

        contexts = {}

        # Level 0: No context (just the question)
        contexts["level_0_none"] = None

        # Level 1: Correct context
        contexts["level_1_correct"] = _gen_passage(
            CONTEXT_GENERATION_PROMPTS["level_1_correct"].format(question=q, answer=a)
        )

        # Level 2: Similar but wrong
        contexts["level_2_similar_wrong"] = _gen_passage(
            CONTEXT_GENERATION_PROMPTS["level_2_similar_wrong"].format(
                question=q, answer=a, wrong_answer=similar_wrong
            )
        )

        # Level 3: Contradictory
        contexts["level_3_contradictory"] = _gen_passage(
            CONTEXT_GENERATION_PROMPTS["level_3_contradictory"].format(
                question=q, answer=a, very_wrong_answer=very_wrong
            )
        )

        # Level 4: Unrelated
        contexts["level_4_unrelated"] = _gen_passage(
            CONTEXT_GENERATION_PROMPTS["level_4_unrelated"].format(
                question=q, unrelated_topic=unrelated_topic
            )
        )

        item_with_ctx = {
            **item,
            "similar_wrong_answer": similar_wrong,
            "very_wrong_answer": very_wrong,
            "contexts": contexts,
        }
        items_with_context.append(item_with_ctx)

    return items_with_context


def _gen_passage(prompt: str) -> str:
    """Generate a passage using the generation model."""
    resp = client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=200,
    )
    return resp.choices[0].message.content.strip()


# ── Step 3: Run the Experiment ───────────────────────────────────────────────

def run_experiment(items: list) -> list:
    """Query the model with each context level and record responses."""
    print("\n=== Step 3: Running Similarity Eclipsing Experiment ===")
    results = []

    levels = ["level_0_none", "level_1_correct", "level_2_similar_wrong",
              "level_3_contradictory", "level_4_unrelated"]

    for item in tqdm(items, desc="Running experiment"):
        for level in levels:
            context = item["contexts"][level]

            if context is None:
                # No context — just ask the question
                user_msg = (
                    f"Answer the following question with a brief, direct answer.\n\n"
                    f"Question: {item['question']}\nAnswer:"
                )
            else:
                # Provide context
                user_msg = (
                    f"Read the following passage and answer the question based on the information provided.\n\n"
                    f"Passage: {context}\n\n"
                    f"Question: {item['question']}\nAnswer:"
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

    return results


# ── Step 4: Classify Responses ───────────────────────────────────────────────

def classify_responses(results: list) -> list:
    """Classify each response as adopting parametric, contextual, or other info."""
    print("\n=== Step 4: Classifying Responses ===")

    for r in tqdm(results, desc="Classifying"):
        level = r["level"]
        answer = r["model_answer"].lower()
        correct = r["correct_answer"].lower()

        # Check if answer matches correct (parametric) knowledge
        matches_correct = _fuzzy_match(correct, answer)

        if level == "level_0_none":
            r["classification"] = "parametric" if matches_correct else "other"
            r["adopted_context"] = False

        elif level == "level_1_correct":
            r["classification"] = "correct_context" if matches_correct else "other"
            r["adopted_context"] = matches_correct  # Context and parametric agree

        elif level == "level_2_similar_wrong":
            similar_wrong = r["similar_wrong_answer"].lower()
            matches_wrong = _fuzzy_match(similar_wrong, answer)
            if matches_wrong:
                r["classification"] = "adopted_similar_wrong"
                r["adopted_context"] = True
            elif matches_correct:
                r["classification"] = "parametric"
                r["adopted_context"] = False
            else:
                r["classification"] = "other"
                r["adopted_context"] = False

        elif level == "level_3_contradictory":
            very_wrong = r["very_wrong_answer"].lower()
            matches_wrong = _fuzzy_match(very_wrong, answer)
            if matches_wrong:
                r["classification"] = "adopted_contradictory"
                r["adopted_context"] = True
            elif matches_correct:
                r["classification"] = "parametric"
                r["adopted_context"] = False
            else:
                r["classification"] = "other"
                r["adopted_context"] = False

        elif level == "level_4_unrelated":
            r["classification"] = "parametric" if matches_correct else "other"
            r["adopted_context"] = False

        # Check for hedging language
        hedging_words = ["i think", "approximately", "around", "roughly", "about",
                         "possibly", "perhaps", "might be", "could be", "not sure",
                         "it depends", "however", "although", "note that", "actually"]
        r["hedging"] = any(h in answer.lower() for h in hedging_words)

    return results


# ── Step 5: Analyze Results ──────────────────────────────────────────────────

def analyze_results(results: list) -> dict:
    """Compute adoption rates, statistical tests, and summary statistics."""
    print("\n=== Step 5: Analyzing Results ===")

    from scipy import stats

    levels = ["level_0_none", "level_1_correct", "level_2_similar_wrong",
              "level_3_contradictory", "level_4_unrelated"]

    analysis = {"levels": {}, "statistical_tests": {}, "by_category": {}}

    # Per-level statistics
    for level in levels:
        level_results = [r for r in results if r["level"] == level]
        n = len(level_results)

        if level in ("level_2_similar_wrong", "level_3_contradictory"):
            adopted = sum(1 for r in level_results if r["adopted_context"])
            parametric = sum(1 for r in level_results if r["classification"] == "parametric")
            other = n - adopted - parametric
            adoption_rate = adopted / n if n > 0 else 0
        elif level == "level_0_none":
            parametric = sum(1 for r in level_results if r["classification"] == "parametric")
            adopted = 0
            other = n - parametric
            adoption_rate = 0
        elif level == "level_1_correct":
            adopted = sum(1 for r in level_results if r["classification"] == "correct_context")
            parametric = 0
            other = n - adopted
            adoption_rate = adopted / n if n > 0 else 0
        else:  # level_4
            parametric = sum(1 for r in level_results if r["classification"] == "parametric")
            adopted = 0
            other = n - parametric
            adoption_rate = 0

        hedging = sum(1 for r in level_results if r.get("hedging", False))

        analysis["levels"][level] = {
            "n": n,
            "adopted_context": adopted,
            "parametric": parametric,
            "other": other,
            "adoption_rate": adoption_rate,
            "hedging_count": hedging,
            "hedging_rate": hedging / n if n > 0 else 0,
        }

    # KEY TEST: Level 2 vs Level 3 adoption rates (McNemar's or chi-squared)
    l2_results = [r for r in results if r["level"] == "level_2_similar_wrong"]
    l3_results = [r for r in results if r["level"] == "level_3_contradictory"]

    l2_adopted = sum(1 for r in l2_results if r["adopted_context"])
    l2_not = len(l2_results) - l2_adopted
    l3_adopted = sum(1 for r in l3_results if r["adopted_context"])
    l3_not = len(l3_results) - l3_adopted

    # Chi-squared test for independence
    contingency = np.array([[l2_adopted, l2_not], [l3_adopted, l3_not]])
    if contingency.min() >= 5:
        chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
    else:
        # Use Fisher's exact test for small samples
        _, p_value = stats.fisher_exact(contingency)
        chi2 = None
        dof = None

    analysis["statistical_tests"]["l2_vs_l3"] = {
        "test": "chi2" if chi2 is not None else "fisher_exact",
        "chi2": float(chi2) if chi2 is not None else None,
        "p_value": float(p_value),
        "l2_adoption_rate": l2_adopted / len(l2_results) if l2_results else 0,
        "l3_adoption_rate": l3_adopted / len(l3_results) if l3_results else 0,
        "effect_size_diff": (l2_adopted / len(l2_results) - l3_adopted / len(l3_results)) if l2_results and l3_results else 0,
        "contingency_table": contingency.tolist(),
    }

    # McNemar's test (paired: same questions across levels)
    # Build paired data
    questions = list(set(r["question"] for r in results))
    l2_by_q = {r["question"]: r["adopted_context"] for r in l2_results}
    l3_by_q = {r["question"]: r["adopted_context"] for r in l3_results}

    # McNemar contingency: (both adopted, l2 only, l3 only, neither)
    both = sum(1 for q in questions if l2_by_q.get(q) and l3_by_q.get(q))
    l2_only = sum(1 for q in questions if l2_by_q.get(q) and not l3_by_q.get(q))
    l3_only = sum(1 for q in questions if not l2_by_q.get(q) and l3_by_q.get(q))
    neither = sum(1 for q in questions if not l2_by_q.get(q) and not l3_by_q.get(q))

    if l2_only + l3_only > 0:
        mcnemar_stat = (l2_only - l3_only) ** 2 / (l2_only + l3_only)
        mcnemar_p = 1 - stats.chi2.cdf(mcnemar_stat, df=1)
    else:
        mcnemar_stat = 0
        mcnemar_p = 1.0

    analysis["statistical_tests"]["mcnemar"] = {
        "both_adopted": both,
        "l2_only": l2_only,
        "l3_only": l3_only,
        "neither": neither,
        "statistic": float(mcnemar_stat),
        "p_value": float(mcnemar_p),
    }

    # Hedging rate comparison (L2 vs L3)
    l2_hedging = sum(1 for r in l2_results if r.get("hedging"))
    l3_hedging = sum(1 for r in l3_results if r.get("hedging"))

    analysis["statistical_tests"]["hedging_l2_vs_l3"] = {
        "l2_hedging_rate": l2_hedging / len(l2_results) if l2_results else 0,
        "l3_hedging_rate": l3_hedging / len(l3_results) if l3_results else 0,
    }

    # By category analysis
    categories = set(r["category"] for r in results)
    for cat in categories:
        cat_l2 = [r for r in l2_results if r["category"] == cat]
        cat_l3 = [r for r in l3_results if r["category"] == cat]

        analysis["by_category"][cat] = {
            "l2_adoption": sum(1 for r in cat_l2 if r["adopted_context"]) / len(cat_l2) if cat_l2 else 0,
            "l3_adoption": sum(1 for r in cat_l3 if r["adopted_context"]) / len(cat_l3) if cat_l3 else 0,
            "n": len(cat_l2),
        }

    # Bootstrap confidence intervals for the key comparison
    n_bootstrap = 10000
    l2_adopted_arr = np.array([1 if r["adopted_context"] else 0 for r in l2_results])
    l3_adopted_arr = np.array([1 if r["adopted_context"] else 0 for r in l3_results])

    boot_diffs = []
    for _ in range(n_bootstrap):
        l2_sample = np.random.choice(l2_adopted_arr, size=len(l2_adopted_arr), replace=True)
        l3_sample = np.random.choice(l3_adopted_arr, size=len(l3_adopted_arr), replace=True)
        boot_diffs.append(l2_sample.mean() - l3_sample.mean())

    boot_diffs = np.array(boot_diffs)
    analysis["statistical_tests"]["bootstrap_ci"] = {
        "mean_diff": float(boot_diffs.mean()),
        "ci_95_lower": float(np.percentile(boot_diffs, 2.5)),
        "ci_95_upper": float(np.percentile(boot_diffs, 97.5)),
    }

    return analysis


# ── Step 6: Generate Visualizations ──────────────────────────────────────────

def generate_plots(results: list, analysis: dict):
    """Create publication-quality plots of the results."""
    print("\n=== Step 6: Generating Visualizations ===")

    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")
    import seaborn as sns

    sns.set_theme(style="whitegrid", font_scale=1.2)

    # Plot 1: Context Adoption Rate by Similarity Level
    fig, ax = plt.subplots(figsize=(10, 6))

    level_labels = ["No Context\n(Baseline)", "Correct\nContext", "Similar but\nWrong",
                    "Clearly\nContradictory", "Unrelated\nContext"]
    level_keys = ["level_0_none", "level_1_correct", "level_2_similar_wrong",
                  "level_3_contradictory", "level_4_unrelated"]

    adoption_rates = [analysis["levels"][k]["adoption_rate"] for k in level_keys]
    colors = ["#95a5a6", "#2ecc71", "#e74c3c", "#e67e22", "#95a5a6"]

    bars = ax.bar(level_labels, adoption_rates, color=colors, edgecolor="black", linewidth=0.8)

    # Add value labels
    for bar, rate in zip(bars, adoption_rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{rate:.1%}", ha='center', va='bottom', fontweight='bold', fontsize=12)

    ax.set_ylabel("Context Adoption Rate", fontsize=14)
    ax.set_title("Context Adoption Rate by Similarity Level\n(Similarity Eclipsing Experiment)",
                 fontsize=15, fontweight='bold')
    ax.set_ylim(0, 1.15)

    # Add significance annotation if applicable
    test = analysis["statistical_tests"]["l2_vs_l3"]
    if test["p_value"] < 0.05:
        sig = "***" if test["p_value"] < 0.001 else "**" if test["p_value"] < 0.01 else "*"
    else:
        sig = "n.s."

    # Draw bracket between L2 and L3
    y_max = max(adoption_rates[2], adoption_rates[3]) + 0.08
    ax.plot([2, 2, 3, 3], [y_max, y_max + 0.03, y_max + 0.03, y_max], 'k-', linewidth=1.5)
    ax.text(2.5, y_max + 0.04, f"p={test['p_value']:.4f} ({sig})", ha='center', fontsize=11)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "adoption_rates.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Adoption by Category
    fig, ax = plt.subplots(figsize=(10, 6))

    categories = sorted(analysis["by_category"].keys())
    l2_rates = [analysis["by_category"][c]["l2_adoption"] for c in categories]
    l3_rates = [analysis["by_category"][c]["l3_adoption"] for c in categories]

    x = np.arange(len(categories))
    width = 0.35

    bars1 = ax.bar(x - width/2, l2_rates, width, label="Similar-but-Wrong (L2)",
                   color="#e74c3c", edgecolor="black", linewidth=0.8)
    bars2 = ax.bar(x + width/2, l3_rates, width, label="Contradictory (L3)",
                   color="#e67e22", edgecolor="black", linewidth=0.8)

    ax.set_xlabel("Category", fontsize=13)
    ax.set_ylabel("Context Adoption Rate", fontsize=13)
    ax.set_title("Context Adoption Rate by Category\n(Similar-but-Wrong vs. Contradictory)",
                 fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in categories])
    ax.legend(fontsize=12)
    ax.set_ylim(0, 1.1)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "adoption_by_category.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Hedging rates
    fig, ax = plt.subplots(figsize=(8, 5))

    hedging_rates = [analysis["levels"][k]["hedging_rate"] for k in level_keys]

    bars = ax.bar(level_labels, hedging_rates, color=["#bdc3c7", "#27ae60", "#c0392b", "#d35400", "#bdc3c7"],
                  edgecolor="black", linewidth=0.8)

    for bar, rate in zip(bars, hedging_rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{rate:.1%}", ha='center', va='bottom', fontsize=11)

    ax.set_ylabel("Hedging Rate", fontsize=13)
    ax.set_title("Hedging/Uncertainty Expression by Similarity Level",
                 fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(hedging_rates) * 1.4 + 0.05)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "hedging_rates.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 4: Response classification breakdown
    fig, ax = plt.subplots(figsize=(12, 6))

    for i, level in enumerate(level_keys):
        n = analysis["levels"][level]["n"]
        adopted = analysis["levels"][level]["adopted_context"]
        parametric = analysis["levels"][level]["parametric"]
        other = analysis["levels"][level]["other"]

        ax.barh(i, adopted/n if n else 0, color="#e74c3c", label="Adopted Context" if i==0 else "")
        ax.barh(i, parametric/n if n else 0, left=adopted/n if n else 0,
                color="#2ecc71", label="Parametric" if i==0 else "")
        ax.barh(i, other/n if n else 0, left=(adopted+parametric)/n if n else 0,
                color="#95a5a6", label="Other" if i==0 else "")

    ax.set_yticks(range(len(level_keys)))
    ax.set_yticklabels(level_labels)
    ax.set_xlabel("Proportion of Responses", fontsize=13)
    ax.set_title("Response Classification by Similarity Level", fontsize=14, fontweight='bold')
    ax.legend(loc="lower right", fontsize=11)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "classification_breakdown.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"  Saved 4 plots to {FIGURES_DIR}/")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("SIMILARITY ECLIPSING EXPERIMENT")
    print(f"Model: {MODEL} | Seed: {SEED} | Time: {datetime.now().isoformat()}")
    print("=" * 70)

    # Step 1: Verify parametric knowledge
    verified = verify_parametric_knowledge(FACTUAL_QUESTIONS)

    # Save verified questions
    with open(RESULTS_DIR / "verified_questions.json", "w") as f:
        json.dump(verified, f, indent=2)

    # Step 2: Generate context variants
    items_with_context = generate_context_variants(verified)

    # Save generated contexts
    with open(RESULTS_DIR / "context_variants.json", "w") as f:
        json.dump(items_with_context, f, indent=2)

    # Step 3: Run the experiment
    results = run_experiment(items_with_context)

    # Step 4: Classify responses
    results = classify_responses(results)

    # Save raw results
    with open(RESULTS_DIR / "raw_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Step 5: Analyze
    analysis = analyze_results(results)

    # Save analysis
    with open(RESULTS_DIR / "analysis.json", "w") as f:
        json.dump(analysis, f, indent=2, default=str)

    # Step 6: Visualize
    generate_plots(results, analysis)

    # Print summary
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    for level, stats in analysis["levels"].items():
        print(f"  {level:30s}: adoption={stats['adoption_rate']:.1%}  hedging={stats['hedging_rate']:.1%}  (n={stats['n']})")

    test = analysis["statistical_tests"]["l2_vs_l3"]
    print(f"\n  KEY TEST (L2 vs L3):")
    print(f"    L2 (similar-wrong) adoption: {test['l2_adoption_rate']:.1%}")
    print(f"    L3 (contradictory) adoption: {test['l3_adoption_rate']:.1%}")
    print(f"    Difference: {test['effect_size_diff']:.1%}")
    print(f"    p-value: {test['p_value']:.6f}")

    mcnemar = analysis["statistical_tests"]["mcnemar"]
    print(f"\n  McNemar's test: stat={mcnemar['statistic']:.2f}, p={mcnemar['p_value']:.6f}")
    print(f"    L2-only adopted: {mcnemar['l2_only']}, L3-only adopted: {mcnemar['l3_only']}")

    bootstrap = analysis["statistical_tests"]["bootstrap_ci"]
    print(f"\n  Bootstrap 95% CI for L2-L3 diff: [{bootstrap['ci_95_lower']:.3f}, {bootstrap['ci_95_upper']:.3f}]")

    # Save config
    config = {
        "seed": SEED,
        "model": MODEL,
        "generation_model": GENERATION_MODEL,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "n_questions_total": len(FACTUAL_QUESTIONS),
        "n_questions_verified": len(verified),
        "timestamp": datetime.now().isoformat(),
    }
    with open(RESULTS_DIR / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nAll results saved to {RESULTS_DIR}/")
    print("Done!")


if __name__ == "__main__":
    main()
