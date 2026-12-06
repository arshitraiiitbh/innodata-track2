import os
import json
import random
import matplotlib.pyplot as plt

OUTPUT_DIR = "generated_dataset"
IMAGES_DIR = os.path.join(OUTPUT_DIR, "images")
os.makedirs(IMAGES_DIR, exist_ok=True)

CATEGORIES_POOL = [
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
    ["C Prog", "Linear Alg", "Basic Elect", "Eng. Graphics", "Real Anal"],
    ["CodeChef", "Codeforces", "Arrays", "Loops", "Pointers"],
    ["Unnati", "Akshar", "Blender", "Canva", "Capcut"],
    ["Classes", "Lab", "Mess", "Study"],
]

TITLES_POOL = [
    "Weekly Study Hours by Topic",
    "Practice Problems Solved",
    "Weekly Focus Time",
    "Subject Readiness Score",
    "Module Completion Index",
]

COLORS_POOL = [
    ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974", "#64B5CD"],
    ["#2b5c8f", "#38761d", "#b45f06", "#741b47", "#134f5c", "#990000"]
]


def generate_sample(sample_id: int, difficulty: str):
    categories = random.choice(CATEGORIES_POOL)
    title = random.choice(TITLES_POOL)
    colors = random.choice(COLORS_POOL)

    if difficulty == "easy":
        values = random.sample(range(20, 100, 10), len(categories))
        show_labels = True
        rotate_x = 0
    elif difficulty == "medium":
        base = random.randint(40, 70)
        values = [base + random.choice([-4, -2, 0, 2, 4, 6]) for _ in categories]
        values[0] += 5
        values[-1] -= 5
        show_labels = False
        rotate_x = 0
    else:  # "hard"
        base = random.randint(50, 80)
        values = [base + i for i in random.sample(range(-3, 4), len(categories))]
        show_labels = False
        rotate_x = 40

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    bars = ax.bar(categories, values, color=colors[:len(categories)], edgecolor="black", linewidth=0.7)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Value", fontsize=10)
    ax.set_ylim(0, max(values) + 15)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    if rotate_x:
        plt.xticks(rotation=rotate_x, ha="right")

    if show_labels:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold"
            )

    plt.tight_layout()
    image_filename = f"chart_{sample_id:02d}_{difficulty}.png"
    image_path = os.path.join(IMAGES_DIR, image_filename)
    plt.savefig(image_path)
    plt.close(fig)

    max_val = max(values)
    min_val = min(values)
    max_cat = categories[values.index(max_val)]
    diff_val = max_val - min_val

    tasks = [
        {
            "task_id": f"{sample_id:02d}_max",
            "question": "Which category has the highest bar in this chart? Reply with ONLY the exact category name.",
            "ground_truth": max_cat,
            "reasoning_type": "extremum_identification"
        },
        {
            "task_id": f"{sample_id:02d}_diff",
            "question": "What is the exact numerical difference between the highest bar and the lowest bar? Reply with ONLY a single number.",
            "ground_truth": str(diff_val),
            "reasoning_type": "visual_arithmetic"
        }
    ]

    return {
        "sample_id": sample_id,
        "difficulty": difficulty,
        "image_path": image_path,
        "tasks": tasks
    }


def main():
    random.seed(42)
    dataset = []
    difficulties = ["easy"] * 5 + ["medium"] * 5 + ["hard"] * 5

    for idx, diff in enumerate(difficulties, start=1):
        dataset.append(generate_sample(idx, diff))

    dataset_file = os.path.join(OUTPUT_DIR, "dataset.json")
    with open(dataset_file, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)

    print(f"Generated {len(dataset)} images and {len(dataset) * 2} tasks in '{dataset_file}'")


if __name__ == "__main__":
    main()