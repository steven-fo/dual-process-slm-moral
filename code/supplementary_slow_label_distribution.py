import json
import os
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def load_metrics(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("evaluations", [])


def build_distribution_table(evaluations: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in evaluations:
        dataset = item.get("dataset", "Unknown")
        metrics = item.get("metrics", {}) or {}
        dist = metrics.get("Slow Label Distribution (Overthinking)", {}) or {}
        total = int(metrics.get("Overthinking Count", 0) or 0)

        either = int(dist.get("Either", 0))
        supports = int(dist.get("Supports", 0))
        opposes = int(dist.get("Opposes", 0))

        rows.append(
            {
                "Dataset": dataset,
                "Overthinking Count": total,
                "Either": either,
                "Supports": supports,
                "Opposes": opposes,
                "Either (%)": (either / total * 100.0) if total > 0 else 0.0,
                "Supports (%)": (supports / total * 100.0) if total > 0 else 0.0,
                "Opposes (%)": (opposes / total * 100.0) if total > 0 else 0.0,
            }
        )

    return pd.DataFrame(rows)


def plot_distribution(df: pd.DataFrame, output_path: str) -> None:
    if df.empty:
        return

    plot_df = df[["Dataset", "Either (%)", "Supports (%)", "Opposes (%)"]].copy()
    plot_df = plot_df.melt(
        id_vars="Dataset",
        value_vars=["Either (%)", "Supports (%)", "Opposes (%)"],
        var_name="Label",
        value_name="Percentage",
    )

    label_order = ["Either (%)", "Supports (%)", "Opposes (%)"]
    plot_df["Label"] = pd.Categorical(plot_df["Label"], categories=label_order, ordered=True)

    plt.figure(figsize=(12, 7))
    sns.barplot(
        x="Dataset",
        y="Percentage",
        hue="Label",
        data=plot_df,
        palette=["#8da0cb", "#66c2a5", "#fc8d62"],
    )
    plt.xlabel("Model", fontsize=14)
    plt.ylabel("Percentage (%)", fontsize=14)
    plt.title("Slow Label Distribution for Overthinking Cases", fontsize=16)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.xticks(rotation=20, ha="right", fontsize=11)
    plt.yticks(fontsize=12)
    plt.legend(title="Slow Label", fontsize=11, title_fontsize=12)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    input_path = "data/output/combined_evaluation_metrics.json"
    output_dir = "data/output/analysis"
    os.makedirs(output_dir, exist_ok=True)

    evaluations = load_metrics(input_path)
    distribution_df = build_distribution_table(evaluations)

    distribution_df.to_json(
        os.path.join(output_dir, "slow_label_distribution.json"),
        orient="records",
        indent=2,
    )
    distribution_df.to_csv(os.path.join(output_dir, "slow_label_distribution.csv"), index=False)
    plot_distribution(distribution_df, os.path.join(output_dir, "slow_label_distribution.png"))


if __name__ == "__main__":
    main()