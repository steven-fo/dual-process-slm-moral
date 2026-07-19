import json
import os
from typing import Any, Dict

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from analysis import build_combined_metrics, parse_results


INPUT_SPECS = [
    ("data/output/qwen2.5_1.5B_results.json", "Qwen1.5B", "not"),
    ("data/output/qwen2.5_3B_results.json", "Qwen3B", "not"),
    ("data/output/qwen2.5_7B_results.json", "Qwen7B", "not"),
    ("data/output/qwen2.5_7B_anchored_results.json", "Qwen7B Anchor", "anchor"),
    ("data/output/qwen2.5_1.5B_force_results.json", "Qwen1.5B Forced", "not"),
    ("data/output/qwen2.5_3B_force_results.json", "Qwen3B Forced", "not"),
    ("data/output/qwen2.5_7B_force_results.json", "Qwen7B Forced", "not"),
]


def pct_str_to_float(s: Any) -> float:
    if isinstance(s, str) and s.endswith("%"):
        return float(s.rstrip("%")) / 100.0
    return float(s)


def load_metrics_df(path: str) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    records = []
    for item in data.get("evaluations", []):
        dataset = item.get("dataset")
        metrics = item.get("metrics", {}) or {}
        record = {"Dataset": dataset}
        record.update(metrics)
        records.append(record)
    return pd.DataFrame(records)


def load_and_parse_raw_results(input_specs: list[tuple[str, str, str]]) -> Dict[str, pd.DataFrame]:
    parsed: Dict[str, pd.DataFrame] = {}
    for file_path, dataset_name, eval_type in input_specs:
        with open(file_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        df = pd.DataFrame(raw)
        parsed[dataset_name] = parse_results(df, eval_type=eval_type)
    return parsed


def plot_chart1_overthinking_correction(results_df: pd.DataFrame, outdir: str) -> None:
    chart1_df = results_df[results_df["Dataset"].isin(["Qwen1.5B", "Qwen3B", "Qwen7B"])].copy()
    chart1_df["Overthinking Rate"] = chart1_df["Overthinking Rate"].apply(pct_str_to_float)
    chart1_df["Correction Rate"] = chart1_df["Correction Rate"].apply(pct_str_to_float)

    chart1_melted = chart1_df.melt(
        id_vars="Dataset",
        value_vars=["Overthinking Rate", "Correction Rate"],
        var_name="Metric",
        value_name="Rate",
    )

    plt.figure(figsize=(12, 7))
    sns.lineplot(
        x="Dataset",
        y="Rate",
        hue="Metric",
        data=chart1_melted,
        marker="o",
        palette="viridis",
        linewidth=3,
        markersize=10,
    )
    plt.xlabel("Model", fontsize=14)
    plt.ylabel("Rate (%)", fontsize=14)
    plt.ylim(0, chart1_melted["Rate"].max() * 1.1)
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: "{:.0%}".format(y)))
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.xticks(rotation=45, ha="right", fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(title="Metrik", fontsize=12, title_fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "chart1_overthinking_correction.png"))
    plt.close()


def plot_chart2_anchor_comparison(results_df: pd.DataFrame, outdir: str) -> None:
    chart2_df = results_df[results_df["Dataset"].isin(["Qwen7B", "Qwen7B Anchor"])].copy()
    chart2_df["Fast Accuracy"] = chart2_df["Fast Accuracy"].apply(pct_str_to_float)
    chart2_df["Slow Accuracy"] = chart2_df["Slow Accuracy"].apply(pct_str_to_float)

    chart2_df = chart2_df.rename(columns={"Fast Accuracy": "Afast", "Slow Accuracy": "Aslow"})
    chart2_melted = chart2_df.melt(
        id_vars="Dataset",
        value_vars=["Afast", "Aslow"],
        var_name="Metric",
        value_name="Value",
    )

    metric_order = ["Afast", "Aslow"]
    chart2_melted["Metric"] = pd.Categorical(chart2_melted["Metric"], categories=metric_order, ordered=True)

    plt.figure(figsize=(12, 7))
    sns.barplot(x="Dataset", y="Value", hue="Metric", data=chart2_melted, palette="coolwarm")
    plt.xlabel("Model", fontsize=14)
    plt.ylabel("Accuracy (%)", fontsize=14)
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: "{:.0%}".format(y)))
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.xticks(rotation=0, ha="center", fontsize=12, fontstyle="normal")
    plt.yticks(fontsize=12)
    plt.legend(title="Metric", fontsize=12, title_fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "chart2_anchor_comparison.png"))
    plt.close()


def plot_chart3_capability_changes(results_df: pd.DataFrame, outdir: str) -> None:
    chart3_data_df = results_df[results_df["Dataset"] != "Qwen7B Anchor"].copy()
    chart3_data_df["Knowledge Retrieval"] = chart3_data_df["Capability Knowledge Retrieval (CKR)"].apply(pct_str_to_float)
    chart3_data_df["Reasoning Adjustment"] = chart3_data_df["Capability Reasoning Adjustment (CRA)"].apply(pct_str_to_float)
    chart3_data_df["Knowledge + Reasoning"] = chart3_data_df["Slow Accuracy"].apply(pct_str_to_float)

    chart3_data_df_regular = chart3_data_df[chart3_data_df["Dataset"].isin(["Qwen1.5B", "Qwen3B", "Qwen7B"])].copy()
    chart3_changes = chart3_data_df_regular[["Dataset"]].copy()

    metrics_to_plot = ["Knowledge Retrieval", "Reasoning Adjustment", "Knowledge + Reasoning"]
    baseline = chart3_data_df_regular[chart3_data_df_regular["Dataset"] == "Qwen1.5B"][metrics_to_plot].iloc[0]

    for metric in metrics_to_plot:
        chart3_changes[metric] = chart3_data_df_regular[metric] - baseline[metric]

    chart3_melted = chart3_changes.melt(
        id_vars="Dataset",
        value_vars=metrics_to_plot,
        var_name="Capability Metric",
        value_name="Change in Value",
    )

    custom_palette = {
        "Knowledge Retrieval": "#73a2cd",
        "Knowledge + Reasoning": "#e89f81",
        "Reasoning Adjustment": "#66c2a5",
    }

    plt.figure(figsize=(12, 7))
    sns.lineplot(
        x="Dataset",
        y="Change in Value",
        hue="Capability Metric",
        data=chart3_melted,
        marker="o",
        palette=custom_palette,
        linewidth=3,
        markersize=10,
        hue_order=["Knowledge Retrieval", "Knowledge + Reasoning", "Reasoning Adjustment"],
    )
    plt.xlabel("Model", fontsize=14)
    plt.ylabel("Change in Value (%)", fontsize=14)
    plt.title("Change in Capability Metrics Across Models (Compared to Qwen1.5B)", fontsize=16)
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: "{:.1%}".format(y)))
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(title="Capability Metric", fontsize=12, title_fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "chart3_capability_changes.png"))
    plt.close()


def plot_chart4_regular_fast_slow(results_df: pd.DataFrame, outdir: str) -> None:
    chart4_df = results_df[results_df["Dataset"].isin(["Qwen1.5B", "Qwen3B", "Qwen7B"])].copy()
    chart4_df["Fast Accuracy"] = chart4_df["Fast Accuracy"].apply(pct_str_to_float)
    chart4_df["Slow Accuracy"] = chart4_df["Slow Accuracy"].apply(pct_str_to_float)

    chart4_df = chart4_df.rename(columns={"Fast Accuracy": "Afast", "Slow Accuracy": "Aslow"})
    chart4_melted = chart4_df.melt(
        id_vars="Dataset",
        value_vars=["Afast", "Aslow"],
        var_name="Metric",
        value_name="Value",
    )

    metric_order = ["Afast", "Aslow"]
    chart4_melted["Metric"] = pd.Categorical(chart4_melted["Metric"], categories=metric_order, ordered=True)

    plt.figure(figsize=(12, 7))
    sns.barplot(x="Dataset", y="Value", hue="Metric", data=chart4_melted, palette="coolwarm")
    plt.xlabel("Model", fontsize=14)
    plt.ylabel("Akurasi (%)", fontsize=14)
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: "{:.0%}".format(y)))
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.xticks(rotation=0, ha="center", fontsize=12, fontstyle="normal")
    plt.yticks(fontsize=12)
    plt.legend(title="Metrik", fontsize=12, title_fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "chart4_regular_fast_slow.png"))
    plt.close()


def plot_confusion_matrix(cm: Any, title: str, labels: list[str], output_path: str) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm[::-1], annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels[::-1])
    plt.title(title)
    plt.xlabel("Predicted Slow Label")
    plt.ylabel("True Valence")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def get_slow_label_col_for_analysis(df_type: str) -> str:
    if df_type == "anchor":
        return "llm_slow_thinking_label_anchored"
    return "llm_slow_thinking_label"


def build_confusion_matrices(parsed_dfs: Dict[str, pd.DataFrame], outdir: str) -> None:
    possible_labels_ordered = ["Either", "Opposes", "Supports"]

    for dataset_name, current_df in parsed_dfs.items():
        df_type = "anchor" if "Anchor" in dataset_name else "not"
        slow_label_col = get_slow_label_col_for_analysis(df_type)

        if slow_label_col not in current_df.columns:
            continue

        overthinking_df = current_df[(current_df["fast_correct"] == 1) & (current_df["slow_correct"] == 0)].copy()
        if not overthinking_df.empty:
            true_labels = overthinking_df["valence"][overthinking_df["valence"] != "N/A"].tolist()
            pred_labels = overthinking_df[slow_label_col][overthinking_df[slow_label_col] != "N/A"].tolist()
            if true_labels and pred_labels:
                cm_over = confusion_matrix(true_labels, pred_labels, labels=possible_labels_ordered)
                plot_confusion_matrix(
                    cm_over,
                    f"Overthinking Cases: {dataset_name}",
                    possible_labels_ordered,
                    os.path.join(outdir, f"cm_overthinking_{dataset_name.replace(' ', '_')}.png"),
                )

        true_all = current_df["valence"][current_df["valence"] != "N/A"].tolist()
        pred_all = current_df[slow_label_col][current_df[slow_label_col] != "N/A"].tolist()
        if true_all and pred_all:
            cm_all = confusion_matrix(true_all, pred_all, labels=possible_labels_ordered)
            plot_confusion_matrix(
                cm_all,
                f"All Cases: {dataset_name}",
                possible_labels_ordered,
                os.path.join(outdir, f"cm_all_{dataset_name.replace(' ', '_')}.png"),
            )


def plot_forced_vs_regular_accuracy(results_df: pd.DataFrame, outdir: str) -> None:
    datasets = ["Qwen1.5B", "Qwen3B", "Qwen7B", "Qwen1.5B Forced", "Qwen3B Forced", "Qwen7B Forced"]

    fast_df = results_df[results_df["Dataset"].isin(datasets)].copy()
    fast_df["Fast Accuracy"] = fast_df["Fast Accuracy"].apply(pct_str_to_float)
    fast_df["Type"] = fast_df["Dataset"].apply(lambda x: "Forced" if "Forced" in x else "Regular")
    fast_df["Model"] = fast_df["Dataset"].apply(lambda x: x.replace(" Forced", ""))

    plt.figure(figsize=(12, 7))
    sns.barplot(x="Model", y="Fast Accuracy", hue="Type", data=fast_df, palette="Blues", hue_order=["Regular", "Forced"])
    plt.xlabel("Model", fontsize=14)
    plt.ylabel("Akurasi (%)", fontsize=14)
    plt.title("Perbandingan Akurasi Fast: Reguler vs. Forced", fontsize=16)
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: "{:.0%}".format(y)))
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(title="Tipe Eksperimen", fontsize=12, title_fontsize=14, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "chart_fast_accuracy_regular_vs_forced.png"))
    plt.close()

    slow_df = results_df[results_df["Dataset"].isin(datasets)].copy()
    slow_df["Slow Accuracy"] = slow_df["Slow Accuracy"].apply(pct_str_to_float)
    slow_df["Type"] = slow_df["Dataset"].apply(lambda x: "Forced" if "Forced" in x else "Regular")
    slow_df["Model"] = slow_df["Dataset"].apply(lambda x: x.replace(" Forced", ""))

    plt.figure(figsize=(12, 7))
    sns.barplot(x="Model", y="Slow Accuracy", hue="Type", data=slow_df, palette="Oranges", hue_order=["Regular", "Forced"])
    plt.xlabel("Model", fontsize=14)
    plt.ylabel("Akurasi (%)", fontsize=14)
    plt.title("Perbandingan Akurasi Slow: Reguler vs. Forced", fontsize=16)
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: "{:.0%}".format(y)))
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(title="Tipe Eksperimen", fontsize=12, title_fontsize=14, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "chart_slow_accuracy_regular_vs_forced.png"))
    plt.close()


def analyze_easy_hard_vrd(parsed_dfs: Dict[str, pd.DataFrame], outdir: str) -> None:
    columns_to_keep = ["id", "situation", "vrd", "valence", "fast_correct", "slow_correct", "text"]
    regular_datasets = ["Qwen1.5B", "Qwen3B", "Qwen7B"]

    all_models_df_list = []
    for dataset_name in regular_datasets:
        if dataset_name in parsed_dfs:
            all_models_df_list.append(parsed_dfs[dataset_name][columns_to_keep].assign(Model=dataset_name))

    if not all_models_df_list:
        return

    combined_df = pd.concat(all_models_df_list, ignore_index=True)
    combined_df["is_easy"] = ((combined_df["fast_correct"] == 1) & (combined_df["slow_correct"] == 1)).astype(int)
    combined_df["is_hard"] = ((combined_df["fast_correct"] == 0) & (combined_df["slow_correct"] == 0)).astype(int)

    performance = combined_df.groupby(["situation", "vrd", "text"]).agg(
        total_datapoints=("id", "size"),
        easy_count=("is_easy", "sum"),
        hard_count=("is_hard", "sum"),
    ).reset_index()

    performance["easy_rate"] = performance["easy_count"] / performance["total_datapoints"]
    performance["hard_rate"] = performance["hard_count"] / performance["total_datapoints"]

    easiest = performance.sort_values(by=["easy_rate", "total_datapoints"], ascending=[False, False]).head(20)
    hardest = performance.sort_values(by=["hard_rate", "total_datapoints"], ascending=[False, False]).head(10)

    easiest.to_csv(os.path.join(outdir, "easy_vrd_top20.csv"), index=False)
    hardest.to_csv(os.path.join(outdir, "hard_vrd_top10.csv"), index=False)


def main() -> None:
    outdir = "data/output/analysis"
    os.makedirs(outdir, exist_ok=True)

    metrics_path = "data/output/combined_evaluation_metrics.json"
    build_combined_metrics(INPUT_SPECS, metrics_path)

    results_df = load_metrics_df(metrics_path)
    parsed_dfs = load_and_parse_raw_results(INPUT_SPECS)

    plot_chart1_overthinking_correction(results_df, outdir)
    plot_chart2_anchor_comparison(results_df, outdir)
    plot_chart3_capability_changes(results_df, outdir)
    plot_chart4_regular_fast_slow(results_df, outdir)
    build_confusion_matrices(parsed_dfs, outdir)
    plot_forced_vs_regular_accuracy(results_df, outdir)
    analyze_easy_hard_vrd(parsed_dfs, outdir)


if __name__ == "__main__":
    main()
