import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib import colormaps
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict


class ExperimentResults:
    """Container for a single experiment run results"""

    def __init__(
        self, filepath: str, window_size_days: int = 7, quality_threshold: float = 50.0
    ):
        self.filepath = Path(filepath)
        self.window_size_days = window_size_days
        self.quality_threshold = quality_threshold

        # Parse filename
        self.dataset_name, self.mod_time, self.top_k, self.run_id = (
            self._parse_filename()
        )

        # Results
        self.windows: List[Dict[str, Any]] = []
        self.min_time: Optional[datetime] = None
        self.max_time: Optional[datetime] = None
        self.total_days: float = 0

    def _parse_filename(self) -> Tuple[str, Optional[int], int, int]:
        """
        Parse filename: datasetName_moderationTime_topKUsers_runX.csv
        Examples:
            covid_baseline_top0_run1.csv -> ('covid', None, 0, 1)
            covid_t20_top10_run2.csv -> ('covid', 20, 10, 2)
        """
        filename = self.filepath.stem
        parts = filename.split("_")

        # Extract components
        dataset_name = parts[0]

        # Find moderation time (e.g., 't20' or 'baseline')
        mod_time: Optional[int] = None
        for part in parts:
            if part == "baseline":
                mod_time = None
                break
            if part.startswith("t") and part[1:].isdigit():
                mod_time = int(part[1:])
                break

        # Find top-k (e.g., 'top10')
        top_k = 0
        for part in parts:
            if part.startswith("top") and part[3:].isdigit():
                top_k = int(part[3:])
                break

        # Find run number (e.g., 'run1')
        run_id = 1
        for part in parts:
            if part.startswith("run") and part[3:].isdigit():
                run_id = int(part[3:])
                break

        return dataset_name, mod_time, top_k, run_id

    def process_csv(self, chunk_size: int = 50000) -> None:
        """Process CSV file and compute window statistics"""
        print(f"Processing {self.filepath.name}...")

        # Read and process in chunks
        window_data: Dict[int, Dict[str, int]] = defaultdict(
            lambda: {"total_reshares": 0, "lq_reshares": 0}
        )

        for chunk in pd.read_csv(self.filepath, chunksize=chunk_size):
            chunk["created_at"] = pd.to_datetime(chunk["created_at"])

            # Set time bounds
            if self.min_time is None:
                self.min_time = chunk["created_at"].min()
            else:
                chunk_min = chunk["created_at"].min()
                if pd.notna(chunk_min):
                    self.min_time = min(self.min_time, chunk_min)

            if self.max_time is None:
                self.max_time = chunk["created_at"].max()
            else:
                chunk_max = chunk["created_at"].max()
                if pd.notna(chunk_max):
                    self.max_time = max(self.max_time, chunk_max)

            # Filter reshares only
            reshares = chunk[chunk["target_user_id"] != "AUTHOR"].copy()

            # Assign to windows
            for _, row in reshares.iterrows():
                if self.min_time is not None:
                    days_from_start = (
                        row["created_at"] - self.min_time
                    ).total_seconds() / 86400
                    window_idx = int(days_from_start / self.window_size_days)

                    window_data[window_idx]["total_reshares"] += 1
                    if row["quality"] < self.quality_threshold:
                        window_data[window_idx]["lq_reshares"] += 1

        # Convert to sorted list of windows
        if self.min_time is not None and self.max_time is not None:
            self.total_days = (self.max_time - self.min_time).total_seconds() / 86400
            num_windows = int(np.ceil(self.total_days / self.window_size_days))

            for window_idx in range(num_windows):
                data = window_data[window_idx]
                window_start_day = window_idx * self.window_size_days
                window_end_day = (window_idx + 1) * self.window_size_days

                total = data["total_reshares"]
                lq = data["lq_reshares"]

                self.windows.append(
                    {
                        "window_idx": window_idx,
                        "start_day": window_start_day,
                        "end_day": min(window_end_day, self.total_days),
                        "total_reshares": total,
                        "lq_reshares": lq,
                        "lq_fraction": lq / total if total > 0 else 0.0,
                    }
                )

        total_reshares = sum(w["total_reshares"] for w in self.windows)
        total_lq = sum(w["lq_reshares"] for w in self.windows)
        print(
            f"  Processed {len(self.windows)} windows, "
            f"{total_reshares} total reshares, "
            f"{total_lq} low-quality"
        )

    def is_baseline(self) -> bool:
        """Check if this is a baseline run"""
        return self.mod_time is None and self.top_k == 0

    def get_experiment_key(self) -> str:
        """Get unique key for this experiment setting (excluding run_id)"""
        if self.is_baseline():
            return f"{self.dataset_name}_baseline"
        return f"{self.dataset_name}_t{self.mod_time}_top{self.top_k}"


class ExperimentGroup:
    """Aggregates multiple runs of the same experiment"""

    def __init__(self, experiment_key: str, results: List[ExperimentResults]):
        self.experiment_key = experiment_key
        self.results = results
        self.dataset_name = results[0].dataset_name
        self.mod_time = results[0].mod_time
        self.top_k = results[0].top_k
        self.is_baseline_flag = results[0].is_baseline()

        # Aggregated statistics
        self.avg_windows: List[Dict[str, Any]] = []

    def aggregate(self) -> None:
        """Compute average and std across runs"""
        if not self.results:
            return

        # Get max number of windows
        max_windows = max(len(r.windows) for r in self.results)

        for window_idx in range(max_windows):
            window_values: Dict[str, List[float]] = {
                "lq_reshares": [],
                "total_reshares": [],
                "lq_fraction": [],
            }

            start_days: List[float] = []
            end_days: List[float] = []

            for result in self.results:
                if window_idx < len(result.windows):
                    w = result.windows[window_idx]
                    window_values["lq_reshares"].append(float(w["lq_reshares"]))
                    window_values["total_reshares"].append(float(w["total_reshares"]))
                    window_values["lq_fraction"].append(float(w["lq_fraction"]))
                    start_days.append(float(w["start_day"]))
                    end_days.append(float(w["end_day"]))

            if window_values["lq_reshares"]:
                self.avg_windows.append(
                    {
                        "window_idx": window_idx,
                        "start_day": float(np.mean(start_days)),
                        "end_day": float(np.mean(end_days)),
                        "lq_reshares_mean": float(
                            np.mean(window_values["lq_reshares"])
                        ),
                        "lq_reshares_std": float(np.std(window_values["lq_reshares"])),
                        "total_reshares_mean": float(
                            np.mean(window_values["total_reshares"])
                        ),
                        "total_reshares_std": float(
                            np.std(window_values["total_reshares"])
                        ),
                        "lq_fraction_mean": float(
                            np.mean(window_values["lq_fraction"])
                        ),
                        "lq_fraction_std": float(np.std(window_values["lq_fraction"])),
                    }
                )

    def is_baseline(self) -> bool:
        """Check if this is a baseline experiment"""
        return self.is_baseline_flag

    def get_label(self) -> str:
        """Get label for plotting"""
        if self.is_baseline():
            return f"Baseline (n={len(self.results)})"
        return f"t={self.mod_time}d, top-{self.top_k} (n={len(self.results)})"

    def compute_metrics(
        self, baseline_group: Optional["ExperimentGroup"] = None
    ) -> Dict[str, Any]:
        """
        Compute performance metrics for this experiment.

        Metrics:
        - Average LQ fraction: Mean of low-quality fraction across all windows
        - Total LQ count: Sum of low-quality reshares
        - AUC (Area Under Curve): Area under the LQ fraction curve
        - Reduction vs baseline: If baseline provided, compute improvements
        """
        metrics: Dict[str, Any] = {}

        # Basic metrics
        lq_fractions = [w["lq_fraction_mean"] for w in self.avg_windows]
        lq_counts = [w["lq_reshares_mean"] for w in self.avg_windows]

        metrics["avg_lq_fraction"] = (
            float(np.mean(lq_fractions)) if lq_fractions else 0.0
        )
        metrics["total_lq_count"] = float(np.sum(lq_counts)) if lq_counts else 0.0
        metrics["auc_lq_fraction"] = (
            float(np.trapz(lq_fractions)) if lq_fractions else 0.0
        )

        # If moderation was applied, compute post-intervention metrics
        if not self.is_baseline() and self.mod_time is not None:
            # Find intervention window
            intervention_window_idx: Optional[int] = None
            for i, w in enumerate(self.avg_windows):
                if w["start_day"] >= self.mod_time:
                    intervention_window_idx = i
                    break

            if intervention_window_idx is not None:
                post_intervention_lq = lq_fractions[intervention_window_idx:]
                if post_intervention_lq:
                    metrics["post_intervention_avg_lq_fraction"] = float(
                        np.mean(post_intervention_lq)
                    )
                metrics["intervention_window_idx"] = intervention_window_idx

        # Comparison with baseline
        if baseline_group is not None:
            baseline_metrics = baseline_group.compute_metrics()

            # Compute reductions
            baseline_avg = baseline_metrics["avg_lq_fraction"]
            if baseline_avg > 0:
                metrics["lq_fraction_reduction"] = (
                    baseline_avg - metrics["avg_lq_fraction"]
                ) / baseline_avg
            else:
                metrics["lq_fraction_reduction"] = 0.0

            metrics["total_lq_prevented"] = (
                baseline_metrics["total_lq_count"] - metrics["total_lq_count"]
            )

            if (
                not self.is_baseline()
                and self.mod_time is not None
                and "post_intervention_avg_lq_fraction" in metrics
            ):
                if baseline_avg > 0:
                    metrics["post_intervention_reduction"] = (
                        baseline_avg - metrics["post_intervention_avg_lq_fraction"]
                    ) / baseline_avg
                else:
                    metrics["post_intervention_reduction"] = 0.0

        return metrics


class CrossExperimentComparison:
    """Compare multiple experiments with different datasets and ranking methods"""

    def __init__(self):
        self.experiments: Dict[str, Dict[str, ExperimentGroup]] = {}
        self.dataset_names: List[str] = []
        self.ranking_methods: List[str] = []

    def add_experiment_folder(
        self,
        folder_path: str,
        window_size_days: int = 7,
        quality_threshold: float = 50.0,
    ) -> None:
        """
        Add an experiment folder to comparison.
        Folder name format: datasetName_rankingMethod

        Args:
            folder_path: Path to experiment folder
            window_size_days: Window size in days
            quality_threshold: Quality threshold
        """
        folder = Path(folder_path)
        folder_name = folder.name

        # Parse folder name: datasetName_rankingMethod
        parts = folder_name.split("_", 1)  # Split on first underscore only
        if len(parts) >= 2:
            dataset_name = parts[0]
            ranking_method = parts[1]
        else:
            print(f"Warning: Folder name '{folder_name}' doesn't follow convention.")
            print("Expected format: datasetName_rankingMethod")
            dataset_name = folder_name
            ranking_method = "unknown"

        # Load experiment groups
        experiment_groups = load_experiment_folder(
            str(folder_path), window_size_days, quality_threshold
        )

        # Create unique key
        exp_key = f"{dataset_name}_{ranking_method}"
        self.experiments[exp_key] = experiment_groups

        if dataset_name not in self.dataset_names:
            self.dataset_names.append(dataset_name)
        if ranking_method not in self.ranking_methods:
            self.ranking_methods.append(ranking_method)

        print(f"Added experiment: {dataset_name} with {ranking_method} ranking")

    def get_available_interventions(self) -> Dict[str, List[str]]:
        """
        Get all available interventions across all experiments.

        Returns:
            Dict mapping exp_key to list of available interventions
        """
        available: Dict[str, List[str]] = {}

        for exp_key, experiment_groups in self.experiments.items():
            interventions = []
            for group in experiment_groups.values():
                if not group.is_baseline():
                    int_key = f"t{group.mod_time}_top{group.top_k}"
                    if int_key not in interventions:
                        interventions.append(int_key)
            available[exp_key] = sorted(interventions)

        return available

    def compute_normalized_auc_reduction(
        self, intervention_key: str
    ) -> Dict[str, float]:
        """
        Compute normalized AUC reduction for a specific intervention across all experiments.

        Metric: (Baseline AUC - Intervention AUC) / Baseline AUC

        Args:
            intervention_key: Intervention to compare (e.g., "t20_top10")

        Returns:
            Dict mapping exp_key to normalized AUC reduction
        """
        results: Dict[str, float] = {}

        # Parse intervention key
        parts = intervention_key.split("_")
        if (
            len(parts) != 2
            or not parts[0].startswith("t")
            or not parts[1].startswith("top")
        ):
            print(f"Warning: Invalid intervention key format: {intervention_key}")
            print("Expected format: tXX_topYY (e.g., t20_top10)")
            return results

        mod_time = int(parts[0][1:])
        top_k = int(parts[1][3:])

        for exp_key, experiment_groups in self.experiments.items():
            # Find baseline
            baseline_group: Optional[ExperimentGroup] = None
            for group in experiment_groups.values():
                if group.is_baseline():
                    baseline_group = group
                    break

            if baseline_group is None:
                print(f"Warning: No baseline found for experiment {exp_key}")
                continue

            baseline_metrics = baseline_group.compute_metrics()
            baseline_auc = baseline_metrics["auc_lq_fraction"]

            if baseline_auc == 0:
                print(f"Warning: Baseline AUC is 0 for experiment {exp_key}")
                continue

            # Find matching intervention
            intervention_group: Optional[ExperimentGroup] = None
            for group in experiment_groups.values():
                if (
                    not group.is_baseline()
                    and group.mod_time == mod_time
                    and group.top_k == top_k
                ):
                    intervention_group = group
                    break

            if intervention_group is None:
                print(
                    f"Warning: Intervention {intervention_key} not found in {exp_key}"
                )
                continue

            # Compute normalized reduction
            metrics = intervention_group.compute_metrics(baseline_group)
            intervention_auc = metrics["auc_lq_fraction"]
            normalized_reduction = (baseline_auc - intervention_auc) / baseline_auc

            results[exp_key] = normalized_reduction

        return results

    def plot_cross_experiment_comparison(
        self, intervention_key: str, figsize: Tuple[int, int] = (14, 8)
    ) -> Figure:
        """
        Create grouped bar plot comparing ranking methods across datasets for a specific intervention.

        Args:
            intervention_key: Intervention to compare (e.g., "t20_top10")
            figsize: Figure size

        Returns:
            Matplotlib figure
        """
        # Get normalized reductions
        reductions = self.compute_normalized_auc_reduction(intervention_key)

        if not reductions:
            print(f"Error: No data for intervention {intervention_key}")
            return plt.figure()

        # Organize data: data[dataset][ranking_method] = normalized_reduction
        data_by_dataset: Dict[str, Dict[str, float]] = defaultdict(dict)

        for exp_key, reduction in reductions.items():
            # Parse exp_key: dataset_rankingmethod
            parts = exp_key.split("_", 1)
            if len(parts) == 2:
                dataset, ranking = parts
            else:
                dataset = exp_key
                ranking = "unknown"

            data_by_dataset[dataset][ranking] = reduction

        # Prepare data for plotting
        datasets = sorted(data_by_dataset.keys())
        ranking_methods = sorted(
            set(
                ranking
                for rankings in data_by_dataset.values()
                for ranking in rankings.keys()
            )
        )

        # Create matrix for grouped bar plot
        data_matrix = np.zeros((len(datasets), len(ranking_methods)))
        for i, dataset in enumerate(datasets):
            for j, ranking in enumerate(ranking_methods):
                data_matrix[i, j] = data_by_dataset[dataset].get(ranking, 0)

        # Create plot
        fig, ax = plt.subplots(figsize=figsize)

        x = np.arange(len(datasets))
        width = 0.8 / len(ranking_methods)

        colors = colormaps["Set2"](np.linspace(0, 1, len(ranking_methods)))

        for j, ranking in enumerate(ranking_methods):
            offset = width * j - (width * len(ranking_methods)) / 2 + width / 2
            values = data_matrix[:, j]
            bars = ax.bar(
                x + offset,
                values,
                width,
                label=ranking,
                color=colors[j],
                alpha=0.8,
                edgecolor="black",
                linewidth=1,
            )

            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                if height > 0.01:  # Only show label if value is significant
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        height,
                        f"{height:.1%}",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        fontweight="bold",
                    )

        ax.set_xlabel("Dataset / Experiment", fontsize=13, fontweight="bold")
        ax.set_ylabel("Normalized AUC Reduction", fontsize=13, fontweight="bold")
        ax.set_title(
            f"Ranking Method Comparison Across Experiments\n(Intervention: {intervention_key})",
            fontsize=15,
            fontweight="bold",
            pad=20,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=45, ha="right")
        ax.legend(title="Ranking Method", fontsize=10, title_fontsize=11, loc="best")
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_ylim(0, max(data_matrix.max() * 1.15, 0.1))

        # Add horizontal line at 0
        ax.axhline(y=0, color="black", linestyle="-", linewidth=0.8)

        plt.tight_layout()
        return fig

    def print_comparison_summary(self, intervention_key: Optional[str] = None) -> None:
        """
        Print detailed comparison summary.

        Args:
            intervention_key: If specified, show details for this intervention.
                            If None, show all available interventions.
        """
        print("\n" + "=" * 80)
        print("CROSS-EXPERIMENT COMPARISON SUMMARY")
        print("=" * 80)

        if intervention_key is None:
            # Show all available interventions
            print("\nAvailable interventions per experiment:")
            available = self.get_available_interventions()
            for exp_key, interventions in sorted(available.items()):
                print(f"\n{exp_key}:")
                for int_key in interventions:
                    print(f"  - {int_key}")
        else:
            # Show detailed comparison for specific intervention
            reductions = self.compute_normalized_auc_reduction(intervention_key)

            print(f"\nNormalized AUC Reduction for intervention: {intervention_key}")
            print("-" * 80)

            # Organize by dataset and ranking
            data_by_dataset: Dict[str, Dict[str, float]] = defaultdict(dict)
            for exp_key, reduction in reductions.items():
                parts = exp_key.split("_", 1)
                dataset = parts[0] if len(parts) > 0 else exp_key
                ranking = parts[1] if len(parts) > 1 else "unknown"
                data_by_dataset[dataset][ranking] = reduction

            for dataset in sorted(data_by_dataset.keys()):
                print(f"\n{dataset.upper()}:")
                rankings = data_by_dataset[dataset]
                for ranking in sorted(rankings.keys()):
                    reduction = rankings[ranking]
                    print(f"  {ranking:30s}: {reduction:>7.2%}")

                # Show best ranking for this dataset
                best_ranking = max(rankings.items(), key=lambda x: x[1])
                print(f"  → Best: {best_ranking[0]} ({best_ranking[1]:.2%})")

            # Overall ranking performance
            print("\n" + "-" * 80)
            print("RANKING METHOD PERFORMANCE (averaged across datasets):")
            print("-" * 80)

            ranking_performance: Dict[str, List[float]] = defaultdict(list)
            for exp_key, reduction in reductions.items():
                parts = exp_key.split("_", 1)
                ranking = parts[1] if len(parts) > 1 else "unknown"
                ranking_performance[ranking].append(reduction)

            for ranking in sorted(ranking_performance.keys()):
                reductions_list = ranking_performance[ranking]
                avg = np.mean(reductions_list)
                std = np.std(reductions_list)
                print(f"\n{ranking}:")
                print(f"  Average: {avg:>6.2%} ± {std:.2%}")
                print(f"  Datasets: {len(reductions_list)}")

        print("\n" + "=" * 80)


def load_experiment_folder(
    folder_path: str, window_size_days: int = 7, quality_threshold: float = 50.0
) -> Dict[str, ExperimentGroup]:
    """
    Load all CSV files from a folder and group by experiment settings.

    Args:
        folder_path: Path to folder containing CSV files
        window_size_days: Size of time windows in days
        quality_threshold: Threshold for low-quality content

    Returns:
        Dictionary mapping experiment_key -> ExperimentGroup
    """
    folder = Path(folder_path)
    csv_files = list(folder.glob("*.csv"))

    print(f"Found {len(csv_files)} CSV files in {folder}")

    # Process all files
    all_results: List[ExperimentResults] = []
    for csv_file in csv_files:
        result = ExperimentResults(str(csv_file), window_size_days, quality_threshold)
        result.process_csv()
        all_results.append(result)

    # Group by experiment key
    groups: Dict[str, List[ExperimentResults]] = defaultdict(list)
    for result in all_results:
        groups[result.get_experiment_key()].append(result)

    # Create ExperimentGroup objects
    experiment_groups: Dict[str, ExperimentGroup] = {}
    for key, results in groups.items():
        group = ExperimentGroup(key, results)
        group.aggregate()
        experiment_groups[key] = group

    print(f"\nGrouped into {len(experiment_groups)} unique experiment settings")
    for key, group in experiment_groups.items():
        print(f"  {key}: {len(group.results)} runs")

    return experiment_groups


def plot_experiment_comparison(
    experiment_groups: Dict[str, ExperimentGroup],
    metric: str = "lq_reshares",
    show_std: bool = True,
    figsize: Tuple[int, int] = (18, 6),
) -> Figure:
    """
    Create comparison plot with baseline and intervention trajectories.

    Args:
        experiment_groups: Dictionary of experiment groups
        metric: Which metric to plot ('lq_reshares', 'lq_fraction', 'total_reshares')
        show_std: Whether to show standard deviation bands
        figsize: Figure size

    Returns:
        Matplotlib figure object
    """
    # Find baseline
    baseline_group: Optional[ExperimentGroup] = None
    for group in experiment_groups.values():
        if group.is_baseline():
            baseline_group = group
            break

    if baseline_group is None:
        print("Warning: No baseline found in experiment groups")

    # Sort non-baseline groups by moderation time, then by top-k
    intervention_groups = [g for g in experiment_groups.values() if not g.is_baseline()]
    intervention_groups.sort(key=lambda g: (g.mod_time or 999, g.top_k))

    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Color palette
    colors = colormaps["tab10"](np.linspace(0, 1, len(intervention_groups) + 1))

    # Determine ylabel based on metric
    if metric == "lq_reshares":
        ylabel = "Low-Quality Reshares per Window"
    elif metric == "lq_fraction":
        ylabel = "Fraction of Low-Quality Reshares"
    else:  # total_reshares
        ylabel = "Total Reshares per Window"

    # Plot baseline
    if baseline_group:
        days = [w["start_day"] for w in baseline_group.avg_windows]

        if metric == "lq_reshares":
            values = [w["lq_reshares_mean"] for w in baseline_group.avg_windows]
            stds = [w["lq_reshares_std"] for w in baseline_group.avg_windows]
        elif metric == "lq_fraction":
            values = [w["lq_fraction_mean"] for w in baseline_group.avg_windows]
            stds = [w["lq_fraction_std"] for w in baseline_group.avg_windows]
        else:  # total_reshares
            values = [w["total_reshares_mean"] for w in baseline_group.avg_windows]
            stds = [w["total_reshares_std"] for w in baseline_group.avg_windows]

        ax1.plot(
            days,
            values,
            marker="o",
            linewidth=2.5,
            markersize=5,
            label=baseline_group.get_label(),
            color="#E63946",
            linestyle="-",
            alpha=0.9,
        )

        if show_std and len(baseline_group.results) > 1:
            lower = [v - s for v, s in zip(values, stds)]
            upper = [v + s for v, s in zip(values, stds)]
            ax1.fill_between(days, lower, upper, alpha=0.2, color="#E63946")

    # Plot interventions
    for i, group in enumerate(intervention_groups):
        days = [w["start_day"] for w in group.avg_windows]

        if metric == "lq_reshares":
            values = [w["lq_reshares_mean"] for w in group.avg_windows]
            stds = [w["lq_reshares_std"] for w in group.avg_windows]
        elif metric == "lq_fraction":
            values = [w["lq_fraction_mean"] for w in group.avg_windows]
            stds = [w["lq_fraction_std"] for w in group.avg_windows]
        else:  # total_reshares
            values = [w["total_reshares_mean"] for w in group.avg_windows]
            stds = [w["total_reshares_std"] for w in group.avg_windows]

        ax1.plot(
            days,
            values,
            marker="s",
            linewidth=2,
            markersize=4,
            label=group.get_label(),
            color=colors[i],
            alpha=0.8,
        )

        if show_std and len(group.results) > 1:
            lower = [v - s for v, s in zip(values, stds)]
            upper = [v + s for v, s in zip(values, stds)]
            ax1.fill_between(days, lower, upper, alpha=0.15, color=colors[i])

        # Mark intervention point
        if group.mod_time is not None:
            ax1.axvline(
                x=group.mod_time,
                color=colors[i],
                linestyle="--",
                alpha=0.4,
                linewidth=1.5,
            )

    ax1.set_xlabel("Days from Start", fontsize=12)
    ax1.set_ylabel(ylabel, fontsize=12)
    ax1.set_title(
        "Trajectory Comparison: Baseline vs Interventions",
        fontsize=14,
        fontweight="bold",
    )
    ax1.legend(fontsize=9, loc="best")
    ax1.grid(True, alpha=0.3)

    # Plot 2: Cumulative prevented (only for lq_reshares)
    if baseline_group and metric == "lq_reshares":
        baseline_values = [w["lq_reshares_mean"] for w in baseline_group.avg_windows]

        for i, group in enumerate(intervention_groups):
            days = [w["start_day"] for w in group.avg_windows]
            values = [w["lq_reshares_mean"] for w in group.avg_windows]

            # Calculate cumulative prevented
            cumulative_prevented: List[float] = []
            cumsum = 0.0
            for b_val, v_val in zip(baseline_values[: len(values)], values):
                cumsum += max(0.0, b_val - v_val)
                cumulative_prevented.append(cumsum)

            ax2.plot(
                days,
                cumulative_prevented,
                marker="o",
                linewidth=2,
                markersize=4,
                label=group.get_label(),
                color=colors[i],
                alpha=0.8,
            )
            ax2.fill_between(days, 0, cumulative_prevented, alpha=0.15, color=colors[i])

            # Mark intervention point
            if group.mod_time is not None:
                ax2.axvline(
                    x=group.mod_time,
                    color=colors[i],
                    linestyle="--",
                    alpha=0.4,
                    linewidth=1.5,
                )

        ax2.set_xlabel("Days from Start", fontsize=12)
        ax2.set_ylabel("Cumulative Prevented Low-Quality Reshares", fontsize=12)
        ax2.set_title(
            "Cumulative Impact of Interventions", fontsize=14, fontweight="bold"
        )
        ax2.legend(fontsize=9, loc="best")
        ax2.grid(True, alpha=0.3)
    else:
        # If not lq_reshares metric, show metrics comparison table
        ax2.axis("off")

        # Compute metrics for all groups
        metrics_data: List[List[str]] = [
            ["Experiment", "Avg LQ Frac", "Total LQ", "AUC", "Reduction"]
        ]

        if baseline_group:
            baseline_metrics = baseline_group.compute_metrics()
            metrics_data.append(
                [
                    "Baseline",
                    f"{baseline_metrics['avg_lq_fraction']:.4f}",
                    f"{int(baseline_metrics['total_lq_count']):,}",
                    f"{baseline_metrics['auc_lq_fraction']:.2f}",
                    "-",
                ]
            )

        for group in intervention_groups:
            metrics = group.compute_metrics(baseline_group)
            metrics_data.append(
                [
                    f"t={group.mod_time}d, k={group.top_k}",
                    f"{metrics['avg_lq_fraction']:.4f}",
                    f"{int(metrics['total_lq_count']):,}",
                    f"{metrics['auc_lq_fraction']:.2f}",
                    f"{metrics.get('lq_fraction_reduction', 0):.2%}",
                ]
            )

        table = ax2.table(
            cellText=metrics_data,
            cellLoc="left",
            loc="center",
            colWidths=[0.25, 0.15, 0.15, 0.15, 0.15],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)

        # Style header
        for col in range(5):
            cell = table[(0, col)]
            cell.set_facecolor("#2E86AB")
            cell.set_text_props(weight="bold", color="white")

        # Alternate row colors
        for row in range(1, len(metrics_data)):
            for col in range(5):
                if row % 2 == 0:
                    table[(row, col)].set_facecolor("#E8E8E8")

        ax2.set_title("Performance Metrics", fontsize=14, fontweight="bold", pad=20)

    plt.tight_layout()
    return fig


def print_metrics_summary(experiment_groups: Dict[str, ExperimentGroup]) -> None:
    """Print detailed metrics summary for all experiments"""

    # Find baseline
    baseline_group: Optional[ExperimentGroup] = None
    for group in experiment_groups.values():
        if group.is_baseline():
            baseline_group = group
            break

    print("\n" + "=" * 80)
    print("METRICS SUMMARY")
    print("=" * 80)

    if baseline_group:
        print("\nBASELINE:")
        metrics = baseline_group.compute_metrics()
        print(f"  Runs: {len(baseline_group.results)}")
        print(f"  Average LQ Fraction: {metrics['avg_lq_fraction']:.4f}")
        print(f"  Total LQ Count: {int(metrics['total_lq_count']):,}")
        print(f"  AUC (LQ Fraction): {metrics['auc_lq_fraction']:.2f}")

    # Sort interventions
    intervention_groups = [g for g in experiment_groups.values() if not g.is_baseline()]
    intervention_groups.sort(key=lambda g: (g.mod_time or 999, g.top_k))

    for group in intervention_groups:
        print(f"\nINTERVENTION: t={group.mod_time}d, top-{group.top_k}")
        metrics = group.compute_metrics(baseline_group)
        print(f"  Runs: {len(group.results)}")
        print(f"  Average LQ Fraction: {metrics['avg_lq_fraction']:.4f}")
        print(f"  Total LQ Count: {int(metrics['total_lq_count']):,}")
        print(f"  AUC (LQ Fraction): {metrics['auc_lq_fraction']:.2f}")

        if baseline_group:
            print(f"  vs Baseline:")
            print(
                f"    LQ Fraction Reduction: {metrics.get('lq_fraction_reduction', 0):.2%}"
            )
            print(
                f"    Total LQ Prevented: {int(metrics.get('total_lq_prevented', 0)):,}"
            )
            if "post_intervention_reduction" in metrics:
                print(
                    f"    Post-Intervention Reduction: {metrics['post_intervention_reduction']:.2%}"
                )

    print("=" * 80)
