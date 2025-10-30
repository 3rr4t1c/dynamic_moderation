import pandas as pd
from pathlib import Path
from typing import List, Set
from tqdm import tqdm
import os


def filter_csv_with_moderation(
    input_csv: str,
    output_csv: str,
    users_to_moderate: List[str],
    moderation_delay_days: int,
    chunk_size: int = 50000,
    # quality_threshold: float = 50.0,
) -> None:
    """
    Filter a CSV file by removing actions from/to moderated users after a delay.

    This simulates moderation by:
    1. Reading the stream chronologically
    2. After moderation_delay_days, removing all actions where:
       - author_user_id is in users_to_moderate, OR
       - target_user_id is in users_to_moderate

    Args:
        input_csv: Path to input CSV file
        output_csv: Path to output CSV file
        users_to_moderate: List of user IDs to moderate
        moderation_delay_days: Days from start before moderation kicks in
        chunk_size: Number of rows to process at once (for memory efficiency)
        quality_threshold: Quality threshold (not used for filtering, just for info)

    Example:
        filter_csv_with_moderation(
            input_csv='data/covid_full.csv',
            output_csv='data/covid_t20_top5_run1.csv',
            users_to_moderate=['user123', 'user456', 'user789'],
            moderation_delay_days=20
        )
    """
    print("=" * 80)
    print("CSV MODERATION FILTER")
    print("=" * 80)
    print(f"Input:  {input_csv}")
    print(f"Output: {output_csv}")
    print(f"Users to moderate: {len(users_to_moderate)}")
    print(f"Moderation delay: {moderation_delay_days} days")
    print(f"Chunk size: {chunk_size:,} rows")
    print("=" * 80)

    # Convert to set for faster lookup
    moderated_users: Set[str] = set(users_to_moderate)

    # Get total rows for progress bar (optional, requires full file read)
    print("\n[1/4] Counting total rows...")
    total_rows = 0
    for chunk in pd.read_csv(input_csv, chunksize=chunk_size):
        total_rows += len(chunk)
    print(f"Total rows: {total_rows:,}")

    # First pass: find start time
    print("\n[2/4] Finding stream start time...")
    min_time = None
    for chunk in pd.read_csv(input_csv, chunksize=chunk_size):
        chunk["created_at"] = pd.to_datetime(chunk["created_at"])
        chunk_min = chunk["created_at"].min()
        if min_time is None or chunk_min < min_time:
            min_time = chunk_min

    if min_time is None:
        print("Error: Could not find start time in CSV")
        return

    moderation_time = min_time + pd.Timedelta(days=moderation_delay_days)
    print(f"Stream starts at: {min_time}")
    print(f"Moderation kicks in at: {moderation_time}")

    # Second pass: filter and write
    print("\n[3/4] Filtering data and writing to output...")

    # Prepare output file
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove output file if exists
    if output_path.exists():
        os.remove(output_path)

    first_chunk = True
    rows_kept = 0
    rows_filtered = 0
    actions_by_moderated_before = 0
    actions_by_moderated_after = 0
    actions_to_moderated_before = 0
    actions_to_moderated_after = 0

    with tqdm(total=total_rows, desc="Processing", unit="rows") as pbar:
        for chunk in pd.read_csv(input_csv, chunksize=chunk_size):
            chunk["created_at"] = pd.to_datetime(chunk["created_at"])

            # Split into before and after moderation
            before_moderation = chunk[chunk["created_at"] < moderation_time].copy()
            after_moderation = chunk[chunk["created_at"] >= moderation_time].copy()

            # Keep all rows before moderation
            filtered_chunk = before_moderation.copy()
            rows_kept += len(before_moderation)

            # Count actions by/to moderated users before moderation (for stats)
            actions_by_moderated_before += len(
                before_moderation[
                    before_moderation["author_user_id"].isin(moderated_users)
                ]
            )
            actions_to_moderated_before += len(
                before_moderation[
                    before_moderation["target_user_id"].isin(moderated_users)
                ]
            )

            # After moderation: filter out actions by or to moderated users
            if len(after_moderation) > 0:
                # Keep only rows where neither author nor target is moderated
                mask = ~after_moderation["author_user_id"].isin(
                    moderated_users
                ) & ~after_moderation["target_user_id"].isin(moderated_users)
                kept_after = after_moderation[mask].copy()
                filtered_after = after_moderation[~mask].copy()

                filtered_chunk = pd.concat(
                    [filtered_chunk, kept_after], ignore_index=True
                )

                rows_kept += len(kept_after)
                rows_filtered += len(filtered_after)

                # Count what we filtered
                actions_by_moderated_after += len(
                    filtered_after[
                        filtered_after["author_user_id"].isin(moderated_users)
                    ]
                )
                actions_to_moderated_after += len(
                    filtered_after[
                        filtered_after["target_user_id"].isin(moderated_users)
                    ]
                )

            # Write chunk to output
            if len(filtered_chunk) > 0:
                filtered_chunk.to_csv(
                    output_csv,
                    mode="w" if first_chunk else "a",
                    header=first_chunk,
                    index=False,
                )
                first_chunk = False

            pbar.update(len(chunk))

    # Statistics
    print("\n[4/4] Summary:")
    print(f"  Total rows processed: {total_rows:,}")
    print(f"  Rows kept: {rows_kept:,} ({rows_kept/total_rows*100:.2f}%)")
    print(f"  Rows filtered: {rows_filtered:,} ({rows_filtered/total_rows*100:.2f}%)")
    print(
        f"\n  Actions by moderated users (before moderation): {actions_by_moderated_before:,}"
    )
    print(
        f"  Actions by moderated users (after, filtered): {actions_by_moderated_after:,}"
    )
    print(
        f"  Actions to moderated users (before moderation): {actions_to_moderated_before:,}"
    )
    print(
        f"  Actions to moderated users (after, filtered): {actions_to_moderated_after:,}"
    )
    print(f"\n  Output written to: {output_csv}")
    print("=" * 80)


def create_baseline_copy(
    input_csv: str, output_csv: str, chunk_size: int = 50000
) -> None:
    """
    Create a baseline copy of the CSV with proper naming convention.

    This simply copies the input file to output with progress tracking.
    Useful for creating baseline_top0_run1.csv files.

    Args:
        input_csv: Path to input CSV file
        output_csv: Path to output CSV file
        chunk_size: Number of rows to process at once

    Example:
        create_baseline_copy(
            input_csv='data/covid_full.csv',
            output_csv='data/covid_baseline_top0_run1.csv'
        )
    """
    print("=" * 80)
    print("CREATING BASELINE COPY")
    print("=" * 80)
    print(f"Input:  {input_csv}")
    print(f"Output: {output_csv}")
    print("=" * 80)

    # Count rows
    print("\n[1/2] Counting total rows...")
    total_rows = 0
    for chunk in pd.read_csv(input_csv, chunksize=chunk_size):
        total_rows += len(chunk)
    print(f"Total rows: {total_rows:,}")

    # Copy with progress
    print("\n[2/2] Copying data...")

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        os.remove(output_path)

    first_chunk = True

    with tqdm(total=total_rows, desc="Copying", unit="rows") as pbar:
        for chunk in pd.read_csv(input_csv, chunksize=chunk_size):
            chunk.to_csv(
                output_csv,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False,
            )
            first_chunk = False
            pbar.update(len(chunk))

    print(f"\n✓ Baseline copy created: {output_csv}")
    print("=" * 80)


def generate_moderation_filename(
    dataset_name: str, moderation_delay_days: int, top_k: int, run_id: int = 1
) -> str:
    """
    Generate output filename following the convention:
    datasetName_tXX_topK_runN.csv

    Args:
        dataset_name: Name of the dataset (e.g., 'covid', 'election')
        moderation_delay_days: Days from start when moderation kicks in
        top_k: Number of users moderated
        run_id: Run number (default 1 for static/non-simulator runs)

    Returns:
        Filename string

    Example:
        >>> generate_moderation_filename('covid', 20, 5, 1)
        'covid_t20_top5_run1.csv'
    """
    return f"{dataset_name}_t{moderation_delay_days}_top{top_k}_run{run_id}.csv"


def generate_baseline_filename(dataset_name: str, run_id: int = 1) -> str:
    """
    Generate baseline filename following the convention:
    datasetName_baseline_top0_runN.csv

    Args:
        dataset_name: Name of the dataset
        run_id: Run number (default 1)

    Returns:
        Filename string

    Example:
        >>> generate_baseline_filename('covid', 1)
        'covid_baseline_top0_run1.csv'
    """
    return f"{dataset_name}_baseline_top0_run{run_id}.csv"


# Example usage function for Jupyter notebook
def prepare_static_experiment(
    input_csv: str,
    output_folder: str,
    dataset_name: str,
    user_ranking: List[str],
    moderation_scenarios: List[tuple],
    chunk_size: int = 50000,
) -> None:
    """
    Prepare multiple moderation scenarios for static comparison.

    This is a convenience function to generate baseline + multiple intervention files.

    Args:
        input_csv: Path to the full dataset CSV
        output_folder: Folder where to save the filtered CSVs
        dataset_name: Name of the dataset (used in filenames)
        user_ranking: Ranked list of users (by priority for moderation)
        moderation_scenarios: List of (delay_days, top_k) tuples
        chunk_size: Chunk size for processing

    Example:
        prepare_static_experiment(
            input_csv='data/covid_full.csv',
            output_folder='experiments/static_comparison',
            dataset_name='covid',
            user_ranking=my_ranked_users,  # From your ranking algorithm
            moderation_scenarios=[
                (20, 5),   # Moderate top-5 users at day 20
                (20, 10),  # Moderate top-10 users at day 20
                (30, 5),   # Moderate top-5 users at day 30
            ]
        )
    """
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("PREPARING STATIC EXPERIMENT")
    print("=" * 80)
    print(f"Input CSV: {input_csv}")
    print(f"Output folder: {output_folder}")
    print(f"Dataset name: {dataset_name}")
    print(f"Total scenarios: 1 baseline + {len(moderation_scenarios)} interventions")
    print("=" * 80)

    # Create baseline
    baseline_file = str(output_path / generate_baseline_filename(dataset_name))
    create_baseline_copy(input_csv, baseline_file, chunk_size)

    # Create intervention scenarios
    for i, (delay, top_k) in enumerate(moderation_scenarios, 1):
        print(f"\n{'='*80}")
        print(f"SCENARIO {i}/{len(moderation_scenarios)}")
        print(f"{'='*80}")

        output_file = str(
            output_path
            / generate_moderation_filename(dataset_name, delay, top_k, run_id=1)
        )

        users = user_ranking[:top_k]

        filter_csv_with_moderation(
            input_csv=input_csv,
            output_csv=output_file,
            users_to_moderate=users,
            moderation_delay_days=delay,
            chunk_size=chunk_size,
        )

    print("\n" + "=" * 80)
    print("✓ ALL SCENARIOS COMPLETED")
    print("=" * 80)
    print(f"\nGenerated files in {output_folder}:")
    for file in sorted(output_path.glob("*.csv")):
        print(f"  - {file.name}")
    print("=" * 80)
