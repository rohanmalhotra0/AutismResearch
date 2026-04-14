#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def ensure_figures_directory(figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)


def load_mutation_matrix(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    # Normalize first column name (sample id)
    if df.columns[0] in ("", "Unnamed: 0", None):
        df = df.rename(columns={df.columns[0]: "sample_id"})
    if df.columns[0] != "sample_id":
        # In case the first column is the sample ID under some other name
        df = df.rename(columns={df.columns[0]: "sample_id"})

    # Set index to sample_id
    if "sample_id" in df.columns:
        df = df.set_index("sample_id")

    # Coerce all mutation indicators to integers (0/1). Non-numeric -> 0.
    numeric_df = df.apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    return numeric_df


def compute_basic_stats(mutation_df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    gene_mutation_counts = mutation_df.sum(axis=0).sort_values(ascending=False)
    sample_mutation_burden = mutation_df.sum(axis=1).sort_values(ascending=False)
    return gene_mutation_counts, sample_mutation_burden


def plot_top_mutated_genes(
    gene_counts: pd.Series,
    output_path: Path,
    top_n: int = 25,
) -> None:
    top_genes = gene_counts.head(top_n)[::-1]  # reverse for horizontal bar order
    plt.figure(figsize=(10, max(6, top_n * 0.35)))
    sns.barplot(x=top_genes.values, y=top_genes.index, color="#2a9d8f")
    plt.xlabel("Number of samples mutated")
    plt.ylabel("Gene")
    plt.title(f"Top {top_n} Mutated Genes")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_mutation_burden_histogram(
    sample_burden: pd.Series,
    output_path: Path,
    bins: int = 30,
) -> None:
    plt.figure(figsize=(10, 6))
    sns.histplot(sample_burden.values, bins=bins, kde=False, color="#264653")
    plt.xlabel("Mutated genes per sample")
    plt.ylabel("Count of samples")
    plt.title("Mutation Burden Distribution")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_top_heatmap(
    mutation_df: pd.DataFrame,
    gene_counts: pd.Series,
    sample_burden: pd.Series,
    output_path: Path,
    top_genes: int = 25,
    top_samples: int = 50,
) -> None:
    genes = gene_counts.head(top_genes).index
    samples = sample_burden.head(top_samples).index
    submatrix = mutation_df.loc[samples, genes]

    plt.figure(figsize=(min(18, 0.4 * top_genes + 6), min(12, 0.25 * top_samples + 3)))
    sns.heatmap(
        submatrix,
        cmap=sns.color_palette(["#ffffff", "#e76f51"]),
        cbar=True,
        linewidths=0.2,
        linecolor="#eeeeee",
        square=False,
    )
    plt.xlabel("Genes")
    plt.ylabel("Samples (top by burden)")
    plt.title(f"Mutation Heatmap (Top {top_samples} samples × Top {top_genes} genes)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> int:
    repo_root = Path(__file__).resolve().parent
    csv_path = repo_root / "breast.mutation.csv"
    figures_dir = repo_root / "figures"

    # Style
    sns.set_theme(style="whitegrid", context="notebook")
    ensure_figures_directory(figures_dir)

    mutation_df = load_mutation_matrix(csv_path)
    gene_counts, sample_burden = compute_basic_stats(mutation_df)

    # Save basic summaries
    (repo_root / "data").mkdir(exist_ok=True)
    gene_counts.to_csv(repo_root / "data" / "breast_top_gene_counts.csv", header=["num_samples_mutated"])
    sample_burden.to_csv(repo_root / "data" / "breast_sample_mutation_burden.csv", header=["mutated_genes"])

    # Plots
    plot_top_mutated_genes(
        gene_counts,
        figures_dir / "breast_top_mutated_genes.png",
        top_n=25,
    )
    plot_mutation_burden_histogram(
        sample_burden,
        figures_dir / "breast_mutation_burden_hist.png",
        bins=30,
    )
    plot_top_heatmap(
        mutation_df,
        gene_counts,
        sample_burden,
        figures_dir / "breast_mutation_heatmap_top25x50.png",
        top_genes=25,
        top_samples=50,
    )

    # Console summary
    num_samples, num_genes = mutation_df.shape
    print(f"Loaded matrix with {num_samples} samples × {num_genes} genes/features.")
    print(
        f"Mutation burden per sample (mutated genes): "
        f"mean={sample_burden.mean():.1f}, median={sample_burden.median():.0f}, "
        f"min={sample_burden.min()}, max={sample_burden.max()}"
    )
    print("Top 10 genes by number of mutated samples:")
    print(gene_counts.head(10).to_string())
    print(f"Figures saved to: {figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



