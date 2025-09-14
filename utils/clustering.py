import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from tqdm import tqdm


# Option 1: PCA visualization (2D)
def plot_pca_clustering(
    matrix,
    labels,
    save_path="/cluster/CBIO/data1/st_segmentation/open_vizgen/RNAseg_DATASET/lung/partitioned/transcriptsclustering_pca.png",
):
    """Plot clustering results using PCA dimensionality reduction"""
    pca = PCA(n_components=2)
    matrix_pca = pca.fit_transform(matrix)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        matrix_pca[:, 0], matrix_pca[:, 1], c=labels, cmap="viridis", s=50, alpha=0.7
    )
    plt.colorbar(scatter, label="Cluster")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    plt.title("Gene Expression Clustering (PCA)")
    plt.grid(True, alpha=0.3)

    # Add cluster centers
    centers_pca = pca.transform(kmeans.cluster_centers_)
    plt.scatter(
        centers_pca[:, 0],
        centers_pca[:, 1],
        c="red",
        marker="x",
        s=200,
        linewidths=3,
        label="Centroids",
    )
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()