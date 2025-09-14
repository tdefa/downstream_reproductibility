from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score


def compute_quality_cluster(matrix, labels, kmeans):
    centroids = kmeans.cluster_centers_
    distances = np.linalg.norm(matrix - centroids[labels], axis=1)

    cluster_inertia = {}
    for c in np.unique(labels):
        cluster_inertia[c] = (distances[labels == c] ** 2).sum()

    print(cluster_inertia)

    sil_samples = silhouette_samples(matrix, labels)

    # Average silhouette per cluster
    cluster_silhouette = {}
    for c in np.unique(labels):
        cluster_silhouette[c] = sil_samples[labels == c].mean()

    print(cluster_silhouette)

    return cluster_inertia, cluster_silhouette, silhouette_score(matrix, labels)


# Option 1: PCA visualization (2D)
def plot_pca_clustering(
    kmeans: KMeans,
    matrix: np.ndarray,
    labels: np.ndarray,
    save_path: Path
    | str = "/cluster/CBIO/data1/st_segmentation/open_vizgen/RNAseg_DATASET/lung/partitioned/transcriptsclustering_pca.png",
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


def compute_centroid(
    sdata: ad.AnnData, n_clusters: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Compute centroids of clusters in the AnnData object.

    Parameters
    ----------
    sdata : ad.AnnData
        Input AnnData object with observations to cluster.
    n_clusters : int, optional
        Number of clusters to form, by default 5.

    Returns
    -------
    tuple
        (centroids, labels)
        - centroids: array of shape (n_clusters, n_features)
        - labels: array of cluster assignments for each cell
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=0)
    labels = kmeans.fit_predict(sdata.X)
    sdata.obs["kmeans"] = labels
    centroids = kmeans.cluster_centers_
    return centroids, labels, kmeans
