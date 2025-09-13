import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import sopa
import spatialdata as sd
from spatialdata.transformations import Affine, set_transformation
from tqdm import tqdm

import scanpy as sc
from sklearn.cluster import KMeans
from collections import Counter
import numpy as np
from scipy.stats import pearsonr
from itertools import combinations

def compute_centroid(sdata: ad.AnnData, n_clusters: int = 5) -> tuple[np.ndarray, np.ndarray]:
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
    return centroids, labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process some integers")

    ### Dataset Parameters
    parser.add_argument(
        "--path_partition",
        type=str,
        help="Path to partitioned data.",
        default="/cluster/CBIO/data1/st_segmentation/open_vizgen/RNAseg_DATASET/lung/partitioned",
    )
    parser.add_argument(
        "--list_shapes_key",
        nargs="+",
        default=[
            "rna_seg_apply_sopa_patches_rna_seg_1200_150_channelnet_wo_rna_unet_binary_27276_ter",
            "proseg_boundaries_cellpose1",
            "Cellbound1_dapi_cyto3_d60_2008",
            "Cellbound1_dapi_cyto3_d60_2008",
            "merscope_output",
        ],
        help="List of Cellbound channels",
    )
    parser.add_argument("--n_clusters", type=int, default=5, help="Number of clusters for KMeans.")

    ### Server Parameters ###
    parser.add_argument("--port", default=3950)
    parser.add_argument("--mode", default="client")
    parser.add_argument("--host", default="127.0.0.2")

    args = parser.parse_args()
    dict_res = {}
    for shape in tqdm(args.list_shapes_key):
        path_merged = Path(args.path_partition) / shape
        print(f"Processing {path_merged}...")

        if not path_merged.exists():
            raise FileNotFoundError(f"Path {path_merged} does not exist.")

        # Load list of small AnnData
        list_path = list(path_merged.glob(f"*.h5ad"))
        list_sdata = [ad.read_h5ad(path) for path in list_path]

        # Concatenate into one global AnnData
        sdata_global = ad.concat(list_sdata, merge="same")

        # Compute centroids + labels
        centroids, labels = compute_centroid(sdata_global, n_clusters=args.n_clusters)

        # Count number of cells per cluster in each small AnnData
        cell_type_vectors = []
        offset = 0
        for path, sdata in zip(list_path, list_sdata):
            n_cells = sdata.n_obs
            cluster_labels = labels[offset : offset + n_cells]  # slice labels for this AnnData
            counts = Counter(cluster_labels)
            list_counts = []
            for i in range(args.n_clusters):  # e.g. {0: 100, 1: 50, ...}
                if i in counts:
                    list_counts.append(counts[i])
                else:
                    list_counts.append(0)
            cell_type_vectors.append(np.array(list_counts))
            offset += n_cells

        print(f"Centroids for {shape}:\n", centroids)
        print(f"Cluster counts per file for {shape}:\n", cell_type_vectors)


        # compute the person correlation between the vectors
        cell_type_vectors = np.array(cell_type_vectors)
        X=cell_type_vectors
        def compute_pearson_correlation(X):
            corrs = []
            from scipy.stats import pearsonr
            for i, j in combinations(range(X.shape[0]), 2):  # all unique pairs
                corr, _ = pearsonr(X[i], X[j])
                corrs.append(corr)

            # Average correlation
            avg_corr = np.mean(corrs)
            return avg_corr
        avg_corr = compute_pearson_correlation(cell_type_vectors)
        dict_res[shape] = (centroids, cell_type_vectors, avg_corr)
        print(f"Average Pearson correlation between cluster count vectors for {shape}: {avg_corr}")
    # Save results to a text file
    with open(path_merged.parent / "centroids_and_correlation.txt", "w") as f:
        for shape, (centroids, vectors, avg_corr) in dict_res.items():
            f.write(f"Shape: {shape}")
           # f.write(f"Centroids:\n{centroids}\n")
           # f.write(f"Cluster Count Vectors:\n{vectors}\n")
            f.write(f"Average Pearson Correlation: {avg_corr}\n\n")

    