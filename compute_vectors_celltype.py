import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from tqdm import tqdm

from utils.clustering import plot_pca_clustering


def compute_centroid(
    sdata: ad.AnnData,
    n_clusters: int = 5,
    kmeans: KMeans | None = None,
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
    if kmeans is None:
        kmeans = KMeans(n_clusters=n_clusters, random_state=0)
    labels = kmeans.fit_predict(sdata.X)
    sdata.obs["kmeans"] = labels
    centroids = kmeans.cluster_centers_
    return centroids, labels, kmeans


def compute_pearson_correlation(X):
    corrs = []
    from scipy.stats import pearsonr

    for i, j in combinations(range(X.shape[0]), 2):  # all unique pairs
        corr, _ = pearsonr(X[i], X[j])
        corrs.append(corr)

    # Average correlation
    avg_corr = np.mean(corrs)
    return avg_corr, corrs


if __name__ == "__main__":
    for n_clusters in [2, 3, 4, 5, 6, 7, 8, 9, 10]:

        parser = argparse.ArgumentParser(description="Process some integers")
        ### Dataset Parameters
        parser.add_argument(
            "--path_partition",
            type=str,
            help="Path to partitioned data.",
            default="/cluster/CBIO/data1/st_segmentation/open_vizgen/RNAseg_DATASET/lung/partitioned_very_large",
        )
        parser.add_argument(
            "--list_shapes_key",
            nargs="+",
            default=[
                "rna_seg_apply_sopa_patches_rna_seg_1200_150_channelnet_wo_rna_unet_binary_27276_ter",
                "proseg_boundaries_cellpose1",
                "proseg_boundaries_cellpose3",
                "Cellbound1_dapi_cyto3_d60_2008",
                "Cellbound1_dapi_cyto3_d60_2008",
                "merscope_output",
            ],
            help="List of Cellbound channels",
        )
        parser.add_argument(
            "--n_clusters",
            type=int,
            default=n_clusters,
            help="Number of clusters for KMeans.",
        )

        parser.add_argument(
            "--csv_labels",
            type=str,
            default="transcripts_clustering_labels_nb_cluster_4.csv",
            help="Number of clusters for KMeans.",
        )

        parser.add_argument(
            "--dict_kmeans",
            type=str,
            default="dict_res_cluster_quality.npy",
            help="Number of clusters for KMeans.",
        )

        ### Server Parameters ###
        parser.add_argument("--port", default=3950)
        parser.add_argument("--mode", default="client")
        parser.add_argument("--host", default="127.0.0.2")

        args = parser.parse_args()
        args.path_partition = Path(args.path_partition)

        #########################
        # create empty results files
        #########################
        with open(
            args.path_partition / f"centroids_and_correlation_{args.n_clusters}.txt",
            "w",
        ) as f:
            f.write(f"\n\nResults for partitioned data in {args.path_partition}\n")
            f.write(f"Number of cell type clusters: {args.n_clusters}\n")

        with open(
            args.path_partition / f"differential_gene_expression_{args.n_clusters}.txt",
            "w",
        ) as f:
            f.write(f"\n\nResults for partitioned data in {args.path_partition}\n")
            f.write(f"Number of cell type clusters: {args.n_clusters}\n")

        df_labels = pd.read_csv(
            Path(args.path_partition) / args.csv_labels,
        )
        dict_kmeans = np.load(
            Path(args.path_partition) / args.dict_kmeans, allow_pickle=True
        ).item()
        labels = df_labels["label"].unique().tolist()
        labels.sort()
        print(f"Found {len(labels)} clusters in transcripts clustering.")
        dict_res_cluster_celltype = {}
        dict_res_diff_gene = {}
        for shape in tqdm(args.list_shapes_key):
            dict_res_cluster_celltype[shape] = {}
            dict_res_diff_gene[shape] = {}

        #########################
        # for each label, compute the clustering on each shape
        #########################
        for label in tqdm(labels):
            crops_label = df_labels[df_labels["label"] == label]["file"].tolist()
            crops_label = [crop.split("transcripts_")[1][:-4] for crop in crops_label]
            print(f"Processing label {label} with {len(crops_label)} crops...")
            for shape in tqdm(args.list_shapes_key):
                dict_res_cluster_celltype[shape][label] = []
                dict_res_diff_gene[shape][label] = []

                path_merged = Path(args.path_partition) / shape
                print(f"Processing {path_merged}...")

                if not path_merged.exists():
                    raise FileNotFoundError(f"Path {path_merged} does not exist.")

                ############################
                # cell type cluster the data for this shape by merging all the crops
                ############################
                list_path = list(path_merged.glob("*.h5ad"))
                list_sdata = [
                    ad.read_h5ad(path)
                    for path in list_path
                    if any(crop in path.name for crop in crops_label)
                ]
                sdata_global = ad.concat(list_sdata, merge="same")
                kmeans = dict_kmeans[shape][args.n_clusters]["kmeans"]
                centroids, labels, kmeans = compute_centroid(
                    sdata_global, n_clusters=args.n_clusters, kmeans=kmeans
                )

                plot_pca_clustering(
                    kmeans=kmeans,
                    matrix=sdata_global.X,
                    labels=labels,
                    save_path=Path(args.path_partition)
                    / f"clustering_celltype_labels_{label}_{shape}_{args.n_clusters}.png",
                )
                ############################
                # create clletype and gene diff vector for all crops
                ############################
                cell_type_vectors = []
                differential_gene_vectors = []
                offset = 0
                for path, sdata in zip(list_path, list_sdata, strict=False):
                    n_cells = sdata.n_obs
                    cluster_labels = labels[offset : offset + n_cells]
                    counts = Counter(cluster_labels)
                    list_counts = []
                    for i in range(args.n_clusters):  # e.g. {0: 100, 1: 50, ...}
                        if i in counts:
                            list_counts.append(counts[i])
                        else:
                            list_counts.append(0)
                    cell_type_vectors.append(np.array(list_counts))
                    offset += n_cells

                    # compute differential gene reproductibility
                    cluster_unique = list(range(args.n_clusters))
                    cluster_avg_gene_expression = []
                    for cluster in cluster_unique:
                        X_cluster = sdata.X[cluster_labels == cluster]
                        if X_cluster.shape[0] == 0:
                            # If no cells in this cluster, use zeros
                            avg_gene_expression = np.zeros([1, sdata.X.shape[1]])
                        else:
                            avg_gene_expression = np.mean(X_cluster, axis=0)
                        print(len(avg_gene_expression))
                        cluster_avg_gene_expression.append(avg_gene_expression)
                    differential_gene_vector = [
                        cluster_avg_gene_expression[i] - cluster_avg_gene_expression[j]
                        for i, j in combinations(range(len(cluster_unique)), 2)
                    ]
                    differential_gene_vectors.append(differential_gene_vector)

                print(f"Centroids for {shape}:\n", centroids)
                print(f"Cluster counts per file for {shape}:\n", cell_type_vectors)

                # compute the person correlation between the vectors
                cell_type_vectors = np.array(cell_type_vectors)
                X = cell_type_vectors

                avg_corr, corrs = compute_pearson_correlation(cell_type_vectors)
                dict_res_cluster_celltype[shape][label] = (
                    centroids,
                    cell_type_vectors,
                    avg_corr,
                )
                print(
                    f"Average Pearson correlation between cluster count vectors for {shape}: {avg_corr}"
                )
                # compute differential gene vectors correlation
                differential_gene_vectors = np.array(differential_gene_vectors)
                differential_gene_vectors = differential_gene_vectors.reshape((
                    cell_type_vectors.shape[0],
                    -1,
                ))

                avg_corr_diff, corrs = compute_pearson_correlation(
                    differential_gene_vectors
                )
                dict_res_diff_gene[shape][label] = avg_corr_diff
                print(
                    f"Average Pearson correlation between differential gene vectors for {shape}: {avg_corr_diff}"
                )

        # Save results to a text file
        with open(
            args.path_partition / f"centroids_and_correlation_{args.n_clusters}.txt",
            "a",
        ) as f:
            for shape in dict_res_cluster_celltype:
                for label in dict_res_cluster_celltype[shape]:
                    centroids, vectors, avg_corr = dict_res_cluster_celltype[shape][label]
                    f.write(f"Shape: {shape} and  label: {label}\n")
                    # f.write(f"Centroids:\n{centroids}\n")
                    # f.write(f"Cluster Count Vectors:\n{vectors}\n")
                    f.write(f"Average Pearson Correlation: {avg_corr}\n\n")

        with open(
            args.path_partition / f"differential_gene_expression_{args.n_clusters}.txt",
            "a",
        ) as f:
            for shape in dict_res_diff_gene:
                for label in dict_res_diff_gene[shape]:
                    avg_corr_diff = dict_res_diff_gene[shape][label]
                    f.write(f"Shape: {shape} and  label: {label}\n")
                    f.write(
                        f"Average Pearson Correlation of Differential Gene Expression: {avg_corr_diff}\n\n"
                    )

        # add the average correlation for each shape

        with open(
            args.path_partition / f"centroids_and_correlation_{args.n_clusters}.txt",
            "a",
        ) as f:
            f.write("\n\n Summary of average correlations for each shape \n")
            for shape in args.list_shapes_key:
                values = []
                weights = []
                for label in dict_res_cluster_celltype[shape]:
                    _, vectors, avg_corr = dict_res_cluster_celltype[shape][label]
                    # if avg_corr is nan, skip
                    if np.isnan(avg_corr):
                        continue
                    values.append(avg_corr)
                    weights.append(len(vectors))  # weight = number of values for that label

                average_corr = np.average(values, weights=weights)
                f.write(f"Shape: {shape}, Average Pearson Correlation: {average_corr}\n")

        with open(
            args.path_partition / f"differential_gene_expression_{args.n_clusters}.txt",
            "a",
        ) as f:
            f.write(
                "\n\n Summary of average correlations of differential gene expression for each shape \n"
            )
            for shape in args.list_shapes_key:
                values = []
                weights = []
                for label in dict_res_cluster_celltype[shape]:
                    _, vectors, _ = dict_res_cluster_celltype[shape][label]
                    avg_corr = dict_res_diff_gene[shape][label]
                    values.append(avg_corr)
                    weights.append(len(vectors))
                average_corr_diff = np.mean([
                    dict_res_diff_gene[shape][label] for label in dict_res_diff_gene[shape]
                ])
                f.write(
                    f"Shape: {shape}, Average Pearson Correlation of Differential Gene Expression: {average_corr_diff}\n"
                )
