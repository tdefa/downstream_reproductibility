import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from tqdm import tqdm

from utils.clustering import plot_pca_clustering, 

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process some integers")
    parser.add_argument(
        "--path_transcripts",
        type=str,
        help="Path to partitioned data.",
        default="/cluster/CBIO/data1/st_segmentation/open_vizgen/RNAseg_DATASET/lung/partitioned_very_large/transcripts",
    )

    # parser.add_argument(
    #    "--n_clusters", type=int, default=4, help="Number of clusters for KMeans."
    # )

    ### Server Parameters ###
    parser.add_argument("--port", default=3950)
    parser.add_argument("--mode", default="client")
    parser.add_argument("--host", default="127.0.0.2")

    args = parser.parse_args()
    with open(
        Path(args.path_transcripts).parent / "transcripts_clustering_quality.txt", "w"
    ) as f:
        f.write(f"\n\n CLUSTER QUALITY METRIC {args.path_transcripts}\n")

    for nb_cluster in [2, 3, 4, 5, 6, 7, 8, 9, 10]:
        args.n_clusters = nb_cluster

        list_files = list(Path(args.path_transcripts).glob("transcripts_*.csv"))

        ################################
        # compute the gene count matrix
        ################################
        dict_gene_count = {}
        set_genes = set()
        for file in tqdm(list_files):
            df = pd.read_csv(file, index_col=0)
            list_genes = df["gene"].unique().tolist()
            set_genes.update(list_genes)
        list_genes = sorted(list(set_genes))
        list_genes = [gene for gene in list_genes if "Blank" not in gene]

        matrix = np.zeros((len(list_files), len(list_genes)), dtype=float)
        dict_gene_count = {gene: 0 for gene in list_genes}

        for i, file in enumerate(tqdm(list_files)):
            df = pd.read_csv(file, index_col=0)
            for j, gene in enumerate(list_genes):
                matrix[i, j] = df[df["gene"] == gene].shape[0]
            # normalize by total number of genes in the crop
            matrix[i, :] = matrix[i, :] / np.sum(matrix[i, :])

        ##############
        # clustering
        ##############

        kmeans = KMeans(n_clusters=args.n_clusters, random_state=0)
        labels = kmeans.fit_predict(matrix)

        ##############
        # compute  cluster quality matrix
        ##############
        cluster_inertia, cluster_silhouette, silhouette_score = compute_quality_cluster(matrix, labels, kmeans):


        ##############
        # WRITE RESULTS
        ##############
        with open(
            Path(args.path_transcripts).parent / "transcripts_clustering_quality.txt",
            "a",
        ) as f:
            f.write(f"\n\nResults for {args.n_clusters} clusters\n")
            f.write(f"Cluster inertia: {cluster_inertia}\n")
            f.write(f"Average silhouette per cluster: {cluster_silhouette}\n")
            f.write(f"Overall average silhouette: {silhouette_score}\n")

        plot_pca_clustering(
            kmeans,
            matrix,
            labels,
            save_path=Path(args.path_transcripts).parent
            / f"transcripts_clustering_pca_nb_cluster_{args.n_clusters}.png",
        )

        # save the label of each crop
        df_labels = pd.DataFrame({
            "file": [file.name for file in list_files],
            "label": labels,
        })
        df_labels.to_csv(
            Path(args.path_transcripts).parent
            / f"transcripts_clustering_labels_nb_cluster_{args.n_clusters}.csv",
            index=False,
        )
