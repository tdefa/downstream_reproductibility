import argparse
from pathlib import Path

import anndata as ad
import numpy as np
from tqdm import tqdm

from utils.clustering import (
    compute_centroid,
    compute_quality_cluster,
    plot_pca_clustering,
)

if __name__ == "__main__":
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
        "--save_file_name",
        type=str,
        default="celltype_clustering_quality2.txt",
    )

    ### Server Parameters ###
    parser.add_argument("--port", default=3950)
    parser.add_argument("--mode", default="client")
    parser.add_argument("--host", default="127.0.0.2")

    args = parser.parse_args()
    args.path_partition = Path(args.path_partition)

    with open(
        args.path_partition / args.save_file_name,
        "w",
    ) as f:
        f.write("\n\ncelltype_clustering_quality\n")

    #########################
    # create empty results files
    #########################

    dict_res_cluster_quality = {}
    for shape in args.list_shapes_key:
        dict_res_cluster_quality[shape] = {}

    for nb_cluster in tqdm([2, 3, 4, 5, 6, 7, 8, 9, 10]):
        args.n_clusters = nb_cluster

        for shape in tqdm(args.list_shapes_key):
            dict_res_cluster_quality[shape][args.n_clusters] = {}

            path_merged = Path(args.path_partition) / shape
            print(f"Processing {path_merged}...")

            if not path_merged.exists():
                raise FileNotFoundError(f"Path {path_merged} does not exist.")

            ############################
            # cell type cluster the data for this shape by merging all the crops
            ############################
            list_path = list(path_merged.glob("*.h5ad"))
            list_sdata = [ad.read_h5ad(path) for path in list_path]
            sdata_global = ad.concat(list_sdata, merge="same")
            centroids, labels, kmeans = compute_centroid(
                sdata_global, n_clusters=args.n_clusters
            )
            dict_res_cluster_quality[shape][args.n_clusters]["centroids"] = centroids
            dict_res_cluster_quality[shape][args.n_clusters]["labels"] = labels
            dict_res_cluster_quality[shape][args.n_clusters]["kmeans"] = kmeans

            plot_pca_clustering(
                kmeans=kmeans,
                matrix=sdata_global.X,
                labels=labels,
                save_path=Path(args.path_partition)
                / f"clustering_celltype_label__shape_{shape}_{args.n_clusters}.png",
            )

            cluster_inertia, cluster_silhouette, silhouette_score = (
                compute_quality_cluster(
                    matrix=sdata_global.X, labels=labels, kmeans=kmeans
                )
            )
            dict_res_cluster_quality[shape][args.n_clusters]["cluster_inertia"] = (
                cluster_inertia
            )
            dict_res_cluster_quality[shape][args.n_clusters]["cluster_silhouette"] = (
                cluster_silhouette
            )
            dict_res_cluster_quality[shape][args.n_clusters]["silhouette_score"] = (
                silhouette_score
            )

            with open(
                args.path_partition / args.save_file_name,
                "a",
            ) as f:
                f.write(
                    f"\n\nResults for shape {shape} and cluster {args.n_clusters}\n"
                )
                f.write(f"Cluster inertia: {cluster_inertia}\n")
                f.write(f"Average silhouette per cluster: {cluster_silhouette}\n")
                f.write(f"Overall average silhouette: {silhouette_score}\n")

            np.save(
                args.path_partition / args.save_file_name.replace(".txt", ".npy"),
                dict_res_cluster_quality,
                allow_pickle=True,
            )
