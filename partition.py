import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import sopa
import spatialdata as sd
from spatialdata.transformations import Affine, set_transformation
from tqdm import tqdm

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process some integers")

    ### Dataset Parameters
    parser.add_argument(
        "--merfish_zarr_path",
        type=str,
        help="Path to MERFISH zarr data.",
        # default="/media/tom/Transcend/open_merfish/test_spatial_data/from_cluster/small_merfish_for_test.zarr")
        default="/cluster/CBIO/data1/st_segmentation/open_vizgen/RNAseg_DATASET/lung/lung.zarr",
    )
    parser.add_argument(
        "--list_shapes_key",
        nargs="+",
        default=[
            "rna_seg_apply_sopa_patches_rna_seg_1200_150_augm3_3127",
            "DAPI",
            "Cellbound1_dapi_cyto3_d60_2008",
            "Cellbound1_dapi_cyto3_d60_2008",
            "merscope_output",
        ],
        help="List of Cellbound channels",
    )

    ### Server Parameters ###
    parser.add_argument("--port", default=3950)
    parser.add_argument("--mode", default="client")
    parser.add_argument("--host", default="127.0.0.2")

    args = parser.parse_args()

    sdata = sd.read_zarr(args.merfish_zarr_path)
    sdata = sd.read_zarr(
        "/cluster/CBIO/data1/st_segmentation/open_vizgen/RNAseg_DATASET/lung/lung.zarr"
    )
    matrix = np.array(
        [
            [1.07998588e-01, 0.0, -1.27997284e02],
            [0.0, 0.10799914, -47.99736001],
            [0.0, 0.0, 1.0],
        ]
    )
    affine_transform = Affine(
        matrix=matrix, input_axes=("x", "y"), output_axes=("x", "y")
    )

    for shape in tqdm(list(sdata.shapes)):
        if shape not in [
            "transcripts_patches",
            "proseg_boundaries_cellpose1",
            "proseg_boundaries_cellpose3",
            "proseg_boundaries_merscope",
        ]:
            set_transformation(
                sdata.shapes[shape], affine_transform, to_coordinate_system="microns"
            )
    set_transformation(
        sdata["staining_z3"], affine_transform, to_coordinate_system="microns"
    )

    step = 120
    globl_y_max = int(36434 * 0.108) -500 # 3936
    globl_x_max = int(41213 * 0.108) -500 # 4450
    list_shapes_key = [
        "Cellbound1_dapi_cyto3_d60_2008",
        "merscope_output",
        "Cellbound3_dapi_cyto3_d60_2008",
        "proseg_boundaries_cellpose3",
        "proseg_boundaries_cellpose1",
        "rna_seg_apply_sopa_patches_rna_seg_1200_150_channelnet_wo_rna_unet_binary_27276_ter",
    ]

    for x in tqdm(list(range(1500, globl_x_max, step))):
        for y in tqdm(list(range(1500, globl_y_max, step))):
            xmin, ymin, xmax, ymax = x, y, x + step, y + step

            crop_sdata = sdata.query.bounding_box(
                axes=["x", "y"],
                min_coordinate=[xmin, ymin],
                max_coordinate=[xmax, ymax],
                target_coordinate_system="microns",
            )

            n_transcript = crop_sdata["transcripts"].shape[0].compute()
            if n_transcript < 1000:
                continue
            # save the dataframe
            pdf = crop_sdata['transcripts'].compute()
            path_save = Path(f"/cluster/CBIO/data1/st_segmentation/open_vizgen/RNAseg_DATASET/lung/partitioned/transcripts")
            path_save.mkdir(parents=True, exist_ok=True)
            pdf.to_csv(path_save / f"transcripts_x{xmin}_y{ymin}.csv")

            

            for shapes_key in list_shapes_key:
                if shapes_key not in crop_sdata.shapes:
                    continue
                sopa.aggregate(
                    crop_sdata,
                    aggregate_genes=True,
                    aggregate_channels=False,
                    image_key="staining_z3",
                    points_key="transcripts",
                    gene_column=None,
                    shapes_key=shapes_key,
                    bins_key=None,
                    expand_radius_ratio=None,
                    min_transcripts=0,
                    min_intensity_ratio=0.1,
                    # no_overlap=False,
                    key_added=f"table_{shapes_key}",
                )

                path_save = f"/cluster/CBIO/data1/st_segmentation/open_vizgen/RNAseg_DATASET/lung/partitioned/{shapes_key}"
                path_save = Path(path_save)
                path_save.mkdir(parents=True, exist_ok=True)
                crop_sdata[f"table_{shapes_key}"].write_h5ad(
                    path_save / f"table_x{xmin}_y{ymin}.h5ad"
                )

