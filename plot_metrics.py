from pathlib import Path

import matplotlib.pyplot as plt

color_dict = {
    "RNASEG": "#f46d43",
    "Cellpose": "#008000ff",
    "Merscope": "#800080ff",
    "gensetnet": "#87CEEB",
    "proseg": "#FFFF00",
}

color_dict = {
    "RNASEG": "#f46d43",
    "Cellpose": "#008000ff",
    "Merscope": "#800080ff",
    "gensetnet": "#87CEEB",
    "proseg": "#FFFF00",
}


def plot_bar_chart(values_dict, path_save=None):
    methods = list(values_dict.keys())
    values = list(values_dict.values())
    values = [round(v, 2) for v in values]

    # Bar plot
    plt.figure(figsize=(8, 5))
    bars = plt.bar(methods, values, color=[color_dict[m] for m in methods])

    # Add value labels above bars
    for bar, val in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.3f}",
            ha="center",
            va="bottom",
        )

    plt.title("Average Pearson Correlation per Segmentation Method")
    plt.ylabel("Average Pearson Correlation")
    plt.ylim(0.2, 1.05)  # keep scale between 0 and 1
    plt.tight_layout()
    plt.savefig(path_save, format="svg", dpi=300, bbox_inches="tight")

        # save as svg


if __name__ == "__main__":
    # Your summary values

    path_save = Path(
        "/home/thomas/Bureau/rna2seg/dowstream_for_paper/"
    )

    values_dict = {
        "RNASEG": 0.9266180498535045,
        "proseg": 0.8588110357517924,
        "Cellpose": 0.8155310394654707,
        "Merscope": 0.9243331400446897,
    }

    plot_bar_chart(values_dict, path_save=path_save / "reproductibility_celltype.svg")

    values_dict = {
        "RNASEG": 0.5760898974421217,
        "proseg": 0.571847529247514,
        "Cellpose": 0.5122031227532697,
        "Merscope": 0.5831815331153518,
    }

    plot_bar_chart(values_dict, path_save=path_save / "reproductibility_genediff.svg")
