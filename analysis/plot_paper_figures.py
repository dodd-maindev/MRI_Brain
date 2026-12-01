"""Publication-grade Matplotlib figure builders matching Paper Fig. 7, Fig. 8, and Q1 Fig. 9."""

from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _overlay_heatmap(bg: np.ndarray, heat: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Blend a normalized [0, 1] jet heatmap onto a grayscale CT patch."""
    bg_n = (bg - bg.min()) / (bg.max() - bg.min() + 1e-7)
    h_n = (heat - heat.min()) / (heat.max() - heat.min() + 1e-7)
    rgb_bg = np.stack([bg_n, bg_n, bg_n], axis=-1)
    rgb_h = plt.cm.jet(h_n)[..., :3]
    return np.clip((1.0 - alpha) * rgb_bg + alpha * rgb_h, 0.0, 1.0)


def _clean_axis(ax: plt.Axes) -> None:
    """Hide ticks and spines for tight medical image grids."""
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def save_fig7_segmentation_grid(
    cases: List[Dict[str, np.ndarray]], model_names: List[str], out_path: Path
) -> None:
    """Save Fig. 7 style segmentation comparison grid: rows (a)-(h), columns CT -> Models -> GT."""
    cols = ["Nodule\n(Lung)", "Medias"] + model_names + ["4-Rater\nCons.", "Mask\n(ann0)"]
    n_rows, n_cols = len(cases), len(cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.35, n_rows * 1.35), dpi=300)
    plt.subplots_adjust(wspace=0.05, hspace=0.06)
    for r, case in enumerate(cases):
        imgs = [case["lung"], case["medias"]] + [case["masks"][m] for m in model_names] + [case["cons4"], case["gt0"]]
        for c, img in enumerate(imgs):
            ax = axes[r, c] if n_rows > 1 else axes[c]
            ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0); _clean_axis(ax)
            if r == 0: ax.set_title(cols[c], fontsize=8.5, fontweight="bold", pad=4)
            if c == 0: ax.set_ylabel(f"({chr(97 + r)})", fontsize=9, fontweight="bold", rotation=0, labelpad=14, va="center")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=300); plt.close(fig)


def save_fig8_gradcam_grid(
    cases: List[Dict[str, np.ndarray]], model_names: List[str], out_path: Path
) -> None:
    """Save Fig. 8 style Grad-CAM grid: columns (a)-(h), rows Input -> Grad-CAMs -> Mask -> GT."""
    row_labels = ["Input"] + model_names + ["Mask\n(Ours)", "GT"]
    n_rows, n_cols = len(row_labels), len(cases)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.25, n_rows * 1.25), dpi=300)
    plt.subplots_adjust(wspace=0.05, hspace=0.06)
    ours = model_names[-1]
    for c, case in enumerate(cases):
        items = [(case["lung"], "gray")] + [(_overlay_heatmap(case["lung"], case["cams"][m], 0.55), None) for m in model_names] + [(case["masks"][ours], "gray"), (case["gt0"], "gray")]
        for r, (img, cmap) in enumerate(items):
            ax = axes[r, c] if n_cols > 1 else axes[r]
            ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0); _clean_axis(ax)
            if r == 0: ax.set_title(f"({chr(97 + c)})", fontsize=9, fontweight="bold", pad=4)
            if c == 0: ax.set_ylabel(row_labels[r], fontsize=8.5, fontweight="bold", rotation=90, labelpad=6, va="center")
    fig.savefig(out_path, bbox_inches="tight", dpi=300); plt.close(fig)


def save_fig9_uncertainty_grid(cases: List[Dict[str, np.ndarray]], out_path: Path) -> None:
    """Save Q1 Fig. 9: Lung, Medias, 4-Rater Disagreement, Aleatoric, Epistemic, Conflict C_lm."""
    row_labels = ["Lung CT", "Medias CT", "4-Rater\nDisagree", "Aleatoric\n(Ours)", "Epistemic\n(Ours)", "Conflict\nC_lm", "Pred\n(Ours)", "GT\n(ann0)"]
    n_rows, n_cols = len(row_labels), len(cases)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.3, n_rows * 1.25), dpi=300)
    plt.subplots_adjust(wspace=0.05, hspace=0.06)
    for c, case in enumerate(cases):
        items = [(case["lung"], "gray"), (case["medias"], "gray"), (_overlay_heatmap(case["lung"], case["disagree"], 0.60), None),
                 (_overlay_heatmap(case["lung"], case["alea"], 0.60), None), (_overlay_heatmap(case["lung"], case["epi"], 0.60), None),
                 (_overlay_heatmap(case["lung"], case["clm"], 0.60), None), (case["ours_mask"], "gray"), (case["gt0"], "gray")]
        for r, (img, cmap) in enumerate(items):
            ax = axes[r, c] if n_cols > 1 else axes[r]
            ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0); _clean_axis(ax)
            if r == 0: ax.set_title(f"({chr(97 + c)})", fontsize=9, fontweight="bold", pad=4)
            if c == 0: ax.set_ylabel(row_labels[r], fontsize=8, fontweight="bold", rotation=90, labelpad=6, va="center")
    fig.savefig(out_path, bbox_inches="tight", dpi=300); plt.close(fig)
