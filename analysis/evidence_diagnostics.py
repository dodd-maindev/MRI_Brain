"""Diagnose evidence inflation from Dempster fusion and boundary-proximity confounding of AUROCs."""

import argparse, sys
from pathlib import Path
import numpy as np, scipy.ndimage as ndi, torch, yaml
from scipy import stats
from sklearn.linear_model import LogisticRegression

_parent = str(Path(__file__).resolve().parents[2])
if _parent not in sys.path:
    sys.path.insert(0, _parent)
from mus_net.analysis.annotation_utils import center_crop_64, get_filtered_fold_val_indices
from mus_net.analysis.multi_eval_metrics import compute_union_roi_mask, safe_auroc
from mus_net.data.data_factory import prepare_fold_dataloaders
from mus_net.train import build_network_from_config
from mus_net.utils.uncertainty_decomposition import decompose_beta_uncertainty

ROOT = "/content/drive/MyDrive"
METHODS = [("B0", "edl_mus_net.yaml", "edl_mus_net_experiments_v1"), ("B2", "edl_soft_label.yaml", "edl_b2_soft_v1"),
           ("M", "edl_beta_binomial.yaml", "edl_m_betabinomial_v1"), ("B2-Avg", "edl_averaging_soft.yaml", "edl_b2_avg_v1")]


@torch.no_grad()
def collect_maps(cfg: dict, ckpt: Path, fold: int, device: torch.device) -> dict:
    """Run single-pass inference and gather probability, Beta strengths, uncertainty and conflict maps."""
    model = build_network_from_config(cfg).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device)["model_state_dict"], strict=False)
    model.eval()
    keys = ["prob", "strength_final", "strength_branch", "aleatoric", "epistemic", "conflict"]
    maps = {k: [] for k in keys}
    for batch in prepare_fold_dataloaders(cfg, fold)[1]:
        out = model({k: batch[k].to(device) for k in ["raw", "lung", "medias"]})
        alpha, beta = out["final_evidence"]
        dec = decompose_beta_uncertainty(alpha[:, 0], beta[:, 0])
        branch_strength = torch.stack([a + b for a, b in out["branch_evidence"].values()]).median(dim=0).values
        for key, value in [("prob", out["final_prediction"][:, 0]), ("strength_final", (alpha + beta)[:, 0]),
                           ("strength_branch", branch_strength[:, 0]), ("aleatoric", dec["aleatoric"]),
                           ("epistemic", dec["epistemic"]), ("conflict", out["conflict_map"][:, 0])]:
            maps[key].append(value.cpu().numpy())
    return {k: np.concatenate(v) for k, v in maps.items()}


def boundary_proximity_score(prob: np.ndarray) -> np.ndarray:
    """Return negative Euclidean distance to the predicted mask boundary (trivial baseline score)."""
    scores = np.zeros_like(prob, dtype=np.float32)
    for i, p in enumerate(prob >= 0.5):
        edge = p ^ ndi.binary_erosion(p) if p.any() else np.zeros_like(p)
        scores[i] = -ndi.distance_transform_edt(~edge) if edge.any() else -float(np.hypot(*p.shape))
    return scores


def logistic_auroc_gain(alea: np.ndarray, epi: np.ndarray, err: np.ndarray, seed: int = 42) -> tuple[float, float]:
    """Return held-out AUROC of error prediction from [aleatoric] and from [aleatoric, epistemic]."""
    order = np.random.default_rng(seed).permutation(len(err))
    train, test = order[: len(order) // 2], order[len(order) // 2 :]
    results = []
    for features in (alea[:, None], np.stack([alea, epi], axis=1)):
        mean, std = features[train].mean(0), features[train].std(0) + 1e-8
        clf = LogisticRegression(max_iter=1000).fit((features[train] - mean) / std, err[train])
        results.append(safe_auroc(clf.predict_proba((features[test] - mean) / std)[:, 1], err[test]))
    return results[0], results[1]


def main() -> None:
    """Print evidence-inflation statistics and AUROCs against trivial baselines for B0, B2, M."""
    ap = argparse.ArgumentParser(description="Evidence inflation and confounding diagnostics.")
    ap.add_argument("--fold", type=int, default=1); ap.add_argument("--max_pixels", type=int, default=400_000)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Path(f"{ROOT}/lidc_full_v2/lidc_packed_cache_25d.npz")
    base = yaml.safe_load(Path("/content/mus_net/configs/edl_mus_net.yaml").read_text(encoding="utf-8"))
    base["dataset"]["data_directory"] = str(cache.parent)
    idx = get_filtered_fold_val_indices(cache, base)[args.fold]
    with np.load(cache) as c, np.load(cache.parent / "lidc_multi_annotator_cache.npz") as m:
        counts, masks = np.minimum(c["num_annotators"][idx], 4), center_crop_64(m["annotator_masks"], 64)[idx]
    votes = np.stack([masks[i, :n].sum(0) for i, n in enumerate(counts)]).astype(np.float32)
    roi = compute_union_roi_mask(masks, counts, dilate_px=3)
    disagree = ((votes > 0) & (votes < counts[:, None, None]))[roi].astype(np.uint8)
    pick = np.random.default_rng(0).permutation(int(roi.sum()))[: args.max_pixels]
    print("| Method | S_branch med | S_final p5/p50/p95 | Inflation | epi<1e-3 | rho(alea,epi) | "
          "AUROC dis: alea / epi / 4p(1-p) / -dist / C_lm | err AUROC: alea -> alea+epi |")
    for name, cfg_name, folder in METHODS:
        ckpt = Path(f"{ROOT}/{folder}/checkpoints/best_model_fold_{args.fold}.pth")
        if not ckpt.exists(): continue
        cfg = yaml.safe_load(Path(f"/content/mus_net/configs/{cfg_name}").read_text(encoding="utf-8"))
        cfg["dataset"]["data_directory"] = str(cache.parent)
        mp = collect_maps(cfg, ckpt, args.fold, device)
        trivial = {"var": 4.0 * mp["prob"] * (1.0 - mp["prob"]), "dist": boundary_proximity_score(mp["prob"])}
        err = ((mp["prob"] >= 0.5) != (votes / counts[:, None, None] >= 0.5))[roi].astype(np.uint8)
        sel = {k: v[roi][pick] for k, v in {**mp, **trivial}.items()}
        s_f, s_b = np.percentile(sel["strength_final"], [5, 50, 95]), float(np.median(sel["strength_branch"]))
        aurocs = [safe_auroc(sel[k], disagree[pick]) for k in ["aleatoric", "epistemic", "var", "dist", "conflict"]]
        gain = logistic_auroc_gain(sel["aleatoric"], sel["epistemic"], err[pick])
        print(f"| {name:2s} | {s_b:8.1f} | {s_f[0]:.1f} / {s_f[1]:.1f} / {s_f[2]:.1f} | {s_f[1] / s_b:7.1f}x | "
              f"{float((sel['epistemic'] < 1e-3).mean()):.3f} | {stats.spearmanr(sel['aleatoric'], sel['epistemic']).statistic:.3f} | "
              + " / ".join(f"{a:.4f}" for a in aurocs) + f" | {gain[0]:.4f} -> {gain[1]:.4f} |")


if __name__ == "__main__":
    main()
