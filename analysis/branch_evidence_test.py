"""Zero-cost test: does Beta-Binomial-trained branch evidence carry information beyond p_bar?"""

import argparse, sys
from pathlib import Path
import numpy as np, torch, yaml

_parent = str(Path(__file__).resolve().parents[2])
if _parent not in sys.path:
    sys.path.insert(0, _parent)
from mus_net.analysis.annotation_utils import center_crop_64, get_filtered_fold_val_indices
from mus_net.analysis.evidence_diagnostics import METHODS, ROOT, logistic_auroc_gain
from mus_net.analysis.multi_eval_metrics import compute_union_roi_mask, safe_auroc
from mus_net.data.data_factory import prepare_fold_dataloaders
from mus_net.train import build_network_from_config


@torch.no_grad()
def collect_averaged_branch_maps(cfg: dict, ckpt: Path, fold: int, device: torch.device) -> dict:
    """Fuse branch opinions post hoc by averaging belief fusion (mean evidence) and return p_bar and S."""
    model = build_network_from_config(cfg).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device)["model_state_dict"], strict=False)
    model.eval()
    probs, strengths = [], []
    for batch in prepare_fold_dataloaders(cfg, fold)[1]:
        out = model({k: batch[k].to(device) for k in ["raw", "lung", "medias"]})
        evidence = [(a - 1.0, b - 1.0) for a, b in out["branch_evidence"].values()]
        alpha = 1.0 + torch.stack([e[0] for e in evidence]).mean(0)
        beta = 1.0 + torch.stack([e[1] for e in evidence]).mean(0)
        probs.append((alpha / (alpha + beta))[:, 0].cpu().numpy())
        strengths.append((alpha + beta)[:, 0].cpu().numpy())
    return {"prob": np.concatenate(probs), "strength": np.concatenate(strengths)}


def global_dice(prediction: np.ndarray, target: np.ndarray) -> float:
    """Compute Global Volumetric DSC in percent."""
    denominator = prediction.sum() + target.sum()
    return 100.0 if denominator == 0 else 200.0 * float(np.logical_and(prediction, target).sum()) / float(denominator)


def main() -> None:
    """Report whether averaged-branch strength S adds disagreement/error information beyond p_bar."""
    ap = argparse.ArgumentParser(description="Branch-level evidence information test.")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--band_low", type=float, default=0.2)
    ap.add_argument("--band_high", type=float, default=0.8)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Path(f"{ROOT}/lidc_full_v2/lidc_packed_cache_25d.npz")
    base = yaml.safe_load(Path("/content/mus_net/configs/edl_mus_net.yaml").read_text(encoding="utf-8"))
    base["dataset"]["data_directory"] = str(cache.parent)
    idx = get_filtered_fold_val_indices(cache, base)[args.fold]
    with np.load(cache) as c, np.load(cache.parent / "lidc_multi_annotator_cache.npz") as m:
        counts = np.minimum(c["num_annotators"][idx], 4)
        masks = center_crop_64(m["annotator_masks"], 64)[idx]
    votes = np.stack([masks[i, :n].sum(0) for i, n in enumerate(counts)]).astype(np.float32)
    soft_target = votes / counts[:, None, None]
    roi = compute_union_roi_mask(masks, counts, dilate_px=3)
    disagree_all = (votes > 0) & (votes < counts[:, None, None])

    print("| Method | DSC_ann0(avg-branch) | S p5/p50/p95 | band px | rho(S,4p(1-p)) | "
          "dis: AUROC S | dis: 4p(1-p) -> +S | err: AUROC S | err: 4p(1-p) -> +S |")
    for name, cfg_name, folder in METHODS:
        ckpt = Path(f"{ROOT}/{folder}/checkpoints/best_model_fold_{args.fold}.pth")
        if not ckpt.exists(): continue
        cfg = yaml.safe_load(Path(f"/content/mus_net/configs/{cfg_name}").read_text(encoding="utf-8"))
        cfg["dataset"]["data_directory"] = str(cache.parent)
        mp = collect_averaged_branch_maps(cfg, ckpt, args.fold, device)
        dsc = global_dice(mp["prob"] >= 0.5, masks[:, 0] > 0)
        band = roi & (mp["prob"] >= args.band_low) & (mp["prob"] <= args.band_high)
        var = (4.0 * mp["prob"] * (1.0 - mp["prob"]))[band]
        strength = np.log(mp["strength"][band])
        disagree = disagree_all[band].astype(np.uint8)
        error = ((mp["prob"] >= 0.5) != (soft_target >= 0.5))[band].astype(np.uint8)
        rho = float(np.corrcoef(np.argsort(np.argsort(strength)), np.argsort(np.argsort(var)))[0, 1])
        dis_gain, err_gain = logistic_auroc_gain(var, strength, disagree), logistic_auroc_gain(var, strength, error)
        s_pct = np.percentile(mp["strength"][band], [5, 50, 95])
        print(f"| {name:2s} | {dsc:6.2f} | {s_pct[0]:.1f} / {s_pct[1]:.1f} / {s_pct[2]:.1f} | {int(band.sum()):7d} | {rho:+.3f} | "
              f"{safe_auroc(strength, disagree):.4f} | {dis_gain[0]:.4f} -> {dis_gain[1]:.4f} | "
              f"{safe_auroc(-strength, error):.4f} | {err_gain[0]:.4f} -> {err_gain[1]:.4f} |")


if __name__ == "__main__":
    main()
