"""Run inference on diverse validation nodules and export Paper Fig. 7, Fig. 8, and Q1 Fig. 9."""

import argparse, sys
from pathlib import Path
import numpy as np, torch, yaml

_parent = str(Path(__file__).resolve().parents[2])
if _parent not in sys.path:
    sys.path.insert(0, _parent)
from mus_net.analysis.annotation_utils import center_crop_64, get_filtered_fold_val_indices
from mus_net.analysis.plot_paper_figures import save_fig7_segmentation_grid, save_fig8_gradcam_grid, save_fig9_uncertainty_grid
from mus_net.data.data_factory import prepare_fold_dataloaders
from mus_net.train import build_network_from_config
from mus_net.utils.gradcam import GradCamExplainer
from mus_net.utils.uncertainty_decomposition import decompose_beta_uncertainty

ROOT = "/content/drive/MyDrive"
MODEL_SPECS = [("MUS-Net", "default.yaml", "mus_net_experiments_v2", True), ("AMU-Net\nv5", "amu_net.yaml", "amu_net_experiments_v5", False),
               ("EDL\n(B0)", "edl_mus_net.yaml", "edl_mus_net_experiments_v1", False), ("AEDL\n(Ours)", "edl_averaging_soft.yaml", "edl_b2_avg_v1", False)]


def _pick_diverse_indices(ann_m: np.ndarray, n_anns: np.ndarray, nkeys: np.ndarray, val_idx: list[int], k: int) -> list[int]:
    """Select k distinct nodules spanning diverse sizes and high inter-rater disagreement."""
    by_nodule = {}
    for pos, ci in enumerate(val_idx):
        n = min(int(n_anns[ci]), 4)
        votes = ann_m[ci, :n].sum(axis=0)
        area = int((ann_m[ci, 0] > 0).sum())
        dis = int(((votes > 0) & (votes < n)).sum())
        nk = str(nkeys[ci])
        if nk not in by_nodule or dis > by_nodule[nk][0]:
            by_nodule[nk] = (dis, area, pos)
    ranked = sorted(by_nodule.values(), key=lambda t: t[0], reverse=True)
    top_pool = sorted(ranked[: max(k * 4, 24)], key=lambda t: t[1])
    picks = np.linspace(0, len(top_pool) - 1, min(k, len(top_pool)), dtype=int)
    return [top_pool[p][2] for p in picks]


def _load_model(cfg_path: Path, ckpt_path: Path, data_dir: Path, dev: torch.device) -> torch.nn.Module:
    """Instantiate model from YAML and load best fold checkpoint."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["dataset"]["data_directory"] = str(data_dir)
    model = build_network_from_config(cfg).to(dev)
    model.load_state_dict(torch.load(ckpt_path, map_location=dev)["model_state_dict"], strict=False)
    return model.eval()


def main() -> None:
    """Export Fig. 7 (masks), Fig. 8 (Grad-CAM), and Fig. 9 (uncertainty & C_lm) on Fold 1."""
    ap = argparse.ArgumentParser(description="Export paper-style qualitative figures.")
    ap.add_argument("--fold", type=int, default=1); ap.add_argument("--num_cases", type=int, default=8)
    ap.add_argument("--out_dir", type=str, default=f"{ROOT}/edl_b2_avg_v1/visualizations")
    args = ap.parse_args()
    dev, data_dir = torch.device("cuda" if torch.cuda.is_available() else "cpu"), Path(f"{ROOT}/lidc_full_v2")
    cache_p = data_dir / "lidc_packed_cache_25d.npz"
    base_cfg = yaml.safe_load(Path("/content/mus_net/configs/edl_averaging_soft.yaml").read_text(encoding="utf-8"))
    base_cfg["dataset"]["data_directory"] = str(data_dir)
    val_idx = get_filtered_fold_val_indices(cache_p, base_cfg)[args.fold]
    with np.load(cache_p) as c, np.load(data_dir / "lidc_multi_annotator_cache.npz") as m:
        n_anns, nkeys, ann_m = c["num_annotators"], c["nodule_keys"], center_crop_64(m["annotator_masks"], 64)

    picks = _pick_diverse_indices(ann_m, n_anns, nkeys, val_idx, args.num_cases)
    val_ds = prepare_fold_dataloaders(base_cfg, args.fold)[1].dataset
    active_specs = [(n, Path(f"/content/mus_net/configs/{c}"), Path(f"{ROOT}/{d}/checkpoints/best_model_fold_{args.fold}.pth"), s2d)
                    for n, c, d, s2d in MODEL_SPECS if Path(f"{ROOT}/{d}/checkpoints/best_model_fold_{args.fold}.pth").exists()]
    models, names = {n: (_load_model(cp, kp, data_dir, dev), s2d) for n, cp, kp, s2d in active_specs}, [s[0] for s in active_specs]

    cases = []
    for pos in picks:
        item = val_ds[pos]
        ci = val_idx[pos]
        n = min(int(n_anns[ci]), 4)
        votes = ann_m[ci, :n].sum(axis=0).astype(np.float32)
        inp4 = {k: item[k].unsqueeze(0).to(dev) for k in ["raw", "lung", "medias"]}
        case = {"lung": item["lung"][1].numpy(), "medias": item["medias"][1].numpy(), "gt0": ann_m[ci, 0].astype(np.float32),
                "cons4": (votes >= 0.5 * n).astype(np.float32), "disagree": ((votes > 0) & (votes < n)).astype(np.float32),
                "masks": {}, "cams": {}}
        for name, (model, is_2d) in models.items():
            inp = {k: v[:, 1:2] for k, v in inp4.items()} if is_2d else inp4
            explainer = GradCamExplainer(model, model.fusion_head[2].block[3])
            out = model(inp)
            cam = explainer.generate_cam(out["final_prediction"], spatial_size=(64, 64))[0, 0].detach().cpu().numpy()
            pred_b = (out["final_prediction"][0, 0].detach().cpu().numpy() >= 0.5).astype(np.float32)
            case["masks"][name], case["cams"][name] = pred_b, cam
            if name == names[-1]:
                a_f, b_f = out["final_evidence"]
                dec = decompose_beta_uncertainty(a_f[0, 0].detach(), b_f[0, 0].detach())
                case["alea"], case["epi"] = dec["aleatoric"].cpu().numpy(), dec["epistemic"].cpu().numpy()
                case["clm"], case["ours_mask"] = out["conflict_map"][0, 0].detach().cpu().numpy(), pred_b
        cases.append(case)

    out_dir = Path(args.out_dir)
    save_fig7_segmentation_grid(cases, names, out_dir / "fig7_segmentation_comparison.png")
    save_fig8_gradcam_grid(cases, names, out_dir / "fig8_gradcam_comparison.png")
    save_fig9_uncertainty_grid(cases, out_dir / "fig9_evidential_uncertainty_conflict.png")
    print(f"Saved 3 publication figures (300 DPI) to {out_dir}")


if __name__ == "__main__":
    main()
