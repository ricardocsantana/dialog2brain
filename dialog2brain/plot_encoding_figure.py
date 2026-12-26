"""The paper's brain figure: where held-out prediction is reliably above chance.

Consumes ``subject_vertex_maps.npz`` (from ``dialog2brain.subject_vertex_maps``),
which holds one ``(n_subjects, n_vertices)`` map per evaluation state in
fsaverage5 space.

The map shows the across-participant mean held-out correlation, with vertices
that fail a vertex-wise group test left unshaded. The test is the *same*
one-sample t-test used for the whole-brain scalar in
``compare_conditions.ttest_vs_zero`` -- one value per participant, Fisher-z
transformed, one-sided (r > 0) -- applied independently at every cortical vertex
with Benjamini-Hochberg FDR control across the vertices actually tested.

A caveat that belongs in the caption: when prediction is above chance almost
everywhere, the threshold carries no spatial claim. Regional structure should be
read from the magnitude of r, not from the extent of the significance mask,
which is why the colour scale starts at 0 and the mask is the only threshold.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from .config import load_config
from .surface import _robust_abs_limit, _surface_grid
from .tribe_finetune import _load_network_ids
from .vertex_stats import vertex_group_ttest


_CLIP = 0.999999  # matches metrics.fisher_mean


def _mask_nonsignificant(values: np.ndarray, significant: np.ndarray) -> np.ndarray:
    out = values.astype(np.float64).copy()
    out[~significant] = np.nan
    return out


def gain_over_floor(
    full_maps: np.ndarray,
    floor_maps: np.ndarray,
    *,
    cortex: np.ndarray,
    alpha: float = 0.05,
    fdr_method: str = "bh",
):
    """Where does the full model predict better than the turn-taking floor?

    Both models are scored on the same participants, runs and vertices, so the
    per-participant Fisher-z difference is paired and a one-sample t-test across
    participants on that difference *is* the paired test. Two-sided, because a
    region where the floor wins would be as informative as one where it loses.

    This is a difference in predictive accuracy, not a variance decomposition:
    it says where the extra modalities buy predictive power, not how much unique
    variance they explain. It is also implicitly SNR-weighted, since a vertex
    with no reliable signal cannot show a difference either way.
    """
    if full_maps.shape != floor_maps.shape:
        raise ValueError(f"map shapes differ: {full_maps.shape} vs {floor_maps.shape}")
    delta_z = np.arctanh(np.clip(full_maps, -_CLIP, _CLIP)) - np.arctanh(np.clip(floor_maps, -_CLIP, _CLIP))
    return vertex_group_ttest(
        delta_z, mask=cortex, correlations=False, alternative="two-sided", method=fdr_method, alpha=alpha
    )


# Order of the ids in atlases/yeo17_fsaverage5.npy (1-17). It is NOT the alphabetical
# ContA, ContB, ContC, DefaultA, ... order that an earlier version of this list assumed.
YEO17_LABELS = [
    "VisCent", "VisPeri", "SomMotA", "SomMotB", "DorsAttnA", "DorsAttnB",
    "SalVentAttnA", "SalVentAttnB", "LimbicA", "LimbicB", "ContC", "ContA",
    "ContB", "TempPar", "DefaultC", "DefaultA", "DefaultB",
]


def make_figure(
    condition_dir: Path,
    config: dict,
    output_dir: Path,
    *,
    floor_dir: Path | None = None,
    network_labels: list[str] | None = YEO17_LABELS,
    eval_state: str = "all",
    alpha: float = 0.05,
    fdr_method: str = "bh",
    enc_vmax: float | None = None,
) -> dict[str, object]:
    data = np.load(condition_dir / "subject_vertex_maps.npz", allow_pickle=False)
    subject_maps = {key: data[key] for key in data.files}

    network_ids = _load_network_ids(config)
    if network_ids is None:
        raise RuntimeError("Yeo17 network ids (paths.yeo17_network_ids) could not be loaded")
    # Network id 0 is the medial wall: no cortical signal, so testing it would
    # only inflate the number of comparisons the FDR correction pays for.
    cortex = network_ids != 0

    maps = subject_maps[f"corr__{eval_state}"]
    result = vertex_group_ttest(
        maps, mask=cortex, correlations=True, alternative="greater", method=fdr_method, alpha=alpha
    )
    display = _mask_nonsignificant(result.mean_value, result.significant)
    vmax = enc_vmax if enc_vmax is not None else (float(np.nanpercentile(display, 99)) if result.n_significant else 0.1)

    _surface_grid(
        [("", display)],
        output_base=output_dir / "encoding_map",
        # vmin=0 so the FDR mask is the *only* threshold in the panel: a colour
        # floor above 0 would clamp small-but-significant vertices to the bottom
        # of the scale and make them read as non-significant.
        cmap="inferno",
        vmin=0.0,
        vmax=vmax,
        symmetric=False,
        colorbar_label=r"held-out encoding accuracy ($r$, FDR $q<0.05$)",
        cbar_orientation="horizontal",
    )

    # Written to disk so the caption's numbers are reproducible rather than
    # scraped from a job log.
    tested = int(result.tested.sum())
    summary = {
        "condition_dir": str(condition_dir),
        "eval_state": eval_state,
        "n_subjects": int(maps.shape[0]),
        "alpha": alpha,
        "fdr_method": fdr_method,
        "test": "one-sample t across participants on Fisher-z r, one-sided (r>0)",
        "vertices_tested": tested,
        "vertices_significant": result.n_significant,
        "percent_significant": round(100.0 * result.n_significant / max(tested, 1), 1),
        "mean_r_over_significant": round(float(np.nanmean(display)), 4),
        "max_r": round(float(np.nanmax(display)), 4) if result.n_significant else None,
        "colorbar_vmax": round(float(vmax), 4),
    }
    # --- Panel B: gain over the turn-taking floor ---------------------------
    if floor_dir is not None:
        floor_maps = np.load(floor_dir / "subject_vertex_maps.npz", allow_pickle=False)[f"corr__{eval_state}"]
        gain = gain_over_floor(maps, floor_maps, cortex=cortex, alpha=alpha, fdr_method=fdr_method)
        gain_disp = _mask_nonsignificant(gain.mean_value, gain.significant)
        limit = _robust_abs_limit(gain_disp)
        _surface_grid(
            [("", gain_disp)],
            output_base=output_dir / "gain_over_floor_map",
            cmap="seismic",
            vmin=-limit,
            vmax=limit,
            symmetric=True,
            colorbar_label=r"multimodal $-$ speaker-state only (Fisher $z$, FDR $q<0.05$)",
            cbar_orientation="horizontal",
        )
        tested_g = int(gain.tested.sum())
        sig = gain.significant & gain.tested
        summary["gain_over_floor"] = {
            "floor_dir": str(floor_dir),
            "test": "paired one-sample t across participants on Fisher-z difference, two-sided",
            "vertices_tested": tested_g,
            "vertices_significant": int(sig.sum()),
            "percent_significant": round(100.0 * int(sig.sum()) / max(tested_g, 1), 2),
            "percent_full_beats_floor": round(100.0 * int((sig & (gain.mean_value > 0)).sum()) / max(tested_g, 1), 2),
            "percent_floor_beats_full": round(100.0 * int((sig & (gain.mean_value < 0)).sum()) / max(tested_g, 1), 2),
        }
        if network_labels is not None:
            by_net = [
                (round(float(np.nanmean(gain.mean_value[(network_ids == i + 1) & cortex])), 4), network_labels[i])
                for i in range(len(network_labels))
            ]
            summary["gain_over_floor"]["by_network"] = [
                {"network": lbl, "mean_delta_z": val} for val, lbl in sorted(by_net, reverse=True)
            ]

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "encoding_map_stats.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Whole-brain encoding accuracy figure.")
    parser.add_argument("--condition-dir", type=Path, default=Path("outputs/tribe_finetune/dual_audio_tribe_init"))
    parser.add_argument("--floor-dir", type=Path, default=Path("outputs/tribe_finetune/speaker_state_only"),
                        help="Turn-taking floor condition; adds the gain-over-floor panel. Pass 'none' to skip.")
    parser.add_argument("--config", type=Path, default=Path("configs/paper.yaml"))
    parser.add_argument("--output-dir", type=Path, default=None, help="Defaults to <condition-dir>/figure.")
    parser.add_argument("--eval-state", default="all", help="Which evaluation state's map to plot.")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--fdr-method", choices=["bh", "by"], default="bh")
    parser.add_argument("--enc-vmax", type=float, default=None, help="Fixed colorbar max (default: 99th pct of significant vertices).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output_dir = args.output_dir or args.condition_dir / "figure"
    floor_dir = None if str(args.floor_dir).lower() == "none" else args.floor_dir
    summary = make_figure(
        args.condition_dir,
        config,
        output_dir,
        floor_dir=floor_dir,
        eval_state=args.eval_state,
        alpha=args.alpha,
        fdr_method=args.fdr_method,
        enc_vmax=args.enc_vmax,
    )
    print(f"figure -> {output_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
