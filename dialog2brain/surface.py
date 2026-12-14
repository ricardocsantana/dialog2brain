"""Rendering cortical maps on the fsaverage5 inflated surface.

Vertex vectors in this repository are always length 20,484 = the two fsaverage5
hemispheres concatenated, left first. ``_hemi_values`` is the one place that
convention is turned back into per-hemisphere arrays.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib import cm
from matplotlib.colors import ListedColormap, Normalize
import matplotlib.pyplot as plt


def _hemi_values(values: np.ndarray, hemi: str) -> np.ndarray:
    midpoint = values.shape[0] // 2
    return values[:midpoint] if hemi == "left" else values[midpoint:]


def _robust_abs_limit(values: np.ndarray, percentile: float = 99.0) -> float:
    """Symmetric colour limit that ignores a handful of extreme vertices."""
    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size == 0:
        return 1.0
    limit = float(np.nanpercentile(np.abs(finite), percentile))
    if not np.isfinite(limit) or limit <= 0:
        limit = float(np.nanmax(np.abs(finite)))
    return limit if np.isfinite(limit) and limit > 0 else 1.0


def _surface_grid(
    rows: list[tuple[str, np.ndarray]],
    *,
    output_base: Path,
    cmap: str | ListedColormap,
    vmin: float | None,
    vmax: float | None,
    symmetric: bool,
    threshold: float | None = None,
    colorbar_label: str | None = None,
    cbar_orientation: str = "vertical",
) -> None:
    """One row per map, four standard views per row, saved as PNG + PDF."""
    from nilearn.datasets import load_fsaverage
    from nilearn.plotting import plot_surf_stat_map

    fsaverage = load_fsaverage(mesh="fsaverage5")
    views = [("left", "lateral"), ("left", "medial"), ("right", "lateral"), ("right", "medial")]
    fig, axes = plt.subplots(
        len(rows),
        len(views),
        figsize=(10.0, 2.45 * len(rows)),
        subplot_kw={"projection": "3d"},
        gridspec_kw={"wspace": -0.08, "hspace": -0.18},
    )
    if len(rows) == 1:
        axes = np.asarray([axes])

    for row_index, (label, values) in enumerate(rows):
        for col_index, (hemi, view) in enumerate(views):
            ax = axes[row_index, col_index]
            plot_surf_stat_map(
                fsaverage.inflated.parts[hemi],
                stat_map=_hemi_values(values, hemi),
                hemi=hemi,
                view=view,
                axes=ax,
                figure=fig,
                cmap=cmap,
                colorbar=False,
                vmin=vmin,
                vmax=vmax,
                symmetric_cbar=symmetric,
                threshold=threshold,
                bg_on_data=True,
            )
            ax.set_title("" if row_index else f"{hemi[0].upper()} {view}", fontsize=9, pad=0)
            if col_index == 0:
                ax.text2D(-0.10, 0.50, label, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=10)

    # A vertical colourbar label is rotated 90 deg, so a long label needs more
    # room than a short-but-wide brain row is tall, and gets clipped.
    # cbar_orientation="horizontal" puts the bar under the brains, where the
    # label has the full figure width. tight_layout is skipped in that case: it
    # cannot lay out 3D axes (it warns) and re-squeezes the reserved space.
    horizontal = cbar_orientation == "horizontal"
    if colorbar_label is not None:
        mappable = cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
        mappable.set_array([])
        if horizontal:
            fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.16)
            cax = fig.add_axes([0.33, 0.10, 0.34, 0.035])
            cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
        else:
            cbar = fig.colorbar(mappable, ax=axes.ravel().tolist(), shrink=0.72, pad=0.01)
        cbar.set_label(colorbar_label)
    if not horizontal:
        fig.tight_layout(pad=0.25)
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
