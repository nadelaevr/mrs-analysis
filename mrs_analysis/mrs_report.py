"""High-DPI PNG plots, protocol text, and self-contained interactive HTML report (English by default, optional Russian)."""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from .i18n import kind_label, role_text, tr
from .mrs_fit import LactateAnalysis, SpectrumFitResult, VoxelComparison
from .mrs_localize import AnatomyVolume
from .mrs_parser import CSIGrid, VoxelGroup, fit_key

VOXEL_COLORS = ["#f97316", "#38bdf8", "#22c55e", "#a855f7", "#f43f5e", "#eab308"]

PEAK_LABELS_DISPLAY = [
    ("mI", 3.56, "#c084fc"),
    ("Cho", 3.22, "#fb7185"),
    ("Cr", 3.03, "#38bdf8"),
    ("Glx", 2.35, "#fbbf24"),
    ("NAA", 2.02, "#4ade80"),
    ("Lac", 1.33, "#f43f5e"),
    ("Lip", 0.90, "#94a3b8"),
]


def _fmt(val: float | None, digits: int = 2, suffix: str = "") -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{val:.{digits}f}{suffix}"


def _fmt_delta(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.0f}%"


def _voxel_canon_bounds(
    anatomy: AnatomyVolume,
    canon_labels: np.ndarray,
    voxel_id: int,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None:
    coords = np.argwhere(canon_labels == voxel_id)
    if len(coords) == 0:
        return None
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    return (int(lo[0]), int(hi[0])), (int(lo[1]), int(hi[1])), (int(lo[2]), int(hi[2]))


def _render_plane_slice(
    ax: plt.Axes,
    anatomy: AnatomyVolume,
    canon_labels: np.ndarray,
    groups: list[VoxelGroup],
    plane: str,  # "AX", "COR", "SAG"
    focus_voxel_id: int,
    roles: dict[int, str],
) -> None:
    vol = anatomy.canon_data
    nx, ny, nz = vol.shape
    vx, vy, vz = anatomy.canon_voxel_sizes

    bounds_map: dict[int, tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = {}
    for g in groups:
        b = _voxel_canon_bounds(anatomy, canon_labels, g.voxel_id)
        if b is not None:
            bounds_map[g.voxel_id] = b

    if focus_voxel_id in bounds_map:
        bx, by, bz = bounds_map[focus_voxel_id]
        cx, cy, cz = (bx[0] + bx[1]) // 2, (by[0] + by[1]) // 2, (bz[0] + bz[1]) // 2
    else:
        cx, cy, cz = nx // 2, ny // 2, nz // 2

    nz_vals = vol[vol > np.percentile(vol, 30)]
    vmin = float(np.percentile(nz_vals, 2)) if len(nz_vals) else float(vol.min())
    vmax = float(np.percentile(nz_vals, 99.2)) if len(nz_vals) else float(vol.max())

    if plane == "AX":
        img = vol[:, :, cz].T[:, ::-1]
        aspect = vy / max(vx, 1e-3)
        orient = ("R", "L", "A", "P")
        title = f"AX (z={cz})"
    elif plane == "COR":
        img = vol[:, cy, :].T[:, ::-1]
        aspect = vz / max(vx, 1e-3)
        orient = ("R", "L", "S", "I")
        title = f"COR (y={cy})"
    else:
        img = vol[cx, :, :].T[:, ::-1]
        aspect = vz / max(vy, 1e-3)
        orient = ("A", "P", "S", "I")
        title = f"SAG (x={cx}, V{focus_voxel_id})"

    ax.imshow(img, cmap="gray", origin="lower", vmin=vmin, vmax=vmax, aspect=aspect, interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(1.0)

    h_img, w_img = img.shape
    ax.text(0.03, 0.50, orient[0], transform=ax.transAxes, color="#94a3b8", fontsize=8, fontweight="bold", va="center")
    ax.text(0.97, 0.50, orient[1], transform=ax.transAxes, color="#94a3b8", fontsize=8, fontweight="bold", va="center", ha="right")
    ax.text(0.50, 0.96, orient[2], transform=ax.transAxes, color="#94a3b8", fontsize=8, fontweight="bold", ha="center", va="top")
    ax.text(0.50, 0.03, orient[3], transform=ax.transAxes, color="#94a3b8", fontsize=8, fontweight="bold", ha="center", va="bottom")
    ax.text(0.03, 0.03, title, transform=ax.transAxes, color="#e2e8f0", fontsize=8.0, fontweight="bold", va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", edgecolor="none", alpha=0.75))

    for g in groups:
        if g.voxel_id not in bounds_map:
            continue
        bx, by, bz = bounds_map[g.voxel_id]
        color = VOXEL_COLORS[(g.voxel_id - 1) % len(VOXEL_COLORS)]
        if plane == "AX":
            if not (bz[0] - 12 <= cz <= bz[1] + 12):
                continue
            in_plane = bz[0] <= cz <= bz[1]
            x0, x1 = (nx - 1 - bx[1]), (nx - 1 - bx[0])
            y0, y1 = by[0], by[1]
        elif plane == "COR":
            if not (by[0] - 14 <= cy <= by[1] + 14):
                continue
            in_plane = by[0] <= cy <= by[1]
            x0, x1 = (nx - 1 - bx[1]), (nx - 1 - bx[0])
            y0, y1 = bz[0], bz[1]
        else:
            if not (bx[0] <= cx <= bx[1]):
                continue
            in_plane = True
            x0, x1 = (ny - 1 - by[1]), (ny - 1 - by[0])
            y0, y1 = bz[0], bz[1]

        rect = mpatches.Rectangle(
            (x0, y0), max(1, x1 - x0), max(1, y1 - y0),
            linewidth=2.0 if in_plane else 1.2,
            linestyle="-" if in_plane else "--",
            edgecolor=color, facecolor=color,
            alpha=0.22 if in_plane else 0.08,
        )
        ax.add_patch(rect)
        rect_edge = mpatches.Rectangle(
            (x0, y0), max(1, x1 - x0), max(1, y1 - y0),
            linewidth=2.0 if in_plane else 1.2,
            linestyle="-" if in_plane else "--",
            edgecolor=color, facecolor="none",
        )
        ax.add_patch(rect_edge)
        ax.text(
            x0 + 0.5 * (x1 - x0), min(h_img - 4, y1 + 4), g.label,
            color=color, fontsize=8.5, fontweight="bold", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#0b0f17", edgecolor=color, linewidth=0.8, alpha=0.85),
        )


def _plot_single_spectrum(
    ax: plt.Axes,
    fit: SpectrumFitResult,
    voxel_label: str,
    color: str,
    role_label: str = "",
    lang: str = "en",
) -> None:
    ppm = fit.ppm_cal
    win = (ppm >= 0.25) & (ppm <= 4.20)
    x = ppm[win]
    y_corr = fit.signal_corr[win] / max(fit.cr_scale, 1e-6)
    y_fit = fit.fit_curve[win] / max(fit.cr_scale, 1e-6)

    ax.set_facecolor("#0f172a")
    ax.axhline(0.0, color="#334155", linewidth=0.8, linestyle="--")
    ax.plot(x, y_corr, color="#e2e8f0", linewidth=1.15, alpha=0.88, label=tr("plot_spectrum", lang))
    ax.plot(x, y_fit, color=color, linewidth=1.65, alpha=0.95, label=tr("plot_fit", lang))
    ax.fill_between(x, 0.0, y_fit, color=color, alpha=0.10)

    ymax = max(float(np.max(y_corr)), float(np.max(y_fit)), 1.5)
    ymin = min(float(np.min(y_corr)), -0.35)
    y_span = ymax - ymin

    placed: list[tuple[float, float]] = []
    for name, ref_ppm, p_col in PEAK_LABELS_DISPLAY:
        if name in ("Glx", "mI") and fit.raw.te_ms > 60.0:
            continue
        near = (x >= ref_ppm - 0.10) & (x <= ref_ppm + 0.10)
        if not np.any(near):
            continue
        if name == "Lac" and fit.lac_inverted:
            idx_p = int(np.argmin(y_corr[near]))
            px_val = float(x[near][idx_p])
            py_val = float(y_corr[near][idx_p])
            ax.annotate(
                "Lac↓", xy=(px_val, py_val), xytext=(px_val, py_val - 0.18 * y_span),
                color=p_col, fontsize=7.8, fontweight="bold", ha="center", va="top",
                arrowprops=dict(arrowstyle="-", color=p_col, lw=0.7, alpha=0.75),
            )
            continue

        idx_p = int(np.argmax(y_corr[near]))
        px_val = float(x[near][idx_p])
        py_val = float(y_corr[near][idx_p])
        if py_val < 0.12 * ymax and name not in ("NAA", "Cr", "Cho"):
            continue
        ty = py_val + 0.11 * y_span
        for ox, oy in placed:
            if abs(px_val - ox) < 0.30 and abs(ty - oy) < 0.14 * y_span:
                ty = max(ty, oy + 0.15 * y_span)
        placed.append((px_val, ty))
        ax.annotate(
            name, xy=(px_val, py_val), xytext=(px_val, ty),
            color=p_col, fontsize=7.8, fontweight="bold", ha="center", va="bottom",
            arrowprops=dict(arrowstyle="-", color=p_col, lw=0.65, alpha=0.65),
        )

    ax.set_xlim(4.20, 0.25)
    top_lim = max(ymax * 1.42, max((oy for _, oy in placed), default=ymax) + 0.18 * y_span)
    ax.set_ylim(ymin - 0.12 * y_span, top_lim)
    ax.grid(True, color="#1e293b", linewidth=0.6, linestyle=":")
    ax.tick_params(colors="#94a3b8", labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")

    hem = fit.raw.geometry.hemisphere_short if fit.raw.geometry else "?"
    title_str = f"{voxel_label} ({hem}) · #{fit.raw.series_number} · TE {fit.raw.te_ms:.0f} {tr('plot_ms', lang)}"
    if role_label:
        title_str += f" · {role_label}"
    ax.set_title(title_str, color="#f8fafc", fontsize=9.5, fontweight="bold", loc="left", pad=5)

    badge_lines = [
        f"NAA/Cr {fit.ratios['NAA/Cr']:.2f}  Cho/Cr {fit.ratios['Cho/Cr']:.2f}",
        f"Cho/NAA {fit.ratios['Cho/NAA']:.2f}" + (f"  mI/Cr {fit.ratios['mI/Cr']:.2f}" if fit.ratios.get("mI/Cr") is not None else ""),
        f"SNR {fit.snr_naa:.0f}  R² {fit.r2_fit:.2f}" + (f"  FWHM {fit.raw.prescan.fwhm_hz:.0f} {tr('plot_hz', lang)}" if fit.raw.prescan.fwhm_hz else ""),
    ]
    ax.text(
        0.985, 0.96, "\n".join(badge_lines),
        transform=ax.transAxes, color="#cbd5e1", fontsize=7.3, family="monospace",
        ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#0b0f17", edgecolor="#334155", alpha=0.88),
    )


def generate_overview_png(
    out_path: Path,
    groups: list[VoxelGroup],
    fits_by_series: dict[str, SpectrumFitResult],
    roles: dict[int, str],
    anatomy: AnatomyVolume | None,
    canon_labels: np.ndarray | None,
    anonymize: bool = False,
    lang: str = "en",
) -> Path:
    all_items: list[tuple[VoxelGroup, SpectrumFitResult]] = []
    for g in groups:
        for sp in g.spectra:
            fr = fits_by_series.get(fit_key(sp))
            if fr is not None:
                all_items.append((g, fr))

    n_spec = max(1, len(all_items))
    has_anat = anatomy is not None and anatomy.has_pixels and canon_labels is not None

    fig = plt.figure(figsize=(16.5 if has_anat else 11.5, max(8.5, 2.55 * n_spec)), dpi=150)
    fig.patch.set_facecolor("#0b0f17")

    first_raw = all_items[0][1].raw if all_items else None
    kinds = [fr.raw.modality_kind for _g, fr in all_items]
    header = tr("plot_header", lang, kind=kind_label(kinds, lang))
    if first_raw:
        mhz = first_raw.imaging_freq_mhz
        field = " (3T)" if mhz > 100 else (" (1.5T)" if 50 < mhz < 80 else "")
        header += f" · {mhz:.1f} {tr('plot_mhz', lang)}{field}"
        if not anonymize and first_raw.patient_id:
            header += f" · ID: {first_raw.patient_id}"
        if first_raw.study_date:
            header += f" · {first_raw.study_date}"
    fig.suptitle(header, color="#f8fafc", fontsize=13.5, fontweight="bold", x=0.02, y=0.985, ha="left")

    if has_anat:
        outer = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.85], left=0.03, right=0.98, top=0.935, bottom=0.055, wspace=0.14)
        left_gs = outer[0].subgridspec(3, 1, hspace=0.12)
        focus_vid = next((vid for vid, r in roles.items() if r == "lesion"), groups[0].voxel_id if groups else 1)
        for i, pl in enumerate(("AX", "COR", "SAG")):
            ax_l = fig.add_subplot(left_gs[i, 0])
            _render_plane_slice(ax_l, anatomy, canon_labels, groups, pl, focus_vid, roles)
        right_gs = outer[1].subgridspec(n_spec, 1, hspace=0.40)
    else:
        right_gs = fig.add_gridspec(n_spec, 1, left=0.06, right=0.97, top=0.92, bottom=0.06, hspace=0.40)

    for i, (g, fr) in enumerate(all_items):
        ax_r = fig.add_subplot(right_gs[i, 0])
        col = VOXEL_COLORS[(g.voxel_id - 1) % len(VOXEL_COLORS)]
        code = roles.get(g.voxel_id, "")
        short_role = tr("role_short_lesion", lang) if code == "lesion" else (tr("role_short_reference", lang) if code == "reference" else "")
        _plot_single_spectrum(ax_r, fr, g.label, col, short_role, lang=lang)
        ax_r.set_ylabel(tr("plot_ylabel", lang), color="#94a3b8", fontsize=8)
        if i == n_spec - 1:
            ax_r.set_xlabel(tr("plot_xlabel", lang), color="#cbd5e1", fontsize=9, fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), facecolor=fig.get_facecolor(), dpi=150)
    plt.close(fig)
    return out_path


def generate_comparison_png(
    out_path: Path,
    groups: list[VoxelGroup],
    fits_by_series: dict[str, SpectrumFitResult],
    roles: dict[int, str],
    comparisons: list[VoxelComparison],
    lang: str = "en",
) -> Path | None:
    if len(groups) < 2 or not comparisons:
        return None

    lesion_id = comparisons[0].lesion_voxel_id
    normal_id = comparisons[0].normal_voxel_id
    g_l = next(g for g in groups if g.voxel_id == lesion_id)
    g_n = next(g for g in groups if g.voxel_id == normal_id)
    col_l = VOXEL_COLORS[(lesion_id - 1) % len(VOXEL_COLORS)]
    col_n = VOXEL_COLORS[(normal_id - 1) % len(VOXEL_COLORS)]

    n_te = len(comparisons)
    fig = plt.figure(figsize=(15.5, 4.1 * n_te + 3.8), dpi=150)
    fig.patch.set_facecolor("#0b0f17")
    fig.suptitle(
        tr("cmp_title", lang, a=g_l.label, b=g_n.label),
        color="#f8fafc", fontsize=13, fontweight="bold", x=0.025, y=0.985, ha="left",
    )

    gs = fig.add_gridspec(
        n_te + 1, 2, height_ratios=[1.15] * n_te + [1.0],
        left=0.055, right=0.975, top=0.92, bottom=0.07, hspace=0.38, wspace=0.16,
    )

    for row_i, comp in enumerate(comparisons):
        sp_l = min(g_l.spectra, key=lambda s: abs(s.te_ms - comp.te_ms))
        sp_n = min(g_n.spectra, key=lambda s: abs(s.te_ms - comp.te_ms))
        fr_l = fits_by_series[fit_key(sp_l)]
        fr_n = fits_by_series[fit_key(sp_n)]

        for col_i, mode in enumerate(("cr", "water")):
            ax = fig.add_subplot(gs[row_i, col_i])
            ax.set_facecolor("#0f172a")
            ax.axhline(0.0, color="#334155", linewidth=0.8, linestyle="--")

            for fr, g, col, tag in ((fr_l, g_l, col_l, tr("role_short_lesion", lang)), (fr_n, g_n, col_n, tr("role_short_reference", lang))):
                win = (fr.ppm_cal >= 0.3) & (fr.ppm_cal <= 4.15)
                x = fr.ppm_cal[win]
                if mode == "cr":
                    y = fr.signal_corr[win] / max(fr.cr_scale, 1e-6)
                else:
                    scale = fr.water_scale if fr.water_scale is not None else (1.0 / max(fr.cr_scale, 1e-6))
                    y = fr.signal_corr[win] * scale
                ax.plot(x, y, color=col, linewidth=1.6, label=f"{g.label} ({tag})", alpha=0.92)
                ax.fill_between(x, 0.0, y, color=col, alpha=0.09)

            for pname, pppm in (("mI", 3.56), ("Cho", 3.22), ("Cr", 3.03), ("NAA", 2.02), ("Lac", 1.33)):
                if pname == "mI" and comp.te_ms > 60:
                    continue
                ax.axvline(pppm, color="#475569", linewidth=0.6, linestyle=":", alpha=0.6)
                ax.text(pppm, 0.96, pname, transform=ax.get_xaxis_transform(), color="#94a3b8", fontsize=7.5, ha="center", va="top")

            y0_lo, y0_hi = ax.get_ylim()
            ax.set_ylim(y0_lo, y0_hi * 1.16)
            ax.set_xlim(4.15, 0.30)
            ax.grid(True, color="#1e293b", linewidth=0.5, linestyle=":")
            ax.tick_params(colors="#94a3b8", labelsize=8)
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")
            mode_title = tr("cmp_mode_cr", lang) if mode == "cr" else tr("cmp_mode_water", lang)
            ax.set_title(f"TE {comp.te_ms:.0f} {tr('plot_ms', lang)} · {mode_title}", color="#f8fafc", fontsize=9.5, fontweight="bold", loc="left")
            ax.legend(loc="upper right", facecolor="#0b0f17", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
            if row_i == n_te - 1:
                ax.set_xlabel("ppm", color="#94a3b8", fontsize=8.5)

    comp0 = comparisons[0]
    sp_l0 = min(g_l.spectra, key=lambda s: abs(s.te_ms - comp0.te_ms))
    sp_n0 = min(g_n.spectra, key=lambda s: abs(s.te_ms - comp0.te_ms))
    fr_l0 = fits_by_series[fit_key(sp_l0)]
    fr_n0 = fits_by_series[fit_key(sp_n0)]

    ax_b1 = fig.add_subplot(gs[n_te, 0])
    ax_b1.set_facecolor("#0f172a")
    r_keys = [k for k in ("NAA/Cr", "Cho/Cr", "Cho/NAA", "mI/Cr") if fr_l0.ratios.get(k) is not None]
    x_pos = np.arange(len(r_keys))
    w_bar = 0.34
    vals_l = [fr_l0.ratios[k] or 0.0 for k in r_keys]
    vals_n = [fr_n0.ratios[k] or 0.0 for k in r_keys]
    ax_b1.bar(x_pos - w_bar / 2, vals_l, w_bar, color=col_l, label=f"{g_l.label} ({tr('role_short_lesion', lang)})", alpha=0.9)
    ax_b1.bar(x_pos + w_bar / 2, vals_n, w_bar, color=col_n, label=f"{g_n.label} ({tr('role_short_reference', lang)})", alpha=0.9)
    ymax_b1 = max(vals_l + vals_n + [1.0]) * 1.30
    ax_b1.set_ylim(0, ymax_b1)
    for i, k in enumerate(r_keys):
        d_pct = comp0.ratio_deltas_pct.get(k)
        top_y = max(vals_l[i], vals_n[i])
        ax_b1.text(i, top_y + ymax_b1 * 0.03, _fmt_delta(d_pct), color="#fde047", fontsize=8.5, fontweight="bold", ha="center")
    ax_b1.set_xticks(x_pos)
    ax_b1.set_xticklabels(r_keys, color="#e2e8f0", fontsize=9, fontweight="bold")
    ax_b1.tick_params(axis="y", colors="#94a3b8", labelsize=8)
    ax_b1.grid(True, axis="y", color="#1e293b", linewidth=0.6, linestyle=":")
    for sp in ax_b1.spines.values():
        sp.set_edgecolor("#334155")
    ax_b1.set_title(tr("cmp_ratios_title", lang, te=f"{comp0.te_ms:.0f}"), color="#f8fafc", fontsize=9.5, fontweight="bold", loc="left")
    ax_b1.legend(loc="upper right", facecolor="#0b0f17", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    ax_b2 = fig.add_subplot(gs[n_te, 1])
    ax_b2.set_facecolor("#0f172a")
    w_keys = [k for k in ("NAA/H2O", "Cr/H2O", "Cho/H2O", "mI/H2O") if fr_l0.water_conc.get(k) is not None]
    if w_keys:
        xw = np.arange(len(w_keys))
        wl = [fr_l0.water_conc[k] or 0.0 for k in w_keys]
        wn = [fr_n0.water_conc[k] or 0.0 for k in w_keys]
        ax_b2.bar(xw - w_bar / 2, wl, w_bar, color=col_l, label=f"{g_l.label} ({tr('role_short_lesion', lang)})", alpha=0.9)
        ax_b2.bar(xw + w_bar / 2, wn, w_bar, color=col_n, label=f"{g_n.label} ({tr('role_short_reference', lang)})", alpha=0.9)
        ymax_b2 = max(wl + wn + [1.0]) * 1.30
        ax_b2.set_ylim(0, ymax_b2)
        for i, k in enumerate(w_keys):
            d_pct = comp0.water_deltas_pct.get(k)
            top_y = max(wl[i], wn[i])
            ax_b2.text(i, top_y + ymax_b2 * 0.03, _fmt_delta(d_pct), color="#fde047", fontsize=8.5, fontweight="bold", ha="center")
        ax_b2.set_xticks(xw)
        ax_b2.set_xticklabels(w_keys, color="#e2e8f0", fontsize=9, fontweight="bold")
        h2o_note = f" (H2O Δ: {_fmt_delta(comp0.h2o_delta_pct)})" if comp0.h2o_delta_pct is not None else ""
        ax_b2.set_title(tr("cmp_water_title", lang, te=f"{comp0.te_ms:.0f}", note=h2o_note), color="#f8fafc", fontsize=9.5, fontweight="bold", loc="left")
        ax_b2.legend(loc="upper right", facecolor="#0b0f17", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
    else:
        ax_b2.text(0.5, 0.5, tr("cmp_no_water", lang), color="#94a3b8", ha="center", va="center", transform=ax_b2.transAxes)
    ax_b2.tick_params(axis="y", colors="#94a3b8", labelsize=8)
    ax_b2.grid(True, axis="y", color="#1e293b", linewidth=0.6, linestyle=":")
    for sp in ax_b2.spines.values():
        sp.set_edgecolor("#334155")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), facecolor=fig.get_facecolor(), dpi=150)
    plt.close(fig)
    return out_path


def _render_voxel_loc_b64(
    anatomy: AnatomyVolume,
    canon_labels: np.ndarray,
    groups: list[VoxelGroup],
    focus_vid: int,
    roles: dict[int, str],
) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.1), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    for ax, pl in zip(axes, ("AX", "COR", "SAG")):
        _render_plane_slice(ax, anatomy, canon_labels, groups, pl, focus_vid, roles)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.02, wspace=0.04)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), dpi=130)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_protocol_text(
    groups: list[VoxelGroup],
    fits_by_series: dict[str, SpectrumFitResult],
    roles: dict[int, str],
    comparisons: list[VoxelComparison],
    lactate_map: dict[int, LactateAnalysis] | None = None,
    clinical_flags: list[dict[str, str]] | None = None,
    lang: str = "en",
) -> str:
    """Build the ready-to-paste radiology protocol text in the requested language."""
    kinds = [sp.modality_kind for g in groups for sp in g.spectra]
    lines = [tr("proto_header", lang, kind=kind_label(kinds, lang))]
    ms = tr("plot_ms", lang)
    for g in groups:
        role = role_text(roles.get(g.voxel_id, ""), lang)
        loc = ""
        if g.geometry:
            c = g.geometry.center_lps
            s = g.geometry.size_mm
            loc = tr(
                "proto_loc", lang,
                hem=g.geometry.hemisphere_label(lang), x=c[0], y=c[1], z=c[2],
                vol=g.geometry.volume_cm3, sx=s[0], sy=s[1], sz=s[2],
            )
        lines.append(tr("proto_voxel", lang, label=g.label, role=role, loc=loc))
        for sp in g.spectra:
            fr = fits_by_series.get(fit_key(sp))
            if fr is None:
                continue
            r = fr.ratios
            te_prefix = tr("proto_te", lang, te=f"{sp.te_ms:.0f}", series=sp.series_number)
            parts = [
                f"NAA/Cr = {_fmt(r['NAA/Cr'])}",
                f"Cho/Cr = {_fmt(r['Cho/Cr'])}",
                f"Cho/NAA = {_fmt(r['Cho/NAA'])}",
            ]
            if r.get("mI/Cr") is not None:
                parts.append(f"mI/Cr = {_fmt(r['mI/Cr'])}")
            if fr.lac_inverted:
                parts.append(tr("proto_lac_inv", lang))
            if fr.water_conc.get("NAA/H2O") is not None:
                parts.append(tr(
                    "proto_water", lang,
                    naa=_fmt(fr.water_conc["NAA/H2O"], 1),
                    cr=_fmt(fr.water_conc["Cr/H2O"], 1),
                    cho=_fmt(fr.water_conc["Cho/H2O"], 1),
                ))
            qc = tr("proto_quality", lang, grade=fr.quality_grade.lower(), snr=fr.snr_naa)
            if sp.prescan.fwhm_hz:
                qc += tr("proto_fwhm", lang, v=sp.prescan.fwhm_hz)
            if sp.prescan.water_supp_pct:
                qc += tr("proto_ws", lang, v=sp.prescan.water_supp_pct)
            qc += ")"
            lines.append("    " + te_prefix + ", ".join(parts) + f"; {qc}.")

    if lactate_map:
        lac_lines = []
        for g in groups:
            la = lactate_map.get(g.voxel_id)
            if la:
                lac_lines.append(f"  {g.label}: {la.status} - {la.explanation}")
        if lac_lines:
            lines.append(tr("proto_lac_header", lang))
            lines.extend(lac_lines)

    if comparisons:
        lines.append(tr("proto_cmp_header", lang))
        for c in comparisons:
            bits = []
            for k in ("NAA/Cr", "Cho/Cr", "Cho/NAA", "mI/Cr"):
                d = c.ratio_deltas_pct.get(k)
                if d is not None:
                    bits.append(f"{k} {_fmt_delta(d)}")
            if c.h2o_delta_pct is not None:
                bits.append(tr("proto_h2o_signal", lang, d=_fmt_delta(c.h2o_delta_pct)))
            lines.append(f"  TE {c.te_ms:.0f} {ms} ({c.lesion_label} vs {c.normal_label}): " + ", ".join(bits) + ".")

        c0 = comparisons[0]
        cho_naa_d = c0.ratio_deltas_pct.get("Cho/NAA") or 0.0
        naa_cr_d = c0.ratio_deltas_pct.get("NAA/Cr") or 0.0
        if cho_naa_d > 35.0 and naa_cr_d < -20.0:
            lines.append(tr("proto_conclusion", lang, lesion=c0.lesion_label, ref=c0.normal_label))
    if clinical_flags:
        for w in clinical_flags:
            if "Cr/H2O" in w.get("title", ""):
                lines.append(tr("proto_water_note", lang) + w.get("text", ""))
    lines.append("")
    lines.append(tr("proto_disclaimer", lang))
    return "\n".join(lines)


# Backwards-compatible alias (older callers).
build_russian_protocol_text = build_protocol_text
def generate_html_report(
    out_path: Path,
    groups: list[VoxelGroup],
    fits_by_series: dict[str, SpectrumFitResult],
    roles: dict[int, str],
    comparisons: list[VoxelComparison],
    anatomy: AnatomyVolume | None,
    canon_labels: np.ndarray | None,
    csi_grids: list[CSIGrid],
    protocol_text: str,
    anonymize: bool = False,
    lang: str = "en",
) -> Path:
    lang = "ru" if str(lang).lower().startswith("ru") else "en"
    ru = lang == "ru"

    def h(en: str, ru_text: str) -> str:
        return ru_text if ru else en

    ms = tr("plot_ms", lang)
    js_spectra: list[dict[str, Any]] = []
    for g in groups:
        col = VOXEL_COLORS[(g.voxel_id - 1) % len(VOXEL_COLORS)]
        for sp in g.spectra:
            fr = fits_by_series.get(fit_key(sp))
            if fr is None:
                continue
            win = (fr.ppm_cal >= 0.20) & (fr.ppm_cal <= 4.25)
            js_spectra.append(
                {
                    "id": f"v{g.voxel_id}_te{int(round(sp.te_ms))}_s{sp.series_number}",
                    "voxel_id": g.voxel_id,
                    "voxel_label": g.label,
                    "role": role_text(roles.get(g.voxel_id, ""), lang),
                    "color": col,
                    "series_number": sp.series_number,
                    "te_ms": round(sp.te_ms, 1),
                    "cr_scale": float(fr.cr_scale),
                    "water_scale": float(fr.water_scale) if fr.water_scale is not None else None,
                    "ppm": [round(float(v), 4) for v in fr.ppm_cal[win]],
                    "corr": [round(float(v), 4) for v in fr.signal_corr[win]],
                    "raw": [round(float(v), 4) for v in fr.signal_raw[win]],
                    "baseline": [round(float(v), 4) for v in fr.baseline[win]],
                    "fit": [round(float(v), 4) for v in fr.fit_curve[win]],
                    "residual": [round(float(v), 4) for v in fr.residual[win]],
                    "peaks": {
                        name: [round(float(v), 4) for v in pk.curve[win]]
                        for name, pk in fr.peaks.items()
                        if abs(pk.amplitude) > 1e-3
                    },
                    "ratios": {k: (round(v, 3) if v is not None else None) for k, v in fr.ratios.items()},
                    "water_conc": {k: (round(v, 2) if v is not None else None) for k, v in fr.water_conc.items()},
                    "snr": round(fr.snr_naa, 1),
                    "r2": round(fr.r2_fit, 3),
                    "fwhm_hz": sp.prescan.fwhm_hz,
                    "water_supp": sp.prescan.water_supp_pct,
                    "quality": fr.quality_grade,
                    "quality_color": fr.quality_color,
                    "lac_inverted": fr.lac_inverted,
                }
            )

    loc_cards_html = ""
    if anatomy is not None and anatomy.has_pixels and canon_labels is not None:
        cards = []
        for g in groups:
            b64 = _render_voxel_loc_b64(anatomy, canon_labels, groups, g.voxel_id, roles)
            col = VOXEL_COLORS[(g.voxel_id - 1) % len(VOXEL_COLORS)]
            geom_txt = ""
            if g.geometry:
                c = g.geometry.center_lps
                s = g.geometry.size_mm
                mm = h("mm", "мм")
                cc = h("cm3", "см³")
                geom_txt = f"{g.geometry.hemisphere_label(lang)} · LPS ({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f}) {mm} · {s[0]:.1f}×{s[1]:.1f}×{s[2]:.1f} {mm} ({g.geometry.volume_cm3:.1f} {cc})"
            cards.append(
                f'<div class="loc-card" style="border-left: 3px solid {col};">'
                f'<div class="loc-head"><span class="badge" style="background:{col};color:#0b0f17">{html.escape(g.label)}</span>'
                f'<strong>{html.escape(role_text(roles.get(g.voxel_id, ""), lang))}</strong>'
                f'<span class="muted">{html.escape(geom_txt)}</span></div>'
                f'<img src="data:image/png;base64,{b64}" alt="{h("Localization", "Локализация")} {html.escape(g.label)}" /></div>'
            )
        loc_cards_html = "".join(cards)

    table_rows = []
    for g in groups:
        col = VOXEL_COLORS[(g.voxel_id - 1) % len(VOXEL_COLORS)]
        for sp in g.spectra:
            fr = fits_by_series.get(fit_key(sp))
            if fr is None:
                continue
            ge = sp.ge_ref
            crlb_naa = _fmt(fr.peaks["NAA"].crlb_pct, 0, "%") if "NAA" in fr.peaks else "—"
            crlb_cho = _fmt(fr.peaks["Cho"].crlb_pct, 0, "%") if "Cho" in fr.peaks else "—"
            table_rows.append(
                f'<tr>'
                f'<td><span class="dot" style="background:{col}"></span><strong>{html.escape(g.label)}</strong> #{sp.series_number}</td>'
                f'<td>{sp.te_ms:.0f} {ms}</td>'
                f'<td><strong>{_fmt(fr.ratios["NAA/Cr"])}</strong> <span class="muted">({_fmt(ge.naa_cr)})</span></td>'
                f'<td><strong>{_fmt(fr.ratios["Cho/Cr"])}</strong> <span class="muted">({_fmt(ge.cho_cr)})</span></td>'
                f'<td><strong>{_fmt(fr.ratios["Cho/NAA"])}</strong></td>'
                f'<td>{_fmt(fr.ratios["mI/Cr"])} <span class="muted">({_fmt(ge.mi_cr)})</span></td>'
                f'<td>{_fmt(fr.water_conc["NAA/H2O"], 1)} / {_fmt(fr.water_conc["Cr/H2O"], 1)} / {_fmt(fr.water_conc["Cho/H2O"], 1)}</td>'
                f'<td>{_fmt(ge.h2o, 0)}</td>'
                f'<td>{_fmt(sp.prescan.fwhm_hz, 0, " " + tr("plot_hz", lang))} · {_fmt(sp.prescan.water_supp_pct, 0, "%")}</td>'
                f'<td>{fr.snr_naa:.0f} · R² {fr.r2_fit:.2f} · CRLB {crlb_naa}/{crlb_cho}</td>'
                f'<td><span class="qbadge" style="background:{fr.quality_color}22;color:{fr.quality_color};border:1px solid {fr.quality_color}66">{fr.quality_grade}</span></td>'
                f'</tr>'
            )

    comp_rows = []
    for c in comparisons:
        comp_rows.append(
            f'<tr>'
            f'<td>TE {c.te_ms:.0f} {ms} ({html.escape(c.lesion_label)} vs {html.escape(c.normal_label)})</td>'
            f'<td>{_fmt_delta(c.ratio_deltas_pct.get("NAA/Cr"))}</td>'
            f'<td>{_fmt_delta(c.ratio_deltas_pct.get("Cho/Cr"))}</td>'
            f'<td><strong>{_fmt_delta(c.ratio_deltas_pct.get("Cho/NAA"))}</strong></td>'
            f'<td>{_fmt_delta(c.ratio_deltas_pct.get("mI/Cr"))}</td>'
            f'<td>{_fmt_delta(c.water_deltas_pct.get("NAA/H2O"))}</td>'
            f'<td>{_fmt_delta(c.water_deltas_pct.get("Cr/H2O"))}</td>'
            f'<td>{_fmt_delta(c.water_deltas_pct.get("Cho/H2O"))}</td>'
            f'<td>{_fmt_delta(c.h2o_delta_pct)}</td>'
            f'</tr>'
        )

    comp_section = ""
    if comp_rows:
        comp_section = (
            f'<div class="card"><h2>{h("Voxel comparison (delta% Lesion vs Contralateral reference)", "Сравнение вокселей (Δ% Очаг vs Контралатеральная норма)")}</h2>'
            '<div class="tbl-wrap"><table><thead><tr>'
            f'<th>{h("Pair / TE", "Пара / TE")}</th><th>Δ NAA/Cr</th><th>Δ Cho/Cr</th><th>Δ Cho/NAA</th><th>Δ mI/Cr</th>'
            '<th>Δ NAA/H2O</th><th>Δ Cr/H2O</th><th>Δ Cho/H2O</th><th>Δ H2O</th>'
            '</tr></thead><tbody>' + "".join(comp_rows) + '</tbody></table></div></div>'
        )

    csi_json = "[]"
    csi_section = ""
    if csi_grids:
        csi_payload = []
        for grid in csi_grids:
            rows_g, cols_g, slc_g = grid.shape
            cells = []
            for v in grid.voxels:
                fr = fits_by_series.get(fit_key(v))
                if fr is None:
                    continue
                r_i, c_i, s_i = v.grid_index or (0, 0, 0)
                cells.append(
                    {
                        "r": r_i, "c": c_i, "s": s_i,
                        "Cho/NAA": fr.ratios.get("Cho/NAA"),
                        "Cho/Cr": fr.ratios.get("Cho/Cr"),
                        "NAA/Cr": fr.ratios.get("NAA/Cr"),
                        "Lac/Cr": fr.ratios.get("Lac/Cr"),
                    }
                )
            csi_payload.append({"desc": grid.series_description, "shape": [rows_g, cols_g, slc_g], "cells": cells})
        csi_json = json.dumps(csi_payload, ensure_ascii=False)
        csi_section = (
            f'<div class="card"><h2>{h("2D/3D CSI - metabolite map", "3D/2D CSI — теплокарта метаболитов")}</h2>'
            f'<div class="controls"><label>{h("Metric", "Метрика")}: <select id="csiMetric">'
            '<option value="Cho/NAA">Cho/NAA</option><option value="Cho/Cr">Cho/Cr</option>'
            '<option value="NAA/Cr">NAA/Cr</option><option value="Lac/Cr">Lac/Cr</option>'
            '</select></label></div>'
            '<canvas id="csiCanvas" width="420" height="420" style="max-width:100%;border-radius:8px;background:#0b0f17"></canvas></div>'
        )

    first_sp = groups[0].spectra[0] if groups and groups[0].spectra else None
    meta_str = ""
    if first_sp:
        bits = [f"{first_sp.imaging_freq_mhz:.2f} {tr('plot_mhz', lang)}", f"TR {first_sp.tr_ms:.0f} {ms}"]
        if not anonymize and first_sp.patient_id:
            bits.append(f"ID {first_sp.patient_id}")
        if first_sp.study_date:
            bits.append(first_sp.study_date)
        meta_str = " · ".join(bits)

    data_json = json.dumps(js_spectra, ensure_ascii=False)
    loc_section = ""
    if loc_cards_html and anatomy is not None:
        loc_section = f'<div class="card"><h2>{h("3D voxel localization on anatomy", "3D-локализация вокселей на анатомии")} ({html.escape(anatomy.series_description)})</h2><div class="loc-grid">{loc_cards_html}</div></div>'

    html_doc = f"""<!DOCTYPE html>
<html lang="{lang}">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{h("MR Spectroscopy - Report", "МР-спектроскопия — Отчёт")}</title>
<style>
  :root {{ --bg:#0b0f17; --card:#121826; --border:#1e293b; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:18px; background:var(--bg); color:var(--text); font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; font-size:13.5px; }}
  .wrap {{ max-width:1360px; margin:0 auto; display:flex; flex-direction:column; gap:14px; }}
  header {{ display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:8px; border-bottom:1px solid var(--border); padding-bottom:10px; }}
  h1 {{ margin:0; font-size:19px; color:#f8fafc; }}
  h2 {{ margin:0 0 10px 0; font-size:14.5px; color:#f1f5f9; }}
  .muted {{ color:var(--muted); font-size:12px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-bottom:10px; }}
  select, button {{ background:#0f172a; color:#f8fafc; border:1px solid #334155; border-radius:6px; padding:5px 10px; font-size:12.5px; cursor:pointer; }}
  button:hover {{ border-color:var(--accent); }}
  .btn-group button.active {{ background:#1d4ed8; border-color:#3b82f6; }}
  label.chk {{ display:inline-flex; align-items:center; gap:4px; font-size:12px; color:#cbd5e1; cursor:pointer; }}
  .canvas-box {{ position:relative; width:100%; }}
  canvas#specCanvas {{ width:100%; height:410px; display:block; background:#090d14; border:1px solid var(--border); border-radius:8px; }}
  #cursorInfo {{ position:absolute; top:10px; right:12px; background:#0b0f17dd; border:1px solid #334155; padding:4px 8px; border-radius:6px; font-family:monospace; font-size:12px; color:#e2e8f0; pointer-events:none; }}
  .loc-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(460px, 1fr)); gap:12px; }}
  .loc-card {{ background:#0f172a; border:1px solid var(--border); border-radius:8px; padding:10px; }}
  .loc-head {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-bottom:8px; }}
  .loc-card img {{ width:100%; border-radius:6px; display:block; }}
  .badge {{ padding:2px 7px; border-radius:5px; font-weight:700; font-size:12px; }}
  .qbadge {{ padding:2px 7px; border-radius:5px; font-weight:600; font-size:11.5px; white-space:nowrap; }}
  .dot {{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; }}
  .tbl-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ padding:7px 9px; border-bottom:1px solid var(--border); text-align:left; white-space:nowrap; }}
  th {{ color:#94a3b8; font-weight:600; background:#0f172a; }}
  pre.proto {{ background:#090d14; border:1px solid var(--border); border-radius:8px; padding:12px; white-space:pre-wrap; font-family:ui-monospace,Consolas,monospace; font-size:12.5px; line-height:1.5; margin:0; color:#e2e8f0; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{h("MR Spectroscopy - Analysis", "МР-спектроскопия — Анализ")}</h1>
    <div class="muted">{html.escape(meta_str)}</div>
  </header>

  <div class="card">
    <h2>{h("Interactive spectrum viewer", "Интерактивный анализатор спектра")}</h2>
    <div class="controls">
      <label>{h("Spectrum / mode", "Спектр / Режим")}: <select id="specSelect"></select></label>
      <div class="btn-group" id="normGroup">
        <button data-norm="cr" class="active">{h("To creatine (Cr)", "По креатину (Cr)")}</button>
        <button data-norm="water">{h("To water (H2O)", "По воде (H2O)")}</button>
        <button data-norm="raw">{h("Raw", "Исходный")}</button>
      </div>
      <label class="chk"><input type="checkbox" id="chkSpec" checked> {h("Spectrum", "Спектр")}</label>
      <label class="chk"><input type="checkbox" id="chkFit" checked> {h("Fit (Voigt)", "Фит (Voigt)")}</label>
      <label class="chk"><input type="checkbox" id="chkPeaks"> {h("Individual peaks", "Отдельные пики")}</label>
      <label class="chk"><input type="checkbox" id="chkBase"> {h("Baseline", "Базовая линия")}</label>
      <label class="chk"><input type="checkbox" id="chkRes"> {h("Residual", "Остаток")}</label>
      <label class="chk"><input type="checkbox" id="chkLabels" checked> {h("Peak labels", "Подписи пиков")}</label>
    </div>
    <div class="canvas-box">
      <canvas id="specCanvas"></canvas>
      <div id="cursorInfo">{h("Hover over the spectrum", "Наведите курсор на спектр")}</div>
    </div>
  </div>

  {loc_section}

  <div class="card">
    <h2>{h("Metabolite quantification", "Количественные показатели метаболитов")} <span class="muted">{h("(in parentheses: vendor reference values from DICOM, GE)", "(в скобках — референс GE из DICOM)")}</span></h2>
    <div class="tbl-wrap"><table>
      <thead><tr>
        <th>{h("Voxel / Series", "Воксель / Серия")}</th><th>TE</th><th>NAA/Cr</th><th>Cho/Cr</th><th>Cho/NAA</th><th>mI/Cr</th>
        <th>{h("H2O-referenced (NAA / Cr / Cho)", "По H2O (NAA / Cr / Cho)")}</th><th>{h("H2O (signal)", "H2O (инт.)")}</th><th>{h("Prescan (FWHM · WS)", "Прескан (FWHM · WS)")}</th><th>SNR · R² · CRLB</th><th>{h("Quality", "Качество")}</th>
      </tr></thead>
      <tbody>{"".join(table_rows)}</tbody>
    </table></div>
  </div>

  {comp_section}
  {csi_section}

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <h2 style="margin:0;">{h("Radiology protocol text", "Текст для радиологического протокола")}</h2>
      <button id="btnCopy">{h("Copy for protocol", "Копировать для протокола")}</button>
    </div>
    <pre class="proto" id="protoText">{html.escape(protocol_text)}</pre>
  </div>
</div>

<script>
const SPECTRA = {data_json};
const CSI_GRIDS = {csi_json};
const PEAK_REFS = [
  {{name:"Cr2", ppm:3.91, col:"#64748b"}},
  {{name:"Glx", ppm:3.75, col:"#fbbf24"}},
  {{name:"mI",  ppm:3.56, col:"#c084fc"}},
  {{name:"Cho", ppm:3.22, col:"#fb7185"}},
  {{name:"Cr",  ppm:3.03, col:"#38bdf8"}},
  {{name:"Glx", ppm:2.35, col:"#fbbf24"}},
  {{name:"NAA", ppm:2.02, col:"#4ade80"}},
  {{name:"Lac", ppm:1.33, col:"#f43f5e"}},
  {{name:"Lip", ppm:0.90, col:"#94a3b8"}}
];

const sel = document.getElementById("specSelect");
const tes = [...new Set(SPECTRA.map(s => s.te_ms))].sort((a,b)=>a-b);
const voxIds = [...new Set(SPECTRA.map(s => s.voxel_id))];
if (voxIds.length >= 2) {{
  for (const te of tes) {{
    const opt = document.createElement("option");
    opt.value = "CMP_" + te;
    opt.textContent = "{h("Compare all voxels", "Сравнение всех вокселей")} · TE " + te + " {ms}";
    sel.appendChild(opt);
  }}
}}
for (const s of SPECTRA) {{
  const opt = document.createElement("option");
  opt.value = s.id;
  opt.textContent = s.voxel_label + " · #" + s.series_number + " · TE " + s.te_ms + " {ms} (" + s.role + ")";
  sel.appendChild(opt);
}}

let normMode = "cr";
document.querySelectorAll("#normGroup button").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("#normGroup button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    normMode = btn.dataset.norm;
    draw();
  }});
}});

["specSelect","chkSpec","chkFit","chkPeaks","chkBase","chkRes","chkLabels"].forEach(id => {{
  document.getElementById(id).addEventListener("change", draw);
}});

document.getElementById("btnCopy").addEventListener("click", () => {{
  const txt = document.getElementById("protoText").textContent;
  navigator.clipboard.writeText(txt).then(() => {{
    const b = document.getElementById("btnCopy");
    b.textContent = "{h("Copied!", "Скопировано!")}";
    setTimeout(() => b.textContent = "{h("Copy for protocol", "Копировать для протокола")}", 1500);
  }});
}});

const canvas = document.getElementById("specCanvas");
const ctx = canvas.getContext("2d");
let hoverX = null;

function getScale(s) {{
  if (normMode === "cr") return 1.0 / Math.max(s.cr_scale, 1e-6);
  if (normMode === "water" && s.water_scale != null) return s.water_scale;
  return 1.0;
}}

function draw() {{
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(600, Math.floor(rect.width * dpr));
  canvas.height = Math.floor(410 * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = rect.width, H = 410;
  const pad = {{l:54, r:20, t:28, b:38}};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  ctx.fillStyle = "#090d14";
  ctx.fillRect(0, 0, W, H);

  const val = sel.value;
  let active = [];
  if (val.startsWith("CMP_")) {{
    const te = parseFloat(val.slice(4));
    active = SPECTRA.filter(s => Math.abs(s.te_ms - te) < 10);
  }} else {{
    const found = SPECTRA.find(s => s.id === val);
    if (found) active = [found];
  }}
  if (!active.length) return;

  const ppmMin = 0.25, ppmMax = 4.20;
  const xOf = p => pad.l + ((ppmMax - p) / (ppmMax - ppmMin)) * pw;
  const ppmOf = x => ppmMax - ((x - pad.l) / pw) * (ppmMax - ppmMin);

  const showSpec = document.getElementById("chkSpec").checked;
  const showFit = document.getElementById("chkFit").checked;
  const showPeaks = document.getElementById("chkPeaks").checked;
  const showBase = document.getElementById("chkBase").checked;
  const showRes = document.getElementById("chkRes").checked;
  const showLabels = document.getElementById("chkLabels").checked;

  let ymin = -0.25, ymax = 1.5;
  for (const s of active) {{
    const sc = getScale(s);
    const arr = (normMode === "raw" && showBase) ? s.raw : s.corr;
    for (const v of arr) {{
      const sv = v * sc;
      if (sv > ymax) ymax = sv;
      if (sv < ymin) ymin = sv;
    }}
  }}
  const span = Math.max(ymax - ymin, 1e-3);
  ymax += span * 0.16;
  ymin -= span * 0.08;
  const yOf = v => pad.t + (1 - (v - ymin) / (ymax - ymin)) * ph;

  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  ctx.font = "11px monospace";
  ctx.fillStyle = "#94a3b8";
  for (let p = 0.5; p <= 4.0; p += 0.5) {{
    const gx = xOf(p);
    ctx.beginPath(); ctx.moveTo(gx, pad.t); ctx.lineTo(gx, pad.t + ph); ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillText(p.toFixed(1), gx, pad.t + ph + 16);
  }}
  ctx.fillText("ppm", pad.l + pw / 2, H - 5);

  ctx.strokeStyle = "#334155";
  ctx.setLineDash([4,4]);
  ctx.beginPath(); ctx.moveTo(pad.l, yOf(0)); ctx.lineTo(pad.l + pw, yOf(0)); ctx.stroke();
  ctx.setLineDash([]);

  if (showLabels) {{
    for (const pk of PEAK_REFS) {{
      if (active.every(s => s.te_ms > 60) && (pk.name === "mI" || pk.name === "Glx")) continue;
      const gx = xOf(pk.ppm);
      ctx.strokeStyle = pk.col + "44";
      ctx.beginPath(); ctx.moveTo(gx, pad.t); ctx.lineTo(gx, pad.t + ph); ctx.stroke();
      ctx.fillStyle = pk.col;
      ctx.font = "bold 11px system-ui";
      ctx.textAlign = "center";
      ctx.fillText(pk.name, gx, pad.t - 8);
    }}
  }}

  function plotCurve(ppmArr, yArr, sc, stroke, lw, dash) {{
    ctx.save();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lw;
    ctx.setLineDash(dash || []);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < ppmArr.length; i++) {{
      const p = ppmArr[i];
      if (p < ppmMin || p > ppmMax) continue;
      const px = xOf(p), py = yOf(yArr[i] * sc);
      if (!started) {{ ctx.moveTo(px, py); started = true; }} else ctx.lineTo(px, py);
    }}
    ctx.stroke();
    ctx.restore();
  }}

  const isCmp = active.length > 1;
  for (const s of active) {{
    const sc = getScale(s);
    if (showBase) plotCurve(s.ppm, s.baseline, sc, "#f59e0b88", 1.2, [5,4]);
    if (showPeaks && !isCmp) {{
      for (const [pname, pcurve] of Object.entries(s.peaks)) {{
        const ref = PEAK_REFS.find(r => pname.startsWith(r.name));
        plotCurve(s.ppm, pcurve, sc, (ref ? ref.col : "#64748b") + "aa", 1.1);
      }}
    }}
    if (showRes && !isCmp) plotCurve(s.ppm, s.residual, sc, "#64748baa", 1.0);
    if (showSpec) plotCurve(s.ppm, s.corr, sc, isCmp ? s.color : "#e2e8f0", isCmp ? 2.0 : 1.5);
    if (showFit) plotCurve(s.ppm, s.fit, sc, s.color, isCmp ? 1.2 : 2.1, isCmp ? [3,3] : []);
  }}

  let lx = pad.l + 10;
  ctx.font = "bold 12px system-ui";
  for (const s of active) {{
    ctx.fillStyle = s.color;
    ctx.fillRect(lx, pad.t + 6, 12, 10);
    ctx.fillStyle = "#f1f5f9";
    ctx.textAlign = "left";
    const lbl = s.voxel_label + " (TE " + s.te_ms + ")";
    ctx.fillText(lbl, lx + 16, pad.t + 15);
    lx += ctx.measureText(lbl).width + 34;
  }}

  if (hoverX !== null && hoverX >= pad.l && hoverX <= pad.l + pw) {{
    const hp = ppmOf(hoverX);
    ctx.strokeStyle = "#94a3b888";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hoverX, pad.t); ctx.lineTo(hoverX, pad.t + ph); ctx.stroke();
    let nearest = PEAK_REFS.reduce((a,b) => Math.abs(b.ppm - hp) < Math.abs(a.ppm - hp) ? b : a);
    const note = Math.abs(nearest.ppm - hp) < 0.14 ? (" · " + nearest.name + " (" + nearest.ppm + ")") : "";
    document.getElementById("cursorInfo").textContent = hp.toFixed(2) + " ppm" + note;
  }}
}}

canvas.addEventListener("mousemove", e => {{
  const rect = canvas.getBoundingClientRect();
  hoverX = e.clientX - rect.left;
  draw();
}});
canvas.addEventListener("mouseleave", () => {{ hoverX = null; draw(); }});
window.addEventListener("resize", draw);
draw();

if (CSI_GRIDS.length && document.getElementById("csiCanvas")) {{
  const csiSel = document.getElementById("csiMetric");
  const cc = document.getElementById("csiCanvas");
  const cctx = cc.getContext("2d");
  function drawCSI() {{
    const g = CSI_GRIDS[0];
    const metric = csiSel.value;
    const [R, C] = g.shape;
    const cw = cc.width / Math.max(C, 1), ch = cc.height / Math.max(R, 1);
    const vals = g.cells.map(x => x[metric]).filter(v => v != null);
    const vmax = Math.max(...vals, 1.0), vmin = Math.min(...vals, 0.0);
    cctx.clearRect(0, 0, cc.width, cc.height);
    for (const cell of g.cells) {{
      if (cell.s !== 0) continue;
      const v = cell[metric];
      const t = v == null ? 0 : (v - vmin) / Math.max(vmax - vmin, 1e-6);
      const r = Math.floor(255 * Math.min(1, t * 1.6));
      const gr = Math.floor(255 * Math.max(0, 1 - Math.abs(t - 0.5) * 2));
      const b = Math.floor(255 * Math.max(0, 1 - t * 1.5));
      cctx.fillStyle = "rgb(" + r + "," + gr + "," + b + ")";
      cctx.fillRect(cell.c * cw + 1, cell.r * ch + 1, cw - 2, ch - 2);
      if (v != null) {{
        cctx.fillStyle = "#0b0f17";
        cctx.font = "bold 11px monospace";
        cctx.textAlign = "center";
        cctx.fillText(v.toFixed(2), (cell.c + 0.5) * cw, (cell.r + 0.5) * ch + 4);
      }}
    }}
  }}
  csiSel.addEventListener("change", drawCSI);
  drawCSI();
}}
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path
