"""Export compact mrs_view.json for Aegleum's native interactive MR Spectroscopy panel."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .mrs_fit import LactateAnalysis, SpectrumFitResult, VoxelComparison, cho_naa_grade
from .mrs_localize import AnatomyVolume
from .i18n import normalize_lang, role_text
from .mrs_parser import VoxelGroup, fit_key
from .mrs_report import VOXEL_COLORS


def _round_list(arr: np.ndarray, digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in arr]


def write_mrs_view_json(
    out_path: Path,
    groups: list[VoxelGroup],
    fits_by_series: dict[str, SpectrumFitResult],
    roles: dict[int, str],
    comparisons: list[VoxelComparison],
    lactate_map: dict[int, LactateAnalysis],
    clinical_flags: list[dict[str, str]],
    protocol_text: str,
    html_report_path: Path | None = None,
    anatomy: AnatomyVolume | None = None,
    lang: str = "en",
) -> Path:
    lang = normalize_lang(lang)
    voxels_out: list[dict[str, Any]] = []
    for g in groups:
        col = VOXEL_COLORS[(g.voxel_id - 1) % len(VOXEL_COLORS)]
        la = lactate_map.get(g.voxel_id)
        spectra_out: list[dict[str, Any]] = []
        for sp in g.spectra:
            fr = fits_by_series.get(fit_key(sp))
            if fr is None:
                continue
            win = (fr.ppm_cal >= 0.20) & (fr.ppm_cal <= 4.25)
            cn_grade, cn_color = cho_naa_grade(fr.ratios.get("Cho/NAA"), lang)
            peaks_out = []
            for pname, pk in fr.peaks.items():
                if abs(pk.amplitude) <= 1e-4:
                    continue
                peaks_out.append({
                    "name": pname,
                    "ppm": round(pk.center_ppm, 3),
                    "amp": round(pk.amplitude, 3),
                    "area": round(pk.area, 3),
                    "crlb_pct": round(pk.crlb_pct, 1) if pk.crlb_pct is not None else None,
                    "inverted": bool(pk.amplitude < 0),
                })

            spectra_out.append({
                "series_number": sp.series_number,
                "te_ms": round(sp.te_ms, 1),
                "tr_ms": round(sp.tr_ms, 1),
                "freq_mhz": round(sp.imaging_freq_mhz, 2),
                "cr_scale": round(float(fr.cr_scale), 5),
                "water_scale": round(float(fr.water_scale), 6) if fr.water_scale is not None else None,
                "ppm": _round_list(fr.ppm_cal[win], 4),
                "corr": _round_list(fr.signal_corr[win], 3),
                "raw": _round_list(fr.signal_raw[win], 3),
                "baseline": _round_list(fr.baseline[win], 3),
                "fit": _round_list(fr.fit_curve[win], 3),
                "residual": _round_list(fr.residual[win], 3),
                "peaks": peaks_out,
                "ratios": {k: (round(v, 3) if v is not None else None) for k, v in fr.ratios.items()},
                "ge_ratios": {
                    "NAA/Cr": round(sp.ge_ref.naa_cr, 3) if sp.ge_ref.naa_cr is not None else None,
                    "Cho/Cr": round(sp.ge_ref.cho_cr, 3) if sp.ge_ref.cho_cr is not None else None,
                    "mI/Cr": round(sp.ge_ref.mi_cr, 3) if sp.ge_ref.mi_cr is not None else None,
                    "H2O": round(sp.ge_ref.h2o, 1) if sp.ge_ref.h2o is not None else None,
                },
                "water_norm": {k: (round(v, 2) if v is not None else None) for k, v in fr.water_conc.items()},
                "cho_naa_grade": cn_grade,
                "cho_naa_color": cn_color,
                "qc": {
                    "fwhm_hz": round(sp.prescan.fwhm_hz, 1) if sp.prescan.fwhm_hz is not None else None,
                    "water_supp_pct": round(sp.prescan.water_supp_pct, 1) if sp.prescan.water_supp_pct is not None else None,
                    "snr": round(fr.snr_naa, 1),
                    "r2": round(fr.r2_fit, 3),
                    "grade": fr.quality_grade,
                    "color": fr.quality_color,
                },
                "lac_inverted": fr.lac_inverted,
            })

        voxels_out.append({
            "id": g.voxel_id,
            "label": g.label,
            "role": role_text(roles.get(g.voxel_id, ""), lang),
            "role_code": roles.get(g.voxel_id, ""),
            "color": col,
            "hemisphere": g.geometry.hemisphere_label(lang) if g.geometry else "",
            "hemisphere_short": g.geometry.hemisphere_short if g.geometry else "",
            "center_lps": [round(v, 2) for v in g.geometry.center_lps] if g.geometry else None,
            "size_mm": [round(v, 1) for v in g.geometry.size_mm] if g.geometry else None,
            "volume_cm3": round(g.geometry.volume_cm3, 2) if g.geometry else None,
            "lactate": {
                "status": la.status,
                "severity": la.severity,
                "color": la.color,
                "explanation": la.explanation,
                "lac_pos_te35_cr": round(la.lac_pos_te35_cr, 3) if la.lac_pos_te35_cr is not None else None,
                "lac_inv_te144_cr": round(la.lac_inv_te144_cr, 3) if la.lac_inv_te144_cr is not None else None,
                "lac_inv_snr": round(la.lac_inv_snr, 2) if la.lac_inv_snr is not None else None,
                "lip09_te35_cr": round(la.lip09_te35_cr, 3) if la.lip09_te35_cr is not None else None,
                "alanine_detected": la.alanine_detected,
            } if la else None,
            "spectra": spectra_out,
        })

    payload = {
        "schema": "aegleum.mrs_view.v1",
        "lang": lang,
        "html_report": str(html_report_path) if html_report_path else "",
        "anatomy_series_uid": anatomy.series_uid if anatomy else "",
        "anatomy_folder": anatomy.source_path if anatomy else "",
        "anatomy_description": anatomy.series_description if anatomy else "",
        "voxels": voxels_out,
        "comparisons": [
            {
                "lesion_id": c.lesion_voxel_id,
                "normal_id": c.normal_voxel_id,
                "lesion_label": c.lesion_label,
                "normal_label": c.normal_label,
                "te_ms": round(c.te_ms, 1),
                "ratio_deltas_pct": {k: (round(v, 1) if v is not None else None) for k, v in c.ratio_deltas_pct.items()},
                "water_deltas_pct": {k: (round(v, 1) if v is not None else None) for k, v in c.water_deltas_pct.items()},
                "h2o_delta_pct": round(c.h2o_delta_pct, 1) if c.h2o_delta_pct is not None else None,
            }
            for c in comparisons
        ],
        "clinical_flags": clinical_flags,
        "protocol_text": protocol_text,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return out_path
