"""End-to-end GE MR Spectroscopy analysis pipeline."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .mrs_fit import (
    LactateAnalysis,
    SpectrumFitResult,
    VoxelComparison,
    analyze_lactate_and_lipids,
    build_clinical_flags,
    compare_voxel_groups,
    fit_spectrum,
)
from .mrs_localize import (
    AnatomyVolume,
    build_voxel_masks,
    find_best_anatomy_folder,
    find_best_anatomy_in_study_series,
    load_anatomy,
)
from .mrs_parser import CSIGrid, VoxelGroup, discover_mrs_in_path, group_spectra_by_voxel
from .mrs_report import (
    build_russian_protocol_text,
    generate_comparison_png,
    generate_html_report,
    generate_overview_png,
)
from .mrs_view import write_mrs_view_json


@dataclass
class PipelineOutputs:
    out_dir: Path
    groups: list[VoxelGroup]
    fits_by_series: dict[str, SpectrumFitResult]
    roles: dict[int, str]
    comparisons: list[VoxelComparison]
    lactate_map: dict[int, LactateAnalysis]
    clinical_flags: list[dict[str, str]]
    csi_grids: list[CSIGrid]
    overlay_nifti: Path | None = None
    voxel_masks: list[tuple[int, Path]] = field(default_factory=list)
    overview_png: Path | None = None
    comparison_png: Path | None = None
    html_report: Path | None = None
    mrs_view_json: Path | None = None
    metrics_csv: Path | None = None
    primary_curve_csv: Path | None = None
    summary_json: Path | None = None
    protocol_txt: Path | None = None


def run_mrs_pipeline(
    mrs_input: Path,
    output_dir: Path,
    anatomy_input: Path | None = None,
    study_series: list[dict[str, Any]] | None = None,
    auto_scan_study: bool = True,
    auto_find_anatomy: bool = True,
    baseline_smooth: float = 1.0,
    water_correction: bool = True,
    anonymize: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
) -> PipelineOutputs:
    def report(pct: float, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    output_dir.mkdir(parents=True, exist_ok=True)
    report(0.08, "Поиск и чтение серий МР-спектроскопии...")

    spectra, csi_grids, study_uid = discover_mrs_in_path(
        mrs_input,
        auto_scan_study=auto_scan_study,
        study_series=study_series,
    )
    if not spectra and not csi_grids:
        raise ValueError(f"В папке {mrs_input} не найдены DICOM-серии МР-спектроскопии (GE PROBE-SV / CSI / MRS).")

    groups = group_spectra_by_voxel(spectra)
    report(0.25, f"Найдено серий: {len(spectra)}, вокселей: {len(groups)}. Фиттинг пиков...")

    fits_by_series: dict[str, SpectrumFitResult] = {}
    for idx, sp in enumerate(spectra):
        fits_by_series[sp.series_uid] = fit_spectrum(
            sp, baseline_smooth=baseline_smooth, water_correction=water_correction
        )
        report(0.25 + 0.30 * (idx + 1) / max(1, len(spectra)), f"Фиттинг #{sp.series_number} (TE {sp.te_ms:.0f} мс)...")

    for grid in csi_grids:
        for v in grid.voxels:
            fits_by_series[f"{v.series_uid}_{v.grid_index}"] = fit_spectrum(
                v, baseline_smooth=baseline_smooth, water_correction=water_correction
            )

    roles, comparisons = compare_voxel_groups(groups, fits_by_series)
    lactate_map = analyze_lactate_and_lipids(groups, fits_by_series)
    clinical_flags = build_clinical_flags(groups, fits_by_series, roles, comparisons, lactate_map)

    # 3D anatomy localization
    anatomy: AnatomyVolume | None = None
    overlay_nifti: Path | None = None
    voxel_masks: list[tuple[int, Path]] = []
    canon_labels: np.ndarray | None = None

    anat_path = anatomy_input
    if anat_path is None and auto_find_anatomy:
        target_for = next(
            (g.geometry.frame_of_reference_uid for g in groups if g.geometry and g.geometry.frame_of_reference_uid),
            "",
        )
        # Priority 1: Aegleum's study_series list (handles PACS separate temp folders)
        anat_path = find_best_anatomy_in_study_series(
            study_series, target_for=target_for, target_study_uid=study_uid
        )
        # Priority 2: local directory scan
        if anat_path is None:
            base_dir = mrs_input if mrs_input.is_dir() else mrs_input.parent
            anat_path = find_best_anatomy_folder(base_dir, target_for=target_for, target_study_uid=study_uid)
            if anat_path is None and base_dir.parent != base_dir:
                anat_path = find_best_anatomy_folder(base_dir.parent, target_for=target_for, target_study_uid=study_uid)

    if anat_path is not None and anat_path.exists():
        report(0.62, f"Загрузка 3D-анатомии ({anat_path.name}) и локализация вокселей...")
        try:
            anatomy = load_anatomy(anat_path)
            overlay_nifti, voxel_masks, canon_labels = build_voxel_masks(anatomy, groups, output_dir)
        except Exception:
            anatomy = None

    report(0.76, "Построение графиков, интерактивного вида и отчёта...")
    overview_png = generate_overview_png(
        output_dir / "mrs_overview.png",
        groups, fits_by_series, roles, anatomy, canon_labels, anonymize=anonymize,
    )
    comparison_png = generate_comparison_png(
        output_dir / "mrs_comparison.png",
        groups, fits_by_series, roles, comparisons,
    )
    protocol_text = build_russian_protocol_text(
        groups, fits_by_series, roles, comparisons,
        lactate_map=lactate_map, clinical_flags=clinical_flags,
    )
    protocol_txt = output_dir / "mrs_protocol.txt"
    protocol_txt.write_text(protocol_text, encoding="utf-8")

    # Metrics CSV for Aegleum table
    metrics_csv = output_dir / "mrs_metrics.csv"
    with metrics_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "Воксель", "Роль", "Серия", "TE_мс", "Полушарие", "Объём_см3",
            "NAA/Cr", "Cho/Cr", "Cho/NAA", "mI/Cr", "Lac/Cr",
            "GE_NAA/Cr", "GE_Cho/Cr", "GE_mI/Cr",
            "NAA/H2O", "Cr/H2O", "Cho/H2O", "H2O_инт",
            "FWHM_Гц", "Вода_%", "SNR", "R2", "Качество", "Лактат_Липиды",
        ])
        for g in groups:
            la = lactate_map.get(g.voxel_id)
            for sp in g.spectra:
                fr = fits_by_series[sp.series_uid]
                ge = sp.ge_ref
                def _r(v: float | None, d: int = 3) -> str:
                    return f"{v:.{d}f}" if v is not None and np.isfinite(v) else ""
                writer.writerow([
                    g.label, roles.get(g.voxel_id, ""), sp.series_number, f"{sp.te_ms:.0f}",
                    g.geometry.hemisphere if g.geometry else "",
                    f"{g.geometry.volume_cm3:.1f}" if g.geometry else "",
                    _r(fr.ratios["NAA/Cr"]), _r(fr.ratios["Cho/Cr"]), _r(fr.ratios["Cho/NAA"]),
                    _r(fr.ratios["mI/Cr"]), _r(fr.ratios["Lac/Cr"]),
                    _r(ge.naa_cr), _r(ge.cho_cr), _r(ge.mi_cr),
                    _r(fr.water_conc["NAA/H2O"], 2), _r(fr.water_conc["Cr/H2O"], 2), _r(fr.water_conc["Cho/H2O"], 2),
                    _r(ge.h2o, 1), _r(sp.prescan.fwhm_hz, 1), _r(sp.prescan.water_supp_pct, 1),
                    f"{fr.snr_naa:.1f}", f"{fr.r2_fit:.3f}", fr.quality_grade,
                    la.status if la else "",
                ])

    primary_curve_csv = output_dir / "mrs_primary_spectrum.csv"
    if groups and groups[0].spectra:
        focus_vid = next((vid for vid, r in roles.items() if "Очаг" in r), groups[0].voxel_id)
        focus_grp = next(g for g in groups if g.voxel_id == focus_vid)
        fr0 = fits_by_series[focus_grp.spectra[0].series_uid]
        win = (fr0.ppm_cal >= 0.25) & (fr0.ppm_cal <= 4.20)
        with primary_curve_csv.open("w", encoding="utf-8", newline="") as fh:
            fh.write("# ppm,signal_cr_norm\n")
            for p_val, y_val in zip(fr0.ppm_cal[win], fr0.signal_corr[win] / max(fr0.cr_scale, 1e-6)):
                fh.write(f"{p_val:.4f},{y_val:.4f}\n")

    html_report = generate_html_report(
        output_dir / "mrs_report.html",
        groups, fits_by_series, roles, comparisons, anatomy, canon_labels, csi_grids,
        protocol_text, anonymize=anonymize,
    )

    mrs_view_json = write_mrs_view_json(
        output_dir / "mrs_view.json",
        groups, fits_by_series, roles, comparisons, lactate_map, clinical_flags,
        protocol_text, html_report_path=html_report, anatomy=anatomy,
    )

    summary = {
        "voxels": [
            {
                "voxel_id": g.voxel_id,
                "label": g.label,
                "role": roles.get(g.voxel_id, ""),
                "center_lps": list(g.geometry.center_lps) if g.geometry else None,
                "volume_cm3": round(g.geometry.volume_cm3, 2) if g.geometry else None,
                "lactate": {
                    "status": lactate_map[g.voxel_id].status,
                    "severity": lactate_map[g.voxel_id].severity,
                    "lac_pos_te35_cr": lactate_map[g.voxel_id].lac_pos_te35_cr,
                    "lac_inv_te144_cr": lactate_map[g.voxel_id].lac_inv_te144_cr,
                    "lac_inv_snr": lactate_map[g.voxel_id].lac_inv_snr,
                    "lip09_te35_cr": lactate_map[g.voxel_id].lip09_te35_cr,
                    "alanine_detected": lactate_map[g.voxel_id].alanine_detected,
                    "explanation": lactate_map[g.voxel_id].explanation,
                } if g.voxel_id in lactate_map else None,
                "spectra": [
                    {
                        "series_number": sp.series_number,
                        "te_ms": sp.te_ms,
                        "ratios": fits_by_series[sp.series_uid].ratios,
                        "water_conc": fits_by_series[sp.series_uid].water_conc,
                        "snr_naa": round(fits_by_series[sp.series_uid].snr_naa, 2),
                        "r2_fit": round(fits_by_series[sp.series_uid].r2_fit, 4),
                        "quality": fits_by_series[sp.series_uid].quality_grade,
                    }
                    for sp in g.spectra
                ],
            }
            for g in groups
        ],
        "clinical_flags": clinical_flags,
        "protocol_text": protocol_text,
    }
    summary_json = output_dir / "mrs_summary.json"
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report(1.0, "Анализ МР-спектроскопии завершён.")
    return PipelineOutputs(
        out_dir=output_dir,
        groups=groups,
        fits_by_series=fits_by_series,
        roles=roles,
        comparisons=comparisons,
        lactate_map=lactate_map,
        clinical_flags=clinical_flags,
        csi_grids=csi_grids,
        overlay_nifti=overlay_nifti,
        voxel_masks=voxel_masks,
        overview_png=overview_png,
        comparison_png=comparison_png,
        html_report=html_report,
        mrs_view_json=mrs_view_json,
        metrics_csv=metrics_csv,
        primary_curve_csv=primary_curve_csv,
        summary_json=summary_json,
        protocol_txt=protocol_txt,
    )
