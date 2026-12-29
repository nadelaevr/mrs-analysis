#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aegleum ToolHost adapter for the MR Spectroscopy module (mrs-analysis)."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

TOOL_ID = "mrs-analysis"
TOOL_VERSION = "1.2.0"


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=True) + "\n")
    sys.stdout.flush()


def emit_log(message: str) -> None:
    emit({"type": "log", "message": message})


def emit_progress(value: float, message: str) -> None:
    emit({"type": "progress", "value": max(0.0, min(1.0, float(value))), "message": message})


def load_request(raw: str) -> dict:
    text = (raw or "").strip()
    if text.startswith("{"):
        return json.loads(text)
    path = Path(text)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(text)


def role_series_uid(request: dict, role: str) -> str:
    for item in request.get("series") or []:
        if isinstance(item, dict) and item.get("role") == role:
            uid = item.get("uid") or item.get("series_uid")
            if uid:
                return str(uid)
    return ""


def role_folder(request: dict, role: str) -> str:
    for item in request.get("series") or []:
        if isinstance(item, dict) and item.get("role") == role and item.get("folder"):
            return str(item["folder"])
    if role == "mrs":
        return str(request.get("study") or "")
    if role in ("t1", "t2", "flair", "anatomy"):
        return str(request.get("fusion") or "")
    return ""


def param_value(request: dict, key: str, default=None):
    params = request.get("params") or {}
    if isinstance(params, dict) and key in params:
        return params[key]
    return default


def param_flag(request: dict, key: str, default: bool = False) -> bool:
    val = param_value(request, key, None)
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val > 0.5
    return str(val).strip().lower() in ("1", "true", "yes", "on", "да")


def param_number(request: dict, key: str, default: float) -> float:
    try:
        return float(param_value(request, key, default))
    except (TypeError, ValueError):
        return default


def run_host_mode(request: dict, output_dir: Path) -> int:
    emit({"type": "hello", "tool": TOOL_ID, "version": TOOL_VERSION})

    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from mrs_analysis.i18n import lang_from_request, role_text, tr

    lang = lang_from_request(request)

    mrs_str = role_folder(request, "mrs")
    if not mrs_str:
        emit({"type": "error", "message": tr("err_no_input", lang)})
        emit({"type": "done", "code": 1})
        return 1

    mrs_path = Path(mrs_str)
    if not mrs_path.exists():
        emit({"type": "error", "message": tr("err_not_found", lang, path=mrs_path)})
        emit({"type": "done", "code": 1})
        return 1

    t1_str = role_folder(request, "t1")
    t1_uid = role_series_uid(request, "t1")
    anat_path = Path(t1_str) if t1_str and Path(t1_str).exists() else None

    auto_scan = param_flag(request, "auto_scan_study", True)
    auto_anat = param_flag(request, "auto_find_anatomy", True)
    bl_smooth = param_number(request, "baseline_smooth", 1.0)
    water_corr = param_flag(request, "water_correction", True)
    anonymize = param_flag(request, "anonymize", False)

    from mrs_analysis.pipeline import run_mrs_pipeline
    from mrs_analysis.mrs_parser import fit_key

    out_sub = output_dir / "mrs-analysis"
    study_series = request.get("study_series") if isinstance(request.get("study_series"), list) else None
    res = run_mrs_pipeline(
        mrs_input=mrs_path,
        output_dir=out_sub,
        anatomy_input=anat_path,
        anatomy_series_uid=t1_uid,
        study_series=study_series,
        auto_scan_study=auto_scan,
        auto_find_anatomy=auto_anat,
        baseline_smooth=bl_smooth,
        water_correction=water_corr,
        anonymize=anonymize,
        progress_cb=emit_progress,
        lang=lang,
    )

    if res.overlay_nifti and res.overlay_nifti.is_file():
        emit({
            "type": "result",
            "kind": "overlay",
            "path": str(res.overlay_nifti),
            "label": tr("lbl_overlay", lang),
            "palette": "hot",
            "vmin": 0.0,
            "vmax": float(max(1, len(res.groups))),
        })

    for vid, m_path in res.voxel_masks:
        if m_path.is_file():
            role_txt = role_text(res.roles.get(vid, ""), lang)
            lbl = tr("lbl_voxel", lang, label=f"V{vid}") + (f" ({role_txt})" if role_txt else "")
            emit({"type": "result", "kind": "mask", "path": str(m_path), "label": lbl})

    if res.metrics_csv and res.metrics_csv.is_file():
        emit({"type": "result", "kind": "table", "path": str(res.metrics_csv), "label": tr("lbl_table", lang)})

    if res.primary_curve_csv and res.primary_curve_csv.is_file():
        emit({"type": "result", "kind": "curve", "path": str(res.primary_curve_csv), "label": tr("lbl_curve", lang)})

    # Emit key clinical scalars for lesion / primary voxel
    for g in res.groups:
        if not g.spectra:
            continue
        sp = g.spectra[0]
        fr = res.fits_by_series.get(fit_key(sp))
        if fr is None:
            continue
        if fr.ratios.get("Cho/NAA") is not None:
            emit({"type": "result", "kind": "scalar", "label": f"{g.label} Cho/NAA (TE {sp.te_ms:.0f})", "value": round(fr.ratios["Cho/NAA"], 3), "unit": ""})
        if fr.ratios.get("NAA/Cr") is not None:
            emit({"type": "result", "kind": "scalar", "label": f"{g.label} NAA/Cr (TE {sp.te_ms:.0f})", "value": round(fr.ratios["NAA/Cr"], 3), "unit": ""})
        if fr.ratios.get("Cho/Cr") is not None:
            emit({"type": "result", "kind": "scalar", "label": f"{g.label} Cho/Cr (TE {sp.te_ms:.0f})", "value": round(fr.ratios["Cho/Cr"], 3), "unit": ""})

    if res.mrs_view_json and res.mrs_view_json.is_file():
        emit({"type": "result", "kind": "mrs_view", "path": str(res.mrs_view_json), "label": tr("lbl_view", lang)})

    if res.html_report and res.html_report.is_file():
        emit({"type": "result", "kind": "report", "path": str(res.html_report), "label": tr("lbl_report", lang)})

    emit({"type": "done", "code": 0})
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Aegleum host adapter for GE MR Spectroscopy")
    parser.add_argument("--host-mode", action="store_true")
    parser.add_argument("--request", default="")
    parser.add_argument("--output", default="")
    parser.add_argument("--source", default="")
    args, _ = parser.parse_known_args()

    req: dict = {}
    try:
        req = load_request(args.request) if args.request else {}
        out_str = args.output or str(req.get("output") or ".")
        return run_host_mode(req, Path(out_str))
    except Exception as exc:
        lang = "en"
        try:
            from mrs_analysis.i18n import lang_from_request, tr

            lang = lang_from_request(req)
        except Exception:
            pass
        try:
            msg = tr("err_module", lang, err=exc)
        except Exception:
            msg = f"mrs-analysis module error: {exc}"
        emit({"type": "error", "message": msg})
        emit_log(traceback.format_exc())
        emit({"type": "done", "code": 1})
        return 1


if __name__ == "__main__":
    sys.exit(main())
