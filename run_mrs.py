#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone CLI runner for mrs-analysis."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from mrs_analysis.i18n import normalize_lang, tr
from mrs_analysis.pipeline import run_mrs_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="1H MR spectroscopy analysis (DICOM MRS, GE PROBE-SV, Siemens .rda, Philips SDAT/SPAR)")
    parser.add_argument("--input", "-i", required=True, help="Study folder or a single MRS series/file")
    parser.add_argument("--anatomy", "-a", default="", help="Optional 3D anatomy (DICOM folder or NIfTI)")
    parser.add_argument("--output", "-o", required=True, help="Output folder")
    parser.add_argument("--no-auto-scan", action="store_true", help="Do not look for sibling MRS series in the study")
    parser.add_argument("--no-auto-anatomy", action="store_true", help="Do not search for 3D anatomy automatically")
    parser.add_argument("--baseline-smooth", type=float, default=1.0)
    parser.add_argument("--no-water-corr", action="store_true")
    parser.add_argument("--anonymize", action="store_true", help="Hide the patient ID in plots and report")
    parser.add_argument("--lang", default=os.environ.get("MRS_LANG", "en"), choices=("en", "ru"), help="Output language (default: en)")
    args = parser.parse_args()
    lang = normalize_lang(args.lang)

    res = run_mrs_pipeline(
        mrs_input=Path(args.input),
        output_dir=Path(args.output),
        anatomy_input=Path(args.anatomy) if args.anatomy else None,
        auto_scan_study=not args.no_auto_scan,
        auto_find_anatomy=not args.no_auto_anatomy,
        baseline_smooth=args.baseline_smooth,
        water_correction=not args.no_water_corr,
        anonymize=args.anonymize,
        progress_cb=lambda p, m: print(f"[{int(p*100):3d}%] {m}"),
        lang=lang,
    )
    print(tr("cli_done", lang, path=res.out_dir))
    if res.html_report:
        print(f"  HTML report: {res.html_report}")
    if res.overview_png:
        print(f"  Overview PNG: {res.overview_png}")
    if res.comparison_png:
        print(f"  Comparison:   {res.comparison_png}")


if __name__ == "__main__":
    main()
