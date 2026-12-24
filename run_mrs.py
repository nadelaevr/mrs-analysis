#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone CLI runner for mrs-analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from mrs_analysis.pipeline import run_mrs_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Клинический анализ МР-спектроскопии GE (PROBE-SV / CSI)")
    parser.add_argument("--input", "-i", required=True, help="Папка с исследованием или отдельной серией MRS")
    parser.add_argument("--anatomy", "-a", default="", help="Опциональная 3D-анатомия (папка DICOM или NIfTI)")
    parser.add_argument("--output", "-o", required=True, help="Папка для результатов")
    parser.add_argument("--no-auto-scan", action="store_true", help="Не искать соседние MRS-серии в исследовании")
    parser.add_argument("--no-auto-anatomy", action="store_true", help="Не искать 3D-анатомию автоматически")
    parser.add_argument("--baseline-smooth", type=float, default=1.0)
    parser.add_argument("--no-water-corr", action="store_true")
    parser.add_argument("--anonymize", action="store_true", help="Скрыть ID пациента на графиках и в отчёте")
    args = parser.parse_args()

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
    )
    print(f"Готово! Результаты сохранены в: {res.out_dir}")
    if res.html_report:
        print(f"  HTML-отчёт: {res.html_report}")
    if res.overview_png:
        print(f"  Обзор PNG:  {res.overview_png}")
    if res.comparison_png:
        print(f"  Сравнение:  {res.comparison_png}")


if __name__ == "__main__":
    main()
