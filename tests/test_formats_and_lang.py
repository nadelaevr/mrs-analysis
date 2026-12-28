"""Vendor formats, missing tags, CSI and language selection (synthetic data only)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_gen import synth_fid, write_dicom_mrs, write_rda, write_sdat  # noqa: E402

from mrs_analysis.i18n import lang_from_request, normalize_lang  # noqa: E402
from mrs_analysis.mrs_fit import fit_spectrum  # noqa: E402
from mrs_analysis.mrs_parser import discover_mrs_in_path, group_spectra_by_voxel, parse_mrs_file  # noqa: E402
from mrs_analysis.pipeline import run_mrs_pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CYRILLIC = re.compile(r"[\u0400-\u04FF]")


def _peak_ppm(sp) -> float:
    return float(sp.ppm[int(np.argmax(sp.signal))])


def test_standard_dicom_mrs_enhanced_siemens(tmp_path: Path) -> None:
    p = tmp_path / "mrs.dcm"
    write_dicom_mrs(p)
    spectra, grids = parse_mrs_file(p)
    assert len(spectra) == 1 and not grids
    sp = spectra[0]
    assert sp.modality_kind == "DICOM_MRS"
    assert abs(sp.te_ms - 35.0) < 0.1  # EffectiveEchoTime from enhanced functional groups
    assert abs(sp.imaging_freq_mhz - 123.2) < 0.01  # TransmitterFrequency in shared groups
    assert sp.geometry is not None
    assert np.allclose(sp.geometry.center_lps, (-12.0, 5.0, 30.0))
    assert np.allclose(sp.geometry.size_mm, (20.0, 20.0, 15.0))
    assert abs(_peak_ppm(sp) - 2.02) < 0.03
    fr = fit_spectrum(sp)
    assert abs(fr.ratios["NAA/Cr"] - 1.5) < 0.1
    assert abs(fr.ratios["Cho/Cr"] - 0.8) < 0.1


def test_reversed_frequency_axis_is_corrected(tmp_path: Path) -> None:
    p = tmp_path / "rev.dcm"
    write_dicom_mrs(p, fid=synth_fid(reverse=True))
    sp = parse_mrs_file(p)[0][0]
    assert abs(_peak_ppm(sp) - 2.02) < 0.03
    fr = fit_spectrum(sp)
    assert abs(fr.ratios["NAA/Cr"] - 1.5) < 0.1


def test_classic_dicom_mrs_15t_and_missing_te(tmp_path: Path) -> None:
    p = tmp_path / "t15.dcm"
    write_dicom_mrs(p, fid=synth_fid(freq=63.8), freq=63.8, enhanced=False, te=144.0)
    sp = parse_mrs_file(p)[0][0]
    assert abs(sp.imaging_freq_mhz - 63.8) < 0.01
    assert abs(sp.te_ms - 144.0) < 0.1
    assert abs(fit_spectrum(sp).ratios["NAA/Cr"] - 1.5) < 0.15

    q = tmp_path / "note.dcm"
    write_dicom_mrs(q, drop_te=True, slabs=False)
    sp2 = parse_mrs_file(q)[0][0]  # must not crash without TE / localization
    assert sp2.te_ms > 0


def test_siemens_rda(tmp_path: Path) -> None:
    p = tmp_path / "svs.rda"
    write_rda(p)
    spectra, _, _ = discover_mrs_in_path(tmp_path)
    assert len(spectra) == 1
    sp = spectra[0]
    assert sp.modality_kind == "SIEMENS_RDA"
    assert abs(sp.te_ms - 30.0) < 0.1
    assert np.isfinite(sp.signal).all()
    assert sp.geometry is not None and np.allclose(sp.geometry.center_lps, (-12.0, 5.0, 30.0))
    assert abs(fit_spectrum(sp).ratios["NAA/Cr"] - 1.5) < 0.1


def test_philips_sdat_spar(tmp_path: Path) -> None:
    write_sdat(tmp_path / "case")
    spectra, _, _ = discover_mrs_in_path(tmp_path)
    assert len(spectra) == 1  # SDAT + SPAR counted once
    sp = spectra[0]
    assert sp.modality_kind == "PHILIPS_SDAT"
    assert abs(sp.te_ms - 144.0) < 0.1
    assert abs(fit_spectrum(sp).ratios["NAA/Cr"] - 1.5) < 0.1


def test_csi_only_pipeline(tmp_path: Path) -> None:
    fids = [synth_fid() for _ in range(16)]
    write_dicom_mrs(tmp_path / "csi.dcm", fids=fids, rows=4, cols=4)
    res = run_mrs_pipeline(tmp_path, tmp_path / "out", auto_find_anatomy=False)
    assert len(res.csi_grids) == 1
    assert len(res.groups) == 16
    assert res.html_report and res.html_report.is_file()
    assert "csiCanvas" in res.html_report.read_text(encoding="utf-8")


def test_language_selection() -> None:
    assert normalize_lang(None) == "en"
    assert normalize_lang("ru-RU") == "ru"
    assert normalize_lang("EN") == "en"
    assert lang_from_request({}) == "en"
    assert lang_from_request({"lang": "ru"}) == "ru"
    assert lang_from_request({"params": {"lang": "ru"}}) == "ru"


def _run_adapter(study: Path, out: Path, lang: str | None) -> list[dict]:
    req: dict = {"series": [{"role": "mrs", "folder": str(study)}]}
    if lang is not None:
        req["lang"] = lang
    proc = subprocess.run(
        [sys.executable, str(ROOT / "host_adapter.py"), "--host-mode", "--request", json.dumps(req), "--output", str(out)],
        capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]


def test_host_adapter_english_default_and_russian(tmp_path: Path) -> None:
    study = tmp_path / "study"
    study.mkdir()
    write_dicom_mrs(study / "a.dcm")
    write_dicom_mrs(study / "b.dcm", te=144.0)

    events = _run_adapter(study, tmp_path / "en", None)
    labels = [e.get("label", "") + e.get("message", "") for e in events]
    assert any(e.get("type") == "done" and e.get("code") == 0 for e in events)
    assert not any(CYRILLIC.search(x) for x in labels)
    report = (tmp_path / "en" / "mrs-analysis" / "mrs_report.html").read_text(encoding="utf-8")
    assert '<html lang="en">' in report and not CYRILLIC.search(report)

    events_ru = _run_adapter(study, tmp_path / "ru", "ru")
    assert any(CYRILLIC.search(e.get("message", "")) for e in events_ru if e.get("type") == "progress")
    report_ru = (tmp_path / "ru" / "mrs-analysis" / "mrs_report.html").read_text(encoding="utf-8")
    assert '<html lang="ru">' in report_ru
    view_ru = json.loads((tmp_path / "ru" / "mrs-analysis" / "mrs_view.json").read_text(encoding="utf-8"))
    assert view_ru["lang"] == "ru"
