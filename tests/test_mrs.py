"""Unit tests for mrs-analysis (synthetic PROBE-SV TE=35/144 + inverted Lac + CSI)."""

from __future__ import annotations

import numpy as np

from mrs_analysis.mrs_fit import compare_voxel_groups, fit_spectrum
from mrs_analysis.mrs_parser import GERefQuant, PrescanQuality, RawSpectrum, VoxelGeometry, extract_probe_sv_curve, group_spectra_by_voxel


def _synth_spectrum(te_ms: float, naa: float, cr: float, cho: float, mi: float, lac: float = 0.0, shift: float = 0.04) -> tuple[np.ndarray, np.ndarray]:
    ppm = np.linspace(4.3, -0.5, 512)
    p = ppm - shift
    y = np.zeros_like(p)
    for center, amp, w in [
        (3.56, mi, 0.07),
        (3.22, cho, 0.06),
        (3.03, cr, 0.06),
        (2.02, naa, 0.06),
    ]:
        y += amp / (1.0 + ((p - center) / (0.5 * w)) ** 2)
    if lac != 0.0:
        y += 0.5 * lac / (1.0 + ((p - 1.303) / 0.03) ** 2)
        y += 0.5 * lac / (1.0 + ((p - 1.357) / 0.03) ** 2)
    # Mild smooth baseline + low noise
    y += 12.0 + 3.0 * np.sin(p)
    rng = np.random.default_rng(42)
    y += rng.normal(0.0, 0.8, size=len(p))
    return ppm, y


def test_probe_sv_pixel_extraction() -> None:
    px = np.zeros((512, 512), dtype=np.int16)
    # Draw axis at y=460 with 5 major ticks at 4.0, 3.0, 2.0, 1.0, 0.0
    px[460, :] = 400
    for tx in (31, 135, 240, 344, 449):
        px[456:465, tx] = 400
    # Draw synthetic curve with NAA peak near x=238 (2.02 ppm)
    xs = np.arange(512)
    y_sig = 380 - np.rint(200 * np.exp(-0.5 * ((xs - 238) / 6.0) ** 2)).astype(int)
    px[y_sig, xs] = 200

    ppm, sig = extract_probe_sv_curve(px)
    assert len(ppm) == 512
    peak_ppm = ppm[int(np.argmax(sig))]
    assert abs(peak_ppm - 2.02) < 0.05


def test_fit_te35_and_te144_inverted_lactate() -> None:
    ppm35, sig35 = _synth_spectrum(35.0, naa=110.0, cr=95.0, cho=105.0, mi=70.0, shift=0.04)
    sp35 = RawSpectrum(
        source_path="s1.dcm", series_number=11, series_description="PROBE-SV 35",
        series_uid="u1", study_uid="st1", modality_kind="GE_PROBE_SV",
        te_ms=35.0, tr_ms=1500.0, imaging_freq_mhz=127.77, bandwidth_hz=5000.0,
        ppm=ppm35, signal=sig35,
        geometry=VoxelGeometry((-10.0, 10.0, 85.0), (16.0, 22.0, 19.0)),
        prescan=PrescanQuality(fwhm_hz=4.0, water_supp_pct=98.0),
        ge_ref=GERefQuant(naa=79.0, cr=69.5, cho=72.0, mi=51.4, h2o=228000.0, naa_cr=1.14, cho_cr=1.04, mi_cr=0.74),
    )
    fr35 = fit_spectrum(sp35)
    assert abs(fr35.ppm_shift + 0.04) < 0.02
    assert abs(fr35.ratios["NAA/Cr"] - 110.0 / 95.0) < 0.15
    assert abs(fr35.ratios["Cho/Cr"] - 105.0 / 95.0) < 0.15
    assert fr35.water_conc["Cr/H2O"] is not None
    assert fr35.r2_fit > 0.90

    # TE=144 with inverted Lactate doublet
    ppm144, sig144 = _synth_spectrum(144.0, naa=90.0, cr=70.0, cho=100.0, mi=0.0, lac=-45.0, shift=0.03)
    sp144 = RawSpectrum(
        source_path="s2.dcm", series_number=12, series_description="PROBE-SV 144",
        series_uid="u2", study_uid="st1", modality_kind="GE_PROBE_SV",
        te_ms=144.0, tr_ms=1500.0, imaging_freq_mhz=127.77, bandwidth_hz=5000.0,
        ppm=ppm144, signal=sig144,
        geometry=VoxelGeometry((-10.0, 10.0, 85.0), (16.0, 22.0, 19.0)),
        prescan=PrescanQuality(fwhm_hz=4.0, water_supp_pct=98.0),
        ge_ref=GERefQuant(naa=41.0, cr=32.0, cho=45.6, h2o=92000.0),
    )
    fr144 = fit_spectrum(sp144)
    assert fr144.lac_inverted is True
    assert fr144.ratios["Cho/NAA"] > 1.0

    # Normal contralateral voxel
    ppm_n, sig_n = _synth_spectrum(35.0, naa=175.0, cr=100.0, cho=78.0, mi=50.0, shift=0.04)
    sp_n = RawSpectrum(
        source_path="s3.dcm", series_number=13, series_description="PROBE-SV 35",
        series_uid="u3", study_uid="st1", modality_kind="GE_PROBE_SV",
        te_ms=35.0, tr_ms=1500.0, imaging_freq_mhz=127.77, bandwidth_hz=5000.0,
        ppm=ppm_n, signal=sig_n,
        geometry=VoxelGeometry((28.0, 1.0, 82.0), (16.0, 22.0, 19.0)),
        prescan=PrescanQuality(fwhm_hz=6.0, water_supp_pct=97.0),
        ge_ref=GERefQuant(naa=139.0, cr=79.4, cho=61.8, mi=40.6, h2o=141000.0),
    )
    fr_n = fit_spectrum(sp_n)

    groups = group_spectra_by_voxel([sp35, sp144, sp_n])
    assert len(groups) == 2
    roles, comps = compare_voxel_groups(groups, {"u1": fr35, "u2": fr144, "u3": fr_n})
    assert "Очаг" in roles[1]
    assert "норма" in roles[2].lower()
    assert len(comps) == 1
    assert comps[0].ratio_deltas_pct["Cho/NAA"] > 50.0
