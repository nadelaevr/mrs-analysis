"""Spectral preprocessing, baseline correction, Pseudo-Voigt fitting, H2O normalization & QC."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve

from .mrs_parser import RawSpectrum, VoxelGroup


@dataclass
class PeakSpec:
    name: str
    center_ppm: float
    min_ppm: float
    max_ppm: float
    min_fwhm: float
    max_fwhm: float
    allow_negative: bool = False
    is_doublet: bool = False
    doublet_sep_ppm: float = 0.055  # 7 Hz / 127.77 MHz at 3T


@dataclass
class FittedPeak:
    name: str
    center_ppm: float
    amplitude: float
    fwhm_ppm: float
    eta: float
    area: float
    crlb_pct: float | None = None
    curve: np.ndarray = field(default_factory=lambda: np.array([]))


@dataclass
class SpectrumFitResult:
    raw: RawSpectrum
    ppm_cal: np.ndarray
    ppm_shift: float
    signal_raw: np.ndarray
    baseline: np.ndarray
    signal_corr: np.ndarray  # baseline-corrected
    fit_curve: np.ndarray
    residual: np.ndarray
    peaks: dict[str, FittedPeak]
    ratios: dict[str, float | None]  # NAA/Cr, Cho/Cr, Cho/NAA, mI/Cr, Lac/Cr, Lip/Cr, Glx/Cr
    water_conc: dict[str, float | None]  # H2O-normalized concentrations (i.u.)
    cr_scale: float  # factor to divide signal_corr by for Cr=1 display
    water_scale: float | None  # factor to multiply signal_corr by for H2O-corrected display
    snr_naa: float
    noise_std: float
    r2_fit: float
    fwhm_naa_hz: float
    quality_grade: str  # "Отличное", "Удовлетворительное", "Низкое"
    quality_color: str  # hex color
    lac_inverted: bool = False


@dataclass
class VoxelComparison:
    lesion_voxel_id: int
    normal_voxel_id: int
    te_ms: float
    lesion_label: str
    normal_label: str
    ratio_deltas_pct: dict[str, float | None]
    water_deltas_pct: dict[str, float | None]
    h2o_delta_pct: float | None


def _asls_baseline(
    y: np.ndarray,
    lam: float = 1e5,
    p: float = 0.015,
    niter: int = 12,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Asymmetric Least Squares baseline estimation (Eilers & Boelens 2005)."""
    n = len(y)
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
    dtd = lam * (d2.T @ d2)
    w = np.ones(n, dtype=np.float64)
    if mask is not None:
        w = np.where(mask, w, 0.0)
    z = y.copy()
    for _ in range(niter):
        w_mat = sparse.spdiags(w, 0, n, n, format="csc")
        z = spsolve(w_mat + dtd, w * y)
        w_new = np.where(y > z, p, 1.0 - p)
        if mask is not None:
            w_new = np.where(mask, w_new, 0.0)
        w = w_new
    return z


def _calibrate_ppm(ppm: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, float]:
    """Auto-calibrate ppm axis within +/-0.15 ppm by aligning NAA (2.02), Cr (3.03), Cho (3.22)."""
    # Quick local baseline removal for peak alignment
    sig_smooth = signal - np.percentile(signal[(ppm >= 0.4) & (ppm <= 4.1)], 15)
    sig_pos = np.maximum(sig_smooth, 0.0)
    shifts = np.linspace(-0.15, 0.15, 301)
    anchors = [(2.02, 1.2), (3.03, 1.0), (3.22, 1.0)]
    sigma = 0.045
    best_shift = 0.0
    best_score = -np.inf
    for sh in shifts:
        p = ppm + sh
        tmpl = np.zeros_like(p)
        for center, weight in anchors:
            tmpl += weight * np.exp(-0.5 * ((p - center) / sigma) ** 2)
        score = float(np.dot(sig_pos, tmpl))
        if score > best_score:
            best_score = score
            best_shift = float(sh)
    return ppm + best_shift, best_shift


def _pseudo_voigt(x: np.ndarray, center: float, amp: float, fwhm: float, eta: float) -> np.ndarray:
    gamma = max(fwhm * 0.5, 1e-4)
    dx = (x - center) / gamma
    lorentz = 1.0 / (1.0 + dx * dx)
    gauss = np.exp(-math.log(2.0) * dx * dx)
    return amp * (eta * lorentz + (1.0 - eta) * gauss)


def _pseudo_voigt_area(amp: float, fwhm: float, eta: float) -> float:
    gamma = max(fwhm * 0.5, 1e-4)
    return float(amp * gamma * (eta * math.pi + (1.0 - eta) * math.sqrt(math.pi / math.log(2.0))))


def _build_peak_specs(te_ms: float, freq_mhz: float) -> list[PeakSpec]:
    is_short = te_ms <= 60.0
    is_mid = 115.0 <= te_ms <= 165.0
    j_sep = 7.0 / max(freq_mhz, 40.0)  # ~0.055 ppm at 3T, ~0.11 ppm at 1.5T

    specs = [
        PeakSpec("Cr2", 3.91, 3.85, 3.97, 0.04, 0.16),
        PeakSpec("mI", 3.56, 3.50, 3.63, 0.04, 0.18),
        PeakSpec("Cho", 3.22, 3.17, 3.27, 0.04, 0.16),
        PeakSpec("Cr", 3.03, 2.98, 3.08, 0.04, 0.16),
        PeakSpec("NAA", 2.02, 1.97, 2.07, 0.04, 0.16),
        PeakSpec(
            "Lac",
            1.33,
            1.27,
            1.39,
            0.035,
            0.14,
            allow_negative=is_mid,
            is_doublet=True,
            doublet_sep_ppm=j_sep,
        ),
        PeakSpec("Lip13", 1.30, 1.20, 1.42, 0.14, 0.45),
        PeakSpec("Lip09", 0.90, 0.80, 1.00, 0.08, 0.35),
    ]
    if is_short:
        specs.extend(
            [
                PeakSpec("Glx_a", 3.75, 3.69, 3.82, 0.05, 0.22),
                PeakSpec("Glx_b", 2.38, 2.26, 2.48, 0.06, 0.28),
                PeakSpec("Glx_c", 2.16, 2.09, 2.25, 0.05, 0.24),
            ]
        )
    return specs


def fit_spectrum(
    spec: RawSpectrum,
    baseline_smooth: float = 1.0,
    water_correction: bool = True,
) -> SpectrumFitResult:
    """Calibrate ppm, remove baseline, fit Pseudo-Voigt metabolite peaks, compute ratios & QC."""
    ppm_cal, ppm_shift = _calibrate_ppm(spec.ppm, spec.signal)
    sig_raw = spec.signal.astype(np.float64).copy()

    # Work in clinical window for baseline + fitting
    is_mid = 115.0 <= spec.te_ms <= 165.0
    fit_mask = (ppm_cal >= 0.50) & (ppm_cal <= 4.15)
    # Exclude >4.25 ppm residual water tail from baseline estimation
    bl_mask = (ppm_cal >= 0.05) & (ppm_cal <= 4.22)
    if is_mid:
        # Protect potential inverted Lactate doublet (1.18 - 1.48 ppm) from baseline pull
        bl_mask = bl_mask & ~((ppm_cal >= 1.18) & (ppm_cal <= 1.48))

    lam = 1e5 * (max(0.1, float(baseline_smooth)) ** 2)
    p_asym = 0.015 if not is_mid else 0.03
    baseline = _asls_baseline(sig_raw, lam=lam, p=p_asym, niter=12, mask=bl_mask)
    sig_corr = sig_raw - baseline

    # Suppress residual water tail beyond 4.25 ppm for clean visualization
    water_tail = ppm_cal > 4.25
    if np.any(water_tail):
        taper = np.exp(-((ppm_cal[water_tail] - 4.25) / 0.12) ** 2)
        sig_corr[water_tail] *= taper

    x_fit = ppm_cal[fit_mask]
    y_fit = sig_corr[fit_mask]
    y_scale = max(float(np.max(np.abs(y_fit))), 1.0)
    y_norm = y_fit / y_scale

    specs = _build_peak_specs(spec.te_ms, spec.imaging_freq_mhz)
    n_peaks = len(specs)

    # Parameter vector: [amp_0, center_0, fwhm_0, eta_0, ...]
    p0 = []
    lb = []
    ub = []
    for ps in specs:
        near = (x_fit >= ps.min_ppm) & (x_fit <= ps.max_ppm)
        if np.any(near):
            if ps.allow_negative:
                min_v = float(np.min(y_norm[near]))
                max_v = float(np.max(y_norm[near]))
                init_a = min_v if abs(min_v) > abs(max_v) * 0.7 else max(0.0, max_v * 0.2)
            else:
                init_a = max(0.02, float(np.max(y_norm[near])) * 0.85)
        else:
            init_a = 0.05
        init_fwhm = 0.5 * (ps.min_fwhm + ps.max_fwhm) * 0.7
        init_fwhm = max(ps.min_fwhm, min(ps.max_fwhm, init_fwhm))
        p0.extend([init_a, ps.center_ppm, init_fwhm, 0.5])
        lb.extend([-1.5 if ps.allow_negative else 0.0, ps.min_ppm, ps.min_fwhm, 0.0])
        ub.extend([1.8, ps.max_ppm, ps.max_fwhm, 1.0])

    def eval_model(params: np.ndarray, x: np.ndarray) -> np.ndarray:
        total = np.zeros_like(x)
        for i, ps in enumerate(specs):
            a, c, w, eta = params[4 * i : 4 * i + 4]
            if ps.is_doublet:
                half = 0.5 * ps.doublet_sep_ppm
                total += 0.5 * _pseudo_voigt(x, c - half, a, w, eta)
                total += 0.5 * _pseudo_voigt(x, c + half, a, w, eta)
            else:
                total += _pseudo_voigt(x, c, a, w, eta)
        return total

    res = least_squares(
        lambda p: eval_model(p, x_fit) - y_norm,
        x0=np.array(p0, dtype=np.float64),
        bounds=(np.array(lb, dtype=np.float64), np.array(ub, dtype=np.float64)),
        method="trf",
        max_nfev=1500,
    )

    opt = res.x
    fit_full = eval_model(opt, ppm_cal) * y_scale
    resid_full = sig_corr - fit_full

    # Estimate CRLB (%) from Jacobian covariance
    crlb_amps: list[float | None] = [None] * n_peaks
    try:
        j_mat = res.jac
        dof = max(1, len(y_norm) - len(opt))
        s2 = float(np.sum(res.fun**2)) / dof
        jtj = j_mat.T @ j_mat
        cov = np.linalg.pinv(jtj) * s2
        for i in range(n_peaks):
            amp = abs(float(opt[4 * i]))
            se = math.sqrt(max(0.0, float(cov[4 * i, 4 * i])))
            if amp > 1e-4:
                crlb_amps[i] = min(999.0, 100.0 * se / amp)
    except Exception:
        pass

    peaks: dict[str, FittedPeak] = {}
    for i, ps in enumerate(specs):
        a, c, w, eta = opt[4 * i : 4 * i + 4]
        a_real = float(a) * y_scale
        if ps.is_doublet:
            half = 0.5 * ps.doublet_sep_ppm
            curve = (
                0.5 * _pseudo_voigt(ppm_cal, c - half, a_real, w, eta)
                + 0.5 * _pseudo_voigt(ppm_cal, c + half, a_real, w, eta)
            )
        else:
            curve = _pseudo_voigt(ppm_cal, c, a_real, w, eta)
        area = _pseudo_voigt_area(a_real, float(w), float(eta))
        peaks[ps.name] = FittedPeak(
            name=ps.name,
            center_ppm=float(c),
            amplitude=a_real,
            fwhm_ppm=float(w),
            eta=float(eta),
            area=area,
            crlb_pct=crlb_amps[i],
            curve=curve,
        )

    # Combine Glx sub-peaks if present
    glx_area = sum(peaks[k].area for k in ("Glx_a", "Glx_b", "Glx_c") if k in peaks)
    lip_area = sum(peaks[k].area for k in ("Lip13", "Lip09") if k in peaks)

    # Use peak heights (matching GE PROBE-SV clinical convention) OR areas;
    # GE PROBE-SV (0043,1093/1094) reports height-weighted amplitudes, which match
    # our Pseudo-Voigt peak amplitudes closely; let's compute ratios from fitted
    # amplitudes for Cr/NAA/Cho/mI and areas for broad Glx/Lip.
    naa_a = max(peaks["NAA"].amplitude, 1e-6)
    cr_a = max(peaks["Cr"].amplitude, 1e-6)
    cho_a = max(peaks["Cho"].amplitude, 1e-6)
    mi_a = peaks["mI"].amplitude if "mI" in peaks else 0.0
    lac_a = peaks["Lac"].amplitude if "Lac" in peaks else 0.0

    cr_area = max(peaks["Cr"].area, 1e-6)

    ratios: dict[str, float | None] = {
        "NAA/Cr": naa_a / cr_a,
        "Cho/Cr": cho_a / cr_a,
        "Cho/NAA": cho_a / naa_a,
        "mI/Cr": (mi_a / cr_a) if spec.te_ms <= 60.0 and mi_a > 0 else None,
        "Lac/Cr": lac_a / cr_a,
        "Lip/Cr": lip_area / cr_area,
        "Glx/Cr": (glx_area / cr_area) if spec.te_ms <= 60.0 else None,
    }

    # Water-corrected concentrations (using unsuppressed H2O from GE (0043,1093))
    # Institutional units scaled by 1e4 so normal WM Cr ~ 5-8 i.u., NAA ~ 10-14 i.u.
    water_conc: dict[str, float | None] = {
        "NAA/H2O": None,
        "Cr/H2O": None,
        "Cho/H2O": None,
        "mI/H2O": None,
    }
    water_scale: float | None = None
    h2o = spec.ge_ref.h2o
    ge_cr = spec.ge_ref.cr
    if water_correction and h2o is not None and h2o > 0 and ge_cr is not None and ge_cr > 0:
        # True Cr/H2O in institutional units (x1e4)
        cr_h2o = (ge_cr / h2o) * 1e4
        water_conc["Cr/H2O"] = cr_h2o
        water_conc["NAA/H2O"] = cr_h2o * (ratios["NAA/Cr"] or 0.0)
        water_conc["Cho/H2O"] = cr_h2o * (ratios["Cho/Cr"] or 0.0)
        if ratios["mI/Cr"] is not None:
            water_conc["mI/H2O"] = cr_h2o * ratios["mI/Cr"]
        # Factor converting signal_corr to H2O-normalized units
        water_scale = cr_h2o / cr_a

    # SNR & R^2
    noise_win = ((ppm_cal >= 0.0) & (ppm_cal <= 0.55)) | ((ppm_cal >= 3.98) & (ppm_cal <= 4.18))
    noise_vals = resid_full[noise_win] if np.sum(noise_win) >= 10 else resid_full[fit_mask]
    mad = float(np.median(np.abs(noise_vals - np.median(noise_vals))))
    noise_std = max(1.4826 * mad, 1e-3)
    snr_naa = float(naa_a / noise_std)

    ss_res = float(np.sum((y_fit - fit_full[fit_mask]) ** 2))
    ss_tot = float(np.sum((y_fit - np.mean(y_fit)) ** 2))
    r2_fit = max(0.0, 1.0 - ss_res / max(ss_tot, 1e-9))

    fwhm_naa_hz = peaks["NAA"].fwhm_ppm * spec.imaging_freq_mhz

    # Quality badge
    fwhm_ok = (spec.prescan.fwhm_hz is None) or (spec.prescan.fwhm_hz <= 10.0)
    fwhm_mid = (spec.prescan.fwhm_hz is None) or (spec.prescan.fwhm_hz <= 15.0)
    ws_ok = (spec.prescan.water_supp_pct is None) or (spec.prescan.water_supp_pct >= 95.0)
    ws_mid = (spec.prescan.water_supp_pct is None) or (spec.prescan.water_supp_pct >= 90.0)

    if fwhm_ok and ws_ok and snr_naa >= 10.0 and r2_fit >= 0.85:
        q_grade, q_color = "Отличное", "#22c55e"
    elif fwhm_mid and ws_mid and snr_naa >= 5.0 and r2_fit >= 0.65:
        q_grade, q_color = "Удовлетворительное", "#f59e0b"
    else:
        q_grade, q_color = "Низкое", "#ef4444"

    lac_inverted = bool(is_mid and lac_a < -0.15 * cr_a)

    return SpectrumFitResult(
        raw=spec,
        ppm_cal=ppm_cal,
        ppm_shift=ppm_shift,
        signal_raw=sig_raw,
        baseline=baseline,
        signal_corr=sig_corr,
        fit_curve=fit_full,
        residual=resid_full,
        peaks=peaks,
        ratios=ratios,
        water_conc=water_conc,
        cr_scale=cr_a,
        water_scale=water_scale,
        snr_naa=snr_naa,
        noise_std=noise_std,
        r2_fit=r2_fit,
        fwhm_naa_hz=fwhm_naa_hz,
        quality_grade=q_grade,
        quality_color=q_color,
        lac_inverted=lac_inverted,
    )


def compare_voxel_groups(
    groups: list[VoxelGroup],
    fits_by_series: dict[str, SpectrumFitResult],
) -> tuple[dict[int, str], list[VoxelComparison]]:
    """Identify likely lesion vs reference voxel and compute pairwise delta% per TE."""
    roles: dict[int, str] = {}
    comparisons: list[VoxelComparison] = []
    if len(groups) < 2:
        if len(groups) == 1:
            roles[groups[0].voxel_id] = "Исследуемый воксель"
        return roles, comparisons

    # Pathology score per voxel: higher Cho/NAA, higher Cho/Cr, lower NAA/Cr, higher mI/Cr
    scores: dict[int, float] = {}
    for g in groups:
        s_vals = []
        for sp in g.spectra:
            fr = fits_by_series.get(sp.series_uid)
            if fr is None:
                continue
            cho_naa = fr.ratios.get("Cho/NAA") or 0.0
            cho_cr = fr.ratios.get("Cho/Cr") or 0.0
            naa_cr = fr.ratios.get("NAA/Cr") or 1.5
            mi_cr = fr.ratios.get("mI/Cr") or 0.5
            s_vals.append(2.5 * cho_naa + 1.2 * cho_cr - 0.8 * naa_cr + 0.6 * mi_cr)
        scores[g.voxel_id] = float(np.mean(s_vals)) if s_vals else 0.0

    ordered = sorted(groups, key=lambda g: scores[g.voxel_id], reverse=True)
    lesion = ordered[0]
    normal = ordered[-1]
    roles[lesion.voxel_id] = "Очаг (вероятная патология)"
    roles[normal.voxel_id] = "Контралатеральная норма"
    for g in ordered[1:-1]:
        roles[g.voxel_id] = "Дополнительный воксель"

    # Match spectra by TE (within 15 ms)
    for sp_l in lesion.spectra:
        fr_l = fits_by_series.get(sp_l.series_uid)
        if fr_l is None:
            continue
        best_n = min(
            normal.spectra,
            key=lambda sp_n: abs(sp_n.te_ms - sp_l.te_ms),
            default=None,
        )
        if best_n is None or abs(best_n.te_ms - sp_l.te_ms) > 15.0:
            continue
        fr_n = fits_by_series.get(best_n.series_uid)
        if fr_n is None:
            continue

        r_deltas: dict[str, float | None] = {}
        for k in ("NAA/Cr", "Cho/Cr", "Cho/NAA", "mI/Cr", "Lac/Cr", "Lip/Cr"):
            vl = fr_l.ratios.get(k)
            vn = fr_n.ratios.get(k)
            if vl is not None and vn is not None and abs(vn) > 1e-4:
                r_deltas[k] = 100.0 * (vl - vn) / abs(vn)
            else:
                r_deltas[k] = None

        w_deltas: dict[str, float | None] = {}
        for k in ("NAA/H2O", "Cr/H2O", "Cho/H2O", "mI/H2O"):
            vl = fr_l.water_conc.get(k)
            vn = fr_n.water_conc.get(k)
            if vl is not None and vn is not None and abs(vn) > 1e-4:
                w_deltas[k] = 100.0 * (vl - vn) / abs(vn)
            else:
                w_deltas[k] = None

        h2o_l = fr_l.raw.ge_ref.h2o
        h2o_n = fr_n.raw.ge_ref.h2o
        h2o_delta = (
            100.0 * (h2o_l - h2o_n) / h2o_n
            if (h2o_l is not None and h2o_n is not None and h2o_n > 0)
            else None
        )

        comparisons.append(
            VoxelComparison(
                lesion_voxel_id=lesion.voxel_id,
                normal_voxel_id=normal.voxel_id,
                te_ms=sp_l.te_ms,
                lesion_label=lesion.label,
                normal_label=normal.label,
                ratio_deltas_pct=r_deltas,
                water_deltas_pct=w_deltas,
                h2o_delta_pct=h2o_delta,
            )
        )

    return roles, comparisons


@dataclass
class LactateAnalysis:
    voxel_id: int
    voxel_label: str
    has_te35: bool
    has_te144: bool
    lac_pos_te35_cr: float | None
    lac_inv_te144_cr: float | None  # positive depth of inverted peak (rel. to Cr)
    lac_inv_snr: float | None
    lip09_te35_cr: float | None
    lip13_te35_cr: float | None
    ala_inv_te144_snr: float | None
    alanine_detected: bool
    status: str          # short Russian label
    severity: str        # "normal", "warning", "alert"
    color: str           # hex
    explanation: str     # clinical Russian explanation


def cho_naa_grade(val: float | None) -> tuple[str, str]:
    if val is None or not np.isfinite(val):
        return "Нет данных", "#94a3b8"
    if val < 0.60:
        return "Норма", "#22c55e"
    if val < 1.00:
        return "Погранично", "#f59e0b"
    if val < 1.50:
        return "Повышено", "#f97316"
    return "Выраженно повышено", "#ef4444"


def analyze_lactate_and_lipids(
    groups: list[VoxelGroup],
    fits_by_series: dict[str, SpectrumFitResult],
) -> dict[int, LactateAnalysis]:
    """Analyze TE 35 <-> TE 144 Lactate inversion (1.33 ppm), Alanine (1.48 ppm), and Lipids (0.9/1.3 ppm)."""
    out: dict[int, LactateAnalysis] = {}
    for g in groups:
        fr35 = None
        fr144 = None
        for sp in g.spectra:
            fr = fits_by_series.get(sp.series_uid)
            if fr is None:
                continue
            if sp.te_ms <= 60.0 and fr35 is None:
                fr35 = fr
            elif 115.0 <= sp.te_ms <= 165.0 and fr144 is None:
                fr144 = fr

        lac_pos_35: float | None = None
        lip09_35: float | None = None
        lip13_35: float | None = None
        if fr35 is not None:
            cr35 = max(fr35.cr_scale, 1e-6)
            w_lac = (fr35.ppm_cal >= 1.24) & (fr35.ppm_cal <= 1.42)
            w_lip09 = (fr35.ppm_cal >= 0.80) & (fr35.ppm_cal <= 1.02)
            if np.any(w_lac):
                lac_pos_35 = float(max(0.0, np.max(fr35.signal_corr[w_lac])) / cr35)
            if np.any(w_lip09):
                lip09_35 = float(max(0.0, np.max(fr35.signal_corr[w_lip09])) / cr35)
            if "Lip13" in fr35.peaks:
                lip13_35 = float(max(0.0, fr35.peaks["Lip13"].amplitude) / cr35)

        lac_inv_144: float | None = None
        lac_inv_snr: float | None = None
        ala_inv_snr: float | None = None
        if fr144 is not None:
            cr144 = max(fr144.cr_scale, 1e-6)
            nstd = max(fr144.noise_std, 1e-3)
            w_lac = (fr144.ppm_cal >= 1.22) & (fr144.ppm_cal <= 1.42)
            if np.any(w_lac):
                min_val = float(np.min(fr144.signal_corr[w_lac]))
                depth = max(0.0, -min_val)
                lac_inv_144 = depth / cr144
                lac_inv_snr = depth / nstd
            w_ala = (fr144.ppm_cal >= 1.43) & (fr144.ppm_cal <= 1.55)
            if np.any(w_ala):
                ala_depth = max(0.0, -float(np.min(fr144.signal_corr[w_ala])))
                ala_inv_snr = ala_depth / nstd

        ala_det = bool(ala_inv_snr is not None and ala_inv_snr >= 3.2 and (lac_inv_snr is None or ala_inv_snr > lac_inv_snr * 0.9))

        # Classification
        has_inv = bool(fr144 is not None and lac_inv_snr is not None and lac_inv_144 is not None and lac_inv_snr >= 2.5 and lac_inv_144 >= 0.10)
        has_lip09 = bool(lip09_35 is not None and lip09_35 >= 0.25)
        has_pos13 = bool(lac_pos_35 is not None and lac_pos_35 >= 0.18)

        if has_inv and has_lip09:
            status = "Смешанный Lac + Lip"
            severity, color = "alert", "#f97316"
            expl = (
                f"Инверсия на 1.33 ppm при TE 144 (глубина {lac_inv_144:.2f}×Cr, SNR {lac_inv_snr:.1f}) "
                f"подтверждает лактат; выраженный пик 0.9 ppm на TE 35 ({lip09_35:.2f}×Cr) указывает на сопутствующие липиды (некроз/миелин)."
            )
        elif has_inv:
            status = "Лактат подтверждён (инверсия TE 144)"
            severity, color = "alert", "#ef4444"
            expl = (
                f"Инвертированный дублет на 1.33 ppm при TE 144 мс (глубина {lac_inv_144:.2f}×Cr, SNR {lac_inv_snr:.1f}) "
                f"подтверждает лактат (анаэробный гликолиз / гипоксия / высокозлокачественный процесс)."
            )
        elif has_lip09 or has_pos13:
            if fr144 is not None:
                status = "Преимущественно липиды (без инверсии TE 144)"
                severity, color = "warning", "#f59e0b"
                expl = (
                    f"Пик в области 0.9–1.3 ppm на TE 35 (Lip 0.9={lip09_35 or 0:.2f}×Cr, 1.3 ppm={lac_pos_35 or 0:.2f}×Cr) "
                    f"не даёт достоверной инверсии на TE 144 (SNR_inv={lac_inv_snr or 0:.1f}), что характерно для липидов."
                )
            else:
                status = "Пик 1.3 ppm (нужен TE 144 для Lac/Lip)"
                severity, color = "warning", "#f59e0b"
                expl = "Выявлен сигнал в области 0.9–1.3 ppm на TE 35; для разделения лактата и липидов требуется TE 144 мс."
        else:
            status = "Не выявлен"
            severity, color = "normal", "#22c55e"
            expl = "Значимых пиков лактата (1.33 ppm) и свободных липидов (0.9 ppm) не определяется."

        if ala_det:
            expl += f" Внимание: отмечен инвертированный сигнал на 1.48 ppm (SNR {ala_inv_snr:.1f}) — возможен аланин (маркер менингиомы)."

        out[g.voxel_id] = LactateAnalysis(
            voxel_id=g.voxel_id,
            voxel_label=g.label,
            has_te35=fr35 is not None,
            has_te144=fr144 is not None,
            lac_pos_te35_cr=lac_pos_35,
            lac_inv_te144_cr=lac_inv_144,
            lac_inv_snr=lac_inv_snr,
            lip09_te35_cr=lip09_35,
            lip13_te35_cr=lip13_35,
            ala_inv_te144_snr=ala_inv_snr,
            alanine_detected=ala_det,
            status=status,
            severity=severity,
            color=color,
            explanation=expl,
        )
    return out


def build_clinical_flags(
    groups: list[VoxelGroup],
    fits_by_series: dict[str, SpectrumFitResult],
    roles: dict[int, str],
    comparisons: list[VoxelComparison],
    lactate_map: dict[int, LactateAnalysis],
) -> list[dict[str, str]]:
    """Generate structured clinical flags (severity, title, text) for UI & protocol."""
    flags: list[dict[str, str]] = []

    for g in groups:
        role = roles.get(g.voxel_id, "")
        for sp in g.spectra:
            fr = fits_by_series.get(sp.series_uid)
            if fr is None:
                continue
            cn = fr.ratios.get("Cho/NAA")
            if cn is not None and cn >= 1.0:
                grade, col = cho_naa_grade(cn)
                flags.append({
                    "severity": "alert" if cn >= 1.5 else "warning",
                    "color": col,
                    "title": f"{g.label} (TE {sp.te_ms:.0f}): Cho/NAA = {cn:.2f} — {grade}",
                    "text": "Повышение индекса Cho/NAA указывает на пролиферативную/мембранную активность и снижение нейрональной плотности.",
                })
            mi = fr.ratios.get("mI/Cr")
            if sp.te_ms <= 60.0 and mi is not None and mi >= 0.70:
                flags.append({
                    "severity": "warning",
                    "color": "#c084fc",
                    "title": f"{g.label} (TE {sp.te_ms:.0f}): mI/Cr = {mi:.2f}",
                    "text": "Повышение мио-инозитола характерно для глиоза / астроцитарной пролиферации (часто при глиомах низкой степени).",
                })

        la = lactate_map.get(g.voxel_id)
        if la and la.severity != "normal":
            flags.append({
                "severity": la.severity,
                "color": la.color,
                "title": f"{g.label}: {la.status}",
                "text": la.explanation,
            })

    # H2O / Cr drop warning from comparison
    for comp in comparisons:
        cr_w = comp.water_deltas_pct.get("Cr/H2O")
        h2o_d = comp.h2o_delta_pct
        if cr_w is not None and cr_w < -20.0:
            h2o_txt = f" при росте сигнала H2O на {h2o_d:+.0f}% (отёк/тканевые изменения)" if h2o_d is not None and h2o_d > 15.0 else ""
            flags.append({
                "severity": "warning",
                "color": "#38bdf8",
                "title": f"Поправка на воду (TE {comp.te_ms:.0f}): Cr/H2O {cr_w:+.0f}%",
                "text": (
                    f"В {comp.lesion_label} концентрация Cr/H2O снижена на {abs(cr_w):.0f}%{h2o_txt}; "
                    f"рост отношения Cho/Cr частично обусловлен падением креатина — оценивайте также Cho/H2O и NAA/H2O."
                ),
            })
            break

    return flags
