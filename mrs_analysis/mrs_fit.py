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
