"""Parsers for MR spectroscopy data from GE, Siemens, Philips and other vendors.

Supported inputs:
- Standard DICOM MR Spectroscopy Storage (SOP Class 1.2.840.10008.5.1.4.1.1.4.2),
  including Enhanced MR Spectroscopy objects exported by Siemens, Philips and GE
  (single voxel or 2D/3D CSI; time-domain FIDs or frequency-domain spectra).
- GE PROBE-SV screen-save images (spectrum rendered into PixelData).
- GE CSI DICOM objects that carry (5600,0020) Spectroscopy Data.
- Siemens single-voxel ".rda" exports.
- Philips ".SDAT" / ".SPAR" pairs (single voxel or CSI).

GE P-files (".7") are not supported; export the spectroscopy series as DICOM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
from pydicom.dataset import Dataset

MRS_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.4.2"


@dataclass
class VoxelGeometry:
    """Voxel center and extents in DICOM LPS coordinates (mm)."""

    center_lps: tuple[float, float, float]
    size_mm: tuple[float, float, float]  # (RL, AP, SI)
    frame_of_reference_uid: str = ""

    @property
    def volume_cm3(self) -> float:
        return (self.size_mm[0] * self.size_mm[1] * self.size_mm[2]) / 1000.0

    @property
    def hemisphere(self) -> str:
        # DICOM LPS: +X = Left, -X = Right
        x = self.center_lps[0]
        if x > 4.0:
            return "Левое полушарие"
        if x < -4.0:
            return "Правое полушарие"
        return "Срединная локализация"

    def hemisphere_label(self, lang: str = "en") -> str:
        """Localized hemisphere name ("en" or "ru")."""
        from .i18n import hemisphere_text

        return hemisphere_text(self.center_lps[0], lang)

    @property
    def hemisphere_short(self) -> str:
        x = self.center_lps[0]
        if x > 4.0:
            return "L"
        if x < -4.0:
            return "R"
        return "M"


@dataclass
class PrescanQuality:
    fwhm_hz: float | None = None
    tg_or_flip: float | None = None
    water_supp_pct: float | None = None


@dataclass
class GERefQuant:
    naa: float | None = None
    cr: float | None = None
    cho: float | None = None
    mi: float | None = None
    h2o: float | None = None
    naa_cr: float | None = None
    cho_cr: float | None = None
    mi_cr: float | None = None
    h2o_cr: float | None = None


@dataclass
class RawSpectrum:
    """Single extracted MRS spectrum with metadata."""

    source_path: str
    series_number: int
    series_description: str
    series_uid: str
    study_uid: str
    modality_kind: str  # "GE_PROBE_SV", "DICOM_MRS", "GE_CSI_VOXEL"
    te_ms: float
    tr_ms: float
    imaging_freq_mhz: float
    bandwidth_hz: float
    ppm: np.ndarray  # descending ppm axis (e.g. 4.3 -> -0.6)
    signal: np.ndarray  # real absorption-mode spectrum
    geometry: VoxelGeometry | None = None
    prescan: PrescanQuality = field(default_factory=PrescanQuality)
    ge_ref: GERefQuant = field(default_factory=GERefQuant)
    patient_name: str = ""
    patient_id: str = ""
    study_date: str = ""
    manufacturer: str = ""
    grid_index: tuple[int, int, int] | None = None  # (row, col, slice) for CSI


@dataclass
class CSIGrid:
    """Multi-voxel 2D/3D CSI grid."""

    series_number: int
    series_description: str
    series_uid: str
    te_ms: float
    tr_ms: float
    imaging_freq_mhz: float
    shape: tuple[int, int, int]  # (rows, cols, slices)
    center_lps: tuple[float, float, float]
    fov_mm: tuple[float, float, float]
    frame_of_reference_uid: str
    voxels: list[RawSpectrum] = field(default_factory=list)


@dataclass
class VoxelGroup:
    """Group of spectra acquired at the same 3D voxel location (e.g. TE=35 & TE=144)."""

    voxel_id: int  # 1-based
    label: str  # e.g. "V1"
    geometry: VoxelGeometry | None
    spectra: list[RawSpectrum] = field(default_factory=list)


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_float_list(ds: Dataset, tag: tuple[int, int]) -> list[float]:
    if tag not in ds:
        return []
    val = ds[tag].value
    if isinstance(val, (list, tuple, pydicom.multival.MultiValue)):
        out = []
        for item in val:
            f = _safe_float(item)
            if f is not None:
                out.append(f)
        return out
    f = _safe_float(val)
    return [f] if f is not None else []


def is_mrs_dataset(ds: Dataset) -> bool:
    """Return True if a DICOM header represents GE PROBE-SV, GE CSI, or DICOM MRS."""
    sop = str(ds.get("SOPClassUID", ""))
    if sop == MRS_SOP_CLASS or (0x5600, 0x0020) in ds:
        return True
    # GE anatomical MR slices can carry empty/zero private tags (0043,108C/93/94),
    # so require non-empty quantitative spectro values or positive 3D voxel extents + spectro description.
    q_vals = _safe_float_list(ds, (0x0043, 0x1093))
    r_vals = _safe_float_list(ds, (0x0043, 0x1094))
    if len(q_vals) >= 4 and any(v > 0 for v in q_vals):
        return True
    if len(r_vals) >= 3 and any(v > 0 for v in r_vals):
        return True
    v8c = _safe_float_list(ds, (0x0043, 0x108C))
    if len(v8c) >= 6 and v8c[3] > 1.0 and v8c[4] > 1.0 and v8c[5] > 1.0:
        return True
    desc = str(ds.get("SeriesDescription", "")).upper()
    if any(k in desc for k in ("PROBE-SV", "PROBE_SV", "PRESSCSI", "3D CSI", "2D CSI", "SVS_", "SPECTRO")):
        img_type = [str(x).upper() for x in (ds.get("ImageType") or [])]
        if "SCREEN SAVE" in img_type or "SECONDARY" in img_type:
            return len(v8c) >= 6 or len(q_vals) >= 4
        return True
    return False


def _extract_ge_geometry(ds: Dataset) -> VoxelGeometry | None:
    for_uid = str(ds.get("FrameOfReferenceUID", ""))
    v8c = _safe_float_list(ds, (0x0043, 0x108C))
    if len(v8c) >= 6:
        return VoxelGeometry(
            center_lps=(v8c[0], v8c[1], v8c[2]),
            size_mm=(abs(v8c[3]), abs(v8c[4]), abs(v8c[5])),
            frame_of_reference_uid=for_uid,
        )
    # Fallback: (0019,10AF..10B4) = size_RL, size_AP, size_SI, R, A, S
    dx = _safe_float(ds.get((0x0019, 0x10AF)).value if (0x0019, 0x10AF) in ds else None)
    dy = _safe_float(ds.get((0x0019, 0x10B0)).value if (0x0019, 0x10B0) in ds else None)
    dz = _safe_float(ds.get((0x0019, 0x10B1)).value if (0x0019, 0x10B1) in ds else None)
    rx = _safe_float(ds.get((0x0019, 0x10B2)).value if (0x0019, 0x10B2) in ds else None)
    ry = _safe_float(ds.get((0x0019, 0x10B3)).value if (0x0019, 0x10B3) in ds else None)
    rz = _safe_float(ds.get((0x0019, 0x10B4)).value if (0x0019, 0x10B4) in ds else None)
    if None not in (dx, dy, dz, rx, ry, rz):
        # Convert RAS -> LPS by negating R and A
        return VoxelGeometry(
            center_lps=(-rx, -ry, rz),
            size_mm=(abs(dx), abs(dy), abs(dz)),
            frame_of_reference_uid=for_uid,
        )
    return None


def _extract_ge_prescan(ds: Dataset) -> PrescanQuality:
    vals = _safe_float_list(ds, (0x0043, 0x108E))
    return PrescanQuality(
        fwhm_hz=vals[0] if len(vals) >= 1 and vals[0] > 0 else None,
        tg_or_flip=vals[1] if len(vals) >= 2 else None,
        water_supp_pct=vals[2] if len(vals) >= 3 and 0 < vals[2] <= 100 else None,
    )


def _extract_ge_ref_quant(ds: Dataset) -> GERefQuant:
    q = _safe_float_list(ds, (0x0043, 0x1093))
    r = _safe_float_list(ds, (0x0043, 0x1094))

    def pos(arr: list[float], idx: int) -> float | None:
        if idx < len(arr) and arr[idx] > 0:
            return arr[idx]
        return None

    return GERefQuant(
        naa=pos(q, 0),
        cr=pos(q, 1),
        cho=pos(q, 2),
        mi=pos(q, 3),
        h2o=pos(q, 4),
        naa_cr=pos(r, 0),
        cho_cr=pos(r, 2),
        mi_cr=pos(r, 3),
        h2o_cr=pos(r, 4),
    )


def extract_probe_sv_curve(px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract (ppm, signal) from a GE PROBE-SV rendered PixelData image (typically 512x512).

    GE PROBE-SV stores a clean polyline trace (pixel value ~200) and a calibrated
    horizontal ppm axis with major ticks at 4.0, 3.0, 2.0, 1.0, 0.0 ppm (pixel value ~400).
    """
    if px.ndim > 2:
        px = px[0]
    h, w = px.shape
    uniq = np.unique(px)
    nonzero = uniq[uniq > 0]
    if len(nonzero) == 0:
        raise ValueError("GE PROBE-SV PixelData is empty (all zeros).")
    if len(uniq) > 32:
        raise ValueError(f"PixelData has {len(uniq)} grayscale levels — not a GE PROBE-SV spectrum trace.")

    # Identify axis intensity (highest nonzero value with a long horizontal line in bottom 25%)
    axis_val = nonzero[-1]
    y_axis = None
    bottom_start = int(h * 0.70)
    best_count = 0
    for val in reversed(nonzero):
        row_counts = np.sum(px[bottom_start:, :] == val, axis=1)
        idx = int(np.argmax(row_counts))
        if row_counts[idx] > w * 0.6 and row_counts[idx] >= best_count:
            best_count = int(row_counts[idx])
            y_axis = bottom_start + idx
            axis_val = val

    if y_axis is None:
        y_axis = int(h * 0.90)

    # Detect major ppm ticks (4.0, 3.0, 2.0, 1.0, 0.0) extending >=3 px above y_axis
    tick_row = max(0, y_axis - 4)
    tick_xs = np.where(px[tick_row, :] == axis_val)[0]
    # Merge adjacent pixels belonging to the same tick
    major_ticks: list[float] = []
    if len(tick_xs) > 0:
        groups = np.split(tick_xs, np.where(np.diff(tick_xs) > 3)[0] + 1)
        major_ticks = [float(np.mean(g)) for g in groups]

    x_cols = np.arange(w, dtype=np.float64)
    if len(major_ticks) == 5:
        # Standard GE PROBE-SV: 4.0, 3.0, 2.0, 1.0, 0.0 ppm left-to-right
        ppm_vals = np.array([4.0, 3.0, 2.0, 1.0, 0.0], dtype=np.float64)
        slope, intercept = np.polyfit(np.array(major_ticks, dtype=np.float64), ppm_vals, 1)
        ppm = slope * x_cols + intercept
    else:
        # Fallback to canonical GE 512-px PROBE-SV mapping (4.0 at x=31, 104.5 px/ppm)
        scale = w / 512.0
        ppm = 4.0 - (x_cols - 31.0 * scale) / (104.5 * scale)

    # Identify curve intensity: nonzero value occupying the plot area above y_axis - 10
    plot_area = px[: max(1, y_axis - 8), :]
    curve_candidates = [v for v in nonzero if v != axis_val]
    if curve_candidates:
        curve_val = max(curve_candidates, key=lambda v: int(np.sum(plot_area == v)))
    else:
        curve_val = nonzero[0]

    # Trace curve y-coordinate per column
    y_trace = np.full(w, np.nan, dtype=np.float64)
    mask = plot_area == curve_val
    for x in range(w):
        ys = np.where(mask[:, x])[0]
        if len(ys) > 0:
            # Midpoint of vertical segment avoids staircase bias on steep slopes
            y_trace[x] = 0.5 * (float(ys[0]) + float(ys[-1]))

    valid = ~np.isnan(y_trace)
    if np.sum(valid) < w // 4:
        raise ValueError("Could not trace spectrum polyline in GE PROBE-SV PixelData.")
    if not np.all(valid):
        y_trace = np.interp(x_cols, x_cols[valid], y_trace[valid])

    signal = float(y_axis) - y_trace
    return ppm, signal


def _auto_phase_spectrum(spec_complex: np.ndarray, ppm: np.ndarray) -> np.ndarray:
    """Zero-order phase correction maximizing real positive metabolite peaks (1.8-3.4 ppm)."""
    spec_complex = np.asarray(spec_complex, dtype=np.complex128)
    finite = np.isfinite(spec_complex)
    if not finite.all():
        spec_complex = np.where(finite, spec_complex, 0.0)
    win = (ppm >= 1.8) & (ppm <= 3.4)
    sub = spec_complex[win] if np.any(win) else spec_complex
    # Normalize so very large vendor scalings cannot overflow the squared score.
    scale = float(np.max(np.abs(sub))) if sub.size else 0.0
    if scale > 0 and math.isfinite(scale):
        sub = sub / scale
    best_phi = 0.0
    best_score = -np.inf
    for deg in range(0, 360, 2):
        phi = math.radians(deg)
        re = np.real(sub * np.exp(-1j * phi))
        # Prefer strong positive peaks with minimal negative excursions
        score = float(np.sum(np.maximum(re, 0.0) ** 2) - 2.0 * np.sum(np.minimum(re, 0.0) ** 2))
        if score > best_score:
            best_score = score
            best_phi = phi
    return np.real(spec_complex * np.exp(-1j * best_phi))


def _functional_value(ds: Dataset, names: tuple[str, ...]) -> Any:
    for n in names:
        if n in ds:
            return ds.get(n)
    return None


def _spectrum_from_fid_or_freq(
    data: np.ndarray,
    bw: float,
    freq: float,
    domain_frequency: bool,
    ref_ppm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (ppm descending, complex spectrum) for one voxel on the full spectral width.

    The vendor sign convention of the imaginary channel / frequency axis is
    resolved on the full spectrum (see _orient_spectrum), because a mirrored
    spectrum moves the metabolites to the opposite side of the water reference,
    outside the clinical 4.4 .. -0.5 ppm window.
    """
    n_pts = len(data)
    if domain_frequency:
        spec_c = np.asarray(data, dtype=np.complex128)
    else:
        t = np.arange(n_pts, dtype=np.float64) / bw
        apod = np.exp(-math.pi * 2.0 * t)
        spec_c = np.fft.fftshift(np.fft.fft(np.asarray(data) * apod))
    freqs_hz = np.fft.fftshift(np.fft.fftfreq(n_pts, d=1.0 / bw))
    # Reference (water, usually 4.7 ppm) at zero frequency; descending ppm left-to-right
    ppm = ref_ppm - freqs_hz / freq
    if ppm[0] < ppm[-1]:
        ppm = ppm[::-1]
        spec_c = spec_c[::-1]
    return ppm, spec_c


def _crop_clinical(ppm: np.ndarray, spec_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keep = (ppm <= 4.4) & (ppm >= -0.5)
    if np.sum(keep) < 16:
        keep = np.ones_like(ppm, dtype=bool)
    return ppm[keep], spec_c[keep]


def _metabolite_score(spec_c: np.ndarray, ppm: np.ndarray) -> float:
    real = _auto_phase_spectrum(spec_c, ppm)
    win = (ppm >= -0.5) & (ppm <= 4.4)
    if np.sum(win) < 16:
        win = np.ones_like(ppm, dtype=bool)
    base = real - np.percentile(real[win], 20)
    pos = np.maximum(base, 0.0)
    tmpl = np.zeros_like(ppm)
    for c, w in ((2.02, 1.2), (3.03, 1.0), (3.22, 1.0)):
        tmpl += w * np.exp(-0.5 * ((ppm - c) / 0.05) ** 2)
    denom = float(np.sum(pos[win])) + 1e-12
    return float(np.dot(pos[win], tmpl[win])) / denom


def _orient_spectrum(ppm: np.ndarray, specs: list[np.ndarray]) -> tuple[list[np.ndarray], bool]:
    """Mirror spectra around the reference frequency if that matches metabolite anchors better.

    The decision uses the summed score over all voxels (robust for CSI grids).
    Mirroring a spectrum around the reference frequency reverses its sample order
    while the ppm axis stays as is.
    """
    if not specs:
        return specs, False
    direct = 0.0
    mirrored = 0.0
    for sc in specs:
        direct += _metabolite_score(sc, ppm)
        mirrored += _metabolite_score(sc[::-1], ppm)
    if mirrored > 1.35 * max(direct, 1e-12):
        return [sc[::-1] for sc in specs], True
    return specs, False


def _parse_standard_dicom_mrs(ds: Dataset, path: Path) -> list[RawSpectrum] | CSIGrid:
    """Parse standard DICOM MR Spectroscopy Storage (5600,0020) - single voxel or 2D/3D CSI."""
    from .mrs_formats import (
        dicom_echo_time_ms,
        dicom_frequency_mhz,
        dicom_repetition_time_ms,
        frame_positions_lps,
        geometry_from_dicom_mrs,
        safe_float,
    )

    raw_val = ds[(0x5600, 0x0020)].value
    raw = np.frombuffer(raw_val, dtype="<f4")
    rows = int(safe_float(ds.get("Rows"), 1) or 1)
    cols = int(safe_float(ds.get("Columns"), 1) or 1)
    n_frames = int(safe_float(ds.get("NumberOfFrames"), 1) or 1)
    n_pts = int(safe_float(ds.get("DataPointColumns"), 0) or 0)
    if n_pts <= 0:
        n_pts = int(safe_float(ds.get("SpectroscopyAcquisitionDataColumns"), 0) or 0)
    total_voxels = max(1, rows * cols * n_frames)
    representation = str(ds.get("DataRepresentation", "COMPLEX") or "COMPLEX").upper()
    per_point = 1 if representation.startswith("REAL") else 2
    if n_pts <= 0:
        n_pts = int(raw.size // (total_voxels * per_point))
    if n_pts <= 0:
        raise ValueError("DICOM MRS: cannot determine the number of spectral points.")

    bw = safe_float(ds.get("SpectralWidth"))
    if bw is None or bw <= 0:
        bw = 2000.0 if (dicom_frequency_mhz(ds) or 127.0) > 100 else 1000.0
    freq = dicom_frequency_mhz(ds) or 127.77
    te = dicom_echo_time_ms(ds)
    te = te if te is not None else 35.0
    tr = dicom_repetition_time_ms(ds) or 1500.0
    ref_ppm = safe_float(ds.get("ChemicalShiftReference"), 4.7) or 4.7
    if ref_ppm <= 0 or ref_ppm > 10:
        ref_ppm = 4.7
    domain = str(ds.get("SignalDomainColumns", "TIME") or "TIME").upper()
    domain_frequency = domain.startswith("FREQ")

    need = total_voxels * n_pts
    if per_point == 2 and raw.size >= need * 2:
        cpx = raw[: need * 2].reshape(n_frames, rows, cols, n_pts, 2)
        fids = cpx[..., 0] + 1j * cpx[..., 1]
    elif raw.size >= need:
        fids = raw[:need].reshape(n_frames, rows, cols, n_pts).astype(np.complex64)
    else:
        # Dimensions may be swapped or frames counted differently; fall back to flat split.
        usable = raw.size // per_point
        n_vox_guess = max(1, usable // n_pts)
        if per_point == 2:
            cpx = raw[: n_vox_guess * n_pts * 2].reshape(n_vox_guess, n_pts, 2)
            flat = cpx[..., 0] + 1j * cpx[..., 1]
        else:
            flat = raw[: n_vox_guess * n_pts].reshape(n_vox_guess, n_pts).astype(np.complex64)
        fids = flat.reshape(1, 1, n_vox_guess, n_pts)
        n_frames, rows, cols = 1, 1, n_vox_guess
        total_voxels = n_vox_guess

    for_uid = str(ds.get("FrameOfReferenceUID", ""))
    geom = _extract_ge_geometry(ds)
    std_geom = None if geom is not None else geometry_from_dicom_mrs(ds)
    if geom is None and std_geom is not None:
        geom = VoxelGeometry(center_lps=std_geom[0], size_mm=std_geom[1], frame_of_reference_uid=for_uid)
    positions = frame_positions_lps(ds) if total_voxels > 1 else []

    manufacturer = str(ds.get("Manufacturer", ""))
    # Transform all voxels, decide the frequency-axis orientation once per series, then crop.
    full_specs: list[np.ndarray] = []
    ppm_full: np.ndarray | None = None
    for sl in range(fids.shape[0]):
        for r in range(fids.shape[1]):
            for c in range(fids.shape[2]):
                ppm_full, spec_c = _spectrum_from_fid_or_freq(fids[sl, r, c], bw, freq, domain_frequency, ref_ppm)
                full_specs.append(spec_c)
    assert ppm_full is not None
    full_specs, _mirrored = _orient_spectrum(ppm_full, full_specs)
    cropped: list[tuple[np.ndarray, np.ndarray]] = []
    for spec_c in full_specs:
        pc, sc = _crop_clinical(ppm_full, spec_c)
        cropped.append((pc, _auto_phase_spectrum(sc, pc)))

    spectra: list[RawSpectrum] = []
    idx = 0
    for sl in range(fids.shape[0]):
        for r in range(fids.shape[1]):
            for c in range(fids.shape[2]):
                ppm_crop, real_sig = cropped[idx]
                vgeom = geom
                if total_voxels > 1 and idx < len(positions) and all(math.isfinite(v) for v in positions[idx]):
                    base_size = geom.size_mm if geom else (10.0, 10.0, 10.0)
                    vsize = (
                        base_size[0] / max(1, fids.shape[2]),
                        base_size[1] / max(1, fids.shape[1]),
                        base_size[2] / max(1, fids.shape[0]),
                    )
                    vgeom = VoxelGeometry(center_lps=positions[idx], size_mm=vsize, frame_of_reference_uid=for_uid)
                spectra.append(
                    RawSpectrum(
                        source_path=str(path),
                        series_number=int(safe_float(ds.get("SeriesNumber"), 0) or 0),
                        series_description=str(ds.get("SeriesDescription", "MRS")),
                        series_uid=str(ds.get("SeriesInstanceUID", "")),
                        study_uid=str(ds.get("StudyInstanceUID", "")),
                        modality_kind=("CSI_VOXEL" if total_voxels > 1 else "DICOM_MRS"),
                        te_ms=float(te),
                        tr_ms=float(tr),
                        imaging_freq_mhz=float(freq),
                        bandwidth_hz=float(bw),
                        ppm=ppm_crop.copy(),
                        signal=real_sig,
                        geometry=vgeom,
                        prescan=_extract_ge_prescan(ds),
                        ge_ref=_extract_ge_ref_quant(ds),
                        patient_name=str(ds.get("PatientName", "")),
                        patient_id=str(ds.get("PatientID", "")),
                        study_date=str(ds.get("StudyDate", "")),
                        manufacturer=manufacturer,
                        grid_index=(r, c, sl) if total_voxels > 1 else None,
                    )
                )
                idx += 1

    if total_voxels > 1:
        center = geom.center_lps if geom else (0.0, 0.0, 0.0)
        fov = geom.size_mm if geom else (float(cols * 10), float(rows * 10), float(n_frames * 10))
        return CSIGrid(
            series_number=int(safe_float(ds.get("SeriesNumber"), 0) or 0),
            series_description=str(ds.get("SeriesDescription", "CSI")),
            series_uid=str(ds.get("SeriesInstanceUID", "")),
            te_ms=float(te),
            tr_ms=float(tr),
            imaging_freq_mhz=float(freq),
            shape=(rows, cols, n_frames),
            center_lps=center,
            fov_mm=fov,
            frame_of_reference_uid=for_uid,
            voxels=spectra,
        )
    return spectra


def _spectra_from_fid_dict(info: dict[str, Any], path: Path, kind: str) -> tuple[list[RawSpectrum], list[CSIGrid]]:
    """Convert raw FIDs from Siemens RDA / Philips SDAT readers into RawSpectrum objects."""
    from .mrs_formats import PROTON_MHZ_PER_T

    fids = np.asarray(info["fids"])
    n_vox = fids.shape[0]
    n_pts = fids.shape[1]
    freq = info.get("freq_mhz") or 127.77
    bw = info.get("bandwidth_hz") or (2000.0 if freq > 100 else 1000.0)
    te = info.get("te_ms") or 35.0
    tr = info.get("tr_ms") or 1500.0
    geom = None
    if info.get("center_lps") is not None and info.get("size_mm") is not None:
        geom = VoxelGeometry(center_lps=tuple(info["center_lps"]), size_mm=tuple(info["size_mm"]))
    uid = info.get("series_uid") or f"{kind}:{path.name}"
    shape = info.get("shape") or (1, n_vox, 1)
    full_specs: list[np.ndarray] = []
    ppm_full: np.ndarray | None = None
    for i in range(n_vox):
        ppm_full, spec_c = _spectrum_from_fid_or_freq(fids[i], float(bw), float(freq), False, 4.7)
        full_specs.append(spec_c)
    if ppm_full is None:
        raise ValueError("No spectra in file.")
    full_specs, _mirrored = _orient_spectrum(ppm_full, full_specs)

    spectra: list[RawSpectrum] = []
    for i in range(n_vox):
        ppm_crop, sc = _crop_clinical(ppm_full, full_specs[i])
        real_sig = _auto_phase_spectrum(sc, ppm_crop)
        grid_index = None
        if n_vox > 1:
            cols = max(1, shape[1])
            grid_index = ((i // cols) % max(1, shape[0]), i % cols, i // max(1, shape[0] * cols))
        spectra.append(
            RawSpectrum(
                source_path=str(path),
                series_number=int(info.get("series_number") or 0),
                series_description=str(info.get("series_description") or kind),
                series_uid=str(uid),
                study_uid=str(info.get("study_uid") or ""),
                modality_kind=kind if n_vox == 1 else "CSI_VOXEL",
                te_ms=float(te),
                tr_ms=float(tr),
                imaging_freq_mhz=float(freq),
                bandwidth_hz=float(bw),
                ppm=ppm_crop.copy(),
                signal=real_sig,
                geometry=geom,
                patient_name=str(info.get("patient_name") or ""),
                patient_id=str(info.get("patient_id") or ""),
                study_date=str(info.get("study_date") or ""),
                manufacturer="SIEMENS" if kind == "SIEMENS_RDA" else "PHILIPS",
                grid_index=grid_index,
            )
        )
    if n_vox > 1:
        grid = CSIGrid(
            series_number=int(info.get("series_number") or 0),
            series_description=str(info.get("series_description") or kind),
            series_uid=str(uid),
            te_ms=float(te),
            tr_ms=float(tr),
            imaging_freq_mhz=float(freq),
            shape=(int(shape[0]), int(shape[1]), int(shape[2]) if len(shape) > 2 else 1),
            center_lps=geom.center_lps if geom else (0.0, 0.0, 0.0),
            fov_mm=geom.size_mm if geom else (float(shape[1] * 10), float(shape[0] * 10), 10.0),
            frame_of_reference_uid="",
            voxels=spectra,
        )
        return [], [grid]
    return spectra, []


def parse_mrs_file(path: Path) -> tuple[list[RawSpectrum], list[CSIGrid]]:
    """Parse a single MRS file (DICOM, Siemens .rda, Philips .SDAT/.SPAR)."""
    from .mrs_formats import find_sdat_for_spar, find_spar_for_sdat, read_philips_sdat, read_siemens_rda

    suffix = path.suffix.lower()
    if suffix == ".rda":
        return _spectra_from_fid_dict(read_siemens_rda(path), path, "SIEMENS_RDA")
    if suffix in (".sdat", ".spar"):
        if suffix == ".spar":
            sdat = find_sdat_for_spar(path)
            if sdat is None:
                raise ValueError(f"Philips SPAR without matching SDAT: {path.name}")
            spar = path
        else:
            sdat = path
            spar = find_spar_for_sdat(path)
            if spar is None:
                raise ValueError(f"Philips SDAT without matching SPAR: {path.name}")
        return _spectra_from_fid_dict(read_philips_sdat(sdat, spar), sdat, "PHILIPS_SDAT")

    ds = pydicom.dcmread(str(path), force=True)
    if (0x5600, 0x0020) in ds:
        res = _parse_standard_dicom_mrs(ds, path)
        if isinstance(res, CSIGrid):
            return [], [res]
        return res, []

    # GE PROBE-SV screen save: the processed spectrum is rendered into PixelData.
    if "PixelData" not in ds:
        raise ValueError(f"Not an MR spectroscopy file: {path.name}")
    px = ds.pixel_array
    ppm, signal = extract_probe_sv_curve(px)
    from .mrs_formats import dicom_echo_time_ms, dicom_frequency_mhz, dicom_repetition_time_ms

    te = dicom_echo_time_ms(ds) or 35.0
    tr = dicom_repetition_time_ms(ds) or 1500.0
    freq = dicom_frequency_mhz(ds) or 127.77
    bw = _safe_float(ds.get((0x0019, 0x10A7)).value if (0x0019, 0x10A7) in ds else None, 5000.0) or 5000.0

    spec = RawSpectrum(
        source_path=str(path),
        series_number=int(_safe_float(ds.get("SeriesNumber"), 0) or 0),
        series_description=str(ds.get("SeriesDescription", "PROBE-SV")),
        series_uid=str(ds.get("SeriesInstanceUID", "")),
        study_uid=str(ds.get("StudyInstanceUID", "")),
        modality_kind="GE_PROBE_SV",
        te_ms=te,
        tr_ms=tr,
        imaging_freq_mhz=freq,
        bandwidth_hz=bw,
        ppm=ppm,
        signal=signal,
        geometry=_extract_ge_geometry(ds),
        prescan=_extract_ge_prescan(ds),
        ge_ref=_extract_ge_ref_quant(ds),
        patient_name=str(ds.get("PatientName", "")),
        patient_id=str(ds.get("PatientID", "")),
        study_date=str(ds.get("StudyDate", "")),
        manufacturer=str(ds.get("Manufacturer", "GE MEDICAL SYSTEMS")),
    )
    return [spec], []


def _iter_dicom_files(root: Path, max_files: int = 5000) -> list[Path]:
    if root.is_file():
        return [root]
    found: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in (".dcm", ".ima", "", ".rda", ".sdat", ".spar") and not p.name.startswith("."):
            if p.stat().st_size >= 512:
                found.append(p)
                if len(found) >= max_files:
                    break
    return found


def discover_mrs_in_path(
    input_path: Path,
    auto_scan_study: bool = True,
    target_study_uid: str | None = None,
    study_series: list[dict[str, Any]] | None = None,
) -> tuple[list[RawSpectrum], list[CSIGrid], str]:
    """Discover and parse MRS series from input_path (and optionally sibling folders of the same study)."""
    # First inspect input_path to get StudyInstanceUID if not given
    initial_files = _iter_dicom_files(input_path)
    study_uid = target_study_uid or ""
    mrs_paths: list[Path] = []
    seen_series: set[str] = set()

    def add_vendor_file(f: Path) -> None:
        """Register Siemens .rda / Philips .SDAT (or .SPAR without SDAT) exports."""
        suf = f.suffix.lower()
        if suf == ".spar":
            from .mrs_formats import find_sdat_for_spar

            if find_sdat_for_spar(f) is not None:
                return  # the SDAT partner is registered instead
        key = str(f.resolve()) if f.exists() else str(f)
        if suf == ".sdat":
            key = str(f.with_suffix("").resolve())
        if key not in seen_series:
            seen_series.add(key)
            mrs_paths.append(f)

    def scan_dir(folder: Path, require_study_uid: str) -> None:
        # Fast series-level probe: check first DICOM in each leaf directory first
        dirs_checked: dict[Path, list[Path]] = {}
        for f in _iter_dicom_files(folder):
            if f.suffix.lower() in (".rda", ".sdat", ".spar"):
                if not require_study_uid:
                    add_vendor_file(f)
                continue
            dirs_checked.setdefault(f.parent, []).append(f)
        for d, files in sorted(dirs_checked.items()):
            # Check first file in directory (if a directory has 150 T1 slices, we skip the other 149 immediately!)
            probe_list = files[:3] if len(files) > 10 else files
            dir_has_mrs = False
            for f in probe_list:
                try:
                    ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
                except Exception:
                    continue
                suid = str(ds.get("StudyInstanceUID", ""))
                if require_study_uid and suid and suid != require_study_uid:
                    continue
                if is_mrs_dataset(ds):
                    dir_has_mrs = True
                    ser_uid = str(ds.get("SeriesInstanceUID", str(f)))
                    if ser_uid not in seen_series:
                        seen_series.add(ser_uid)
                        mrs_paths.append(f)
            if dir_has_mrs and len(files) > len(probe_list):
                for f in files[len(probe_list) :]:
                    try:
                        ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
                    except Exception:
                        continue
                    if is_mrs_dataset(ds):
                        ser_uid = str(ds.get("SeriesInstanceUID", str(f)))
                        if ser_uid not in seen_series:
                            seen_series.add(ser_uid)
                            mrs_paths.append(f)

    # Determine StudyInstanceUID from input_path
    for f in initial_files[:10]:
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
            suid = str(ds.get("StudyInstanceUID", ""))
            if suid:
                study_uid = suid
                break
        except Exception:
            continue

    scan_dir(input_path if input_path.is_dir() else input_path.parent, "")

    if auto_scan_study:
        # Priority 1: explicit study_series list passed by Aegleum (works for PACS separate temp folders!)
        if study_series:
            for item in study_series:
                if not isinstance(item, dict):
                    continue
                item_suid = str(item.get("study_uid") or "").strip()
                if study_uid and item_suid and item_suid != study_uid:
                    continue
                cand_first = str(item.get("first_path") or "").strip()
                cand_folder = str(item.get("folder") or "").strip()
                probe_path = Path(cand_first) if cand_first and Path(cand_first).is_file() else (Path(cand_folder) if cand_folder else None)
                if probe_path is None or not probe_path.exists():
                    continue
                if probe_path.is_file() and probe_path.suffix.lower() in (".rda", ".sdat", ".spar"):
                    add_vendor_file(probe_path)
                elif probe_path.is_file():
                    try:
                        ds = pydicom.dcmread(str(probe_path), stop_before_pixels=True, force=True)
                    except Exception:
                        continue
                    suid = str(ds.get("StudyInstanceUID", ""))
                    if study_uid and suid and suid != study_uid:
                        continue
                    if is_mrs_dataset(ds):
                        ser_uid = str(ds.get("SeriesInstanceUID", str(probe_path)))
                        if ser_uid not in seen_series:
                            seen_series.add(ser_uid)
                            mrs_paths.append(probe_path)
                elif probe_path.is_dir():
                    scan_dir(probe_path, study_uid)

        # Priority 2: climb up to parent study directory (local folders)
        if study_uid:
            base_dir = input_path if input_path.is_dir() else input_path.parent
            parent = base_dir.parent
            if parent != base_dir and parent.exists():
                entries = list(parent.iterdir())
                if len(entries) <= 80:
                    scan_dir(parent, study_uid)
                else:
                    # Priority 3: viewer PACS cache folders stored side by side in the temp directory
                    pacs_dirs = [
                        e for e in entries
                        if e.is_dir() and e.name.lower().startswith("pet-viewer-pacs")
                    ]
                    for pd in pacs_dirs[:40]:
                        scan_dir(pd, study_uid)

    spectra: list[RawSpectrum] = []
    csi_grids: list[CSIGrid] = []
    for p in mrs_paths:
        try:
            s_list, c_list = parse_mrs_file(p)
            spectra.extend(s_list)
            csi_grids.extend(c_list)
        except Exception:
            continue

    spectra.sort(key=lambda s: (s.series_number, s.te_ms))
    return spectra, csi_grids, study_uid


def group_spectra_by_voxel(spectra: list[RawSpectrum], tol_mm: float = 5.0) -> list[VoxelGroup]:
    """Group spectra acquired at the same 3D voxel location (within tol_mm)."""
    groups: list[VoxelGroup] = []
    for spec in spectra:
        matched: VoxelGroup | None = None
        if spec.grid_index is not None:
            # CSI voxels: keep each grid position separate, even if per-voxel positions are unknown.
            for grp in groups:
                if grp.spectra and grp.spectra[0].grid_index == spec.grid_index and grp.spectra[0].series_uid == spec.series_uid:
                    matched = grp
                    break
        elif spec.geometry is not None:
            c = np.array(spec.geometry.center_lps, dtype=np.float64)
            for grp in groups:
                if grp.geometry is not None:
                    gc = np.array(grp.geometry.center_lps, dtype=np.float64)
                    if float(np.linalg.norm(c - gc)) <= tol_mm:
                        matched = grp
                        break
        if matched is None:
            vid = len(groups) + 1
            matched = VoxelGroup(
                voxel_id=vid,
                label=f"V{vid}",
                geometry=spec.geometry,
                spectra=[],
            )
            groups.append(matched)
        matched.spectra.append(spec)

    for grp in groups:
        grp.spectra.sort(key=lambda s: (s.te_ms, s.series_number))
    return groups


def fit_key(spec: RawSpectrum) -> str:
    """Stable key of a spectrum in the fits dictionary (CSI voxels share a series UID)."""
    if spec.grid_index is not None:
        return f"{spec.series_uid}_{spec.grid_index}"
    return spec.series_uid or spec.source_path
