"""Vendor-neutral helpers: DICOM MR Spectroscopy geometry/parameters, Siemens RDA and Philips SDAT/SPAR readers."""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np
from pydicom.dataset import Dataset

PROTON_MHZ_PER_T = 42.577478  # 1H gyromagnetic ratio, MHz/T
RDA_HEADER_START = b">>> Begin of header <<<"
RDA_HEADER_END = b">>> End of header <<<"


def safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None:
        return default
    if isinstance(val, (list, tuple)) and not isinstance(val, (str, bytes)):
        val = val[0] if len(val) else None
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _seq_items(ds: Any, name: str) -> list[Any]:
    try:
        seq = ds.get(name) if hasattr(ds, "get") else None
    except Exception:
        return []
    if not seq:
        return []
    try:
        return list(seq)
    except Exception:
        return []


def _walk_functional_groups(ds: Dataset) -> list[Any]:
    """Shared + per-frame functional groups of an Enhanced object (may be empty)."""
    items: list[Any] = []
    items.extend(_seq_items(ds, "SharedFunctionalGroupsSequence"))
    items.extend(_seq_items(ds, "PerFrameFunctionalGroupsSequence"))
    return items


def _find_in_groups(ds: Dataset, seq_name: str, attr: str) -> Any:
    for fg in _walk_functional_groups(ds):
        for sub in _seq_items(fg, seq_name):
            val = getattr(sub, attr, None)
            if val is not None:
                return val
    return None


def dicom_echo_time_ms(ds: Dataset) -> float | None:
    """EchoTime, or EffectiveEchoTime from the Enhanced MR Echo functional group."""
    te = safe_float(getattr(ds, "EchoTime", None))
    if te is not None and te > 0:
        return te
    te = safe_float(_find_in_groups(ds, "MREchoSequence", "EffectiveEchoTime"))
    if te is not None and te > 0:
        return te
    # Last resort: TE encoded in the series description, e.g. "SVS_PRESS_144" or "TE 35".
    desc = str(getattr(ds, "SeriesDescription", "") or "") + " " + str(getattr(ds, "ProtocolName", "") or "")
    return te_from_text(desc)


def te_from_text(text: str) -> float | None:
    if not text:
        return None
    m = re.search(r"TE\s*[=:_-]?\s*(\d{2,3}(?:\.\d+)?)", text, flags=re.IGNORECASE)
    if m:
        v = float(m.group(1))
        if 5.0 <= v <= 600.0:
            return v
    m = re.search(r"(?:PRESS|STEAM|SVS|CSI|MRS|SPECTRO\w*)[_\s-]*(\d{2,3})\b", text, flags=re.IGNORECASE)
    if m:
        v = float(m.group(1))
        if v in (20, 30, 31, 35, 40, 68, 135, 136, 144, 145, 270, 272, 280, 288):
            return v
    return None


def dicom_repetition_time_ms(ds: Dataset) -> float | None:
    tr = safe_float(getattr(ds, "RepetitionTime", None))
    if tr is not None and tr > 0:
        return tr
    tr = safe_float(_find_in_groups(ds, "MRTimingAndRelatedParametersSequence", "RepetitionTime"))
    return tr if tr is not None and tr > 0 else None


def dicom_frequency_mhz(ds: Dataset) -> float | None:
    """Transmitter frequency in MHz; falls back to MagneticFieldStrength * 42.577."""
    for attr in ("TransmitterFrequency", "ImagingFrequency"):
        f = safe_float(getattr(ds, attr, None))
        if f is not None and f > 1.0:
            return f / 1e6 if f > 1e4 else f  # tolerate Hz
    for fg in _walk_functional_groups(ds):
        f = safe_float(getattr(fg, "TransmitterFrequency", None))
        if f is not None and f > 1.0:
            return f / 1e6 if f > 1e4 else f
    f = safe_float(_find_in_groups(ds, "MRTransmitCoilSequence", "TransmitterFrequency"))
    if f is not None and f > 1.0:
        return f / 1e6 if f > 1e4 else f
    b0 = safe_float(getattr(ds, "MagneticFieldStrength", None))
    if b0 is not None and b0 > 0.1:
        return b0 * PROTON_MHZ_PER_T
    return None


def dicom_spectral_width_hz(ds: Dataset, n_pts: int) -> float | None:
    bw = safe_float(getattr(ds, "SpectralWidth", None))
    if bw is not None and bw > 0:
        return bw
    # Dwell time is not standard; PixelBandwidth is in Hz/pixel and not spectral. Leave unknown.
    return None


def _slab_list(ds: Dataset) -> list[tuple[np.ndarray, np.ndarray, float]]:
    out = []
    for item in _seq_items(ds, "VolumeLocalizationSequence"):
        try:
            orient = np.array([float(x) for x in item.SlabOrientation], dtype=np.float64)
            mid = np.array([float(x) for x in item.MidSlabPosition], dtype=np.float64)
            thick = float(item.SlabThickness)
        except Exception:
            continue
        n = float(np.linalg.norm(orient))
        if n < 1e-6 or orient.size != 3 or mid.size != 3:
            continue
        out.append((orient / n, mid, abs(thick)))
    return out


def geometry_from_dicom_mrs(ds: Dataset) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """Voxel center (LPS mm) and size (RL, AP, SI mm) from standard DICOM MRS geometry.

    Uses the Volume Localization Sequence (PRESS/STEAM slabs). For three slabs the
    center is the intersection of the mid-slab planes; sizes are the slab
    thicknesses assigned to the nearest patient axis. Falls back to the
    MR Spectroscopy FOV/Geometry Sequence (CSI slab) when present.
    """
    slabs = _slab_list(ds)
    if len(slabs) >= 3:
        a_mat = np.stack([s[0] for s in slabs[:3]])
        b_vec = np.array([float(np.dot(s[0], s[1])) for s in slabs[:3]])
        try:
            center = np.linalg.solve(a_mat, b_vec)
        except np.linalg.LinAlgError:
            center = np.mean([s[1] for s in slabs[:3]], axis=0)
        size = [0.0, 0.0, 0.0]
        for normal, _mid, thick in slabs[:3]:
            axis = int(np.argmax(np.abs(normal)))
            size[axis] = thick
        for i in range(3):
            if size[i] <= 0:
                size[i] = float(np.mean([s[2] for s in slabs[:3]]))
        return (float(center[0]), float(center[1]), float(center[2])), (size[0], size[1], size[2])
    if len(slabs) >= 1:
        center = np.mean([s[1] for s in slabs], axis=0)
        size = [0.0, 0.0, 0.0]
        for normal, _mid, thick in slabs:
            axis = int(np.argmax(np.abs(normal)))
            size[axis] = max(size[axis], thick)
        mean_thick = float(np.mean([s[2] for s in slabs]))
        size = [v if v > 0 else mean_thick for v in size]
        return (float(center[0]), float(center[1]), float(center[2])), (size[0], size[1], size[2])

    for item in _seq_items(ds, "MRSpectroscopyFOVGeometrySequence"):
        slabs2 = []
        for sub in _seq_items(item, "SlabSequence") or []:
            try:
                orient = np.array([float(x) for x in sub.SlabOrientation], dtype=np.float64)
                mid = np.array([float(x) for x in sub.MidSlabPosition], dtype=np.float64)
                thick = float(sub.SlabThickness)
                slabs2.append((orient / max(np.linalg.norm(orient), 1e-6), mid, abs(thick)))
            except Exception:
                continue
        if slabs2:
            center = np.mean([s[1] for s in slabs2], axis=0)
            t = float(np.mean([s[2] for s in slabs2]))
            return (float(center[0]), float(center[1]), float(center[2])), (t, t, t)
    return None


def frame_positions_lps(ds: Dataset) -> list[tuple[float, float, float]]:
    """Per-frame (0020,9113) positions of an Enhanced MR Spectroscopy object."""
    out: list[tuple[float, float, float]] = []
    for fg in _seq_items(ds, "PerFrameFunctionalGroupsSequence"):
        pos = None
        for sub in _seq_items(fg, "PlanePositionSequence"):
            pos = getattr(sub, "ImagePositionPatient", None)
            if pos is not None:
                break
        if pos is None:
            out.append((math.nan, math.nan, math.nan))
            continue
        try:
            vals = [float(x) for x in pos]
            out.append((vals[0], vals[1], vals[2]))
        except Exception:
            out.append((math.nan, math.nan, math.nan))
    return out


# --------------------------------------------------------------------------------------
# Siemens .rda
# --------------------------------------------------------------------------------------

def _rda_header(raw: bytes) -> tuple[dict[str, str], int]:
    start = raw.find(RDA_HEADER_START)
    end = raw.find(RDA_HEADER_END)
    if start < 0 or end < 0 or end < start:
        raise ValueError("Not a Siemens RDA file (header markers missing).")
    text = raw[start + len(RDA_HEADER_START) : end].decode("latin-1", errors="replace")
    header: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        header[key.strip()] = val.strip()
    data_start = end + len(RDA_HEADER_END)
    # Siemens writes a newline (sometimes CRLF) between the end marker and the binary data.
    while data_start < len(raw) and raw[data_start] in (0x0A, 0x0D):
        data_start += 1
    return header, data_start


def _h_float(header: dict[str, str], *keys: str) -> float | None:
    for k in keys:
        for hk, hv in header.items():
            if hk.lower() == k.lower():
                return safe_float(hv)
    return None


def read_siemens_rda(path: Path) -> dict[str, Any]:
    """Read a Siemens single-voxel .rda export.

    Returns dict with keys: fid (complex ndarray [n]), te_ms, tr_ms, freq_mhz,
    bandwidth_hz, center_lps, size_mm, series_number, series_description,
    patient_name, patient_id, study_date, csi (rows, cols, slices).
    """
    raw = path.read_bytes()
    header, data_start = _rda_header(raw)
    n = int(_h_float(header, "VectorSize", "DataSize") or 0)
    rows = int(_h_float(header, "CSIMatrixSize[0]") or 1)
    cols = int(_h_float(header, "CSIMatrixSize[1]") or 1)
    slices = int(_h_float(header, "CSIMatrixSize[2]") or 1)
    n_vox = max(1, rows) * max(1, cols) * max(1, slices)
    if n <= 0:
        raise ValueError("Siemens RDA: VectorSize missing.")
    nbytes = n * n_vox * 2 * 8
    blob = raw[data_start : data_start + nbytes]
    if len(blob) < n * 2 * 8:
        raise ValueError("Siemens RDA: data block truncated.")
    arr = np.frombuffer(blob[: (len(blob) // 16) * 16], dtype="<f8")
    cpx = arr[0::2] + 1j * arr[1::2]
    fids = cpx.reshape(-1, n) if cpx.size % n == 0 else cpx[:n][None, :]

    dwell_us = _h_float(header, "DwellTime")
    bw = 1e6 / dwell_us if dwell_us and dwell_us > 0 else None
    freq = _h_float(header, "MRFrequency")
    if freq is not None and freq > 1e4:
        freq = freq / 1e6
    if freq is None:
        b0 = _h_float(header, "MagneticFieldStrength")
        freq = b0 * PROTON_MHZ_PER_T if b0 else None

    # VOI position in Siemens patient coordinates: Sag = +L, Cor = +P, Tra = +H -> LPS
    sag = _h_float(header, "VOIPositionSag")
    cor = _h_float(header, "VOIPositionCor")
    tra = _h_float(header, "VOIPositionTra")
    center = None
    if None not in (sag, cor, tra):
        center = (-sag, cor, tra)
    th = _h_float(header, "VOIThickness")
    ro = _h_float(header, "VOIReadoutFOV")
    ph = _h_float(header, "VOIPhaseFOV")
    size = None
    if None not in (th, ro, ph):
        # Assign extents to patient axes using VOI orientation (normal / row / column)
        normal = np.array([
            _h_float(header, "VOINormalSag") or 0.0,
            _h_float(header, "VOINormalCor") or 0.0,
            _h_float(header, "VOINormalTra") or 1.0,
        ])
        row = np.array([
            _h_float(header, "VOIRowSag") or 1.0,
            _h_float(header, "VOIRowCor") or 0.0,
            _h_float(header, "VOIRowTra") or 0.0,
        ])
        col = np.cross(normal, row)
        ext = np.zeros(3)
        for vec, length in ((normal, th), (row, ro), (col, ph)):
            axis = int(np.argmax(np.abs(vec))) if np.any(vec) else 2
            ext[axis] = abs(length)
        ext = np.where(ext > 0, ext, max(abs(th), abs(ro), abs(ph)))
        size = (float(ext[0]), float(ext[1]), float(ext[2]))

    series_no = 0
    m = re.search(r"(\d+)", str(header.get("SeriesNumber", "")))
    if m:
        series_no = int(m.group(1))
    return {
        "fids": fids,
        "shape": (max(1, rows), max(1, cols), max(1, slices)),
        "te_ms": _h_float(header, "TE"),
        "tr_ms": _h_float(header, "TR"),
        "freq_mhz": freq,
        "bandwidth_hz": bw,
        "center_lps": center,
        "size_mm": size,
        "series_number": series_no,
        "series_description": header.get("ProtocolName") or header.get("SequenceName") or "Siemens RDA",
        "patient_name": header.get("PatientName", ""),
        "patient_id": header.get("PatientID", ""),
        "study_date": (header.get("StudyDate", "") or "").replace(".", "").replace("-", ""),
        "series_uid": header.get("SeriesInstanceUID", ""),
        "study_uid": header.get("StudyInstanceUID", ""),
    }


# --------------------------------------------------------------------------------------
# Philips SDAT / SPAR
# --------------------------------------------------------------------------------------

def read_philips_spar(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="latin-1", errors="replace")
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("!") or ":" not in line:
            continue
        key, val = line.split(":", 1)
        out[key.strip().lower()] = val.strip().strip('"')
    return out


def find_sdat_for_spar(spar: Path) -> Path | None:
    for ext in (".sdat", ".SDAT"):
        cand = spar.with_suffix(ext)
        if cand.is_file():
            return cand
    return None


def find_spar_for_sdat(sdat: Path) -> Path | None:
    for ext in (".spar", ".SPAR"):
        cand = sdat.with_suffix(ext)
        if cand.is_file():
            return cand
    return None


def read_philips_sdat(sdat: Path, spar: Path) -> dict[str, Any]:
    """Read a Philips SDAT/SPAR pair (single voxel or CSI)."""
    hdr = read_philips_spar(spar)
    n = int(safe_float(hdr.get("samples"), 0) or 0)
    rows = int(safe_float(hdr.get("rows"), 1) or 1)
    if n <= 0:
        raise ValueError("Philips SPAR: 'samples' missing.")
    raw = sdat.read_bytes()
    fmt = (hdr.get("data_val_rep") or hdr.get("data_representation") or "").lower()
    dtype = "<f4" if "float" in fmt or not fmt else "<f4"
    arr = np.frombuffer(raw[: (len(raw) // 4) * 4], dtype=dtype).astype(np.float64)
    if arr.size < 2 * n:
        # maybe float64
        arr = np.frombuffer(raw[: (len(raw) // 8) * 8], dtype="<f8")
    cpx = arr[0::2] + 1j * arr[1::2]
    n_vox = max(1, cpx.size // n)
    fids = cpx[: n_vox * n].reshape(n_vox, n)

    freq = safe_float(hdr.get("synthesizer_frequency"))
    if freq is not None and freq > 1e4:
        freq = freq / 1e6
    sf = safe_float(hdr.get("sample_frequency"))
    bw = sf if sf and sf > 0 else None

    ap_size = safe_float(hdr.get("ap_size"))
    lr_size = safe_float(hdr.get("lr_size"))
    cc_size = safe_float(hdr.get("cc_size"))
    ap_off = safe_float(hdr.get("ap_off_center"), 0.0) or 0.0
    lr_off = safe_float(hdr.get("lr_off_center"), 0.0) or 0.0
    cc_off = safe_float(hdr.get("cc_off_center"), 0.0) or 0.0
    center = None
    size = None
    if None not in (ap_size, lr_size, cc_size):
        # Philips offsets: LR positive to left? Use LPS convention: +X left, +Y posterior, +Z head.
        center = (lr_off, ap_off, cc_off)
        size = (abs(lr_size), abs(ap_size), abs(cc_size))

    nr_lr = int(safe_float(hdr.get("nr_of_phase_encoding_profiles_lr") or hdr.get("dim2_pnts"), 0) or 0)
    nr_ap = int(safe_float(hdr.get("nr_of_phase_encoding_profiles_ap") or hdr.get("dim3_pnts"), 0) or 0)
    shape = (max(1, nr_ap or 1), max(1, nr_lr or 1), 1)
    if shape[0] * shape[1] != n_vox:
        # try rows as number of spectra
        if rows == n_vox:
            side = int(round(math.sqrt(n_vox)))
            shape = (side, max(1, n_vox // max(side, 1)), 1) if side * side == n_vox else (1, n_vox, 1)
        else:
            shape = (1, n_vox, 1) if n_vox > 1 else (1, 1, 1)

    return {
        "fids": fids,
        "shape": shape,
        "te_ms": safe_float(hdr.get("echo_time")),
        "tr_ms": safe_float(hdr.get("repetition_time")),
        "freq_mhz": freq,
        "bandwidth_hz": bw,
        "center_lps": center,
        "size_mm": size,
        "series_number": 0,
        "series_description": hdr.get("scan_id") or "Philips SDAT",
        "patient_name": hdr.get("patient_name", ""),
        "patient_id": "",
        "study_date": (hdr.get("examination_date", "") or "").replace(".", "").replace("-", "").replace("/", "")[:8],
        "series_uid": "",
        "study_uid": "",
        "nucleus": hdr.get("nucleus", ""),
    }
