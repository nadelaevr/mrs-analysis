"""3D anatomical loading, auto-discovery, exact LPS->NIfTI voxel masks & canonical MPR slices."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom

from .mrs_parser import VoxelGroup


@dataclass
class AnatomyVolume:
    data: np.ndarray  # shape (X, Y, Z) matching affine_ras
    affine_ras: np.ndarray  # 4x4 voxel (i, j, k) -> RAS (mm)
    series_description: str
    frame_of_reference_uid: str
    source_path: str
    # Canonical RAS-oriented volume & affine for radiology AX/COR/SAG rendering
    canon_data: np.ndarray
    canon_affine_ras: np.ndarray
    canon_voxel_sizes: tuple[float, float, float]
    series_uid: str = ""
    has_pixels: bool = True


def _score_anatomy_candidate(ds: pydicom.Dataset, n_files: int, target_for: str) -> float:
    if n_files < 16:
        return -1.0
    for_uid = str(ds.get("FrameOfReferenceUID", ""))
    desc = str(ds.get("SeriesDescription", "")).upper()
    if any(k in desc for k in ("PROBE", "CSI", "SPECTRO", "LOCALIZER", "SCOUT", "SCREEN", "DWI", "DTI", "ADC", "DIFF", "TRACE", "PWI", "PERF", "SWAN", "FRACTIONAL", "ISOTROPIC", "AVERAGE DC", "BOLD", "FMRI")):
        return -1.0
    score = float(min(n_files, 300))
    if target_for and for_uid == target_for:
        score += 1000.0
    if any(k in desc for k in ("FSPGR", "MPRAGE", "BRAVO", "3D T1", "T1 3D", "T1_3D", "SAG T1", "T1")):
        score += 300.0
    elif "FLAIR" in desc:
        score += 200.0
    elif "T2" in desc:
        score += 150.0
    return score


def find_best_anatomy_folder(
    study_root: Path,
    target_for: str = "",
    target_study_uid: str = "",
) -> Path | None:
    """Find the best 3D anatomical DICOM series folder in study_root matching FrameOfReferenceUID."""
    if not study_root.exists():
        return None
    best_path: Path | None = None
    best_score = 0.0

    # Group files by parent directory
    dir_files: dict[Path, list[Path]] = {}
    for p in study_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".dcm", ".ima", "") and p.stat().st_size >= 1024:
            dir_files.setdefault(p.parent, []).append(p)

    for folder, files in dir_files.items():
        if len(files) < 16:
            continue
        try:
            ds = pydicom.dcmread(str(files[0]), stop_before_pixels=True, force=True)
        except Exception:
            continue
        if target_study_uid and str(ds.get("StudyInstanceUID", "")) not in ("", target_study_uid):
            continue
        if "ImagePositionPatient" not in ds or "ImageOrientationPatient" not in ds:
            continue
        sc = _score_anatomy_candidate(ds, len(files), target_for)
        if sc > best_score:
            best_score = sc
            best_path = folder

    return best_path


def load_anatomy(path: Path, target_series_uid: str = "") -> AnatomyVolume:
    """Load 3D anatomy from either a NIfTI file or a DICOM series folder."""
    if path.is_file() and (path.name.endswith(".nii") or path.name.endswith(".nii.gz")):
        img = nib.load(str(path))
        data = np.asarray(img.get_fdata(), dtype=np.float32)
        if data.ndim > 3:
            data = data[..., 0]
        aff = np.asarray(img.affine, dtype=np.float64)
        canon = nib.as_closest_canonical(nib.Nifti1Image(data, aff))
        c_data = np.asarray(canon.get_fdata(), dtype=np.float32)
        c_aff = np.asarray(canon.affine, dtype=np.float64)
        zooms = tuple(float(np.linalg.norm(c_aff[:3, i])) for i in range(3))
        return AnatomyVolume(
            data=data,
            affine_ras=aff,
            series_description=path.stem,
            frame_of_reference_uid="",
            source_path=str(path),
            canon_data=c_data,
            canon_affine_ras=c_aff,
            canon_voxel_sizes=zooms,
        )

    # DICOM folder: read headers first so mixed-series folders and compressed
    # transfer syntaxes (JPEG-LS / JPEG 2000 / JPEG Lossless without codecs)
    # still yield exact 3D voxel geometry and NIfTI masks for Aegleum.
    folder = path if path.is_dir() else path.parent
    by_uid: dict[str, list[tuple[float, Path, pydicom.Dataset]]] = {}
    for f in sorted(folder.iterdir()):
        if not f.is_file() or f.stat().st_size < 1024:
            continue
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
        except Exception:
            continue
        if "Rows" not in ds or "Columns" not in ds or "ImagePositionPatient" not in ds or "ImageOrientationPatient" not in ds:
            continue
        try:
            iop = np.array([float(x) for x in ds.ImageOrientationPatient], dtype=np.float64)
            ipp = np.array([float(x) for x in ds.ImagePositionPatient], dtype=np.float64)
            if iop.size < 6 or ipp.size < 3:
                continue
        except Exception:
            continue
        normal = np.cross(iop[:3], iop[3:6])
        proj = float(np.dot(ipp, normal))
        uid = str(ds.get("SeriesInstanceUID", ""))
        by_uid.setdefault(uid, []).append((proj, f, ds))

    if target_series_uid and len(by_uid.get(target_series_uid, [])) >= 2:
        slices = by_uid[target_series_uid]
    elif by_uid:
        scored = [
            (_score_anatomy_candidate(grp[0][2], len(grp), ""), len(grp), grp)
            for grp in by_uid.values()
            if len(grp) >= 2
        ]
        if scored:
            scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
            slices = scored[0][2]
        else:
            slices = []
    else:
        slices = []

    if len(slices) < 2:
        raise ValueError(f"Not enough 3D DICOM slices found in {folder}")

    slices.sort(key=lambda t: t[0])
    ds0 = slices[0][2]
    ds_last = slices[-1][2]
    iop = np.array([float(x) for x in ds0.ImageOrientationPatient], dtype=np.float64)
    row_cos = iop[:3]
    col_cos = iop[3:6]
    try:
        ps = [float(x) for x in ds0.PixelSpacing]
        if len(ps) < 2 or min(ps) <= 0:
            raise ValueError
    except Exception:
        ps = [1.0, 1.0]  # missing PixelSpacing: fall back to 1 mm pixels
    ipp0 = np.array([float(x) for x in ds0.ImagePositionPatient], dtype=np.float64)
    ipp_last = np.array([float(x) for x in ds_last.ImagePositionPatient], dtype=np.float64)
    slc_vec = (ipp_last - ipp0) / max(1, len(slices) - 1)

    rows, cols = int(ds0.Rows), int(ds0.Columns)
    n_slc = len(slices)
    # Volume indexed as (col, row, slice) so affine column 0 = row_cos*ps[1], col 1 = col_cos*ps[0]
    vol = np.zeros((cols, rows, n_slc), dtype=np.float32)
    has_pixels = True
    for k, (_, fpath, _) in enumerate(slices):
        try:
            ds_full = pydicom.dcmread(str(fpath), force=True)
            arr = ds_full.pixel_array.astype(np.float32)
            if arr.ndim > 2:
                arr = arr[0]
            slope = float(getattr(ds_full, "RescaleSlope", 1.0) or 1.0)
            inter = float(getattr(ds_full, "RescaleIntercept", 0.0) or 0.0)
            vol[:, :, k] = (arr * slope + inter).T
        except Exception:
            # Compressed DICOM without a Python pixel codec (e.g. JPEG-LS / JPEG2000):
            # keep exact geometry so 3D voxel masks are still generated for Aegleum.
            has_pixels = False
            vol.fill(0.0)
            break

    # LPS affine -> RAS affine (negate X and Y rows)
    aff_lps = np.eye(4, dtype=np.float64)
    aff_lps[:3, 0] = row_cos * ps[1]
    aff_lps[:3, 1] = col_cos * ps[0]
    aff_lps[:3, 2] = slc_vec
    aff_lps[:3, 3] = ipp0

    lps_to_ras = np.diag([-1.0, -1.0, 1.0, 1.0])
    aff_ras = lps_to_ras @ aff_lps

    canon = nib.as_closest_canonical(nib.Nifti1Image(vol, aff_ras))
    c_data = np.asarray(canon.get_fdata(), dtype=np.float32)
    c_aff = np.asarray(canon.affine, dtype=np.float64)
    zooms = tuple(float(np.linalg.norm(c_aff[:3, i])) for i in range(3))

    return AnatomyVolume(
        data=vol,
        affine_ras=aff_ras,
        series_description=str(ds0.get("SeriesDescription", folder.name)),
        frame_of_reference_uid=str(ds0.get("FrameOfReferenceUID", "")),
        source_path=str(folder),
        canon_data=c_data,
        canon_affine_ras=c_aff,
        canon_voxel_sizes=zooms,
        series_uid=str(ds0.get("SeriesInstanceUID", "")),
        has_pixels=has_pixels,
    )


def build_voxel_masks(
    anatomy: AnatomyVolume,
    groups: list[VoxelGroup],
    out_dir: Path,
) -> tuple[Path, list[tuple[int, Path]], np.ndarray]:
    """Build combined labeled NIfTI overlay + individual binary NIfTI masks in anatomy space.

    Returns (overlay_path, [(voxel_id, mask_path), ...], canonical_label_volume).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    shape = anatomy.data.shape
    aff_lps = np.diag([-1.0, -1.0, 1.0, 1.0]) @ anatomy.affine_ras
    inv_lps = np.linalg.inv(aff_lps)

    overlay = np.zeros(shape, dtype=np.uint8)
    mask_paths: list[tuple[int, Path]] = []

    for grp in groups:
        if grp.geometry is None:
            continue
        cx, cy, cz = grp.geometry.center_lps
        dx, dy, dz = grp.geometry.size_mm
        hx, hy, hz = dx * 0.5, dy * 0.5, dz * 0.5

        # Transform the 8 corners of the LPS voxel box into (i, j, k) to get tight index bounds
        corners_lps = np.array(
            [
                [cx + sx * hx, cy + sy * hy, cz + sz * hz, 1.0]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ],
            dtype=np.float64,
        )
        corners_ijk = (inv_lps @ corners_lps.T).T[:, :3]
        lo = np.maximum(0, np.floor(corners_ijk.min(axis=0)).astype(int) - 1)
        hi = np.minimum(np.array(shape) - 1, np.ceil(corners_ijk.max(axis=0)).astype(int) + 1)

        mask = np.zeros(shape, dtype=np.uint8)
        if np.all(hi >= lo):
            ii, jj, kk = np.meshgrid(
                np.arange(lo[0], hi[0] + 1),
                np.arange(lo[1], hi[1] + 1),
                np.arange(lo[2], hi[2] + 1),
                indexing="ij",
            )
            pts = np.stack([ii, jj, kk, np.ones_like(ii)], axis=-1).reshape(-1, 4)
            lps_pts = (aff_lps @ pts.T).T[:, :3]
            inside = (
                (np.abs(lps_pts[:, 0] - cx) <= hx)
                & (np.abs(lps_pts[:, 1] - cy) <= hy)
                & (np.abs(lps_pts[:, 2] - cz) <= hz)
            ).reshape(ii.shape)
            mask[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1] = inside.astype(np.uint8)
            overlay[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1] = np.where(
                inside, np.uint8(grp.voxel_id), overlay[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1]
            )

        m_path = out_dir / f"mrs_voxel_{grp.voxel_id}.nii.gz"
        nib.save(nib.Nifti1Image(mask, anatomy.affine_ras), str(m_path))
        mask_paths.append((grp.voxel_id, m_path))

    overlay_path = out_dir / "mrs_voxels_overlay.nii.gz"
    nib.save(nib.Nifti1Image(overlay, anatomy.affine_ras), str(overlay_path))

    # Reorient label volume to canonical RAS for display slices
    canon_overlay = nib.as_closest_canonical(nib.Nifti1Image(overlay, anatomy.affine_ras))
    canon_labels = np.rint(canon_overlay.get_fdata()).astype(np.uint8)

    return overlay_path, mask_paths, canon_labels


def find_best_anatomy_in_study_series(
    study_series: list[dict] | None,
    target_for: str = "",
    target_study_uid: str = "",
) -> Path | None:
    """Find best 3D anatomical DICOM folder from Aegleum's study_series list (including PACS temp folders)."""
    if not study_series:
        return None
    best_path: Path | None = None
    best_score = 0.0
    for item in study_series:
        if not isinstance(item, dict):
            continue
        suid = str(item.get("study_uid") or "").strip()
        if target_study_uid and suid and suid != target_study_uid:
            continue
        n_slc = int(item.get("slice_count") or 0)
        folder_str = str(item.get("folder") or "").strip()
        first_str = str(item.get("first_path") or "").strip()
        folder = Path(folder_str) if folder_str else (Path(first_str).parent if first_str else None)
        if folder is None or not folder.exists():
            continue
        probe = Path(first_str) if first_str and Path(first_str).is_file() else None
        if probe is None:
            dcm_files = [p for p in folder.iterdir() if p.is_file() and p.stat().st_size >= 1024]
            if len(dcm_files) < 16:
                continue
            probe = dcm_files[0]
            n_slc = max(n_slc, len(dcm_files))
        if n_slc < 16:
            continue
        try:
            ds = pydicom.dcmread(str(probe), stop_before_pixels=True, force=True)
        except Exception:
            continue
        if "ImagePositionPatient" not in ds or "ImageOrientationPatient" not in ds:
            continue
        sc = _score_anatomy_candidate(ds, n_slc, target_for)
        if sc > best_score:
            best_score = sc
            best_path = folder
    return best_path
