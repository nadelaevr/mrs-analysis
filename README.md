# mrs-analysis — MR Spectroscopy module for Aegleum

Analysis of proton (1H) MR spectroscopy for the **Aegleum** viewer: single-voxel (SVS) and multi-voxel (CSI / MRSI) acquisitions from GE, Siemens, Philips and other scanners that export standard DICOM MR Spectroscopy.

> **For research and educational use only. Not a certified medical device. Not intended for clinical diagnosis or treatment decisions.**

## Features

- **Automatic study scan.** Select one MRS series and the module finds the other spectroscopy series of the same study, groups spectra acquired at the same voxel location (for example short TE + intermediate TE), and picks the best matching 3D anatomy (T1 / FLAIR / T2) with the same `FrameOfReferenceUID`. Aegleum passes the study series list, so series stored in separate folders are found as well.
- **3D voxel localization.** Writes a labeled NIfTI overlay and one mask per voxel in the anatomy grid (DICOM LPS to NIfTI RAS), plus axial / coronal / sagittal localization images in the HTML report.
- **Preprocessing and fitting (pseudo-Voigt).**
  - automatic ppm calibration on NAA (2.02), Cr (3.03) and Cho (3.22);
  - baseline removal with asymmetric least squares, protecting the inverted lactate doublet at intermediate TE (~135–144 ms);
  - fitting of mI, Cho, Cr, NAA, lactate (including inversion at intermediate TE), lipids (0.9 / 1.3 ppm) and Glx (short TE);
  - quality metrics: water FWHM, water suppression, SNR, R² and CRLB%.
- **Metabolite ratios and water reference.** NAA/Cr, Cho/Cr, Cho/NAA, mI/Cr, Lac/Cr, Lip/Cr, and H2O-referenced values when the unsuppressed-water reference stored by GE in private tags (0043,1093) is present. When two or more voxels are present, the voxel with the more abnormal metabolite pattern is compared with the reference voxel (delta %).
- **Lactate / lipid check** across short TE and intermediate TE (lactate inversion at ~135–144 ms).
- **Outputs for Aegleum:** overlay, voxel masks, metrics table, spectrum curve, scalar ratios, `mrs_view.json` for the native MRS panel, and a self-contained interactive HTML report (voxel/TE switching, Cr / H2O / raw normalization, fit layers, ppm cursor, protocol text, CSI metabolite maps).
- **Languages.** Output is English by default. If Aegleum sends `"lang": "ru"` in the `--request` JSON (top level or inside `params`), progress messages, result labels, tables, protocol text and the HTML report are Russian.

## Supported data

| Source | Format | Notes |
|---|---|---|
| Any vendor | DICOM MR Spectroscopy Storage (`1.2.840.10008.5.1.4.1.1.4.2`), including Enhanced MR Spectroscopy | Single voxel and 2D/3D CSI. Time-domain FIDs are Fourier transformed; frequency-domain data are used directly. Echo time is read from `EchoTime` or from `EffectiveEchoTime` in the enhanced functional groups. Voxel position is read from GE private tags or from the standard Volume Localization Sequence. |
| GE | PROBE-SV screen-save images | The processed spectrum drawn in `PixelData` is traced and calibrated from the ppm axis ticks. |
| GE | CSI objects that contain Spectroscopy Data `(5600,0020)` | Treated as standard DICOM MRS. |
| Siemens | Single-voxel `.rda` export | Header + complex float64 FIDs. |
| Philips | `.SDAT` + `.SPAR` pair | Single voxel or CSI. |

Acquisition regimes:

- **Short TE** (about 20–60 ms): mI and Glx are reported.
- **Intermediate TE** (about 115–165 ms, typically 135 ms at 1.5 T and 144 ms at 3 T): lactate inversion is evaluated.
- **Long TE** (about 270–288 ms): fitted as non-inverted spectra; mI/Glx are not reported.
- **1.5 T and 3 T:** the ppm axis uses the transmitter frequency from the data, and the lactate doublet splitting is scaled by field strength.

### Known limitations

- GE P-files (`.7`) are not read. Export the spectroscopy series as DICOM.
- Siemens `.dat` / TWIX raw data and Philips raw `.data` files are not read.
- Spectra stored only as vendor screen captures other than GE PROBE-SV are not read.
- Voxel masks are axis-aligned boxes in patient coordinates; obliquely rotated voxels are approximated by their axis-aligned extent.
- Water-referenced concentrations need the GE unsuppressed-water reference; for other vendors only ratios to creatine are reported.
- Missing optional tags use safe defaults (for example TE from the series description, frequency from `MagneticFieldStrength`). Results from incomplete headers should be checked.
- CSI voxels are analyzed individually and shown as metabolite maps; lesion/reference labeling was designed for a small number of single voxels.

## Installation in Aegleum

1. In Aegleum open **Install module…** and choose this repository (public GitHub repository) or a ZIP archive of it.
2. The Python dependencies (`numpy`, `scipy`, `pydicom`, `nibabel`, `matplotlib`) are installed automatically into the module `.venv`.

## Command line

```bash
python run_mrs.py --input /path/to/study --output /path/to/out
python run_mrs.py --input /path/to/study --output /path/to/out --lang ru
```

## Tests

```bash
python -m pytest -q
```

## License

Copyright (C) 2026 Rostislav Nadelyaev.

This project is licensed under the **GNU General Public License v3.0** (GPL-3.0). See [LICENSE](LICENSE).

For research and educational use only. Not a certified medical device. Not intended for clinical diagnosis or treatment decisions.
