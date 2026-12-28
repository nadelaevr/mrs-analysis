"""Synthetic MRS data generators (no patient data)."""
from __future__ import annotations

import numpy as np

PEAKS_SHORT = [  # (ppm, amplitude, fwhm_ppm)
    (3.56, 0.45, 0.06), (3.22, 0.8, 0.05), (3.03, 1.0, 0.05), (2.02, 1.5, 0.05),
]


def synth_fid(n=2048, bw=2000.0, freq=123.2, peaks=PEAKS_SHORT, ref=4.7, reverse=False, phase_deg=25.0):
    t = np.arange(n) / bw
    fid = np.zeros(n, dtype=np.complex128)
    for ppm, amp, w in peaks:
        f_hz = (ref - ppm) * freq
        t2 = 1.0 / (np.pi * w * freq)
        fid += amp * np.exp(2j * np.pi * f_hz * t) * np.exp(-t / t2)
    fid *= np.exp(1j * np.deg2rad(phase_deg))
    if reverse:
        fid = np.conj(fid)
    rng = np.random.default_rng(1)
    fid += rng.normal(0, 0.002, n) + 1j * rng.normal(0, 0.002, n)
    return fid


def write_dicom_mrs(path, fid=None, fids=None, te=35.0, tr=2000.0, freq=123.2, bw=2000.0,
                    manufacturer="SIEMENS", enhanced=True, slabs=True, drop_te=False,
                    rows=None, cols=None, frames=1, domain="TIME", patient_id="SYNTH001"):
    import pydicom
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4.2"
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=fm, preamble=b"\0" * 128)
    ds.SOPClassUID = fm.MediaStorageSOPClassUID
    ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
    ds.Modality = "MR"
    ds.Manufacturer = manufacturer
    ds.PatientName = "Synthetic^Phantom"
    ds.PatientID = patient_id
    ds.StudyDate = "20260101"
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.FrameOfReferenceUID = generate_uid()
    ds.SeriesNumber = 7
    ds.SeriesDescription = "svs_se_35"
    if fids is None:
        fids = [fid if fid is not None else synth_fid(freq=freq, bw=bw)]
    n_vox = len(fids)
    n = len(fids[0])
    if rows is None:
        rows, cols = 1, n_vox
    ds.Rows = rows
    ds.Columns = cols
    ds.NumberOfFrames = frames
    ds.DataPointColumns = n
    ds.DataRepresentation = "COMPLEX"
    ds.SignalDomainColumns = domain
    if not enhanced:
        if not drop_te:
            ds.EchoTime = te
        ds.RepetitionTime = tr
        ds.ImagingFrequency = freq
    else:
        shared = Dataset()
        if not drop_te:
            echo = Dataset()
            echo.EffectiveEchoTime = te
            shared.MREchoSequence = Sequence([echo])
        shared.TransmitterFrequency = freq
        ds.SharedFunctionalGroupsSequence = Sequence([shared])
        ds.RepetitionTime = tr
    ds.SpectralWidth = bw
    if slabs:
        seq = []
        for orient, mid, th in (((1, 0, 0), (-12.0, 5.0, 30.0), 20.0),
                                ((0, 1, 0), (-12.0, 5.0, 30.0), 20.0),
                                ((0, 0, 1), (-12.0, 5.0, 30.0), 15.0)):
            it = Dataset()
            it.SlabOrientation = list(orient)
            it.MidSlabPosition = list(mid)
            it.SlabThickness = th
            seq.append(it)
        ds.VolumeLocalizationSequence = Sequence(seq)
    data = np.concatenate([np.stack([f.real, f.imag], axis=-1).astype("<f4").ravel() for f in fids])
    ds.add_new((0x5600, 0x0020), "OF", data.tobytes())
    ds.save_as(str(path), enforce_file_format=True)
    return ds


def write_rda(path, fid=None, te=30.0, freq_hz=123250000.0, dwell_us=500.0):
    fid = synth_fid() if fid is None else fid
    header = f""">>> Begin of header <<<
PatientName: Synthetic^Phantom
TE: {te}
TR: 2000
DwellTime: {dwell_us}
MRFrequency: {freq_hz}
VectorSize: {len(fid)}
CSIMatrixSize[0]: 1
CSIMatrixSize[1]: 1
CSIMatrixSize[2]: 1
VOIPositionSag: 12.0
VOIPositionCor: 5.0
VOIPositionTra: 30.0
VOIThickness: 15.0
VOIReadoutFOV: 20.0
VOIPhaseFOV: 20.0
VOINormalSag: 0
VOINormalCor: 0
VOINormalTra: 1
VOIRowSag: 1
VOIRowCor: 0
VOIRowTra: 0
>>> End of header <<<
"""
    data = np.empty(2 * len(fid), dtype="<f8")
    data[0::2] = fid.real
    data[1::2] = fid.imag
    path.write_bytes(header.encode("latin-1") + data.tobytes())


def write_sdat(base, fid=None):
    fid = synth_fid(freq=127.7) if fid is None else fid
    spar = base.with_suffix(".SPAR")
    sdat = base.with_suffix(".SDAT")
    spar.write_text(f"""! Philips
samples : {len(fid)}
rows : {len(fid)}
synthesizer_frequency : 127.700000
sample_frequency : 2000.0
echo_time : 144.0
repetition_time : 2000.0
ap_size : 20
lr_size : 20
cc_size : 15
ap_off_center : 5
lr_off_center : -12
cc_off_center : 30
""")
    data = np.empty(2 * len(fid), dtype="<f4")
    data[0::2] = fid.real
    data[1::2] = fid.imag
    sdat.write_bytes(data.tobytes())
    return sdat, spar
