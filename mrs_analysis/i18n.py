"""Lightweight English/Russian localization for mrs-analysis outputs.

The output language is selected by the optional lang field of the Aegleum
--request JSON (top level or inside params), by the MRS_LANG environment
variable, or by the --lang CLI option. English is the default.
"""

from __future__ import annotations

import os
from typing import Any

DEFAULT_LANG = "en"
SUPPORTED_LANGS = ("en", "ru")


def normalize_lang(value: Any, default: str = DEFAULT_LANG) -> str:
    """Return 'en' or 'ru' for common spellings (ru, ru-RU, Russian, Русский)."""
    if value is None:
        return default
    text = str(value).strip().lower().replace("_", "-")
    if not text:
        return default
    if text.startswith("ru") or text in ("russian", "рус", "русский"):
        return "ru"
    if text.startswith("en") or text in ("english", "англ", "английский"):
        return "en"
    return default


def lang_from_request(request: dict[str, Any] | None) -> str:
    """Resolve language from an Aegleum request dict (lang / language / locale)."""
    request = request or {}
    params = request.get("params") if isinstance(request.get("params"), dict) else {}
    for source in (request, params):
        for key in ("lang", "language", "locale", "ui_lang", "ui_language"):
            if isinstance(source, dict) and source.get(key) not in (None, ""):
                return normalize_lang(source.get(key))
    env = os.environ.get("MRS_LANG") or os.environ.get("AEGLEUM_LANG")
    return normalize_lang(env)


# Strings keyed by stable identifiers. Placeholders are filled with str.format.
_STRINGS: dict[str, dict[str, str]] = {
    "hem_left": {"en": "Left hemisphere", "ru": "Левое полушарие"},
    "hem_right": {"en": "Right hemisphere", "ru": "Правое полушарие"},
    "hem_mid": {"en": "Midline", "ru": "Срединная локализация"},
    "role_single": {"en": "Voxel of interest", "ru": "Исследуемый воксель"},
    "role_lesion": {"en": "Lesion (probable pathology)", "ru": "Очаг (вероятная патология)"},
    "role_reference": {"en": "Contralateral reference", "ru": "Контралатеральная норма"},
    "role_extra": {"en": "Additional voxel", "ru": "Дополнительный воксель"},
    "role_short_lesion": {"en": "Lesion", "ru": "Очаг"},
    "role_short_reference": {"en": "Reference", "ru": "Норма"},
    "quality_good": {"en": "Excellent", "ru": "Отличное"},
    "quality_fair": {"en": "Acceptable", "ru": "Удовлетворительное"},
    "quality_poor": {"en": "Low", "ru": "Низкое"},
    "cn_na": {"en": "No data", "ru": "Нет данных"},
    "cn_normal": {"en": "Normal", "ru": "Норма"},
    "cn_borderline": {"en": "Borderline", "ru": "Погранично"},
    "cn_elevated": {"en": "Elevated", "ru": "Повышено"},
    "cn_marked": {"en": "Markedly elevated", "ru": "Выраженно повышено"},
    "lac_mixed": {"en": "Mixed Lac + Lip", "ru": "Смешанный Lac + Lip"},
    "lac_confirmed": {"en": "Lactate confirmed (TE {te} inversion)", "ru": "Лактат подтверждён (инверсия TE {te})"},
    "lac_lipids": {"en": "Predominantly lipids (no TE {te} inversion)", "ru": "Преимущественно липиды (без инверсии TE {te})"},
    "lac_need_long": {"en": "1.3 ppm peak (TE ~135-144 needed for Lac/Lip)", "ru": "Пик 1.3 ppm (нужен TE 144 для Lac/Lip)"},
    "lac_none": {"en": "Not detected", "ru": "Не выявлен"},
    "lac_expl_mixed": {
        "en": "Inversion at 1.33 ppm on TE {te} (depth {depth:.2f}xCr, SNR {snr:.1f}) confirms lactate; a prominent 0.9 ppm peak on short TE ({lip:.2f}xCr) indicates coexisting lipids (necrosis / myelin breakdown).",
        "ru": "Инверсия на 1.33 ppm при TE {te} (глубина {depth:.2f}×Cr, SNR {snr:.1f}) подтверждает лактат; выраженный пик 0.9 ppm на коротком TE ({lip:.2f}×Cr) указывает на сопутствующие липиды (некроз/миелин).",
    },
    "lac_expl_confirmed": {
        "en": "An inverted doublet at 1.33 ppm on TE {te} ms (depth {depth:.2f}xCr, SNR {snr:.1f}) confirms lactate (anaerobic glycolysis / hypoxia / high-grade process).",
        "ru": "Инвертированный дублет на 1.33 ppm при TE {te} мс (глубина {depth:.2f}×Cr, SNR {snr:.1f}) подтверждает лактат (анаэробный гликолиз / гипоксия / высокозлокачественный процесс).",
    },
    "lac_expl_lipids": {
        "en": "The 0.9-1.3 ppm signal on short TE (Lip 0.9={lip:.2f}xCr, 1.3 ppm={pos:.2f}xCr) shows no convincing inversion on TE {te} (SNR_inv={snr:.1f}), which is typical of lipids.",
        "ru": "Пик в области 0.9–1.3 ppm на коротком TE (Lip 0.9={lip:.2f}×Cr, 1.3 ppm={pos:.2f}×Cr) не даёт достоверной инверсии на TE {te} (SNR_inv={snr:.1f}), что характерно для липидов.",
    },
    "lac_expl_need_long": {
        "en": "Signal is present at 0.9-1.3 ppm on short TE; a TE of about 135-144 ms is required to separate lactate from lipids.",
        "ru": "Выявлен сигнал в области 0.9–1.3 ppm на коротком TE; для разделения лактата и липидов требуется TE 144 мс.",
    },
    "lac_expl_none": {
        "en": "No significant lactate (1.33 ppm) or mobile lipid (0.9 ppm) peaks are identified.",
        "ru": "Значимых пиков лактата (1.33 ppm) и свободных липидов (0.9 ppm) не определяется.",
    },
    "lac_expl_alanine": {
        "en": " Note: an inverted signal at 1.48 ppm (SNR {snr:.1f}) may represent alanine (a marker associated with meningioma).",
        "ru": " Внимание: отмечен инвертированный сигнал на 1.48 ppm (SNR {snr:.1f}) — возможен аланин (маркер менингиомы).",
    },
    "flag_cn_text": {
        "en": "An elevated Cho/NAA index suggests increased membrane turnover / cellular proliferation and reduced neuronal density.",
        "ru": "Повышение индекса Cho/NAA указывает на пролиферативную/мембранную активность и снижение нейрональной плотности.",
    },
    "flag_mi_text": {
        "en": "Elevated myo-inositol is associated with gliosis / astrocytic proliferation (often in low-grade gliomas).",
        "ru": "Повышение мио-инозитола характерно для глиоза / астроцитарной пролиферации (часто при глиомах низкой степени).",
    },
    "flag_water_title": {"en": "Water reference (TE {te}): Cr/H2O {d:+.0f}%", "ru": "Поправка на воду (TE {te}): Cr/H2O {d:+.0f}%"},
    "flag_water_h2o": {
        "en": " with the H2O signal increased by {d:+.0f}% (edema / tissue change)",
        "ru": " при росте сигнала H2O на {d:+.0f}% (отёк/тканевые изменения)",
    },
    "flag_water_text": {
        "en": "In {lesion} the Cr/H2O concentration is reduced by {d:.0f}%{h2o}; the rise in Cho/Cr is partly driven by the creatine decrease - also review Cho/H2O and NAA/H2O.",
        "ru": "В {lesion} концентрация Cr/H2O снижена на {d:.0f}%{h2o}; рост отношения Cho/Cr частично обусловлен падением креатина — оценивайте также Cho/H2O и NAA/H2O.",
    },
    "plot_spectrum": {"en": "Spectrum", "ru": "Спектр"},
    "plot_fit": {"en": "Fit (Voigt)", "ru": "Фит (Voigt)"},
    "plot_ms": {"en": "ms", "ru": "мс"},
    "plot_mhz": {"en": "MHz", "ru": "МГц"},
    "plot_hz": {"en": "Hz", "ru": "Гц"},
    "plot_header": {"en": "MR Spectroscopy ({kind})", "ru": "МР-спектроскопия ({kind})"},
    "plot_ylabel": {"en": "Rel. (Cr=1)", "ru": "Отн. (Cr=1)"},
    "plot_xlabel": {"en": "Chemical shift (ppm)", "ru": "Химический сдвиг (ppm)"},
    "cmp_title": {
        "en": "Voxel comparison: {a} (Lesion) vs {b} (Reference) - normalized to Cr and to water (H2O)",
        "ru": "Сравнение вокселей: {a} (Очаг) vs {b} (Норма) — нормировка по Cr и по воде (H2O)",
    },
    "cmp_mode_cr": {"en": "Normalized to Cr (Cr = 1.0)", "ru": "Нормировка по Cr (Cr = 1.0)"},
    "cmp_mode_water": {"en": "Unsuppressed-water reference (H2O, i.u.)", "ru": "Поправка на неподавленную воду (H2O, усл. ед.)"},
    "cmp_ratios_title": {
        "en": "Metabolite ratios (TE {te} ms, delta% Lesion vs Reference)",
        "ru": "Отношения метаболитов (TE {te} мс, Δ% Очаг vs Норма)",
    },
    "cmp_water_title": {
        "en": "H2O-referenced concentrations (TE {te} ms){note}",
        "ru": "Концентрации с поправкой на H2O (TE {te} мс){note}",
    },
    "cmp_no_water": {"en": "No unsuppressed water (H2O) reference available", "ru": "Нет данных неподавленной воды (H2O)"},
    "proto_header": {"en": "MR SPECTROSCOPY (1H-MRS, {kind}):", "ru": "МР-СПЕКТРОСКОПИЯ (1H-MRS, {kind}):"},
    "proto_voxel": {"en": "- Voxel {label} ({role}): {loc}.", "ru": "- Воксель {label} ({role}): {loc}."},
    "proto_loc": {
        "en": "{hem}, center LPS ({x:.1f}; {y:.1f}; {z:.1f}) mm, volume {vol:.1f} cm3 ({sx:.0f}x{sy:.0f}x{sz:.0f} mm)",
        "ru": "{hem}, центр LPS ({x:.1f}; {y:.1f}; {z:.1f}) мм, объём {vol:.1f} см³ ({sx:.0f}×{sy:.0f}×{sz:.0f} мм)",
    },
    "proto_te": {"en": "TE {te} ms (#{series}): ", "ru": "TE {te} мс (#{series}): "},
    "proto_lac_inv": {"en": "inverted lactate doublet (1.33 ppm)", "ru": "инвертированный дублет лактата (1.33 ppm)"},
    "proto_water": {
        "en": "[H2O-referenced: NAA={naa}, Cr={cr}, Cho={cho} i.u.]",
        "ru": "[по H2O: NAA={naa}, Cr={cr}, Cho={cho} усл.ед.]",
    },
    "proto_quality": {"en": "quality {grade} (SNR {snr:.0f}", "ru": "качество {grade} (SNR {snr:.0f}"},
    "proto_fwhm": {"en": ", FWHM {v:.0f} Hz", "ru": ", FWHM {v:.0f} Гц"},
    "proto_ws": {"en": ", water suppression {v:.0f}%", "ru": ", подавление воды {v:.0f}%"},
    "proto_lac_header": {"en": "Lactate / lipid analysis (short TE <-> TE ~135-144):", "ru": "Анализ лактата / липидов (TE 35 ↔ TE 144):"},
    "proto_cmp_header": {"en": "Comparative analysis (lesion vs contralateral reference):", "ru": "Сравнительный анализ (очаг vs контралатеральная норма):"},
    "proto_h2o_signal": {"en": "H2O signal {d}", "ru": "сигнал H2O {d}"},
    "proto_conclusion": {
        "en": "Conclusion: voxel {lesion} shows marked metabolic changes (decreased NAA/Cr, increased Cho/Cr and Cho/NAA) compared with the contralateral reference ({ref}), a pattern associated with proliferative / glial processes (interpret together with structural MRI and contrast enhancement).",
        "ru": "Заключение: в вокселе {lesion} определяются выраженные метаболические изменения (снижение NAA/Cr, повышение Cho/Cr и Cho/NAA) по сравнению с контралатеральной нормой ({ref}), что характерно для пролиферативного/глиального процесса (оценивать в совокупности со структурной МРТ и контрастированием).",
    },
    "proto_water_note": {"en": "Water (H2O) note: ", "ru": "Примечание по воде (H2O): "},
    "proto_disclaimer": {
        "en": "Research / educational output. Not a certified medical device; not for diagnostic use.",
        "ru": "Результат для исследовательских и образовательных целей. Не является сертифицированным медицинским изделием и не предназначен для диагностики.",
    },
    "csv_header": {
        "en": "Voxel,Role,Series,TE_ms,Hemisphere,Volume_cm3,NAA/Cr,Cho/Cr,Cho/NAA,mI/Cr,Lac/Cr,Vendor_NAA/Cr,Vendor_Cho/Cr,Vendor_mI/Cr,NAA/H2O,Cr/H2O,Cho/H2O,H2O_signal,FWHM_Hz,WaterSuppression_pct,SNR,R2,Quality,Lactate_Lipids",
        "ru": "Воксель,Роль,Серия,TE_мс,Полушарие,Объём_см3,NAA/Cr,Cho/Cr,Cho/NAA,mI/Cr,Lac/Cr,GE_NAA/Cr,GE_Cho/Cr,GE_mI/Cr,NAA/H2O,Cr/H2O,Cho/H2O,H2O_инт,FWHM_Гц,Вода_%,SNR,R2,Качество,Лактат_Липиды",
    },
    "prog_discover": {"en": "Finding and reading MR spectroscopy series...", "ru": "Поиск и чтение серий МР-спектроскопии..."},
    "err_no_mrs": {
        "en": "No MR spectroscopy data found in {path} (supported: DICOM MR Spectroscopy, GE PROBE-SV screen saves, Siemens .rda, Philips .SDAT/.SPAR).",
        "ru": "В папке {path} не найдены данные МР-спектроскопии (поддерживаются: DICOM MR Spectroscopy, GE PROBE-SV, Siemens .rda, Philips .SDAT/.SPAR).",
    },
    "prog_found": {"en": "Spectra found: {n}, voxels: {v}. Fitting peaks...", "ru": "Найдено серий: {n}, вокселей: {v}. Фиттинг пиков..."},
    "prog_fit": {"en": "Fitting #{series} (TE {te} ms)...", "ru": "Фиттинг #{series} (TE {te} мс)..."},
    "prog_anatomy": {"en": "Loading 3D anatomy ({name}) and localizing voxels...", "ru": "Загрузка 3D-анатомии ({name}) и локализация вокселей..."},
    "prog_report": {"en": "Building plots, interactive view and report...", "ru": "Построение графиков, интерактивного вида и отчёта..."},
    "prog_done": {"en": "MR spectroscopy analysis complete.", "ru": "Анализ МР-спектроскопии завершён."},
    "lbl_overlay": {"en": "MRS voxels (3D)", "ru": "MRS воксели (3D)"},
    "lbl_voxel": {"en": "Voxel {label}", "ru": "Воксель {label}"},
    "lbl_table": {"en": "MRS metrics", "ru": "Метрики MRS"},
    "lbl_curve": {"en": "Spectrum (Cr=1)", "ru": "Спектр (Cr=1)"},
    "lbl_view": {"en": "Interactive MRS spectrum", "ru": "Интерактивный спектр MRS"},
    "lbl_report": {"en": "Interactive MRS report (HTML)", "ru": "Интерактивный отчёт MRS (HTML)"},
    "err_no_input": {"en": "No MR spectroscopy input folder was provided (input 'mrs').", "ru": "Не указана папка с серией МР-спектроскопии (вход mrs)."},
    "err_not_found": {"en": "Path not found: {path}", "ru": "Путь не найден: {path}"},
    "err_module": {"en": "mrs-analysis module error: {err}", "ru": "Ошибка модуля mrs-analysis: {err}"},
    "cli_done": {"en": "Done. Results saved to: {path}", "ru": "Готово! Результаты сохранены в: {path}"},
    "kind_ge_probe": {"en": "GE PROBE-SV", "ru": "GE PROBE-SV"},
    "kind_dicom": {"en": "DICOM MRS", "ru": "DICOM MRS"},
    "kind_csi": {"en": "CSI", "ru": "CSI"},
    "kind_rda": {"en": "Siemens RDA", "ru": "Siemens RDA"},
    "kind_sdat": {"en": "Philips SDAT/SPAR", "ru": "Philips SDAT/SPAR"},
    "kind_mixed": {"en": "multi-vendor", "ru": "разные форматы"},
}

ROLE_KEYS = {
    "single": "role_single",
    "lesion": "role_lesion",
    "reference": "role_reference",
    "extra": "role_extra",
}


def tr(key: str, lang: str = DEFAULT_LANG, **kwargs: Any) -> str:
    """Translate key into lang (falls back to English, then to the key itself)."""
    entry = _STRINGS.get(key)
    if entry is None:
        return key
    lang = normalize_lang(lang)
    text = entry.get(lang) or entry.get("en") or key
    if kwargs:
        try:
            return text.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            return text
    return text


def role_text(code: str, lang: str = DEFAULT_LANG) -> str:
    """Translate a voxel role code (single/lesion/reference/extra)."""
    if not code:
        return ""
    return tr(ROLE_KEYS.get(code, code), lang)


def hemisphere_text(center_x_lps: float, lang: str = DEFAULT_LANG) -> str:
    """Hemisphere name from the LPS X coordinate (+X = patient left)."""
    if center_x_lps > 4.0:
        return tr("hem_left", lang)
    if center_x_lps < -4.0:
        return tr("hem_right", lang)
    return tr("hem_mid", lang)


def kind_label(kinds: list[str], lang: str = DEFAULT_LANG) -> str:
    """Human label for the set of source formats present in a result."""
    mapping = {
        "GE_PROBE_SV": "kind_ge_probe",
        "DICOM_MRS": "kind_dicom",
        "GE_CSI_VOXEL": "kind_csi",
        "CSI_VOXEL": "kind_csi",
        "SIEMENS_RDA": "kind_rda",
        "PHILIPS_SDAT": "kind_sdat",
    }
    labels = []
    for k in kinds:
        lab = tr(mapping.get(k, "kind_dicom"), lang)
        if lab not in labels:
            labels.append(lab)
    if not labels:
        return tr("kind_dicom", lang)
    if len(labels) == 1:
        return labels[0]
    return " / ".join(labels)
