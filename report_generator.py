"""
report_generator.py
-------------------
Project 3: Automated Clinical Report Generator

Generates a structured clinical PDF report from a single DICOM slice, including:
  - Patient / study metadata header
  - Original DICOM slice image
  - Segmented lesion overlay image
  - Pixel intensity histogram
  - Quantitative statistics table

Single public API
-----------------
    from report_generator import generate_report
    generate_report("path/to/slice.dcm", "output/report.pdf")

CLI
---
    python report_generator.py --input path/to/slice.dcm --output report.pdf
"""

import os
import argparse
import tempfile
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for scripting
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import pydicom
import imageio.v3 as iio
from scipy.ndimage import (
    label as nd_label,
    binary_fill_holes,
    binary_opening as nd_opening,
    binary_closing as nd_closing,
)
from skimage.morphology import disk, remove_small_objects
from skimage.filters import threshold_otsu

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image as RLImage, HRFlowable,
)


# ─── Colour palette ───────────────────────────────────────────────────────────

_BRAND_BLUE   = colors.HexColor("#1a4f7a")
_BRAND_LIGHT  = colors.HexColor("#e8f4f8")
_ACCENT_RED   = colors.HexColor("#c0392b")
_GRAY_TEXT    = colors.HexColor("#555555")
_DARK_TEXT    = colors.HexColor("#1a1a1a")
_TABLE_HEADER = colors.HexColor("#2c6b9e")
_TABLE_EVEN   = colors.HexColor("#f0f7fb")
_RULE_LIGHT   = colors.HexColor("#c5dce8")


# ─── Image loading (DICOM + raster) ───────────────────────────────────────────

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def _load_image(input_path: str):
    """
    Load a 2D image slice from a DICOM (.dcm) or raster image file
    (PNG / JPG / TIFF / BMP).

    Returns
    -------
    arr  : np.ndarray float32 — pixel values (HU for DICOM; [0,255] for images)
    meta : dict of str → str  — metadata fields (N/A for non-DICOM)
    """
    ext = os.path.splitext(input_path)[1].lower()

    if ext == ".dcm":
        ds  = pydicom.dcmread(input_path)
        arr = ds.pixel_array.astype(np.float32)
        arr = arr * float(getattr(ds, "RescaleSlope",    1)) \
                 + float(getattr(ds, "RescaleIntercept", 0))

        def _s(tag):
            v = getattr(ds, tag, None)
            if v is None:
                return "N/A"
            if hasattr(v, "__iter__") and not isinstance(v, str):
                return str(list(v))
            return str(v)

        meta = {
            "PatientName":       _s("PatientName"),
            "PatientID":         _s("PatientID"),
            "PatientAge":        _s("PatientAge"),
            "PatientSex":        _s("PatientSex"),
            "Modality":          _s("Modality"),
            "StudyDate":         _s("StudyDate"),
            "StudyDescription":  _s("StudyDescription"),
            "SeriesDescription": _s("SeriesDescription"),
            "SliceThickness":    _s("SliceThickness"),
            "PixelSpacing":      _s("PixelSpacing"),
            "Rows":              _s("Rows"),
            "Columns":           _s("Columns"),
            "InstanceNumber":    _s("InstanceNumber"),
            "Manufacturer":      _s("Manufacturer"),
            "InstitutionName":   _s("InstitutionName"),
        }
        return arr, meta

    elif ext in _IMAGE_EXTS:
        raw = iio.imread(input_path)
        # RGB / RGBA → grayscale
        if raw.ndim == 3:
            raw = np.mean(raw[..., :3], axis=2)
        arr = raw.astype(np.float32)

        h, w = arr.shape
        meta = {
            "PatientName":       "N/A",
            "PatientID":         "N/A",
            "PatientAge":        "N/A",
            "PatientSex":        "N/A",
            "Modality":          "MRI (image file)",
            "StudyDate":         "N/A",
            "StudyDescription":  "N/A",
            "SeriesDescription": os.path.basename(input_path),
            "SliceThickness":    "N/A",
            "PixelSpacing":      "N/A",
            "Rows":              str(h),
            "Columns":           str(w),
            "InstanceNumber":    "N/A",
            "Manufacturer":      "N/A",
            "InstitutionName":   "N/A",
        }
        return arr, meta

    else:
        raise ValueError(f"Unsupported file type: {ext}. "
                         f"Expected .dcm or one of {_IMAGE_EXTS}")


# ─── Segmentation ─────────────────────────────────────────────────────────────

def _normalize(arr: np.ndarray) -> np.ndarray:
    lo, hi = arr.min(), arr.max()
    if hi == lo:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - lo).astype(np.float32) / (hi - lo)


def _segment(arr: np.ndarray, min_size: int = 150,
             open_radius: int = 2, close_radius: int = 5):
    """
    Two-pass lesion segmentation.

    Pass 1 — extract tissue mask via Otsu threshold.
    Pass 2 — isolate top-8% brightest pixels within that mask,
              apply morphological cleanup, pick the region with
              the highest mean intensity as the lesion.

    Returns
    -------
    mask  : np.ndarray bool  — lesion binary mask (same shape as arr)
    props : dict | None      — region statistics, or None if no lesion found
    """
    norm = _normalize(arr)

    # ── Pass 1: tissue mask ───────────────────────────────────────────────────
    t_bg       = threshold_otsu(norm)
    brain_mask = binary_fill_holes(norm > t_bg)
    brain_mask = remove_small_objects(brain_mask, min_size=500)

    brain_vals = norm[brain_mask]
    if len(brain_vals) == 0:
        return np.zeros_like(norm, dtype=bool), None

    # ── Pass 2: lesion candidates ─────────────────────────────────────────────
    t_lesion  = np.percentile(brain_vals, 92)
    candidate = (norm > t_lesion) & brain_mask
    candidate = nd_opening(candidate, iterations=3)
    candidate = nd_closing(candidate, structure=disk(close_radius))
    candidate = binary_fill_holes(candidate)
    candidate = remove_small_objects(candidate, min_size=min_size)

    labeled, n_regions = nd_label(candidate)
    if n_regions == 0:
        return np.zeros_like(norm, dtype=bool), None

    # Select region with highest mean intensity
    best = max(range(1, n_regions + 1), key=lambda l: norm[labeled == l].mean())
    mask = labeled == best

    region_px = arr[mask]
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]

    props = {
        "area":           int(mask.sum()),
        "mean_intensity": float(region_px.mean()),
        "min_intensity":  float(region_px.min()),
        "max_intensity":  float(region_px.max()),
        "std_intensity":  float(region_px.std()),
        "bbox":           (int(rows[0]), int(cols[0]), int(rows[-1]), int(cols[-1])),
    }
    return mask, props


# ─── Image rendering (matplotlib → PNG temp files) ───────────────────────────

def _render_original(arr: np.ndarray, path: str) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(_normalize(arr), cmap="gray", origin="upper", interpolation="lanczos")
    ax.axis("off")
    ax.set_title("Original Slice", fontsize=10, fontweight="bold",
                 color="#1a4f7a", pad=6)
    fig.patch.set_facecolor("white")
    plt.tight_layout(pad=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_segmented(arr: np.ndarray, mask: np.ndarray, path: str) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    norm = _normalize(arr)
    ax.imshow(norm, cmap="gray", origin="upper", interpolation="lanczos")

    if mask is not None and mask.any():
        overlay       = np.zeros((*norm.shape, 4), dtype=np.float32)
        overlay[mask] = [1.0, 0.2, 0.2, 0.45]   # translucent red highlight
        ax.imshow(overlay, origin="upper")
        legend_patch = mpatches.Patch(color=(1.0, 0.2, 0.2, 0.7), label="Lesion region")
        ax.legend(handles=[legend_patch], loc="lower right",
                  fontsize=7, framealpha=0.6, facecolor="white")

    ax.axis("off")
    ax.set_title("Segmented Lesion", fontsize=10, fontweight="bold",
                 color="#1a4f7a", pad=6)
    fig.patch.set_facecolor("white")
    plt.tight_layout(pad=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_histogram(arr: np.ndarray, mask: np.ndarray | None,
                      path: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 2.8))

    ax.hist(arr.flatten(), bins=128, color="#2c6b9e", alpha=0.65,
            label="Full image", density=True)

    if mask is not None and mask.any():
        ax.hist(arr[mask], bins=64, color="#e74c3c", alpha=0.75,
                label="Lesion region", density=True)

    ax.set_xlabel("Pixel Intensity (HU)", fontsize=9, color="#333")
    ax.set_ylabel("Density",              fontsize=9, color="#333")
    ax.set_title("Pixel Intensity Distribution", fontsize=10,
                 fontweight="bold", color="#1a4f7a")
    ax.legend(fontsize=8, framealpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.set_facecolor("#fafafa")
    fig.patch.set_facecolor("white")
    plt.tight_layout(pad=0.5)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ─── PDF assembly ─────────────────────────────────────────────────────────────

def _fmt_date(raw: str) -> str:
    """Convert YYYYMMDD → DD/MM/YYYY; pass through anything else unchanged."""
    if len(raw) == 8 and raw.isdigit():
        return f"{raw[6:8]}/{raw[4:6]}/{raw[:4]}"
    return raw


def _build_pdf(output_path: str, meta: dict, props: dict | None,
               img_original: str, img_segmented: str,
               img_histogram: str, arr: np.ndarray) -> None:
    """Assemble and write the final PDF using ReportLab Platypus."""

    page_w, _page_h = A4
    margin = 1.8 * cm
    avail  = page_w - 2 * margin

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=margin, rightMargin=margin,
        topMargin=margin,  bottomMargin=margin,
    )

    # ── Shared paragraph styles ───────────────────────────────────────────────
    def _style(name, font="Helvetica", size=8, color=_DARK_TEXT,
               align=TA_LEFT, bold=False, italic=False, **kw):
        fn = font
        if bold and italic:  fn = f"{font}-BoldOblique"
        elif bold:           fn = f"{font}-Bold"
        elif italic:         fn = f"{font}-Oblique"
        return ParagraphStyle(name, fontName=fn, fontSize=size,
                              textColor=color, alignment=align, **kw)

    story = []

    # ── Header banner ─────────────────────────────────────────────────────────
    hdr_data = [[
        Paragraph("CLINICAL IMAGING REPORT",
                  _style("h1", size=17, color=colors.white,
                         align=TA_LEFT, bold=True)),
        Paragraph(f"Generated: {datetime.now().strftime('%d %b %Y  %H:%M')}",
                  _style("hdate", size=8, color=colors.white, align=TA_CENTER)),
    ]]
    hdr = Table(hdr_data, colWidths=[avail * 0.68, avail * 0.32])
    hdr.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, -1), _BRAND_BLUE),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING",  (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING",   (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 12),
    ]))
    story.append(hdr)
    story.append(Spacer(1, 0.4 * cm))

    # ── Patient / study info grid ─────────────────────────────────────────────
    lbl = _style("lbl", bold=True, size=8, color=_BRAND_BLUE)
    val = _style("val", size=8, color=_DARK_TEXT)

    def _lv(label_text, value_text):
        return [Paragraph(label_text, lbl), Paragraph(str(value_text), val)]

    col = avail / 4
    info_rows = [
        _lv("Patient Name",     meta["PatientName"])
            + _lv("Modality",          meta["Modality"]),
        _lv("Patient ID",       meta["PatientID"])
            + _lv("Study Date",        _fmt_date(meta["StudyDate"])),
        _lv("Age / Sex",        f"{meta['PatientAge']} / {meta['PatientSex']}")
            + _lv("Institution",       meta["InstitutionName"]),
        _lv("Study Description",meta["StudyDescription"])
            + _lv("Series Description",meta["SeriesDescription"]),
        _lv("Image Dimensions", f"{meta['Rows']} × {meta['Columns']} px")
            + _lv("Slice #",           meta["InstanceNumber"]),
        _lv("Slice Thickness",  meta["SliceThickness"])
            + _lv("Pixel Spacing",     meta["PixelSpacing"]),
    ]

    info_tbl = Table(info_rows, colWidths=[col * 0.6, col * 1.4] * 2)
    info_tbl.setStyle(TableStyle([
        ("GRID",         (0, 0), (-1, -1), 0.3, _RULE_LIGHT),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING",  (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING",   (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
        # Alternate row backgrounds
        *[("BACKGROUND", (0, i), (-1, i),
           _BRAND_LIGHT if i % 2 == 0 else colors.white)
          for i in range(len(info_rows))],
    ]))
    story.append(info_tbl)
    story.append(Spacer(1, 0.35 * cm))
    story.append(HRFlowable(width="100%", thickness=1.5, color=_BRAND_BLUE))
    story.append(Spacer(1, 0.35 * cm))

    # ── Section-heading helper ────────────────────────────────────────────────
    sec = _style("sec", size=10, color=_BRAND_BLUE, bold=True, spaceAfter=4)

    # ── Imaging: original + segmented side by side ────────────────────────────
    story.append(Paragraph("Imaging Findings", sec))
    img_w = (avail - 0.4 * cm) / 2

    img_tbl = Table(
        [[RLImage(img_original, width=img_w, height=img_w),
          RLImage(img_segmented, width=img_w, height=img_w)]],
        colWidths=[img_w, img_w],
    )
    img_tbl.setStyle(TableStyle([
        ("ALIGN",        (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING",  (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("LINEABOVE",    (0, 0), (-1, 0),  0.5, _RULE_LIGHT),
        ("LINEBELOW",    (0, 0), (-1, -1), 0.5, _RULE_LIGHT),
        ("LINEBEFORE",   (0, 0), (0, -1),  0.5, _RULE_LIGHT),
        ("LINEAFTER",    (-1, 0),(-1, -1), 0.5, _RULE_LIGHT),
        ("INNERGRID",    (0, 0), (-1, -1), 0.5, _RULE_LIGHT),
    ]))
    story.append(img_tbl)
    story.append(Spacer(1, 0.4 * cm))

    # ── Histogram ─────────────────────────────────────────────────────────────
    story.append(Paragraph("Pixel Intensity Distribution", sec))
    story.append(RLImage(img_histogram, width=avail, height=avail * 0.37))
    story.append(Spacer(1, 0.4 * cm))

    # ── Quantitative statistics table ─────────────────────────────────────────
    story.append(Paragraph("Quantitative Analysis", sec))

    g_mean = float(arr.mean())
    g_std  = float(arr.std())
    g_min  = float(arr.min())
    g_max  = float(arr.max())
    g_med  = float(np.median(arr))

    th  = _style("th",  bold=True, size=8, color=colors.white, align=TA_CENTER)
    td  = _style("td",  size=8,    color=_DARK_TEXT,           align=TA_CENTER)
    tll = _style("tll", bold=True, size=8, color=_BRAND_BLUE)

    def _f(v): return f"{v:.2f}"
    def _p(t, s): return Paragraph(t, s)

    lc, vc = avail * 0.44, avail * 0.28   # label col, value cols

    if props:
        l_area = str(props["area"])
        l_mean = _f(props["mean_intensity"])
        l_min  = _f(props["min_intensity"])
        l_max  = _f(props["max_intensity"])
        l_std  = _f(props["std_intensity"])
    else:
        l_area = l_mean = l_min = l_max = l_std = "—"

    stats_rows = [
        [_p("Metric",                th), _p("Full Image",    th), _p("Lesion Region", th)],
        [_p("Mean Intensity (HU)",  tll), _p(_f(g_mean),      td), _p(l_mean,          td)],
        [_p("Std Deviation (HU)",   tll), _p(_f(g_std),       td), _p(l_std,           td)],
        [_p("Min Intensity (HU)",   tll), _p(_f(g_min),       td), _p(l_min,           td)],
        [_p("Max Intensity (HU)",   tll), _p(_f(g_max),       td), _p(l_max,           td)],
        [_p("Median Intensity (HU)",tll), _p(_f(g_med),       td), _p("—",             td)],
        [_p("Lesion Area (px²)",    tll), _p("—",             td), _p(l_area,          td)],
    ]

    stats_tbl = Table(stats_rows, colWidths=[lc, vc, vc])
    stats_tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0),  _TABLE_HEADER),
        ("LINEBELOW",    (0, 0), (-1, 0),  1.5, _BRAND_BLUE),
        ("GRID",         (0, 0), (-1, -1), 0.4, colors.HexColor("#c0c0c0")),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING",  (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING",   (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
        # Alternate body rows
        *[("BACKGROUND", (0, i), (-1, i),
           colors.white if i % 2 == 1 else _TABLE_EVEN)
          for i in range(1, len(stats_rows))],
    ]))
    story.append(stats_tbl)
    story.append(Spacer(1, 0.5 * cm))

    # ── Footer disclaimer ─────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=0.5, color=_GRAY_TEXT))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph(
        "This report was generated automatically by the Clinical Report Generator. "
        "Segmentation results are provided for informational purposes only and must "
        "be reviewed by a qualified radiologist prior to clinical use.",
        _style("disc", italic=True, size=7, color=_GRAY_TEXT, align=TA_CENTER),
    ))

    doc.build(story)


# ─── Public API ───────────────────────────────────────────────────────────────

def generate_report(dicom_path: str, output_pdf_path: str) -> str:
    """
    Generate a structured clinical PDF report from a single DICOM slice.

    Parameters
    ----------
    dicom_path      : str  — Path to a .dcm DICOM file or a raster image
                            (.png, .jpg, .tif, .bmp).
    output_pdf_path : str  — Destination path for the generated PDF.

    Returns
    -------
    str — Absolute path of the generated PDF.
    """
    dicom_path      = str(dicom_path)
    output_pdf_path = str(output_pdf_path)

    if not os.path.isfile(dicom_path):
        raise FileNotFoundError(f"DICOM file not found: {dicom_path}")

    out_dir = os.path.dirname(os.path.abspath(output_pdf_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print(f"[report] Loading  : {dicom_path}")
    arr, meta = _load_image(dicom_path)

    print(f"[report] Image     : {arr.shape[1]}×{arr.shape[0]} px  "
          f"range [{arr.min():.0f}, {arr.max():.0f}] HU")

    print("[report] Segmenting …")
    mask, props = _segment(arr)

    if props:
        print(f"[report] Lesion    : area={props['area']} px²  "
              f"mean={props['mean_intensity']:.1f} HU  "
              f"bbox={props['bbox']}")
    else:
        print("[report] No lesion region detected — report will note N/A.")

    with tempfile.TemporaryDirectory() as tmp:
        p_orig = os.path.join(tmp, "original.png")
        p_seg  = os.path.join(tmp, "segmented.png")
        p_hist = os.path.join(tmp, "histogram.png")

        print("[report] Rendering images …")
        _render_original(arr, p_orig)
        _render_segmented(arr, mask, p_seg)
        _render_histogram(arr, mask, p_hist)

        print("[report] Building PDF …")
        _build_pdf(
            output_path   = output_pdf_path,
            meta          = meta,
            props         = props,
            img_original  = p_orig,
            img_segmented = p_seg,
            img_histogram = p_hist,
            arr           = arr,
        )

    abs_path = os.path.abspath(output_pdf_path)
    print(f"[report] Done  ->  {abs_path}")
    return abs_path


# ─── CLI entry point ──────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(
        description="Generate a clinical PDF report from a DICOM slice.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input",  required=True,
                   help="Path to the .dcm DICOM file")
    p.add_argument("--output", default="clinical_report.pdf",
                   help="Output path for the generated PDF")
    p.add_argument("--min-size",     type=int, default=150,
                   help="Minimum lesion area in pixels (segmentation tuning)")
    p.add_argument("--open-radius",  type=int, default=2,
                   help="Morphological opening disk radius (segmentation tuning)")
    p.add_argument("--close-radius", type=int, default=5,
                   help="Morphological closing disk radius (segmentation tuning)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    generate_report(args.input, args.output)
