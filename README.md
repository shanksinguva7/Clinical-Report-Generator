# Clinical Report Generator

**Project 3** of a three-part medical imaging pipeline. Takes a DICOM image slice (or MRI PNG) and its segmentation result and produces a clean, structured PDF clinical report — in a single function call.

---

## Overview

`generate_report(dicom_path, output_pdf_path)` loads a medical image, runs lesion segmentation, renders the images and histogram, then assembles a formatted A4 PDF report — no manual steps required.

### Report contents

| Section | Details |
|---|---|
| **Header** | Title banner + generation timestamp |
| **Patient / Study info** | Name, ID, age/sex, modality, study date, institution, series, dimensions, slice thickness, pixel spacing |
| **Imaging findings** | Original slice and segmented lesion overlay side by side |
| **Intensity histogram** | Full-image distribution (blue) vs. lesion region (red) |
| **Quantitative analysis** | Mean, std, min, max, median (full image vs. lesion), lesion area in px² |
| **Disclaimer** | Auto-generated report advisory |

---

## Project structure

```
Clinical Report Generator/
├── report_generator.py   # main module — all logic in one file
├── requirements.txt      # Python dependencies
├── output/               # generated PDFs land here
└── README.md
```

---

## Setup

```bash
pip install -r requirements.txt
```

**Dependencies:** `pydicom`, `numpy`, `scipy`, `scikit-image`, `matplotlib`, `reportlab`, `imageio`

---

## Usage

### As a Python function

```python
from report_generator import generate_report

generate_report("path/to/slice.dcm", "output/report.pdf")
```

### From the command line

```bash
python report_generator.py --input path/to/slice.dcm --output output/report.pdf
```

**Supported input formats:** `.dcm` (DICOM), `.png`, `.jpg`, `.tif`, `.bmp`

### Optional segmentation tuning flags

| Flag | Default | Description |
|---|---|---|
| `--min-size` | `150` | Minimum lesion area in pixels |
| `--open-radius` | `2` | Morphological opening radius |
| `--close-radius` | `5` | Morphological closing radius |

---

## Segmentation pipeline

1. **Tissue mask** — Otsu threshold on the normalised pixel array, binary hole-fill, small-object removal
2. **Lesion candidates** — 92nd-percentile brightness threshold within tissue mask
3. **Morphological cleanup** — binary opening (3 iterations) → closing (disk radius 5) → hole fill → small-object removal
4. **Region selection** — connected-component labelling; the region with the highest mean intensity is selected as the lesion

---

## Part of a larger pipeline

| Project | Description |
|---|---|
| **Project 1** — DICOM Viewer | Loads a DICOM volume, displays axial/sagittal/coronal views, exports metadata to CSV |
| **Project 2** — Tumor Region Segmentation | Segments the brightest lesion from a single MRI/CT slice using morphological operations |
| **Project 3** — Clinical Report Generator *(this repo)* | Combines the above into a single-function PDF report generator |

---

## Notes

- Reports are generated automatically and must be reviewed by a qualified radiologist before clinical use.
- For CT DICOM files, pixel values are in Hounsfield Units (HU). For raster image inputs (PNG/JPG), values are in the 0–255 range.

---

