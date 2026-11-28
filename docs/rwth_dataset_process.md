# RWTH Dataset Processing

Process vendor-bundled MRI ZIP files (Philips/Siemens scanner exports) into inference-ready aligned format.

## Prerequisites

- ZIP files placed in `test_sample/` (or any directory)
- Project dependencies installed (`uv sync`)

## Supported Scanners

| Scanner | T2 | ADC | Calc |
|---------|:--:|:---:|:----:|
| Philips Ambition 1.5T | yes | yes | no |
| Philips Achieva 3T | yes | yes | no |
| Philips Elition X 3T | yes | yes | no |
| Siemens Magnetom Prisma 3T | yes | yes | yes |

Calc/Trace is only available from Siemens scanners. The inference pipeline handles missing modalities by substituting zeros.

## Usage

```bash
uv run dicom-mapper process-vendor \
  --input-dir test_sample \
  --output-dir data/aligned_v2_sample
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--input-dir` | (required) | Directory containing vendor ZIP files |
| `--output-dir` | (required) | Output directory for aligned data |
| `--group-name` | `sample` | Group directory name under output-dir |
| `--retain-source-t2` | off | Also copy the selected T2 DICOM series into `<case>/t2_source/` for later DICOM-SEG/SR export |
| `--annotations-dir` | none | Ground truth; see [Ground-truth annotations](#ground-truth-annotations) |
| `--segment-map` | none | Segment name overrides, e.g. `Segment_1=prostate,Urethra=ignore` (needs `--annotations-dir`) |

### Ground-truth annotations

```bash
uv run dicom-mapper process-vendor \
  --input-dir test_sample \
  --output-dir data/aligned_v2_sample \
  --annotations-dir annotations \
  --segment-map "Segment_1=prostate"
```

`annotations/` holds one sub-directory per ZIP, named after the ZIP stem
(`annotations/SIEMENS MAGNETOM PRISMA 3T GL8/`). Every ZIP must have one; this is
checked before any case is processed. An empty sub-directory means "annotated,
nothing found" and gives zero masks. Files are found recursively; dotfiles are
ignored. 3D Slicer segmentations, DICOM SEG objects (any filename, as syngo
exports have none) and plain NIfTI/NRRD labelmaps (one structure per file) can
be mixed in one sub-directory; their segments merge per mask. The exact format
rules (`_READERS`), the segment-name rule and the contract errors are defined
in `dicom_mapper/io/annotations.py` (`load_case_masks`). Segments are
placed on the T2 grid by physical position, so an annotation drawn on another
series or a cropped extent still lands correctly. A broken annotation stops the
run before that case writes any output.

## What It Does

1. Extracts each ZIP to a temp directory
2. Parses DICOMDIR to discover all series
3. Classifies series by DICOM tags:
   - **T2**: an axial, non-diffusion T2-weighted spin-echo series, closest to 512x512 when several qualify (exact rule: `classify_series` in `dicom_mapper/io/vendor.py`). The model is trained on axial T2 only, so a ZIP without one is skipped with an error.
   - **ADC**: `ImageType` contains `ADC`
   - **Calc**: `ImageType` contains `TRACEW` or `CALC`
4. Loads T2 as reference volume (SimpleITK)
5. Resamples ADC/Calc to T2 spatial grid
6. Exports aligned PNGs (uint8, normalized 0-255)
7. Writes mask PNGs (255 = positive): rasterized annotations with `--annotations-dir`, otherwise all-zero
8. Generates `metadata.json` for the inference pipeline

## Output Structure

```
data/aligned_v2_sample/
├── metadata.json
└── sample/
    ├── case_philips_ambition_1.5t/
    │   ├── t2/
    │   │   ├── 0000.png
    │   │   ├── 0001.png
    │   │   └── ...
    │   ├── adc/
    │   │   └── ...
    │   ├── mask_prostate/
    │   │   └── ...           (all-zero without --annotations-dir)
    │   └── mask_target1/
    │       └── ...           (all-zero without --annotations-dir)
    ├── case_philips_achieva_3t/
    ├── case_philips_elition_x_3t/
    └── case_siemens_prisma_3t/
        ├── t2/
        ├── adc/
        ├── calc/              (only Siemens has this)
        ├── mask_prostate/
        └── mask_target1/
```

## Visualization

Visualize the aligned output to verify spatial alignment across modalities:

```bash
uv run dicom-mapper visualize \
  --aligned-dir data/aligned_v2_sample \
  --output-dir data/visualizations_sample
```

This generates per-case PNG visualizations showing T2/ADC/Calc side-by-side with mask overlays (5 equally spaced slices per case). Output is saved to `data/visualizations_sample/sample/case_*/viz_*.png`.

To visualize a specific group only:

```bash
uv run dicom-mapper visualize \
  --aligned-dir data/aligned_v2_sample \
  --output-dir data/visualizations_sample \
  --group sample
```

## Running Inference

Point the MRI inference pipeline to the generated `metadata.json`:

```python
from mri.data.metadata import load_metadata

metadata_path = "path/to/data/aligned_v2_sample/metadata.json"
meta = load_metadata(metadata_path)
```

The metadata is compatible with both `run_segmentation_inference()` and `run_classification_inference()`.

## Adding New ZIPs

To process additional vendor ZIPs, either:

1. Add the ZIP filename to the `ZIP_TO_CASE` mapping in `dicom_mapper/io/vendor.py`
2. Or let the script auto-generate a case name from the filename

The series classification is tag-based and should work for any Philips or Siemens MRI export that includes a DICOMDIR.
