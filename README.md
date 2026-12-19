# DIP Studio — Digital Image Processing Web Application

**DIP Studio** is an interactive Digital Image Processing web application built with **Python (Flask)**, **NumPy**, **Pillow**, **SciPy**, **scikit-learn**, and a responsive **HTML / CSS / Vanilla JavaScript** darkroom interface.

Users can upload RGB or grayscale images (JPG / PNG), select either a **plain-language goal** (e.g., *Remove Noise*, *Detect Edges*, *Sharpen*, *Separate Objects*) or a specific algorithm across six categories, tune parameters with live sliders, chain filters sequentially, compare Before/After results, and download the lossless PNG output.

- **GitHub Repository:** https://github.com/mhmwd-altr/dip-studio
- **Live Demo:** https://dip-studio-sigma.vercel.app

---

## Problem Statement & Objectives

In introductory Digital Image Processing courses, students implement core spatial, frequency-domain, and segmentation algorithms in standalone notebooks. **DIP Studio** bridges those academic implementations with an intuitive web workspace so users can:

1. **Choose by Goal or Algorithm:** Run 19 DIP algorithms through 11 goal-oriented presets without needing to memorize mathematical names.
2. **Preserve Educational Clarity:** Keep every core algorithm in its own readable Python function written with manual NumPy operations, explicit masks, and clear comments matching the course lab exercises.
3. **Inspect Visually:** Compare Original and Processed images side-by-side or via an interactive Before/After split slider, test denoising with synthetic salt-and-pepper noise, and stack filters sequentially.

---

## Key Features

- **19 Image Processing Algorithms** across Basic Adjustments, Spatial Filtering, Edge Detection, FFT Frequency Filtering, and Segmentation.
- **11 User Goals** mapped on the backend to default algorithms and selectable variants.
- **Automatic RGB & Grayscale Handling:** Preserves color channels where appropriate and converts RGB to grayscale automatically when an algorithm requires single-channel intensity.
- **Dynamic Parameter Controls:** Backend-driven sliders with live numeric readouts and client/server validation.
- **Interactive Comparison Workspace:** Side-by-Side view, Before/After split-slider comparison, lossless PNG download, and workspace reset.
- **Bonus Lab Tools:** Server-side **+ Salt & Pepper** noise injection and **Chain onto current result** sequential filter stacking.

---

## Technology Stack

- **Backend:** Python 3.12, Flask 3.1.3, Gunicorn 27.0.1
- **Image Processing & Math:** NumPy 2.5.5, Pillow 13.0.0, SciPy 1.18.1, scikit-learn 1.10.0
- **Frontend:** Semantic HTML5, CSS3, Vanilla JavaScript (no external frontend frameworks)
- **Testing:** Python `unittest` + Flask test client (30 automated tests)

---

## Project Architecture

```text
proj dip/
├── app.py                     # Flask application factory and error handlers
├── wsgi.py                    # Production WSGI entry point (Gunicorn)
├── config.py                  # Upload limits, allowed formats, host/port config
├── requirements.txt           # Reproducible Python dependencies
├── vercel.json                # Vercel Python/Flask deployment config
├── .vercelignore              # Excludes tests and large reference files from bundle
├── render.yaml                # Render deployment blueprint
├── Procfile                   # Process start command for PaaS hosting
├── dip/
│   ├── __init__.py
│   ├── basic_operations.py    # Grayscale, binary, brightness, contrast, histogram eq, gamma
│   ├── spatial_filters.py     # Average filter, median filter, salt & pepper noise helper
│   ├── edge_detection.py      # Manual 3x3 Sobel and Laplacian convolution
│   ├── frequency_filters.py   # 2D FFT Ideal, Gaussian, and Butterworth filters + sharpening
│   ├── segmentation.py        # Edge-based segmentation + hole filling, KNN color segmentation
│   └── processor.py           # Algorithm registry, parameter validation, and goal mapping
├── routes/
│   ├── __init__.py
│   └── api.py                 # REST endpoints and multipart image validation
├── templates/
│   └── index.html             # Semantic studio UI layout
├── static/
│   ├── css/style.css          # Darkroom engineering theme and responsive grid
│   └── js/main.js             # API integration, dynamic controls, split comparison
├── tests/
│   ├── test_algorithms.py     # Phase 1 unit tests
│   ├── test_api.py            # API endpoint & upload validation tests
│   ├── test_phase2.py         # Phase 2 edge, FFT, segmentation, and goal tests
│   └── test_final_qa.py       # All 11 goals, variants, chaining, and WSGI regression tests
├── DIP_Code.ipynb             # Original course lab notebook (reference)
└── DIP_Project_Requirements.pdf # Official course project specification (reference)
```

---

## Implemented Algorithms

### 1. Manual / NumPy Implementations (No Ready-Made OpenCV Filter Calls)

| Category | Function | Module | Implementation Notes |
| :--- | :--- | :--- | :--- |
| Basic | `rgb_to_grayscale(img)` | `dip/basic_operations.py` | Luminance formula `0.299R + 0.587G + 0.114B` |
| Basic | `binary_threshold(img, threshold=128)` | `dip/basic_operations.py` | Auto-grayscale conversion + `[0, 255]` thresholding |
| Basic | `adjust_brightness(img, bias=50)` | `dip/basic_operations.py` | Integer bias addition + `[0, 255]` clipping |
| Basic | `contrast_stretching(img)` | `dip/basic_operations.py` | Per-channel min-max linear normalization |
| Basic | `histogram_equalization(img)` | `dip/basic_operations.py` | Manual `bincount` histogram, `cumsum` CDF, LUT mapping |
| Basic | `gamma_correction(img, gamma=0.5)` | `dip/basic_operations.py` | Normalized power-law transform `255 * (r/255)^gamma` |
| Spatial | `average_filter(img, kernel_size=3)` | `dip/spatial_filters.py` | Explicit `k×k` uniform mask + edge-replicated padding |
| Spatial | `median_filter(img, kernel_size=3)` | `dip/spatial_filters.py` | Explicit `k×k` neighbor sorting + edge-replicated padding |
| Spatial (Bonus) | `add_salt_and_pepper_noise(img, amount=0.06)` | `dip/spatial_filters.py` | Random salt (`255`) and pepper (`0`) pixel masking |
| Edge Detection | `sobel_edge_detection(img)` | `dip/edge_detection.py` | Manual 3×3 `Gx`/`Gy` convolution + gradient magnitude |
| Edge Detection | `laplacian_edge_detection(img)` | `dip/edge_detection.py` | Manual 3×3 4-neighbor kernel + absolute scaling |
| Frequency (FFT) | `ideal_low_pass(img, cutoff=30)` | `dip/frequency_filters.py` | `np.fft.fft2` / `fftshift` with binary disk mask `D <= D0` |
| Frequency (FFT) | `ideal_high_pass(img, cutoff=30)` | `dip/frequency_filters.py` | Binary mask `D > D0` |
| Frequency (FFT) | `gaussian_low_pass(img, cutoff=30)` | `dip/frequency_filters.py` | Smooth Gaussian mask `exp(-D² / (2*D0²))` |
| Frequency (FFT) | `gaussian_high_pass(img, cutoff=30)` | `dip/frequency_filters.py` | Complement Gaussian mask `1 - H_lp` |
| Frequency (FFT) | `butterworth_low_pass(img, cutoff=30, order=2)` | `dip/frequency_filters.py` | Mask `1 / (1 + (D/D0)^(2n))` |
| Frequency (FFT) | `butterworth_high_pass(img, cutoff=30, order=2)` | `dip/frequency_filters.py` | Mask `1 / (1 + (D0/D)^(2n))` with safe DC `= 0` |
| Sharpening (FFT) | `butterworth_high_pass_sharpening(img, cutoff=30, order=2, strength=1.0)` | `dip/frequency_filters.py` | High-frequency emphasis `H = 1 + k * H_hp` |

### 2. Library-Assisted Operations (Following Course Lab Section 8)

| Category | Function | Module | External Library Usage |
| :--- | :--- | :--- | :--- |
| Segmentation | `edge_based_segmentation(img, threshold=0.15)` | `dip/segmentation.py` | Manual Sobel `Gx`/`Gy` + `scipy.ndimage.gaussian_filter` and `scipy.ndimage.binary_fill_holes` |
| Segmentation | `knn_color_segmentation(img, k=3)` | `dip/segmentation.py` | `sklearn.neighbors.KNeighborsClassifier` trained on RGB color prototypes |

---

## User Goals & Algorithm Mapping

| User Goal (`goal`) | Label | Default Algorithm | Optional Variants |
| :--- | :--- | :--- | :--- |
| `convert_grayscale` | Convert to Grayscale | `rgb_to_grayscale` | — |
| `binary` | Black & White (Binary) | `binary_threshold` | — |
| `adjust_brightness` | Brighter / Darker | `adjust_brightness` | — |
| `improve_contrast` | Improve Contrast | `contrast_stretching` | `histogram_equalization` |
| `fix_exposure` | Fix Dark / Bright Image | `gamma_correction` | — |
| `remove_noise` | Remove Noise | `median_filter` | `average_filter` |
| `blur_smooth` | Blur / Smooth | `average_filter` | `gaussian_low_pass`, `butterworth_low_pass` |
| `detect_edges` | Detect Edges | `sobel_edge_detection` | `laplacian_edge_detection` |
| `sharpen` | Sharpen | `butterworth_high_pass_sharpening` | — |
| `frequency_filters` | Frequency Filters | `ideal_low_pass` | `ideal_high_pass`, `gaussian_low_pass`, `gaussian_high_pass`, `butterworth_low_pass`, `butterworth_high_pass`, `butterworth_high_pass_sharpening` |
| `separate_objects` | Separate Objects (Segmentation) | `edge_based_segmentation` | `knn_color_segmentation` |

---

## Installation & Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/mhmwd-altr/dip-studio.git
cd dip-studio

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run locally
python app.py
```

Open `http://127.0.0.1:5000/` in your browser.

For production WSGI hosting (Linux/macOS):

```bash
gunicorn wsgi:app --bind 0.0.0.0:5000 --workers 2 --timeout 120
```

---

## Usage Instructions

1. Upload a `.jpg`, `.jpeg`, or `.png` image (up to 10 MB) via drag-and-drop or the file picker.
2. Choose **By Goal** (11 plain-language goals) or switch to **By Category** (all 19 algorithms grouped across 6 categories).
3. Adjust any displayed parameter sliders (e.g., threshold, bias, gamma, kernel size, FFT cutoff, Butterworth order, sharpening strength, or KNN `k`).
4. Click **Apply Filter** to process the image on the Python backend.
5. Compare **Original** vs **Processed Result** side-by-side or switch to **Before / After** to drag the split comparison slider.
6. Optionally click **+ Salt & Pepper** or check **Chain onto current result** to test sequential filtering, then click **Download Result** to save the lossless PNG.

---

## API Endpoint Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Renders the DIP Studio web interface |
| `GET` | `/api/health` | Returns backend readiness, phase, algorithm count, and goal count |
| `GET` | `/api/algorithms` | Returns metadata and parameter schemas for all 19 algorithms |
| `GET` | `/api/goals` | Returns all 11 user-facing goals and their mapped algorithms |
| `POST` | `/api/process` | Processes an uploaded `image` using `algorithm` and/or `goal` + `params` |
| `POST` | `/api/noise` | Injects synthetic salt-and-pepper noise into an uploaded `image` |

---

## Testing

Run the full automated unit and integration test suite (30 tests):

```bash
python -m unittest discover -s tests -v
```

---

## Workspace Preview

- **Desktop & Mobile Responsive UI:** Features a dark engineering workspace with a fixed control rail on desktop (`>= 1024px`) and stacked controls + comparison panes on mobile viewports, including interactive Before/After split comparison.

---

## Limitations

- Accepts `.jpg`, `.jpeg`, and `.png` uploads up to **10 MB** locally/Render (Vercel Hobby serverless deployments enforce a ~4.5 MB request body limit).
- `knn_color_segmentation` classifies pixels using fixed Red, Green, and Blue training prototypes as demonstrated in the course lab notebook.
- All image processing executes synchronously in memory per request; very large high-resolution images may take longer on free-tier hosting CPUs.

---

## Credits & Academic Acknowledgements

- Developed as an individual **Digital Image Processing** course project.
- Based directly on the official course specification (`DIP_Project_Requirements.pdf`) and lab exercises (`DIP_Code.ipynb`) included in this repository.
