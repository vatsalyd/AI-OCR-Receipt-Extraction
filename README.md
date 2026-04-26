# Carbon Crunch AI-OCR Receipt Extraction System — Documentation

## 1. Approach

The system follows a four-stage pipeline architecture to extract structured data from receipt images:

### Stage 1 — Image Preprocessing (OpenCV)
Each receipt image undergoes preprocessing to handle real-world noise:
- **Grayscale conversion** to reduce complexity
- **Resolution normalization** — small images (< 500px) are upscaled to 1500px, large images (> 4000px) are downscaled to 3000px to keep OCR performant
- **Denoising** via `cv2.fastNlMeansDenoising` to handle camera noise and artifacts
- **CLAHE (Contrast Limited Adaptive Histogram Equalization)** to fix lighting and contrast inconsistencies common in receipt photos
- **Skew correction** — detects text orientation via `cv2.minAreaRect` on dark pixel coordinates and auto-rotates if the skew angle is between 0.5° and 15°
- **Adaptive thresholding** to produce a clean binary image for OCR

### Stage 2 — OCR Text Extraction (EasyOCR)
- Uses **EasyOCR** (PyTorch-based) as the OCR engine with English language support
- Returns per-word bounding boxes with confidence scores (0.0–1.0)
- Words are grouped into logical text lines based on vertical proximity (y-coordinate clustering with a 15px threshold), then sorted left-to-right within each line

### Stage 3 — Key Information Extraction (Regex + Heuristics)
Four extractors parse the OCR text lines using pattern matching:

| Field | Strategy |
|-------|----------|
| **Store Name** | First non-numeric text line in the top 5 lines of the receipt |
| **Date** | 5 regex patterns covering formats like `MM/DD/YYYY`, `DD-MM-YYYY`, `Jan 01, 2024`, etc. |
| **Total Amount** | Keyword search ("total", "amount due", "balance due", etc.) followed by price extraction; fallback: largest price on the receipt |
| **Items + Prices** | Lines containing both text and a price pattern, excluding keywords like "subtotal", "tax", "cash", "change" |

### Stage 4 — Confidence Scoring
Each extracted field receives a confidence score (0.0–1.0) combining:
1. **OCR confidence** — raw per-word confidence from EasyOCR
2. **Pattern validation** — bonus for regex matches (dates, currency formats)
3. **Heuristic weighting** — keyword-based extractions ("total") receive higher confidence than fallback max-price extractions

Fields with confidence < 0.7 are flagged as `"low_confidence": true`.

## 2. Tools Used

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.11 | Runtime |
| EasyOCR | 1.7.2 | OCR engine (text detection + recognition) |
| OpenCV | 4.13.0 | Image preprocessing (denoise, threshold, deskew) |
| PyTorch | 2.10.0 | Backend for EasyOCR inference |
| NumPy | — | Array operations for image processing |
| Pillow | 11.3.0 | Image I/O support |

## 3. Challenges Faced

1. **Receipt diversity** — The 371 images span different stores, countries, fonts, layouts, and image qualities. Some are printed thermal receipts, others are hand-written or from POS terminals in different languages.

2. **CPU-only inference** — Without GPU, each image takes ~20–30 seconds through the EasyOCR pipeline. Optimized from dual-pass (raw + preprocessed) to single-pass OCR to cut processing time in half.

3. **NumPy type serialization** — EasyOCR returns `numpy.float32` and `numpy.bool_` types that are not natively JSON-serializable. Solved with a custom `NumpyEncoder` class and explicit `bool()` casts.

4. **Store name extraction** — Receipt headers vary wildly (some have logos, some have addresses first, some have all-caps store names mixed with phone numbers). The "first non-numeric line" heuristic works for most cases but struggles with noisy OCR on degraded images.

5. **Total amount ambiguity** — Some receipts have multiple "total" lines (subtotal, tax total, grand total). The keyword-matching approach picks the first match with "total" + a price, which may occasionally pick subtotal instead of grand total.

6. **Item extraction noise** — Lines with prices that are actually addresses, phone numbers, or receipt metadata can be falsely parsed as items. The skip-keywords filter removes most of these false positives.

## 4. Possible Improvements

1. **Fine-tune an OCR model** on receipt-specific data (thermal fonts, POS layouts) to improve character recognition accuracy on degraded images.

2. **Layout-aware extraction** — Use a document understanding model (e.g., LayoutLM, Donut) that jointly processes text and spatial layout, replacing the regex heuristics with learned field extraction.

3. **Named Entity Recognition (NER)** — Train a small NER model to classify OCR text spans into store_name / date / item / price / total categories instead of relying on regex patterns.

4. **Multi-language support** — Add language detection and pass the appropriate language codes to EasyOCR for receipts in non-English languages.

5. **Post-processing validation** — Cross-check extracted total against sum of item prices; flag discrepancies.

6. **GPU acceleration** — Running on a CUDA-capable GPU would reduce per-image processing from ~20s to ~2s.
