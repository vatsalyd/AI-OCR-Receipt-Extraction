import os
import re
import json
import sys
import warnings
from datetime import datetime
from collections import defaultdict

import cv2
import numpy as np
import easyocr

warnings.filterwarnings("ignore")


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "AI-OCR dataset")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
LOW_CONFIDENCE_THRESHOLD = 0.7

DATE_PATTERNS = [
    r'\b(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})\b',
    r'\b(\d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2})\b',
    r'\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,]*\d{2,4})\b',
    r'\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}[\s,]*\d{2,4})\b',
    r'\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)[\s,]*\d{2,4})\b',
]

TOTAL_KEYWORDS = [
    r'(?:grand\s*)?total',
    r'amount\s*due',
    r'balance\s*due',
    r'net\s*amount',
    r'sum\s*total',
    r'total\s*amount',
    r'total\s*due',
    r'amount\s*payable',
    r'you\s*(?:owe|pay)',
]

SKIP_ITEMS_KEYWORDS = {
    'subtotal', 'sub total', 'sub-total', 'tax', 'total', 'grand total',
    'cash', 'change', 'balance', 'visa', 'mastercard', 'debit', 'credit',
    'amount due', 'amount tendered', 'tip', 'gratuity', 'discount', 'savings',
    'points', 'reward', 'coupon', 'card', 'payment', 'tendered', 'rounding',
}

CURRENCY_SYMBOLS = r'[\$\£\€\¥\₹\₩]'
PRICE_PATTERN = re.compile(
    rf'({CURRENCY_SYMBOLS}?\s*\d+[,.]?\d*(?:\.\d{{1,2}})?\s*{CURRENCY_SYMBOLS}?)'
)


def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None, "failed_to_load"

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape[:2]
    if max(h, w) < 500:
        scale = 1500 / max(h, w)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    elif max(h, w) > 4000:
        scale = 3000 / max(h, w)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    coords = np.column_stack(np.where(enhanced < 128))
    if len(coords) > 50:
        try:
            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle
            if abs(angle) > 0.5 and abs(angle) < 15:
                center = (enhanced.shape[1] // 2, enhanced.shape[0] // 2)
                matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                enhanced = cv2.warpAffine(
                    enhanced, matrix, (enhanced.shape[1], enhanced.shape[0]),
                    flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                )
        except Exception:
            pass

    binary = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    return binary, "success"


def extract_text_easyocr(reader, preprocessed_img):
    return reader.readtext(preprocessed_img, detail=1, paragraph=False)


def _avg_confidence(results):
    if not results:
        return 0.0
    return sum(r[2] for r in results) / len(results)


def build_text_lines(ocr_results):
    if not ocr_results:
        return []

    entries = []
    for bbox, text, conf in ocr_results:
        ys = [pt[1] for pt in bbox]
        y_center = sum(ys) / len(ys)
        xs = [pt[0] for pt in bbox]
        x_center = sum(xs) / len(xs)
        entries.append({"text": text.strip(), "confidence": conf, "y": y_center, "x": x_center})

    entries.sort(key=lambda e: (e["y"], e["x"]))

    lines = []
    current_line = [entries[0]]
    for entry in entries[1:]:
        if abs(entry["y"] - current_line[-1]["y"]) < 15:
            current_line.append(entry)
        else:
            current_line.sort(key=lambda e: e["x"])
            combined_text = " ".join(e["text"] for e in current_line)
            avg_conf = sum(e["confidence"] for e in current_line) / len(current_line)
            lines.append({"text": combined_text, "confidence": avg_conf})
            current_line = [entry]

    if current_line:
        current_line.sort(key=lambda e: e["x"])
        combined_text = " ".join(e["text"] for e in current_line)
        avg_conf = sum(e["confidence"] for e in current_line) / len(current_line)
        lines.append({"text": combined_text, "confidence": avg_conf})

    return lines


def extract_store_name(lines):
    if not lines:
        return None, 0.0

    for line in lines[:5]:
        text = line["text"].strip()
        if len(text) < 2:
            continue
        digit_ratio = sum(c.isdigit() for c in text) / max(len(text), 1)
        if digit_ratio > 0.5:
            continue
        if re.fullmatch(r'[\d\s\-\.\/:,]+', text):
            continue
        conf = line["confidence"] * 0.9
        return text, round(conf, 2)

    return None, 0.0


def extract_date(lines):
    if not lines:
        return None, 0.0

    full_text = " ".join(l["text"] for l in lines)
    best_date = None
    best_conf = 0.0

    for pattern in DATE_PATTERNS:
        matches = re.finditer(pattern, full_text, re.IGNORECASE)
        for match in matches:
            date_str = match.group(1).strip()
            for line in lines:
                if date_str in line["text"] or match.group(1) in line["text"]:
                    pattern_conf = 0.95
                    combined = line["confidence"] * 0.6 + pattern_conf * 0.4
                    if combined > best_conf:
                        best_conf = combined
                        best_date = date_str
                    break

    if best_date:
        return best_date, round(best_conf, 2)

    for line in lines:
        text = line["text"]
        if re.search(r'\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}', text):
            return text.strip(), round(line["confidence"] * 0.7, 2)

    return None, 0.0


def parse_price(text):
    text = re.sub(rf'{CURRENCY_SYMBOLS}', '', text).strip()
    text = text.replace(',', '')
    text = text.replace(' ', '')
    try:
        val = float(text)
        if 0 < val < 100000:
            return val
    except ValueError:
        pass
    return None


def extract_total_amount(lines):
    if not lines:
        return None, 0.0

    for i, line in enumerate(lines):
        text = line["text"].lower()
        for kw_pattern in TOTAL_KEYWORDS:
            if re.search(kw_pattern, text):
                prices_in_line = PRICE_PATTERN.findall(line["text"])
                if prices_in_line:
                    price_str = prices_in_line[-1].strip()
                    val = parse_price(price_str)
                    if val is not None:
                        conf = line["confidence"] * 0.5 + 0.5
                        return f"{val:.2f}", round(conf, 2)

                if i + 1 < len(lines):
                    next_prices = PRICE_PATTERN.findall(lines[i + 1]["text"])
                    if next_prices:
                        val = parse_price(next_prices[-1].strip())
                        if val is not None:
                            conf = (line["confidence"] + lines[i + 1]["confidence"]) / 2 * 0.4 + 0.4
                            return f"{val:.2f}", round(conf, 2)

    all_prices = []
    for line in lines:
        prices = PRICE_PATTERN.findall(line["text"])
        for p in prices:
            val = parse_price(p.strip())
            if val is not None and val > 0:
                all_prices.append((val, line["confidence"]))

    if all_prices:
        max_price = max(all_prices, key=lambda x: x[0])
        return f"{max_price[0]:.2f}", round(max_price[1] * 0.5, 2)

    return None, 0.0


def extract_items(lines):
    if not lines:
        return []

    items = []
    for line in lines:
        text = line["text"].strip()
        lower = text.lower()

        if any(kw in lower for kw in SKIP_ITEMS_KEYWORDS):
            continue
        if len(text) < 3:
            continue

        prices = PRICE_PATTERN.findall(text)
        if not prices:
            continue

        price_str = prices[-1].strip()
        val = parse_price(price_str)
        if val is None or val <= 0:
            continue

        name_part = text
        for p in prices:
            name_part = name_part.replace(p, '', 1)
        name_part = re.sub(rf'{CURRENCY_SYMBOLS}', '', name_part)
        name_part = re.sub(r'[\d]+\s*[xX@]\s*', '', name_part)
        name_part = name_part.strip(' \t-_.:,;#*')

        if len(name_part) < 2:
            continue
        digit_ratio = sum(c.isdigit() for c in name_part) / max(len(name_part), 1)
        if digit_ratio > 0.6:
            continue

        conf = line["confidence"] * 0.7 + 0.2
        items.append({
            "name": {"value": name_part, "confidence": round(conf, 2)},
            "price": {"value": f"{val:.2f}", "confidence": round(conf, 2)}
        })

    return items


def process_single_receipt(reader, image_path, filename):
    preprocessed, status = preprocess_image(image_path)
    if preprocessed is None:
        return {
            "filename": filename,
            "status": "error",
            "error": status,
            "store_name": {"value": None, "confidence": 0.0, "low_confidence": True},
            "date": {"value": None, "confidence": 0.0, "low_confidence": True},
            "total_amount": {"value": None, "confidence": 0.0, "low_confidence": True},
            "items": []
        }

    try:
        ocr_results = extract_text_easyocr(reader, preprocessed)
    except Exception as e:
        return {
            "filename": filename,
            "status": "ocr_error",
            "error": str(e),
            "store_name": {"value": None, "confidence": 0.0, "low_confidence": True},
            "date": {"value": None, "confidence": 0.0, "low_confidence": True},
            "total_amount": {"value": None, "confidence": 0.0, "low_confidence": True},
            "items": []
        }

    lines = build_text_lines(ocr_results)
    raw_text = "\n".join(l["text"] for l in lines)
    avg_ocr_conf = _avg_confidence(ocr_results)

    store_name, store_conf = extract_store_name(lines)
    date_val, date_conf = extract_date(lines)
    total_val, total_conf = extract_total_amount(lines)
    items = extract_items(lines)

    return {
        "filename": filename,
        "status": "success",
        "store_name": {
            "value": store_name,
            "confidence": store_conf,
            "low_confidence": bool(store_conf < LOW_CONFIDENCE_THRESHOLD)
        },
        "date": {
            "value": date_val,
            "confidence": date_conf,
            "low_confidence": bool(date_conf < LOW_CONFIDENCE_THRESHOLD)
        },
        "total_amount": {
            "value": total_val,
            "confidence": total_conf,
            "low_confidence": bool(total_conf < LOW_CONFIDENCE_THRESHOLD)
        },
        "items": items,
        "raw_text": raw_text,
        "average_ocr_confidence": round(avg_ocr_conf, 2)
    }


def generate_expense_summary(all_results):
    total_spend = 0.0
    valid_totals = 0
    store_breakdown = defaultdict(lambda: {"total": 0.0, "count": 0, "receipts": []})
    low_confidence_count = 0
    error_count = 0
    items_extracted = 0

    for result in all_results:
        if result["status"] != "success":
            error_count += 1
            continue

        if result["store_name"]["low_confidence"]:
            low_confidence_count += 1
        if result["date"]["low_confidence"]:
            low_confidence_count += 1
        if result["total_amount"]["low_confidence"]:
            low_confidence_count += 1

        total_str = result["total_amount"]["value"]
        if total_str:
            try:
                amount = float(total_str)
                total_spend += amount
                valid_totals += 1
                store = result["store_name"]["value"] or "Unknown Store"
                store_breakdown[store]["total"] += amount
                store_breakdown[store]["count"] += 1
                store_breakdown[store]["receipts"].append(result["filename"])
            except ValueError:
                pass

        items_extracted += len(result["items"])

    store_summary = {}
    for store, data in sorted(store_breakdown.items(), key=lambda x: x[1]["total"], reverse=True):
        store_summary[store] = {
            "total_spend": round(data["total"], 2),
            "receipt_count": data["count"],
            "average_per_receipt": round(data["total"] / data["count"], 2) if data["count"] > 0 else 0,
        }

    return {
        "summary_generated_at": datetime.now().isoformat(),
        "total_receipts_processed": len(all_results),
        "successful_extractions": len(all_results) - error_count,
        "failed_extractions": error_count,
        "total_spend": round(total_spend, 2),
        "receipts_with_valid_total": valid_totals,
        "total_items_extracted": items_extracted,
        "low_confidence_fields_count": low_confidence_count,
        "per_store_breakdown": store_summary,
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image_files = sorted([
        f for f in os.listdir(DATASET_DIR)
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS
    ])

    if not image_files:
        print("No images found in dataset directory.")
        sys.exit(1)

    print(f"Found {len(image_files)} receipt images.")
    print("Initializing EasyOCR reader (first run downloads models)...")

    gpu_available = False
    try:
        import torch
        gpu_available = torch.cuda.is_available()
    except ImportError:
        pass

    reader = easyocr.Reader(['en'], gpu=gpu_available, verbose=False)
    print(f"EasyOCR ready (GPU: {gpu_available})")

    all_results = []
    for idx, filename in enumerate(image_files):
        image_path = os.path.join(DATASET_DIR, filename)
        progress = f"[{idx + 1}/{len(image_files)}]"

        try:
            result = process_single_receipt(reader, image_path, filename)
            all_results.append(result)

            receipt_output = {k: v for k, v in result.items() if k != "raw_text"}
            output_name = os.path.splitext(filename)[0] + ".json"
            output_path = os.path.join(OUTPUT_DIR, output_name)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(receipt_output, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)

            status_icon = "+" if result["status"] == "success" else "x"
            store = result["store_name"]["value"] or "N/A"
            total = result["total_amount"]["value"] or "N/A"
            print(f"  {progress} {status_icon} {filename} | Store: {store} | Total: {total}")

        except Exception as e:
            print(f"  {progress} x {filename} | ERROR: {e}")
            all_results.append({
                "filename": filename, "status": "error", "error": str(e),
                "store_name": {"value": None, "confidence": 0.0, "low_confidence": True},
                "date": {"value": None, "confidence": 0.0, "low_confidence": True},
                "total_amount": {"value": None, "confidence": 0.0, "low_confidence": True},
                "items": []
            })

    summary = generate_expense_summary(all_results)
    summary_path = os.path.join(OUTPUT_DIR, "expense_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)

    print("\n" + "=" * 60)
    print("EXPENSE SUMMARY")
    print("=" * 60)
    print(f"  Total Receipts Processed : {summary['total_receipts_processed']}")
    print(f"  Successful Extractions   : {summary['successful_extractions']}")
    print(f"  Failed Extractions       : {summary['failed_extractions']}")
    print(f"  Total Spend              : ${summary['total_spend']:.2f}")
    print(f"  Receipts with Valid Total : {summary['receipts_with_valid_total']}")
    print(f"  Total Items Extracted    : {summary['total_items_extracted']}")
    print(f"  Low Confidence Fields    : {summary['low_confidence_fields_count']}")
    print(f"\n  Top Stores:")
    for store, data in list(summary["per_store_breakdown"].items())[:10]:
        print(f"    - {store}: ${data['total_spend']:.2f} ({data['receipt_count']} receipts)")
    print("=" * 60)
    print(f"\nOutputs saved to: {OUTPUT_DIR}")
    print(f"  - {len(image_files)} receipt JSON files")
    print(f"  - expense_summary.json")


if __name__ == "__main__":
    main()
