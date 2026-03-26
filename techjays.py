import pdfplumber
import numpy as np
import cv2
import easyocr
import matplotlib.pyplot as plt
import re
import math
import sys
import json

# -----------------------------
# STEP 1: LOAD PDF
# -----------------------------
def load_pdf(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[0]
        im = page.to_image(resolution=150)
        img = np.array(im.original)
        lines = page.lines
    return img, lines


# -----------------------------
# STEP 2: FILTER DUCT LINES
# -----------------------------
def filter_duct_lines(lines):
    ducts = []
    for l in lines:
        x0, y0, x1, y1 = l["x0"], l["top"], l["x1"], l["bottom"]

        length = ((x1 - x0)**2 + (y1 - y0)**2)**0.5

        # Heuristic: long lines
        if length > 50:
            ducts.append({
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1
            })
    return ducts


# -----------------------------
# STEP 3: OCR TEXT
# -----------------------------
def run_ocr(img):
    reader = easyocr.Reader(['en'], gpu=False)
    results = reader.readtext(img)

    texts = []
    for (bbox, text, prob) in results:
        if prob > 0.5:
            cx = sum([p[0] for p in bbox]) / 4
            cy = sum([p[1] for p in bbox]) / 4

            texts.append({
                "text": text,
                "bbox": bbox,
                "center": (cx, cy)
            })
    return texts


# -----------------------------
# STEP 4: EXTRACT DUCT SIZE
# -----------------------------
def extract_size(text):
    patterns = [
        r'(\d+)\s*"?\s*[⌀Ø]?',     # round
        r'(\d+)\s*[xX]\s*(\d+)'    # rectangular
    ]

    for p in patterns:
        if re.search(p, text):
            return text
    return None


def get_size_texts(texts):
    sizes = []
    for t in texts:
        size = extract_size(t["text"])
        if size:
            sizes.append({**t, "size": size})
    return sizes


# -----------------------------
# STEP 5: DISTANCE CALCULATION
# -----------------------------
def distance_point_to_line(px, py, duct):
    x0, y0, x1, y1 = duct["x0"], duct["y0"], duct["x1"], duct["y1"]

    num = abs((y1 - y0)*px - (x1 - x0)*py + x1*y0 - y1*x0)
    den = math.sqrt((y1 - y0)**2 + (x1 - x0)**2)

    return num / (den + 1e-6)


# -----------------------------
# STEP 6: MAP TEXT → DUCT
# -----------------------------
def assign_sizes_to_ducts(ducts, sizes):
    for d in ducts:
        d["size"] = None
        d["distance"] = float('inf')

    for s in sizes:
        px, py = s["center"]

        for d in ducts:
            dist = distance_point_to_line(px, py, d)

            if dist < d["distance"] and dist < 30:
                d["distance"] = dist
                d["size"] = s["size"]

    return ducts


# -----------------------------
# STEP 7: PRESSURE CLASS
# -----------------------------
def classify_pressure(size_text):
    if not size_text:
        return "unknown"

    nums = list(map(int, re.findall(r'\d+', size_text)))
    if not nums:
        return "unknown"

    d = max(nums)

    if d <= 12:
        return "low"
    elif d <= 24:
        return "medium"
    else:
        return "high"


# -----------------------------
# STEP 8: VISUALIZATION
# -----------------------------
def visualize(img, ducts):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(img)

    for d in ducts:
        x0, y0, x1, y1 = d["x0"], d["y0"], d["x1"], d["y1"]
        ax.plot([x0, x1], [y0, y1])

        if d.get("size"):
            ax.text(x0, y0, d["size"], fontsize=8)

    plt.title("Detected Ducts with Sizes")
    plt.show()


# -----------------------------
# STEP 9: MAIN PIPELINE
# -----------------------------
def main(pdf_path):
    print("Loading PDF...")
    img, lines = load_pdf(pdf_path)

    print("Filtering ducts...")
    ducts = filter_duct_lines(lines)
    print(f"Duct candidates: {len(ducts)}")

    print("Running OCR...")
    texts = run_ocr(img)
    print(f"Text elements: {len(texts)}")

    print("Extracting sizes...")
    sizes = get_size_texts(texts)
    print(f"Detected sizes: {len(sizes)}")

    print("Mapping sizes to ducts...")
    ducts = assign_sizes_to_ducts(ducts, sizes)

    print("Classifying pressure...")
    results = []
    for i, d in enumerate(ducts):
        pressure = classify_pressure(d.get("size"))

        results.append({
            "id": f"duct_{i}",
            "x0": d["x0"],
            "y0": d["y0"],
            "x1": d["x1"],
            "y1": d["y1"],
            "size": d.get("size"),
            "pressure": pressure
        })

    print("\nSample Output:")
    print(json.dumps(results[:10], indent=2))

    print("\nVisualizing...")
    visualize(img, ducts)


if __name__ == "__main__":
    main(pdf_path="testset2.pdf")
