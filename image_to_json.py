#!/usr/bin/env python3
"""Hierarchical image decomposition based on closed contour boundaries."""

import base64
import hashlib
import json
import math
import sys
import uuid
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# --- Contour tree config ---
MIN_AREA = 100        # px²; contours smaller than this are discarded as noise
CANNY_LOW = 50
CANNY_HIGH = 150
GAUSSIAN_K = (5, 5)
SIMPLIFY_EPS = 0.001  # Douglas-Peucker factor relative to perimeter; 0 = off
MAX_DEPTH = 10
MAX_NODES = 5000
JPEG_QUALITY = 85     # bitmap encoding quality (1-95)

# --- Index config ---
MAX_FEATURE_POINTS = 50
QUANTIZATION_STEP = 5.0
HARRIS_WINDOW = 15    # patch side length for local descriptor

_count = 0


# ---------------------------------------------------------------------------
# Bitmap helpers
# ---------------------------------------------------------------------------

def _encode(bgr: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> str:
    """Crop to bounding box and encode as base64 JPEG."""
    crop = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    buf = BytesIO()
    Image.fromarray(crop, "RGB").save(buf, format="JPEG", quality=JPEG_QUALITY)
    return base64.b64encode(buf.getvalue()).decode()


def _make_mask(contour: np.ndarray, shape: tuple) -> np.ndarray:
    m = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillPoly(m, [contour], 255)
    return m


# ---------------------------------------------------------------------------
# Contour helpers
# ---------------------------------------------------------------------------

def _simplify(c: np.ndarray) -> np.ndarray:
    if not SIMPLIFY_EPS:
        return c
    return cv2.approxPolyDP(c, SIMPLIFY_EPS * cv2.arcLength(c, True), True)


def _hu_moments(contour: np.ndarray) -> list:
    """7 log-scaled Hu moments of a contour shape."""
    m = cv2.moments(contour)
    hu = cv2.HuMoments(m).flatten()
    return (-np.sign(hu) * np.log10(np.abs(hu) + 1e-10)).tolist()


# ---------------------------------------------------------------------------
# Tree building
# ---------------------------------------------------------------------------

def _find_children(img: np.ndarray, parent: np.ndarray, depth: int, parent_id: str) -> list:
    global _count
    if depth >= MAX_DEPTH or _count >= MAX_NODES:
        return []

    pm = _make_mask(parent, img.shape)

    masked = cv2.bitwise_and(img, img, mask=pm)
    gray = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, GAUSSIAN_K, 0), CANNY_LOW, CANNY_HIGH)

    # Erase parent boundary so it isn't detected as a spurious child contour
    cv2.drawContours(edges, [parent], -1, 0, 5)
    edges = cv2.bitwise_and(edges, edges, mask=pm)

    raw, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    nodes = []
    for r in raw:
        area = cv2.contourArea(r)
        if area < MIN_AREA:
            continue
        c = _simplify(r)
        if len(c) < 3:
            continue

        _count += 1
        nid = str(uuid.uuid4())
        x, y, w, h = cv2.boundingRect(c)
        x2, y2 = x + w, y + h
        nodes.append({
            "id": nid,
            "parent_id": parent_id,
            "contour": c.reshape(-1, 2).tolist(),
            "bitmap": _encode(img, x, y, x2, y2),
            "bitmap_format": "jpeg",
            "bounds": [x, y, x2, y2],
            "area": int(area),
            "hu_moments": _hu_moments(c),
            "children": _find_children(img, c, depth + 1, nid),
        })

    nodes.sort(key=lambda n: n["area"], reverse=True)
    return nodes


# ---------------------------------------------------------------------------
# Feature point extraction
# ---------------------------------------------------------------------------

def _hu_descriptor(gray: np.ndarray, x: int, y: int) -> list:
    """7 log-scaled Hu moments of a local patch around (x, y)."""
    half = HARRIS_WINDOW // 2
    h, w = gray.shape
    y1, y2 = max(0, y - half), min(h, y + half + 1)
    x1, x2 = max(0, x - half), min(w, x + half + 1)
    patch = gray[y1:y2, x1:x2]
    if patch.size == 0:
        return [0.0] * 7
    m = cv2.moments(patch.astype(np.float32))
    hu = cv2.HuMoments(m).flatten()
    return (-np.sign(hu) * np.log10(np.abs(hu) + 1e-10)).tolist()


def _extract_feature_points(img: np.ndarray) -> list:
    """Harris corners on the full image, NMS, capped at MAX_FEATURE_POINTS."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    response = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.04)

    # Non-maximum suppression: keep only local maxima in a 3×3 window
    kernel = np.ones((3, 3), dtype=np.uint8)
    dilated = cv2.dilate(response, kernel)
    local_max = (response == dilated) & (response > 0.01 * response.max())

    ys, xs = np.where(local_max)
    strengths = response[ys, xs]

    # Sort by strength descending, keep top MAX_FEATURE_POINTS
    order = np.argsort(strengths)[::-1][:MAX_FEATURE_POINTS]
    ys, xs = ys[order], xs[order]

    gray_u8 = gray.astype(np.uint8)
    points = []
    for pid, (x, y) in enumerate(zip(xs.tolist(), ys.tolist())):
        points.append({
            "id": pid,
            "x": x,
            "y": y,
            "descriptor": _hu_descriptor(gray_u8, x, y),
        })
    return points


# ---------------------------------------------------------------------------
# Geometric hash
# ---------------------------------------------------------------------------

def _geometric_hash(points: list, q_step: float = QUANTIZATION_STEP) -> dict:
    """Precompute affine-basis geometric hash buckets.

    Returns a dict mapping quantized key -> list of [basis_i, basis_j, point_k] triples.
    """
    n = len(points)
    buckets: dict[str, list] = {}

    for i in range(n):
        pi = points[i]
        for j in range(i + 1, n):
            pj = points[j]
            dx = pj["x"] - pi["x"]
            dy = pj["y"] - pi["y"]
            length = math.sqrt(dx * dx + dy * dy)
            if length < 1e-6:
                continue
            ux, uy = dx / length, dy / length
            vx, vy = -uy, ux

            for k in range(n):
                if k == i or k == j:
                    continue
                pk = points[k]
                kx = pk["x"] - pi["x"]
                ky = pk["y"] - pi["y"]
                u = kx * ux + ky * uy
                v = kx * vx + ky * vy
                key = f"{round(u / q_step)},{round(v / q_step)}"
                if key not in buckets:
                    buckets[key] = []
                buckets[key].append([i, j, k])

    # Keep only buckets with 2–19 entries: singletons are non-discriminative,
    # very common buckets (≥20) are too generic to be useful for matching.
    return {k: v for k, v in buckets.items() if 2 <= len(v) < 20}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def process(image_path: str) -> dict:
    global _count
    _count = 0

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    h, w = img.shape[:2]
    original_hash = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()

    root_contour = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.int32)
    root_id = str(uuid.uuid4())

    _count += 1
    root_node = {
        "id": root_id,
        "parent_id": None,
        "contour": root_contour.reshape(-1, 2).tolist(),
        "bitmap": _encode(img, 0, 0, w, h),
        "bitmap_format": "jpeg",
        "bounds": [0, 0, w, h],
        "area": w * h,
        "hu_moments": _hu_moments(root_contour),
        "children": _find_children(img, root_contour, 0, root_id),
    }

    feature_points = _extract_feature_points(img)
    geo_hash = _geometric_hash(feature_points)

    return {
        "version": "1.0",
        "image_id": Path(image_path).stem,
        "metadata": {
            "width": w,
            "height": h,
            "format": "RGB",
            "original_hash": original_hash,
            "lossless": False,
        },
        "tree": {"root": root_node},
        "index": {
            "quantization_step": QUANTIZATION_STEP,
            "feature_points": feature_points,
            "geometric_hash": geo_hash,
        },
    }


def json_to_image(json_path: str, output_path: str) -> None:
    with open(json_path) as f:
        data = json.load(f)
    bitmap = base64.b64decode(data["tree"]["root"]["bitmap"])
    Image.open(BytesIO(bitmap)).save(output_path)


def export_nodes(json_path: str, output_dir: str = "./generated_images") -> None:
    with open(json_path) as f:
        data = json.load(f)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    children = data["tree"]["root"]["children"]
    for i, node in enumerate(children):
        crop = Image.open(BytesIO(base64.b64decode(node["bitmap"]))).convert("RGB")
        cw, ch = crop.size

        x1, y1 = node["bounds"][0], node["bounds"][1]
        pts = np.array(node["contour"], dtype=np.int32)
        pts[:, 0] -= x1
        pts[:, 1] -= y1

        mask = np.zeros((ch, cw), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)

        rgba = np.zeros((ch, cw, 4), dtype=np.uint8)
        rgba[:, :, :3] = np.array(crop)
        rgba[:, :, 3] = mask

        path = out / f"node_{i:03d}_area{node['area']}.png"
        Image.fromarray(rgba, "RGBA").save(path, format="PNG")
        print(f"  {path}")

    print(f"Exported {len(children)} nodes to {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  image_to_json.py <image> [output.json]")
        print("  image_to_json.py <input.json> <output.png|jpg>")
        print("  image_to_json.py <input.json> --export-nodes")
        sys.exit(1)

    src = sys.argv[1]

    if src.endswith(".json"):
        if len(sys.argv) < 3:
            print("Error: output image path or --export-nodes required when input is JSON")
            sys.exit(1)
        if sys.argv[2] == "--export-nodes":
            export_nodes(src)
        else:
            json_to_image(src, sys.argv[2])
            print(f"Saved {sys.argv[2]}")
    else:
        dst = sys.argv[2] if len(sys.argv) > 2 else str(Path(src).with_suffix(".json"))
        result = process(src)
        with open(dst, "w") as f:
            json.dump(result, f, separators=(",", ":"))
        print(f"Saved {dst} | nodes: {_count} | feature_points: {len(result['index']['feature_points'])} | hash_buckets: {len(result['index']['geometric_hash'])}")
