"""
test_tools.py - build multi-digit test images from Member 1's dataset (no photo needed)
and measure the whole pipeline (segmentation -> recognition -> final number).

IMPORTANT: these are SYNTHETIC test images (single digits from the dataset placed in a row on a
paper-like background). They test our logic, but they are NOT the same as a real photo.
The real test is a photo of a handwritten number from Member 1 / from you.
"""
import random
from pathlib import Path

import cv2
import numpy as np

from pipeline import AR_DIGITS, imread_unicode, read_number


def _pick_digit_image(dataset_dir, split, digit, rng, source):
    files = sorted((Path(dataset_dir) / split / str(digit)).glob("*.png"))
    if source == "mine":                       # only Member 1's own handwriting (my_*.png)
        files = [f for f in files if f.name.startswith("my_")]
    elif source == "madbase":
        files = [f for f in files if not f.name.startswith("my_")]
    if not files:
        raise FileNotFoundError(f"No images for digit {digit} in {Path(dataset_dir)/split} (source={source})")
    return imread_unicode(rng.choice(files), cv2.IMREAD_GRAYSCALE)


def make_test_image(number, dataset_dir, split="test", gap=(45, 100), seed=None, source="all"):
    """
    number : string of Western digits, e.g. "2026"   (we draw it with Arabic-Indic dataset digits)
    gap    : (min, max) pixels between digits. Use e.g. (12, 25) for close digits.
    source : "all" | "mine" (Member 1's own samples) | "madbase"
    returns a BGR image (1400 px wide, paper-like, with a light shadow + JPEG noise).
    """
    from skimage.morphology import skeletonize
    rng = random.Random(seed)
    nprng = np.random.RandomState(seed)
    crops = []
    for ch in str(number):
        d = int(ch)
        g = _pick_digit_image(dataset_dir, split, d, rng, source)
        ys, xs = np.where(g > 40)
        g = g[ys.min():ys.max()+1, xs.min():xs.max()+1]
        h = rng.randint(80, 150) if d != 0 else rng.randint(16, 26)       # zero is a small dot
        sc = h / g.shape[0] if d != 0 else h / max(g.shape)
        g = cv2.resize(g, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        sk = skeletonize(g > 110).astype(np.uint8) * 255                  # pen-like thin stroke
        k = rng.randint(3, 6) if d != 0 else 5
        sk = cv2.dilate(sk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        crops.append(cv2.GaussianBlur(sk, (3, 3), 0))

    H, W = 420, 1400
    need = sum(c.shape[1] for c in crops) + gap[1] * len(crops) + 160
    if need > W:
        raise ValueError("Number too long for this test canvas; use fewer digits or a smaller gap.")
    paper = np.full((H, W), rng.randint(185, 225), np.float32)
    paper += np.linspace(0, -30, W)[None, :] + np.linspace(0, -20, H)[:, None]      # light shadow
    ink = np.zeros((H, W), np.float32)
    x = rng.randint(60, 100)
    for c in crops:
        y = min(max(rng.randint(120, 190) + (150 - c.shape[0]) // 2, 10), H - c.shape[0] - 10)
        ink[y:y+c.shape[0], x:x+c.shape[1]] = np.maximum(ink[y:y+c.shape[0], x:x+c.shape[1]], c)
        x += c.shape[1] + rng.randint(*gap)
    out = paper - ink / 255 * rng.randint(120, 170) + nprng.normal(0, 3, paper.shape)
    out = cv2.GaussianBlur(np.clip(out, 0, 255).astype(np.uint8), (3, 3), 0)
    bgr = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    return cv2.imdecode(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], 1)


def to_arabic(number):
    return "".join(AR_DIGITS[int(c)] for c in str(number))


def run_selftest(predict_fn, dataset_dir, n=30, lengths=(3, 4, 5, 6), seed=0,
                 split="test", gap=(45, 100), source="all", verbose=True, **seg_kwargs):
    """Generate n random numbers, run the full pipeline, print how many were read correctly."""
    rng = random.Random(seed)
    full_ok = seg_ok = dig_ok = dig_tot = done = 0
    wrong = []
    for i in range(n):
        number = "".join(rng.choice("0123456789") for _ in range(rng.choice(lengths)))
        try:
            img = make_test_image(number, dataset_dir, split, gap, seed=seed * 1000 + i, source=source)
        except ValueError:
            continue
        done += 1
        res = read_number(img, predict_fn, **seg_kwargs)
        truth, got = to_arabic(number), res["number"]
        seg_ok += len(got) == len(truth)
        if len(got) == len(truth):
            dig_ok += sum(a == b for a, b in zip(got, truth)); dig_tot += len(truth)
        if got == truth:
            full_ok += 1
        else:
            wrong.append((number, truth, got))
    if verbose:
        print(f"images tested                         : {done}")
        print(f"digit COUNT found correctly (segment) : {seg_ok}/{done}")
        if dig_tot:
            print(f"single digits correct (when count ok) : {dig_ok}/{dig_tot}  ({dig_ok/dig_tot:.1%})")
        print(f"WHOLE number correct                  : {full_ok}/{done}  ({full_ok/max(1,done):.1%})")
        for number, truth, got in wrong[:5]:
            print(f"   wrong example: truth {truth}  ({number})   read {got or '(nothing)'}")
    return dict(n=done, count_ok=seg_ok, digit_ok=dig_ok, digit_total=dig_tot, full_ok=full_ok, wrong=wrong)
