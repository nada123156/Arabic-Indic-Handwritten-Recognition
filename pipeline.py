"""
pipeline.py  -  Member 2: Preprocessing + Segmentation + Recognition glue
Arabic-Indic Handwritten Number Recognition

Based on Member 1's original pipeline.py (same function names / same logic).
What was changed (and why) is marked with  # [M2]  comments.
"""
import inspect
import cv2
import numpy as np
from pathlib import Path

AR_DIGITS = "٠١٢٣٤٥٦٧٨٩"          # index = digit value (0..9)


# ----------------------------------------------------------------------------
# [M2] Windows-safe image reading / writing.
# cv2.imread / cv2.imwrite silently FAIL when the path contains non-English
# letters (e.g. an Arabic folder name or user name on Windows).
# ----------------------------------------------------------------------------
def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    data = np.fromfile(str(path), dtype=np.uint8)      # FileNotFoundError if missing
    img = cv2.imdecode(data, flags)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    return img


def imwrite_unicode(path, img):
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise ValueError(f"Could not encode image: {path}")
    buf.tofile(str(path))


# ----------------------------------------------------------------------------
# 1) PREPROCESSING of the whole page   (unchanged from Member 1)
# ----------------------------------------------------------------------------
def normalize(gray):
    """Remove uneven lighting / shadows: divide the image by its own background."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25)
    bg = cv2.resize(cv2.medianBlur(small, 51), (gray.shape[1], gray.shape[0]))
    return cv2.GaussianBlur(cv2.divide(gray, bg, scale=255), (3, 3), 0)


# ----------------------------------------------------------------------------
# 2) PREPROCESSING of ONE digit -> 28x28 white-on-black   (unchanged)
# ----------------------------------------------------------------------------
def _stroke_width(b):
    from skimage.morphology import skeletonize
    return (b > 0).sum() / max(1, skeletonize(b > 0).sum())


def preprocess_digit(binary, size=28, target_ratio=0.12):
    ys, xs = np.where(binary > 0)
    b = binary[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = b.shape
    s = max(h, w)
    fill = (b > 0).sum() / float(h * w)
    if fill < 0.55:
        try:
            wid, target = _stroke_width(b), target_ratio * s
            if wid < target - 0.5:
                k = int(round(target - wid)) + 1
                b = cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            elif wid > target * 1.3:
                k = int(round(wid - target)) + 1
                thin = cv2.erode(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
                if (thin > 0).sum() > 0.4 * (b > 0).sum():
                    b = thin
        except ImportError:
            k = max(1, int(round(s / 22)))
            if k > 1:
                b = cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    ys, xs = np.where(b > 0)
    b = b[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = b.shape
    s = max(h, w)
    sq = np.zeros((s, s), np.uint8)
    sq[(s-h)//2:(s-h)//2+h, (s-w)//2:(s-w)//2+w] = b
    pad = max(1, s // 5)
    sq = cv2.copyMakeBorder(sq, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------
# 3) SEGMENTATION
# ----------------------------------------------------------------------------
def _digit_like(pieces):
    """[M2] Accept a split only if every piece could be a digit: its height is close to the tallest
    piece, or it is a small dot (the Arabic zero).  Rejects e.g. a '6' cut into 'bar' + 'stem'."""
    hs, ws = [], []
    for p in pieces:
        ys, xs = np.where(p > 0)
        hs.append(ys.max() - ys.min() + 1); ws.append(xs.max() - xs.min() + 1)
    top = max(hs)
    for h_, w_ in zip(hs, ws):
        is_dot = max(h_, w_) <= 0.35 * top
        if not (h_ >= 0.55 * top or is_dot):
            return False
    return True


def _split_blob(comp, k, min_area):
    """
    [M2] NEW helper. `comp` = mask (0/255) of ONE blob that is suspiciously wide
    (probably two digits stuck together). Returns a list of masks (same shape).
      Stage 1: re-group the ink with a much weaker 'merge' -> separates digits that
               are only CLOSE to each other.
      Stage 2: if they really TOUCH, cut at the column with the least ink.
    If nothing sensible is found, returns [comp] (no change).
    """
    h, w = comp.shape
    ks = max(3, (k // 3) | 1)
    weak = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
    n, lab, _, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    parts = [((lab == i) & (comp > 0)).astype(np.uint8) * 255 for i in range(1, n)]
    areas = [int((p > 0).sum()) for p in parts]
    total = max(1, sum(areas))
    keep = max(min_area, 0.05 * total)
    big = [p for p, a in zip(parts, areas) if a >= keep]
    small = [p for p, a in zip(parts, areas) if a < keep]
    if len(big) >= 2:
        def cx(p):
            xs = np.where(p.any(0))[0]
            return (xs.min() + xs.max()) / 2.0
        for s_ in small:                     # attach tiny fragments to nearest big part
            j = int(np.argmin([abs(cx(b) - cx(s_)) for b in big]))
            big[j] = cv2.bitwise_or(big[j], s_)
        if _digit_like(big):
            return big

    col = (comp > 0).sum(0).astype(float)    # Stage 2: touching digits
    if w >= 10:
        sm = np.convolve(col, np.ones(5) / 5.0, mode="same")
        lo, hi = int(0.3 * w), int(0.7 * w)
        cut = lo + int(np.argmin(sm[lo:hi + 1]))
        if sm[cut] <= 0.5 * np.median(col[col > 0]):
            left, right = comp.copy(), comp.copy()
            left[:, cut:] = 0
            right[:, :cut] = 0
            if (left > 0).sum() >= min_area and (right > 0).sum() >= min_area and _digit_like([left, right]):
                return [left, right]
    return [comp]


def segment_digits(img_bgr, target=1400, min_area=40,
                   merge_ratio=0.012, split_wide=True, wide_ratio=1.8, clean_artifacts=True, return_stages=False):
    """
    Find every digit in a photo of a handwritten number.
    Returns (resized_image, digits)  where digits is a LEFT-TO-RIGHT sorted list of
    dicts  {x, y, w, h, mask}.   (+ a dict of intermediate images if return_stages)

    [M2] new optional parameters (defaults keep Member 1's behaviour):
       merge_ratio : how strongly nearby ink is glued into one digit (0.012 = original).
                     Smaller -> digits that are close stay separate.
                     Bigger  -> digits that are broken into pieces get glued.
       split_wide  : try to split blobs much wider than tall (2 digits stuck together).
       wide_ratio  : a blob is 'suspicious' only if width > wide_ratio * height (default 1.8).
       clean_artifacts : [M2] drop (a) thin horizontal slivers left over from ruled-paper lines and
                     (b) specks much smaller than a real dot. Set False to get the previous behaviour.
    """
    h0, w0 = img_bgr.shape[:2]
    s = target / max(h0, w0)
    img = cv2.resize(img_bgr, None, fx=s, fy=s,
                     interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    H, W = img.shape[:2]
    norm = normalize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

    # ink = thin dark structures (black-hat), then remove long ruled/box lines
    bh = cv2.morphologyEx(norm, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    mask = ((bh > 28) * 255).astype(np.uint8)

    m = cv2.dilate(((norm < 0.85*255)*255).astype(np.uint8), np.ones((3, 3), np.uint8))
    L = int(0.16 * max(H, W))
    lines = cv2.bitwise_or(
        cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1))),
        cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, L))))
    mask[cv2.dilate(lines, np.ones((7, 7), np.uint8)) > 0] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # glue pieces of the same digit, then label each glued blob
    k = int(merge_ratio * max(H, W)) | 1
    merged = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)

    digits = []
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        comp = ((lab[y:y+h, x:x+w] == i) & (mask[y:y+h, x:x+w] > 0)).astype(np.uint8) * 255
        if int((comp > 0).sum()) < min_area:
            continue
        pieces = [comp]
        if split_wide:                                           # [M2]
            yy, xx = np.where(comp > 0)
            tw, th = xx.max() - xx.min() + 1, yy.max() - yy.min() + 1
            if tw > wide_ratio * th:
                pieces = _split_blob(comp, k, min_area)
        for pc in pieces:
            if int((pc > 0).sum()) < min_area:
                continue
            ys, xs = np.where(pc > 0)
            crop = pc[ys.min():ys.max()+1, xs.min():xs.max()+1]
            digits.append(dict(x=int(x+xs.min()), y=int(y+ys.min()),
                               w=crop.shape[1], h=crop.shape[0], mask=crop))

    # drop border lines and giant blobs (shadows, table edges)
    def on_edge(d):
        return d["x"] <= 2 or d["y"] <= 2 or d["x"] + d["w"] >= W - 2 or d["y"] + d["h"] >= H - 2
    digits = [d for d in digits
              if not (on_edge(d) and max(d["w"], d["h"]) / max(1, min(d["w"], d["h"])) > 6)]
    if len(digits) >= 3:
        ref = np.percentile([max(d["w"], d["h"]) for d in digits], 75)
        digits = [d for d in digits if max(d["w"], d["h"]) <= 2.2 * ref]

    # [M2] remove ruled-line leftovers and tiny specks (reference = the 3 tallest blobs)
    if clean_artifacts and len(digits) >= 3:
        top = sorted(digits, key=lambda d: d["h"], reverse=True)[:3]
        ref_h = float(np.median([d["h"] for d in top]))
        digits = [d for d in digits
                  if not (d["w"] > 5 * d["h"] and d["h"] < 0.1 * ref_h)      # horizontal slivers
                  and not (max(d["w"], d["h"]) < 0.12 * ref_h)]              # specks far smaller than a dot

    # ORDER: Arabic-Indic numbers are written left -> right, so sort by x-centre
    digits.sort(key=lambda d: d["x"] + d["w"] / 2)

    if return_stages:                                            # [M2] for explaining / debugging
        return img, digits, dict(normalized=norm, ink_mask=mask, merged=merged)
    return img, digits


# ----------------------------------------------------------------------------
# 4) RECOGNITION glue + final number
# ----------------------------------------------------------------------------
def read_number(image, predict_fn, debug_path=None, low_conf_threshold=0.90, **seg_kwargs):
    """
    image      : path to an image file OR a BGR numpy array
    predict_fn : function(crops[N,28,28] uint8) -> list of N ints (0..9)
                 (if it also accepts return_conf=True it must then return (labels, confidences))
    low_conf_threshold : [M2] digits whose confidence is below this are reported in 'uncertain'
    returns dict(number, digits, boxes, debug, crops, confidences, min_confidence, uncertain, needs_review)
    """
    img_bgr = imread_unicode(image) if isinstance(image, (str, Path)) else image   # [M2] Unicode-safe
    img, digits = segment_digits(img_bgr, **seg_kwargs)
    if not digits:
        return dict(number="", digits=[], boxes=[], debug=img, crops=np.zeros((0, 28, 28), np.uint8),
                    confidences=[], min_confidence=None, uncertain=[], needs_review=True)
    crops = np.stack([preprocess_digit(d["mask"]) for d in digits])
    if "return_conf" in inspect.signature(predict_fn).parameters:     # [M2] model confidence (softmax)
        labels, confs = predict_fn(crops, return_conf=True)
        confs = [float(c) for c in confs]
    else:
        labels, confs = predict_fn(crops), [None] * len(crops)
    preds = [int(p) for p in labels]
    known = [c for c in confs if c is not None]
    uncertain = [i for i, c in enumerate(confs) if c is not None and c < low_conf_threshold]
    dbg = img.copy()
    for i, (d, p) in enumerate(zip(digits, preds)):
        color = (0, 140, 255) if i in uncertain else (0, 200, 0)      # orange box = low confidence
        cv2.rectangle(dbg, (d["x"], d["y"]), (d["x"]+d["w"], d["y"]+d["h"]), color, 3)
        cv2.putText(dbg, str(p), (d["x"], max(30, d["y"]-10)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
    if debug_path:
        imwrite_unicode(debug_path, dbg)
    return dict(number="".join(AR_DIGITS[p] for p in preds), digits=preds,
                boxes=[(d["x"], d["y"], d["w"], d["h"]) for d in digits], debug=dbg, crops=crops,
                confidences=confs, min_confidence=(min(known) if known else None),
                uncertain=uncertain, needs_review=bool(uncertain))


def make_torch_predict_fn(model, device):
    """
    Wrap a trained PyTorch model as predict_fn(crops, return_conf=False).
    [M2] With return_conf=True it returns (labels, softmax confidences).
    """
    import torch
    model.eval()

    def fn(crops, return_conf=False):
        x = torch.from_numpy(np.ascontiguousarray(crops)).float().div(255).sub(0.5).div(0.5).unsqueeze(1).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)
            conf, pred = probs.max(dim=1)
        if return_conf:
            return pred.cpu().tolist(), conf.cpu().tolist()
        return pred.cpu().tolist()
    return fn


def to_western(text):
    """[M2] NEW. Arabic-Indic string -> Western digits string, e.g. '٠١٥' -> '015' (zeros kept)."""
    return str(text).translate(str.maketrans(AR_DIGITS, "0123456789"))


def load_cnn(model_path, device="cpu"):
    """
    [M2] NEW. Load Member 1's trained Custom CNN from its saved weights file (cnn_best.pt).
    Raises a clear error if the file is missing (we never invent a model).
    """
    import torch
    from digit_cnn import DigitCNN
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Ask Member 1 for 'cnn_best.pt' (saved by her training cell) and put it next to this notebook.")
    model = DigitCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


# ----------------------------------------------------------------------------
# 5) Display helper (replaces Colab's cv2_imshow)
# ----------------------------------------------------------------------------
def show_result(res, title=None):
    """[M2] NEW. Show the annotated photo + the 28x28 crops the model really saw."""
    import matplotlib.pyplot as plt
    n = max(1, len(res["digits"]))
    fig = plt.figure(figsize=(max(8, 1.2 * n), 5))
    ax = fig.add_axes([0.02, 0.36, 0.96, 0.52])
    ax.imshow(cv2.cvtColor(res["debug"], cv2.COLOR_BGR2RGB)); ax.axis("off")
    ax.set_title(title or f"Result: {res['number']}   (digits: {res['digits']})", fontsize=13)
    for i, (c, p) in enumerate(zip(res["crops"], res["digits"])):
        a = fig.add_axes([0.02 + i * 0.96 / n, 0.02, 0.9 / n, 0.3])
        a.imshow(c, cmap="gray"); a.set_title(str(p), fontsize=11); a.axis("off")
    plt.show()