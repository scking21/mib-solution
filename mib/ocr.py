"""OCR fallback for pages with no usable text layer.

Gated deliberately: 71.7% of pages carry a text layer and extract essentially
perfectly from it, so OCR runs only on the ~28.3% that fail the sufficiency
check. Measured, that is 1.22 pages per packet rather than 4.30 — the
difference between comfortably inside the 6 s/PDF budget and outside it.

OCR output is also the strongest available injection defence, for free: it
reads *rendered pixels*, so white-on-white text, off-crop glyphs and anything
else that does not paint simply is not there. Where the text layer and the
pixels disagree, the pixels are the trustworthy source.

Words come back with boxes in PDF points, matching mib.ingest.Word, so
geometric label->value pairing works identically on OCR'd and native pages.
"""

from __future__ import annotations

import io
import os

import cv2
import numpy as np
import pypdfium2 as pdfium
import pytesseract
from PIL import Image

from .ingest import Word

# 300 DPI is the usual accuracy/cost knee for Tesseract on printed text. 200 is
# roughly half the pixels; revisit only with a measured accuracy comparison.
DEFAULT_DPI = 300
# Tesseract confidences are 0-100; below this a word is more noise than signal.
MIN_WORD_CONF = 40.0
# Page segmentation mode. --psm 3 (full auto) measured far better than --psm 6
# (single uniform block) on this corpus: these pages mix rotated stamps,
# portraits and boxed form regions, and psm 6's uniform-block assumption turns
# that into noise. On one sampled page psm 6 returned 0 real words where psm 3
# read "Home World: Luyten-b Species Code: KAIJU_MICRO Arrival Date: 2026-07-11".
TESSERACT_PSM = os.environ.get("MIB_PSM", "3")
TESSERACT_CONFIG = f"--oem 1 --psm {TESSERACT_PSM}"

# Sparse-text pass. psm 3 beat psm 6 on this corpus, but neither was compared
# against 11 ("sparse text, no layout assumption"), and on speckled pages the
# difference is total: on MIB-000557 page 4 psm 3 returns only the page footer
# while psm 11 returns the whole biometric slip including
# "Observes flaga: bechazard_red", which the fuzzy flag normalizer resolves to
# biohazard_red at 0.855 — the disqualifying evidence for a case the pipeline
# was falsely approving. psm 3's layout analysis discards the form as a picture
# block once dark speckle noise is dense enough.
SPARSE_PSM = os.environ.get("MIB_SPARSE_PSM", "11")
SPARSE_CONFIG = f"--oem 1 --psm {SPARSE_PSM}"
SPARSE_PASS = os.environ.get("MIB_SPARSE", "1") == "1"
# MIN_WORD_CONF was tuned against psm 3, whose confidence distribution differs.
# The sparse pass only ever *adds* candidates on top of the primary pass, and
# every added token still has to survive fuzzy vocabulary matching downstream,
# so it can afford a lower floor: on the MIB-000557 slip the label words read at
# 51-54 but the value `bechazard_red` reads at 25, so a floor of 40 keeps the
# label and throws away the answer.
SPARSE_MIN_CONF = float(os.environ.get("MIB_SPARSE_MIN_CONF", "20"))

# Binarisation measured WORSE than feeding Tesseract the raw grayscale render:
# Tesseract does its own adaptive thresholding internally and does it better,
# and pre-binarising destroys the antialiasing it relies on. Deskew is kept
# (11 ms, and skew is the one defect Tesseract does not correct itself).
# Set MIB_BINARIZE=1 to restore the old behaviour for an A/B.
BINARIZE = os.environ.get("MIB_BINARIZE", "0") == "1"

# Second OCR pass on an eroded render, to recover stroke-eroded text. A 2x2
# ellipse was the smallest kernel that reconnected broken glyphs on the sampled
# damage; 3x3 also worked but blurs tight glyph pairs, and morphological
# closing only got partway ("Fae Status: pad" vs "Fee Status: paid").
# Set MIB_REPAIR=0 to A/B it back out.
REPAIR_ERODE = os.environ.get("MIB_REPAIR", "1") == "1"
ERODE_K = int(os.environ.get("MIB_ERODE_K", "2"))
# Fraction of the smaller box that must overlap for two OCR words to count as
# the same physical word when unioning the two passes.
WORD_OVERLAP = 0.5


def _deskew(gray: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    """Rotate the page upright using the minimum-area box of the ink.

    Skewed scans cost Tesseract far more accuracy than any other single defect,
    and the correction is cheap. Rotations beyond `max_angle` are treated as a
    detection failure rather than applied, since a wrong large rotation is much
    worse than none.
    """
    inverted = cv2.bitwise_not(gray)
    coords = cv2.findNonZero(cv2.threshold(inverted, 0, 255,
                                           cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1])
    if coords is None or len(coords) < 50:
        return gray

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle += 90
    elif angle > 45:
        angle -= 90
    if abs(angle) < 0.25 or abs(angle) > max_angle:
        return gray

    h, w = gray.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


# Non-local-means denoising measured at 56% of total OCR cost per page. It is
# only worth that if it buys accuracy — set MIB_DENOISE=1 to re-enable and
# re-run the A/B before trusting it on a new corpus.
DENOISE = os.environ.get("MIB_DENOISE", "0") == "1"


def preprocess(image: Image.Image) -> Image.Image:
    """Grayscale -> deskew -> (optional denoise) -> (optional binarise).

    Deliberately minimal. Both heavier stages were measured and turned off:
    denoising cost 56% of runtime for -0.2% accuracy, and binarising lost
    ground to Tesseract's own internal thresholding. Deskew stays because skew
    is the one defect Tesseract does not correct for itself, and it costs 11 ms.
    """
    gray = np.array(image.convert("L"))
    gray = _deskew(gray)
    if DENOISE:
        gray = cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7,
                                        searchWindowSize=21)
    if BINARIZE:
        gray = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
        )
    return Image.fromarray(gray)


def render_page(pdf_path: str, page_index: int, dpi: int = DEFAULT_DPI) -> Image.Image | None:
    """Rasterise one page. Returns None rather than raising on a bad page."""
    try:
        pdf = pdfium.PdfDocument(pdf_path)
        try:
            page = pdf[page_index]
            bitmap = page.render(scale=dpi / 72.0, grayscale=False)
            return bitmap.to_pil()
        finally:
            pdf.close()
    except Exception:
        return None


def _words_from_data(data: dict, scale: float,
                     min_conf: float = MIN_WORD_CONF) -> list[Word]:
    """Turn one image_to_data dict into Words with boxes in PDF points."""
    words: list[Word] = []
    for i, raw in enumerate(data.get("text", [])):
        token = (raw or "").strip()
        if not token:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError, KeyError):
            conf = -1.0
        if conf < min_conf:
            continue
        x, y = data["left"][i] * scale, data["top"][i] * scale
        w, h = data["width"][i] * scale, data["height"][i] * scale
        words.append(Word(text=token, x0=x, top=y, x1=x + w, bottom=y + h))
    return words


def _overlaps(a: Word, b: Word) -> bool:
    """True when two boxes overlap enough to be the same physical word."""
    ix = min(a.x1, b.x1) - max(a.x0, b.x0)
    iy = min(a.bottom, b.bottom) - max(a.top, b.top)
    if ix <= 0 or iy <= 0:
        return False
    inter = ix * iy
    area_a = max((a.x1 - a.x0) * (a.bottom - a.top), 1e-6)
    area_b = max((b.x1 - b.x0) * (b.bottom - b.top), 1e-6)
    return inter / min(area_a, area_b) >= WORD_OVERLAP


def ocr_page(pdf_path: str, page_index: int, dpi: int = DEFAULT_DPI
             ) -> tuple[str, list[Word]]:
    """OCR one page, returning (text, words) with boxes in PDF points.

    Two passes, unioned. The second runs on an eroded render, which thickens
    dark strokes and recovers text damaged by the corpus's stroke-erosion
    defect — glyphs shot through with white speckle, which Tesseract reads as
    broken shapes and drops entirely. Measured on MIB-000013 page 5, where the
    only evidence of `Fee Status: paid` is such a line: the baseline pass reads
    the receipt header and nothing else, the eroded pass reads the full line.

    The passes are unioned rather than substituted because erosion is not free:
    across 32 sampled OCR pages it recovered 73 words the baseline missed but
    also lost 79 the baseline found (thickening merges tight glyph pairs). Each
    pass is strictly better on some pages, so keeping both and dropping
    positional duplicates dominates either alone.

    Never raises: OCR is a fallback, and a failure here must degrade one page,
    not the run.
    """
    image = render_page(pdf_path, page_index, dpi)
    if image is None:
        return "", []

    scale = 72.0 / dpi  # pixels -> PDF points, matching the native text layer
    try:
        processed = preprocess(image)
        base = _words_from_data(pytesseract.image_to_data(
            processed, lang="eng", config=TESSERACT_CONFIG,
            output_type=pytesseract.Output.DICT,
        ), scale)
    except Exception:
        return "", []

    words = list(base)

    def merge(extra: list[Word]) -> None:
        """Add only words no *previously established* box already covers.

        The comparison is against a snapshot taken before the pass, not against
        the growing list: a pass emits wide punctuation boxes (long em-dashes on
        rule lines) that would otherwise swallow real words appearing later on
        the same line, which silently dropped `flaga: bechazard_red` while
        keeping the `Observes` in front of it.

        Deterministic order, so output stays byte-identical across runs.
        """
        established = list(words)
        words.extend(w for w in extra if not any(_overlaps(w, k) for k in established))

    if REPAIR_ERODE:
        try:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ERODE_K, ERODE_K))
            repaired = cv2.erode(np.array(processed.convert("L")), kernel)
            merge(_words_from_data(pytesseract.image_to_data(
                Image.fromarray(repaired), lang="eng", config=TESSERACT_CONFIG,
                output_type=pytesseract.Output.DICT,
            ), scale))
        except Exception:
            pass  # a failed repair pass must never lose the baseline pass

    if SPARSE_PASS:
        try:
            merge(_words_from_data(pytesseract.image_to_data(
                processed, lang="eng", config=SPARSE_CONFIG,
                output_type=pytesseract.Output.DICT,
            ), scale, min_conf=SPARSE_MIN_CONF))
        except Exception:
            pass

    from .ingest import words_to_text
    return words_to_text(words), words


def tesseract_available() -> bool:
    """Whether a usable tesseract binary is on PATH."""
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False
