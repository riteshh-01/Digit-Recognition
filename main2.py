import os
import warnings
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Digit Recognition · ANN",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ann_model.keras"
SAMPLES_DIR = BASE_DIR / "samples"
VALID_EXTENSIONS = {".png", ".jpg", ".jpeg"}

# ---------------------------------------------------------------------------
# Custom Dark Monochromatic Theme
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-primary: #09090b;
    --bg-surface: #111114;
    --bg-elevated: #18181b;
    --border-subtle: #27272a;
    --border-strong: #3f3f46;
    --text-primary: #fafafa;
    --text-secondary: #a1a1aa;
    --text-muted: #71717a;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: var(--bg-primary);
    color: var(--text-primary);
}

section[data-testid="stSidebar"] {
    background-color: var(--bg-surface);
    border-right: 1px solid var(--border-subtle);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1180px;
}

/* Responsive Non-Overlapping Images */
[data-testid="stImage"] {
    width: 100% !important;
}

[data-testid="stImage"] > div {
    width: 100% !important;
}

[data-testid="stImage"] img {
    width: 100% !important;
    max-width: 100% !important;
    height: auto !important;
    border-radius: 10px;
    border: 1px solid var(--border-subtle);
    display: block;
}

/* Header */
.app-header {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: 1rem;
    padding-bottom: 1.25rem;
    margin-bottom: 1.75rem;
    border-bottom: 1px solid var(--border-subtle);
}

.app-title {
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--text-primary);
    margin: 0;
    line-height: 1.2;
}

.app-subtitle {
    font-size: 0.92rem;
    color: var(--text-secondary);
    margin: 0.35rem 0 0 0;
}

.meta-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: var(--text-secondary);
    background: var(--bg-elevated);
    border: 1px solid var(--border-subtle);
    padding: 0.35rem 0.75rem;
    border-radius: 999px;
}

/* Cards */
.ui-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 1.25rem;
    margin-bottom: 1rem;
}

.section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    margin-bottom: 0.75rem;
}

/* Hero Prediction Card */
.pred-hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.5rem;
    background: linear-gradient(145deg, #141418 0%, #0e0e11 100%);
    border: 1px solid var(--border-strong);
    border-radius: 14px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.25rem;
}

.pred-digit-box {
    width: 96px;
    height: 96px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: var(--bg-primary);
    border: 1px solid var(--border-strong);
    border-radius: 12px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 3.4rem;
    font-weight: 700;
    color: var(--text-primary);
    flex-shrink: 0;
}

.pred-details {
    flex: 1;
}

.pred-heading {
    font-size: 0.8rem;
    font-family: 'JetBrains Mono', monospace;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    margin-bottom: 0.25rem;
}

.pred-conf {
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    line-height: 1.15;
}

.pred-runner {
    font-size: 0.84rem;
    color: var(--text-secondary);
    margin-top: 0.45rem;
}

.conf-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    margin-top: 0.45rem;
}

.badge-high {
    background: rgba(34, 197, 94, 0.12);
    color: #4ade80;
    border: 1px solid rgba(34, 197, 94, 0.3);
}

.badge-mid {
    background: rgba(245, 158, 11, 0.12);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.3);
}

.badge-low {
    background: rgba(239, 68, 68, 0.12);
    color: #f87171;
    border: 1px solid rgba(239, 68, 68, 0.3);
}

/* Probability Bars */
.prob-row {
    display: grid;
    grid-template-columns: 28px 1fr 64px;
    align-items: center;
    gap: 0.75rem;
    padding: 0.32rem 0.5rem;
    border-radius: 6px;
    margin-bottom: 0.2rem;
}

.prob-row-top {
    background: rgba(250, 250, 250, 0.05);
}

.prob-digit {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--text-secondary);
    text-align: center;
}

.prob-row-top .prob-digit {
    color: var(--text-primary);
}

.prob-track {
    width: 100%;
    height: 8px;
    background: #1f1f23;
    border-radius: 999px;
    overflow: hidden;
}

.prob-fill {
    height: 100%;
    background: #52525b;
    border-radius: 999px;
    transition: width 0.3s ease;
}

.prob-row-top .prob-fill {
    background: #fafafa;
}

.prob-pct {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--text-muted);
    text-align: right;
}

.prob-row-top .prob-pct {
    color: var(--text-primary);
    font-weight: 600;
}

/* Stat Chips */
.chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.75rem;
}

.stat-chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    color: var(--text-secondary);
    background: var(--bg-elevated);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 0.28rem 0.55rem;
}

/* Empty State */
.empty-state {
    text-align: center;
    padding: 3.25rem 1.5rem;
    border: 1px dashed var(--border-strong);
    border-radius: 14px;
    background: var(--bg-surface);
    margin-top: 1rem;
}

.empty-state h3 {
    color: var(--text-primary);
    font-size: 1.05rem;
    font-weight: 600;
    margin: 0 0 0.4rem 0;
}

.empty-state p {
    color: var(--text-secondary);
    font-size: 0.88rem;
    margin: 0;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Model & Image Utilities
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading neural network...")
def load_digit_model(model_path: str) -> tf.keras.Model:
    return tf.keras.models.load_model(model_path, compile=False)


def get_sample_files() -> list[Path]:
    if not SAMPLES_DIR.exists() or not SAMPLES_DIR.is_dir():
        return []
    return sorted(
        p for p in SAMPLES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    )


def load_grayscale_image(source) -> tuple[Image.Image, tuple[int, int]]:
    """Open an image safely, fix EXIF rotation, and handle RGBA transparency."""
    raw = Image.open(source)
    raw = ImageOps.exif_transpose(raw)
    orig_size = raw.size

    if raw.mode in ("RGBA", "LA") or (
        raw.mode == "P" and "transparency" in raw.info
    ):
        rgba = raw.convert("RGBA")
        alpha = np.array(rgba.getchannel("A"))
        rgb_gray = np.array(rgba.convert("L"))
        opaque = rgb_gray[alpha > 20]
        bg_color = (
            (255, 255, 255)
            if (opaque.size > 0 and np.mean(opaque) < 128)
            else (0, 0, 0)
        )
        canvas = Image.new("RGB", rgba.size, bg_color)
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        gray = canvas.convert("L")
    else:
        gray = raw.convert("L")

    return gray, orig_size


def strip_outer_border(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Automatically remove solid frame borders along the outer 12% edges."""
    h, w = img.shape
    if h < 20 or w < 20:
        return img, False

    bright = img > 40
    max_y = max(2, int(h * 0.12))
    max_x = max(2, int(w * 0.12))

    row_ratio = bright.mean(axis=1)
    col_ratio = bright.mean(axis=0)

    top, bottom, left, right = 0, h, 0, w
    trimmed = False

    top_lines = np.where(row_ratio[:max_y] > 0.65)[0]
    if top_lines.size > 0:
        top = int(top_lines[-1]) + 2
        trimmed = True

    bottom_lines = np.where(row_ratio[h - max_y :] > 0.65)[0]
    if bottom_lines.size > 0:
        bottom = (h - max_y) + int(bottom_lines[0]) - 2
        trimmed = True

    left_lines = np.where(col_ratio[:max_x] > 0.65)[0]
    if left_lines.size > 0:
        left = int(left_lines[-1]) + 2
        trimmed = True

    right_lines = np.where(col_ratio[w - max_x :] > 0.65)[0]
    if right_lines.size > 0:
        right = (w - max_x) + int(right_lines[0]) - 2
        trimmed = True

    if trimmed and (bottom - top) >= 10 and (right - left) >= 10:
        return img[top:bottom, left:right], True
    return img, False


def preprocess_digit(
    gray_image: Image.Image,
    color_mode: str,
    smart_center: bool,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Convert grayscale PIL image into normalized (1, 28, 28) float32 tensor."""
    img = np.array(gray_image, dtype=np.uint8)

    # 1. Polarity handling (MNIST expects white digit on black background)
    median_val = float(np.median(img))
    is_light_bg = median_val > 127.0
    if color_mode == "Dark digit on light background" or (
        color_mode == "Auto-detect" and is_light_bg
    ):
        img = 255 - img
        inverted = True
    else:
        inverted = False

    # 2. Automatically strip boxed frame borders if present
    img, border_trimmed = strip_outer_border(img)

    # 3. Resize to 28x28 (MNIST-style 20x20 centered fit or direct resize)
    if smart_center:
        _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        coords = cv2.findNonZero(thresh)

        if coords is not None:
            x, y, bw, bh = cv2.boundingRect(coords)
            pad = max(2, int(max(bw, bh) * 0.08))
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(img.shape[1], x + bw + pad)
            y2 = min(img.shape[0], y + bh + pad)
            cropped = img[y1:y2, x1:x2]

            bg_floor = float(np.percentile(img, 40))
            cleaned = np.clip(cropped.astype(np.float32) - bg_floor, 0.0, 255.0)
            max_val = float(cleaned.max())
            if max_val > 0.0:
                cleaned = (cleaned / max_val * 255.0).astype(np.uint8)
            else:
                cleaned = cleaned.astype(np.uint8)

            ch, cw = cleaned.shape
            scale = 20.0 / max(ch, cw)
            new_w = min(20, max(1, int(round(cw * scale))))
            new_h = min(20, max(1, int(round(ch * scale))))
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            resized_digit = cv2.resize(cleaned, (new_w, new_h), interpolation=interp)

            canvas = np.zeros((28, 28), dtype=np.uint8)
            y_off = (28 - new_h) // 2
            x_off = (28 - new_w) // 2
            canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized_digit

            # Align to center of mass (matches MNIST dataset preprocessing)
            moments = cv2.moments(canvas)
            if moments["m00"] > 0:
                cx = moments["m10"] / moments["m00"]
                cy = moments["m01"] / moments["m00"]
                shift_x = round(14.0 - cx)
                shift_y = round(14.0 - cy)
                matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
                img_28 = cv2.warpAffine(canvas, matrix, (28, 28), borderValue=0)
            else:
                img_28 = canvas
        else:
            interp = cv2.INTER_AREA if min(img.shape) > 28 else cv2.INTER_CUBIC
            img_28 = cv2.resize(img, (28, 28), interpolation=interp)
    else:
        interp = cv2.INTER_AREA if min(img.shape) > 28 else cv2.INTER_CUBIC
        img_28 = cv2.resize(img, (28, 28), interpolation=interp)

    # 4. Normalize to [0, 1] float32 and reshape for Sequential ANN
    normalized = img_28.astype(np.float32) / 255.0
    tensor = normalized.reshape(1, 28, 28)

    meta = {
        "inverted": inverted,
        "detected_bg": "Light" if is_light_bg else "Dark",
        "border_trimmed": border_trimmed,
        "active_pct": float(np.mean(normalized > 0.15) * 100.0),
        "max_intensity": float(normalized.max()),
        "mean_intensity": float(normalized.mean()),
    }
    return img_28, tensor, meta


def render_probability_bars(probs: np.ndarray, top_digit: int) -> str:
    rows = []
    for digit, prob in enumerate(probs):
        pct = float(prob) * 100.0
        row_cls = "prob-row prob-row-top" if digit == top_digit else "prob-row"
        rows.append(
            f'<div class="{row_cls}">'
            f'<div class="prob-digit">{digit}</div>'
            f'<div class="prob-track"><div class="prob-fill" style="width: {pct:.2f}%;"></div></div>'
            f'<div class="prob-pct">{pct:.1f}%</div>'
            f"</div>"
        )
    return "".join(rows)


# ---------------------------------------------------------------------------
# Load Model Safely
# ---------------------------------------------------------------------------
if not MODEL_PATH.exists():
    st.error(
        f"Model file not found at `{MODEL_PATH}`. "
        "Place `ann_model.keras` in the same directory as `main.py` and reload."
    )
    st.stop()

try:
    model = load_digit_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Failed to load `ann_model.keras`: {exc}")
    st.stop()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="app-header">
  <div>
    <h1 class="app-title">Handwritten Digit Recognition</h1>
    <p class="app-subtitle">Real-time 0–9 classification with live 28×28 preprocessing inspection.</p>
  </div>
  <div class="meta-pill">Keras 3 ANN · 109,386 Params · 28×28</div>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="section-label">Preprocessing</div>', unsafe_allow_html=True)

    color_mode = st.selectbox(
        "Background polarity",
        options=[
            "Auto-detect",
            "White digit on dark background",
            "Dark digit on light background",
        ],
        index=0,
        help="MNIST models expect white digits on a dark background. Auto-detect flips light-background images automatically.",
    )

    smart_center = st.toggle(
        "Smart Center & Contrast",
        value=True,
        help="Removes noise, crops the digit, and aligns it inside a 20×20 MNIST center-of-mass frame.",
    )

    sample_files = get_sample_files()
    selected_sample = None
    if sample_files:
        st.divider()
        st.markdown('<div class="section-label">Quick Test Samples</div>', unsafe_allow_html=True)
        sample_choice = st.selectbox(
            "Load from samples/",
            options=["None (use uploader)"] + [p.name for p in sample_files],
            index=0,
        )
        if sample_choice != "None (use uploader)":
            selected_sample = SAMPLES_DIR / sample_choice

    st.divider()
    st.markdown('<div class="section-label">Model Spec</div>', unsafe_allow_html=True)
    st.markdown(
        """
<div style="font-family: 'JetBrains Mono', monospace; font-size: 0.76rem; color: #a1a1aa; line-height: 1.7;">
  <div>Input&nbsp;&nbsp;&nbsp;&nbsp;: 28 × 28 × 1</div>
  <div>Hidden 1 : Dense(128, ReLU)</div>
  <div>Hidden 2 : Dense(64, ReLU)</div>
  <div>Output&nbsp;&nbsp;&nbsp;: Dense(10, Softmax)</div>
</div>
""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Input Selection
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload a handwritten digit image",
    type=["png", "jpg", "jpeg"],
    help="Supports grayscale, RGB, and transparent PNG images.",
)

active_source = uploaded_file if uploaded_file is not None else selected_sample
source_label = (
    uploaded_file.name
    if uploaded_file is not None
    else (f"samples/{selected_sample.name}" if selected_sample is not None else "")
)

if active_source is None:
    st.markdown(
        """
<div class="empty-state">
  <h3>Upload a digit image to begin</h3>
  <p>Drop a PNG or JPG above — works with both white-on-black MNIST images and dark ink on white paper.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    st.stop()


# ---------------------------------------------------------------------------
# Inference & Results
# ---------------------------------------------------------------------------
try:
    gray_image, orig_size = load_grayscale_image(active_source)
except Exception as exc:
    st.error(f"Could not read the uploaded image: {exc}")
    st.stop()

img_28, input_tensor, meta = preprocess_digit(
    gray_image=gray_image,
    color_mode=color_mode,
    smart_center=smart_center,
)

raw_prediction = model.predict(input_tensor, verbose=0)
probs = np.clip(np.asarray(raw_prediction[0], dtype=np.float32), 0.0, 1.0)
sorted_indices = np.argsort(probs)[::-1]
pred_digit = int(sorted_indices[0])
pred_conf = float(probs[pred_digit]) * 100.0
runner_digit = int(sorted_indices[1])
runner_conf = float(probs[runner_digit]) * 100.0

if pred_conf >= 85.0:
    badge_cls, badge_text = "badge-high", "High Confidence"
elif pred_conf >= 55.0:
    badge_cls, badge_text = "badge-mid", "Moderate Confidence"
else:
    badge_cls, badge_text = "badge-low", "Low Confidence"

# Two-column interactive dashboard
left_col, right_col = st.columns([1.05, 1.15], gap="large")

with left_col:
    st.markdown('<div class="section-label">Pipeline Inspector</div>', unsafe_allow_html=True)
    img_col_1, img_col_2 = st.columns(2, gap="medium")

    with img_col_1:
        st.image(gray_image, caption="Original (Grayscale)")

    with img_col_2:
        pixel_preview = Image.fromarray(img_28).resize(
            (224, 224), resample=Image.Resampling.NEAREST
        )
        st.image(pixel_preview, caption="Model Input (28×28)")

    polarity_label = "Inverted" if meta["inverted"] else "Original"
    border_chip = (
        '<span class="stat-chip">Border: Auto-stripped</span>'
        if meta["border_trimmed"]
        else ""
    )
    st.markdown(
        f"""
<div class="chip-row">
  <span class="stat-chip">File: {source_label}</span>
  <span class="stat-chip">Source: {orig_size[0]}×{orig_size[1]}</span>
  <span class="stat-chip">Polarity: {polarity_label} ({meta["detected_bg"]} BG)</span>
  <span class="stat-chip">Stroke Area: {meta["active_pct"]:.1f}%</span>
  {border_chip}
</div>
""",
        unsafe_allow_html=True,
    )

    if meta["max_intensity"] < 0.05:
        st.warning(
            "The processed 28×28 input appears blank. Try switching the **Background polarity** in the sidebar."
        )
    elif meta["mean_intensity"] > 0.72:
        st.warning(
            "Most of the 28×28 input is bright white. Try switching **Background polarity** in the sidebar."
        )

with right_col:
    st.markdown('<div class="section-label">Classification Result</div>', unsafe_allow_html=True)

    st.markdown(
        f"""
<div class="pred-hero">
  <div class="pred-digit-box">{pred_digit}</div>
  <div class="pred-details">
    <div class="pred-heading">Predicted Digit</div>
    <div class="pred-conf">{pred_conf:.2f}%</div>
    <div class="conf-badge {badge_cls}">{badge_text}</div>
    <div class="pred-runner">Runner-up: <strong>{runner_digit}</strong> ({runner_conf:.2f}%)</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-label">Class Probabilities (0–9)</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="ui-card">{render_probability_bars(probs, pred_digit)}</div>',
        unsafe_allow_html=True,
    )
