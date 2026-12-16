# Digit Recognition

![Python](https://img.shields.io/badge/Python-3.10+-0d1117?style=flat&logo=python&logoColor=e6edf3)
![TensorFlow](https://img.shields.io/badge/TensorFlow_/_Keras_3-0d1117?style=flat&logo=tensorflow&logoColor=e6edf3)
![Streamlit](https://img.shields.io/badge/Streamlit-0d1117?style=flat&logo=streamlit&logoColor=e6edf3)
![OpenCV](https://img.shields.io/badge/OpenCV-0d1117?style=flat&logo=opencv&logoColor=e6edf3)

An interactive Streamlit web application for classifying handwritten digits (`0–9`) using a pre-trained TensorFlow/Keras Artificial Neural Network, with automatic background polarity detection and a live `28×28` preprocessing inspector.

```text
Upload / Sample ─▶ EXIF & Alpha Fix ─▶ Polarity & Framing ─▶ Resize (28×28) ─▶ ANN (784 → 128 → 64 → 10) ─▶ Probabilities (0–9)
```

---

## Features

- **Automatic Polarity Detection** — Works out of the box with both white-on-black MNIST crops and dark ink on white paper, with a sidebar override when needed.
- **Live `28×28` Pipeline Inspector** — Displays the original grayscale upload side by side with the exact nearest-neighbor `28×28` tensor fed into the model, plus an expandable normalized pixel matrix.
- **Confidence & Probability Breakdown** — Renders the top predicted digit, confidence badge, runner-up class, and a full `0–9` softmax probability distribution.
- **MNIST Framing Controls** — Includes an optional **Smart Center & Contrast** mode (bounding-box crop + center-of-mass `20×20` alignment) and an **Outer Border Trim** slider for boxed screenshots or phone photos.
- **Cached Inference & Built-in Samples** — Caches `ann_model.keras` (`109,386` parameters) across reruns with `@st.cache_resource` and lets you load test digits directly from `samples/`.

## Sample Inputs

Load these directly from the sidebar's **Quick Test Samples** selector or upload your own `.png` / `.jpg` / `.jpeg` images:

| `digit_7_a.png` | `digit_7_b.png` | `digit_9_a.png` | `digit_9_b.png` |
| :---: | :---: | :---: | :---: |
| <img src="samples/digit_7_a.png" width="72" alt="Sample 7" /> | <img src="samples/digit_7_b.png" width="72" alt="Sample 7" /> | <img src="samples/digit_9_a.png" width="72" alt="Sample 9" /> | <img src="samples/digit_9_b.png" width="72" alt="Sample 9" /> |

## Run Locally

```bash
git clone [https://github.com/riteshh-01/Handwritten-Digit-Recognition.git](https://github.com/riteshh-01/Handwritten-Digit-Recognition.git)
cd Handwritten-Digit-Recognition
pip install -r requirements.txt
streamlit run main.py
```

---

## Technical Details

<details>
<summary><strong>Model Architecture & Training Config</strong></summary>
<br />

| Layer | Type | Output Shape | Activation | Params |
| :--- | :--- | :--- | :--- | ---: |
| Input | `InputLayer` | `(None, 28, 28)` | — | `0` |
| Flatten | `Flatten` | `(None, 784)` | — | `0` |
| Hidden 1 | `Dense` | `(None, 128)` | `relu` | `100,480` |
| Hidden 2 | `Dense` | `(None, 64)` | `relu` | `8,256` |
| Output | `Dense` | `(None, 10)` | `softmax` | `650` |

- **Total Parameters:** `109,386`
- **Optimizer:** Adam (`learning_rate=0.001`)
- **Loss:** `sparse_categorical_crossentropy`
- **Metric:** `accuracy`

</details>

<details>
<summary><strong>Preprocessing Controls</strong></summary>
<br />

- **Background Polarity:** Defaults to `Auto-detect` using median pixel intensity to flip light backgrounds to MNIST's white-on-black format automatically.
- **Smart Center & Contrast:** Uses Otsu thresholding to isolate the digit, suppresses background noise, and centers the stroke inside a `20×20` box by center of mass. Recommended for hand-drawn photos or off-center scans.
- **Trim Outer Border (%):** Strips `0–20%` from the image edges before resizing to prevent dark frames or borders from distorting predictions.
- **Safe Image Loading:** Corrects mobile EXIF orientation and composites transparent PNGs onto a contrasting background before grayscale conversion.

</details>

<details>
<summary><strong>Project Structure</strong></summary>
<br />

```text
Handwritten-Digit-Recognition/
├── main.py              # Interactive Streamlit UI, preprocessing & inference pipeline
├── ann_model.keras      # Pre-trained Keras 3 Sequential ANN model
├── requirements.txt     # Dependencies (streamlit, tensorflow, numpy, pillow, opencv)
├── samples/             # Ready-to-test digit images loaded in the sidebar
├── .gitignore
└── README.md
```

</details>
