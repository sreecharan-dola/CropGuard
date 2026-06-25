# CropGuard 🌿
### AI-Powered Crop Disease Detection & Treatment Assistant

> *Detect early. Treat right. Save the harvest.*

---

## Demo

![Disease Detection](screenshots/disease.png)
![Healthy Crop](screenshots/health.png)

---

## The Problem

India loses over ₹50,000 crore annually to crop diseases.

Farmers in rural areas have no access to agronomists. By the time a disease is identified, 30–60% of the harvest is already lost. A farmer with a phone camera should be able to know exactly what is wrong with their crop and what to do about it — in seconds.

CropGuard solves this.

---

## What It Does

```
Upload leaf image
        ↓
Custom CNN detects disease
        ↓
Knowledge base lookup
        ↓
Complete treatment plan — pesticide, dosage,
frequency, organic alternative, recovery outlook
```

The key difference from standard plant disease projects — CropGuard does not stop at detection. It tells the farmer **what to do, how urgently, and what to expect**.

---

## Model Architecture

Built from scratch in PyTorch. No pretrained models used.

```
Input (224 × 224 × 3)
        ↓
Conv2d (3→20, stride=2) + BatchNorm
        ↓
ResBlock (20 channels) — skip connection
        ↓
MaxPool (stride=2)
        ↓
Conv2d (20→40, stride=2)
        ↓
ResBlock (40 channels) — skip connection
        ↓
MaxPool (stride=2)
        ↓
Conv2d (40→80, stride=2) + BatchNorm
        ↓
ResBlock (80 channels) — skip connection
        ↓
Flatten → Linear (3920 → nlabels×100) → Linear (→ nlabels)
        ↓
Disease Prediction
```

**Residual Block:**
```python
def forward(self, x):
    x_ = x.clone()
    x = self.conv1(x)
    x = self.relu(x)
    x = self.conv2(x)
    x = x + x_      # skip connection — preserves gradient flow
    return x
```

Residual connections — the same insight behind ResNet (He et al., 2015) — prevent vanishing gradients and allow the network to learn identity mappings when needed. Each crop has its own trained model with crop-specific disease classes.

---

## Knowledge Base Layer

After CNN prediction, CropGuard queries a structured CSV knowledge base built from ICAR (Indian Council of Agricultural Research) verified data.

Each disease entry contains:

| Field | Example |
|---|---|
| Severity | High |
| Urgency | Act within 48 hours |
| Pesticide | Copper Oxychloride 50% WP |
| Dosage | 3g per litre water |
| Frequency | Every 10 days · 3 applications |
| Organic Alternative | Pseudomonas fluorescens 0.5% |
| Crop Loss if Untreated | 40% of expected yield |
| Recovery Probability | 72% with treatment |
| Recovery Time | 3–4 weeks |
| Prevention | Resistant varieties · crop rotation |

This layer is what separates CropGuard from a standard classification project. A farmer does not need to know the disease name. They need to know what to spray tonight.

---

## Supported Crops & Diseases

| Crop | Diseases |
|---|---|
| 🌽 Corn | Blight · Common Rust · Gray Leaf Spot · Healthy |
| 🌿 Cotton | Bacterial Blight · Curl Virus · Fusarium Wilt · Healthy |
| 🥔 Potato | Early Blight · Late Blight · Healthy |
| 🌾 Rice | Bacterial Leaf Blight · Brown Spot · False Smut · Leaf Blast · Sheath Blight · Tungro · Healthy |
| 🪴 Sugarcane | Brown Rust · Mite Infestation · Red Spot · Woolly Aphid · Yellow Leaf · Healthy |
| 🍅 Tomato | Bacterial Spot · Early Blight · Late Blight · Leaf Mold · Mosaic Virus · Septoria Leaf Spot · Spider Mites · Target Spot · Yellow Leaf Curl Virus · Healthy |
| 🌾 Wheat | Brown Rust · Loose Smut · Septoria · Yellow Rust · Healthy |

---

## Project Structure

```
CropGuard/
├── app.py                  # Streamlit UI
├── engine.py               # CNN architecture + training pipeline
├── Disease_Cure.csv        # ICAR-verified knowledge base
├── order.txt               # Crop-disease index reference
├── models/
│   ├── corn_model.pt
│   ├── cotton_model.pt
│   ├── potato_model.pt
│   ├── rice_model.pt
│   ├── sugarcane_model.pt
│   ├── tomato_model.pt
│   └── wheat_model.pt
├── label_map/              # Disease index mappings per crop
├── testing/                # Sample leaf images for demo
└── screenshots/
    ├── disease.png
    └── healthy.png
```

---

## Run Locally

```bash
git clone https://github.com/sreecharan-dola/CropGuard.git
cd CropGuard
pip install streamlit torch numpy pandas
streamlit run app.py
```

---

## Tech Stack

| Component | Tool |
|---|---|
| Deep Learning | PyTorch |
| Architecture | Custom CNN + ResBlocks |
| UI | Streamlit |
| Knowledge Base | CSV + Pandas |
| Numerical | NumPy |

---

## How It Is Different

Most plant disease projects:
```
Image → Pretrained model (MobileNet/ResNet) → Disease name → done
```

CropGuard:
```
Image → Custom CNN built from scratch → Disease name
      → Knowledge base lookup
      → Pesticide · Dosage · Urgency · Recovery outlook
```

Two deliberate choices — building the CNN from scratch to understand the architecture deeply, and adding the knowledge base layer to make the output actionable for farmers.

---
## 🚀 Live Demo

🔗 **Live App:** https://cropguard1.streamlit.app/

---

## Author

**Dola Sreecharan** — Self-taught Machine Learning Engineer

Built this project to understand backpropagation from first principles, not just use it.

- 🐙 GitHub: [sreecharan-dola](https://github.com/sreecharan-dola)
- 💼 LinkedIn: [Dola Sreecharan](https://linkedin.com/in/sreecharan-dola)
- 📧 sreecharan.dola@gmail.com

