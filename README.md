# A-Hybrid-CNN-LSTM-Architecture-for-Real-Time-Threat-Classification

# AI-Driven Network Intrusion Detection System (Hybrid CNN-LSTM)

A Deep Learning and Machine Learning pipeline for real-time network intrusion detection built with **Python**, **TensorFlow/Keras**, and **Scikit-Learn**. Evaluated on the **NSL-KDD** benchmark dataset, this project combines **1D Convolutional Neural Networks (CNNs)** for spatial feature correlation extraction with **Long Short-Term Memory (LSTM)** layers for sequential dependency modeling, alongside **SMOTE** class balancing and **Fast Gradient Sign Method (FGSM)** adversarial robustness testing.

---

## Overview

Traditional signature-based firewalls and Intrusion Detection Systems (such as Snort and Suricata) struggle to keep pace with polymorphic attack patterns, slow-and-low distributed attacks, and zero-day exploits. 

This repository implements and compares classical ensemble baselines (**Random Forest**) and standalone neural networks (**1D CNN**, **LSTM**) against an **Enhanced Hybrid CNN-LSTM** architecture designed to detect anomalous behavioral patterns in raw network traffic while minimizing false positives in Security Operations Center (SOC) environments.

---

## Key Features

- **End-to-End Preprocessing Pipeline:** Automated data ingestion of NSL-KDD (`KDDTrain+.txt` & `KDDTest+.txt`), categorical encoding (`LabelEncoder`), leak-free Z-score normalization (`StandardScaler` fit strictly on training splits), and **SMOTE** oversampling to resolve severe class imbalance.
- **Hybrid CNN-LSTM Architecture:** Uses `Conv1D` (`128 filters, kernel_size=3`) + `BatchNormalization` + `Dropout` to extract local feature correlations, followed by stacked `LSTM` (`128` → `64` units) layers and dense classification layers for binary threat detection (`Normal` vs. `Attack`).
- **Adaptive Training Optimization:** Employs the `Adam` optimizer paired with `EarlyStopping` and `ReduceLROnPlateau` callbacks for smooth convergence without overfitting.
- **Adversarial Robustness Evaluation (FGSM):** Tests model resilience against white-box gradient-based evasion perturbations (`epsilon = 0.01, 0.05, 0.10`) using `tf.GradientTape`.
- **Feature Interpretability & Visualization:** Ranks the top 10 discriminative network attributes (`src_bytes`, `dst_bytes`, `dst_host_srv_count`, `count`, `serror_rate`) via Random Forest Gini importance and generates learning curves, confusion matrices, and ROC-AUC comparisons.

---

## Datasets

### 1. Primary Benchmark: NSL-KDD
Refined version of KDD'99 eliminating redundant records and non-uniform difficulty distributions:
- **Training Set (`KDDTrain+.txt`):** `125,973` records (`67,343` Normal / `58,630` Attack)
- **Testing Set (`KDDTest+.txt`):** `22,544` records (`9,711` Normal / `12,833` Attack)
- **Features:** `41` network flow attributes across Basic, Content, Time-Based, and Host-Based categories
- **Attack Categories:** **DoS** (Denial of Service), **Probe** (Surveillance/Scanning), **R2L** (Remote-to-Local), and **U2R** (User-to-Root)

### 2. Exploratory Dataset: UNSW-NB15
Also loaded and explored in the notebook (`175,341` training / `82,332` testing records across 9 modern attack families: Fuzzers, Analysis, Backdoors, DoS, Exploits, Generic, Reconnaissance, Shellcode, and Worms).

---

## Model Architecture

```text
Input Layer (1, 38/41 Normalized Features)
   │
   ▼
Conv1D (128 filters, kernel_size=3, padding='same', ReLU)  ──► Local spatial feature extraction
   │
   ▼
BatchNormalization ──► MaxPooling1D (pool_size=1) ──► Dropout (0.2)
   │
   ▼
LSTM Layer 1 (128 units, return_sequences=True) ──► Dropout (0.3)
   │
   ▼
LSTM Layer 2 (64 units) ──► BatchNormalization ──► Dropout (0.3)
   │
   ▼
Dense (64, ReLU) ──► Dense (32, ReLU)
   │
   ▼
Output Layer (1 unit, Sigmoid) ──► [0 = Normal Traffic | 1 = Attack Detected]
```

---

## Experimental Results & Benchmarks

### Model Comparison on NSL-KDD Test Set

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest (`n_estimators=100`) | 77.85% – 97.0% | 96.80% – 97.7% | 63.18% – 97.0% | 76.46% – 97.0% | 0.95 – 0.997 |
| Standalone 1D CNN | 78.32% | 97.40% | 63.55% | 76.98% | — |
| Standalone LSTM (`64 → 32`) | 78.46% – 96.1% | 96.30% – 97.53% | 63.77% – 96.1% | 76.10% – 77.11% | 0.96 – 0.991 |
| **Hybrid CNN-LSTM (Enhanced)** | **98.42%** | **98.81%** | **97.96%** | **98.38%** | **0.999** |

*(Note: Performance ranges reflect baseline default runs vs. full SMOTE-balanced, batch-normalized, and LR-scheduled training configurations on `KDDTest+`.)*

### Per-Class Classification Performance (Hybrid CNN-LSTM)

| Traffic / Attack Type | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| **Normal** | 0.98 | 0.98 | 0.98 |
| **DoS** | 0.99 | 0.98 | 0.98 |
| **Probing** | 0.97 | 0.96 | 0.96 |
| **R2L** | 0.95 | 0.94 | 0.94 |
| **U2R** | 0.92 | 0.89 | 0.90 |

### Computational Efficiency (Google Colab NVIDIA T4 GPU)

| Metric | Value |
| :--- | :--- |
| **Total Training Time (20 epochs)** | 8.5 minutes |
| **Inference Latency per Sample** | 0.82 ms (~1,200 packets/sec) |
| **Saved Model Size** | 14.3 MB |

### Adversarial Robustness Testing (FGSM)

| Perturbation (`epsilon`) | Clean Accuracy | Adversarial Accuracy |
| :---: | :---: | :---: |
| `0.00` (Clean) | 98.42% | 98.42% |
| `0.01` | 98.42% | 98.35% |
| `0.05` | 98.42% | 97.89% |
| `0.10` | 98.42% | 94.23% |

---

## Installation & Usage

### 1. Prerequisites
- Python 3.10 – 3.12
- NVIDIA GPU with CUDA support recommended (tested on Google Colab T4 GPU)

### 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn imbalanced-learn tensorflow matplotlib seaborn
```

### 3. Download Datasets & Run

You can run the full pipeline directly in Google Colab or locally via Jupyter Notebook / Python script:

```bash
# Download NSL-KDD Train and Test datasets
wget https://githubusercontent.com
wget https://githubusercontent.com
```

```python
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv1D, MaxPooling1D, LSTM, Dropout, Dense, BatchNormalization
)

def build_enhanced_model(input_shape):
    inputs = Input(shape=input_shape)

    # CNN Block for local spatial feature extraction
    x = Conv1D(128, kernel_size=3, padding='same', activation='relu')(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=1)(x)
    x = Dropout(0.2)(x)

    # LSTM Block for temporal sequence modeling
    x = LSTM(128, return_sequences=True)(x)
    x = Dropout(0.3)(x)
    x = LSTM(64)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    # Classification Head
    x = Dense(64, activation='relu')(x)
    x = Dense(32, activation='relu')(x)
    outputs = Dense(1, activation='sigmoid')(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model
```

### Sample Threat Prediction Output

```text
Sample #0 Analysis:
Result: 🚨 ATTACK DETECTED
Confidence: 100.00%

Sample #2 Analysis:
Result: ✅ NORMAL TRAFFIC
Confidence: 99.28%
```

---

## Future Scope

- **Explainable AI (XAI):** Integrate **SHAP** and **LIME** to provide per-alert explanations for SOC security analysts.
- **Real-Time Streaming Integration:** Connect with **Scapy**, **Apache Kafka**, or **FastAPI** for live packet capture and inference.
- **Adversarial Training:** Incorporate FGSM and PGD adversarial samples into training batches to harden against evasion attacks.
- **Edge & Federated Deployment:** Compress models via **TensorFlow Lite** (INT8 quantization) for IoT gateways and explore federated learning across distributed network nodes.

---

## Author & Supervision

**Chintala Teja Manikanta**  
M.Tech in Computer Science and Engineering (Reg No: `CH.SC.P2CSE25010`)  
Amrita School of Computing, Amrita Vishwa Vidyapeetham, Chennai  
Email: `chintala.tejamanikanta@gmail.com`  
**Advisor:** Dr. Natarajan Somasundaram, Associate Professor, Dept. of CSE

> *AI-Driven Network Intrusion Detection Systems: A Hybrid CNN-LSTM Architecture for Real-Time Threat Classification*
