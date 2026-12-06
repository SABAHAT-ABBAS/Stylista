# Model & Dependency Licensing Audit (`fashn-vton-1.5` Pipeline)

Verified directly from official Hugging Face model card metadata and upstream GitHub `LICENSE` files on 2026-12-06. **Do NOT assume the entire pipeline is Apache-2.0 for commercial deployment.**

| Component | Repository / Model ID | Verified Licence | Commercial Use? |
|---|---|---|---|
| **FASHN VTON v1.5 Code & Model Weights** | `fashn-ai/fashn-vton-1.5` (GitHub & Hugging Face) | **Apache License 2.0** | **Yes** (with Apache-2.0 notice/attribution) |
| **DWPose Weights & Integration** | `fashn-ai/DWPose` / `IDEA-Research/DWPose` | **Apache License 2.0** | **Yes** |
| **YOLOX Detector** | `Megvii-BaseDetection/YOLOX` | **Apache License 2.0** | **Yes** |
| **FASHN Human Parser (SegFormer-B4)** | `fashn-ai/fashn-human-parser` (based on `nvidia/mit-b4`) | **NVIDIA Source Code License for SegFormer** (`license: other`, `nvidia-segformer`) | **NO — Non-commercial research & evaluation ONLY** |

## Critical Commercial-Use Restriction

`fashn-ai/fashn-human-parser` is a required preprocessing dependency of `fashn_vton.TryOnPipeline` and inherits the **NVIDIA Source Code License for SegFormer** (`https://github.com/NVlabs/SegFormer/blob/master/LICENSE`).

Section 3.3 of that licence explicitly states:

> *"3.3 Use Limitation. The Work and any derivative works thereof only may be used or intended for use non-commercially. Notwithstanding the foregoing, NVIDIA and its affiliates may use the Work and any derivative works commercially. As used herein, 'non-commercially' means for research or evaluation purposes only."*

## What This Means for Stylista

1. **Academic, Prototype & Research Evaluation**: Permitted under the NVIDIA SegFormer licence + Apache-2.0 terms (retain all upstream licence notices).
2. **Commercial Production Launch**: **Blocked as-is** by `fashn-ai/fashn-human-parser`. Before any commercial release of Stylista's Mannequin VTON worker, you must either:
   - Replace `fashn-human-parser` inside `TryOnPipeline` with a commercially licensed 18-class human parser (e.g., Apache-2.0 / MIT-licensed weights trained on commercially cleared data), **or**
   - Obtain a commercial licence from NVIDIA covering SegFormer.
