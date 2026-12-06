# Stylista Mannequin VTON — Stage 3 Report: Lower-Body Integration & Accessory Testing

- **Model**: `fashn-ai/fashn-vton-1.5` (Apache-2.0), explicit `torch.float16`, 30 inference steps, `guidance_scale=1.5`, `seed=42`
- **Hardware**: Kaggle NVIDIA Tesla T4 (`14,911.7 MB` VRAM, compute capability `[7, 5]`, PyTorch `2.11.0+cu130`)
- **Kaggle Kernel**: `rohanmunir16/stylista-vton-stage-3-lowerbody-accessories` (version 1, `KernelWorkerStatus.COMPLETE`, zero runtime errors or warnings)
- **Model Weights / Repo Isolation**: Stored strictly in `/tmp/fashn-vton-1.5` and `/tmp/fashn_weights` on Kaggle; zero weights exported or downloaded locally.

---

## 1. Execution Summary & Runtime Metrics

| Phase / Pass | Track | Category | Actual Dtype | Steps | Total Time (s) | Sampling (s) | Peak VRAM (Reserved / Alloc) | Status | Output File |
|---|---|---|---|---:|---:|---:|---|---|---|
| Install & Weight Download (`/tmp`) | Setup | — | — | — | `74.26` | — | — | Success | — |
| Pipeline Load (`torch.float16`) | Setup | — | `torch.float16` | — | `12.79` | — | `3996.0 / 3727.8 MB` | Success | — |
| **`R1`** *(Reused Stage 1 `02b`)* | Genuine VTON | `tops` | `torch.float16` | 30 | `0.00` *(reused)* | — | — | Reused | `01_reused_vton_shirt_only.png` |
| **`R2`** *(Reused Stage 1 `04c`\*)* | Genuine VTON | `bottoms` | `torch.float16` | 30 | `0.00` *(reused)* | — | — | Reused | `02_reused_vton_shirt_then_trousers.png` |
| **`P1`**: `R1 → Denim Jacket (3076)` | Genuine VTON | `tops` | `torch.float16` | 30 | `71.12` | `64.57` | `3686.0 / 3026.9 MB` | Success | `03a_vton_shirt_then_jacket.png` |
| **`P2`**: `P1 → Blue Jeans (3041)` | Genuine VTON | `bottoms` | `torch.float16` | 30 | `68.62` | `68.32` | `3686.0 / 3026.9 MB` | Success | `03b_vton_shirt_jacket_then_trousers.png` |
| **`P3`**: `R2 → Denim Jacket (3076)` | Genuine VTON | `tops` | `torch.float16` | 30 | `68.01` | `67.72` | `3686.0 / 3026.9 MB` | Success | `03c_vton_shirt_trousers_then_jacket.png` |
| **`P4`**: `P2 → Maroon Scarf (3065)` | Genuine VTON Probe | `tops` | `torch.float16` | 30 | `67.96` | `67.64` | `3686.0 / 3026.9 MB` | Success\*\* | `04a_vton_probe_scarf_on_outfit.png` |
| **`P5`**: `R2 → Sneakers (3066)` | Genuine VTON Probe | `bottoms` | `torch.float16` | 30 | `68.06` | `67.75` | `3686.0 / 3026.9 MB` | Success\*\* | `05a_vton_probe_shoes_on_trousers.png` |
| **`P6`**: `P4 → Sneakers (3066)` | Genuine VTON Only | `bottoms` | `torch.float16` | 30 | `68.00` | `67.69` | `3686.0 / 3026.9 MB` | Success\*\* | `06a_vton_only_combined_5items.png` |
| **`C1a`, `C1b`, `C2`, `C3a`, `C3b`** | Coordinate / Hybrid | CPU/OpenCV | — | — | `< 3.0` total | — | — | Executed | `04b`, `04c`, `05b`, `06b`, `06c` |

- **Unique VTON Passes Executed**: Exactly **6** (`P1`–`P6`), total inference time **`411.77 s` (~6.86 min)**, total active runtime **~8.5 min**.
- **Runtime Errors / Warnings**: **0** Python errors, **0** warnings (`metrics["errors"] = []`).
- **\*R2 Basewear Transparency Note**: `R2` (`04c_combined_tops_then_bottoms.png`) was generated in Stage 1 on the pixel-exact leggings-basewear variant of the same fixed female mannequin (identical body, pose, proportions, head, hands, bare feet, and background; leggings completely covered by the full-length blue jeans).
- **\*\*Visual Outcome Note**: `status: "success"` indicates the pass ran without runtime exceptions; visually, `P4`, `P5`, and `P6` **failed** to render scarf/shoe accessories via VTON (detailed honestly below).

---

## 2. Honest Visual Assessment by Test

### Test 1 — Lower-Body Integration (`07a_grid_test1_lower_body.png`)
- **Trouser Quality (`R2`, `P2`, `P3`) — STRONG PASS**:
  - Full-length blue wide-leg jeans (`Item 3041`) fit cleanly to ankle length across all three outputs:
    - `R2 (Shirt → Trousers)`: `94.1%` hip-to-ankle coverage (`29,756` trouser px), both barefoot feet 100% visible (`2,548` px below hem).
    - `P2 (Shirt → Jacket → Trousers)`: `99.6%` hip-to-ankle coverage (`29,993` trouser px), straight leg proportions, both bare feet 100% visible (`2,475` px below hem), background L1 diff `1.07`.
    - `P3 (Shirt → Trousers → Jacket)`: `93.4%` hip-to-ankle coverage (`29,801` trouser px), both bare feet 100% visible (`2,336` px below hem), background L1 diff `1.13`.
  - Fixed mannequin body shape, pose, hands, head, and studio background are preserved consistently across all passes (18/18 DWPose keypoints detected on every output).
- **Order Comparison (`P2` vs `P3`) — IMPORTANT FINDING**:
  - **`P3` (`Shirt → Trousers → Jacket`) outperformed `P2` (`Shirt → Jacket → Trousers`) on the torso**:
    - In **`P1` (`Shirt → Jacket`)** and **`P2` (`Shirt → Jacket → Trousers`)**, applying the open denim jacket over the pale pink shirt caused FASHN VTON to replace the upper pink chest with a **hallucinated white crop top + exposed mannequin midriff**, leaving only the bottom pink shirt tail sticking out below the jacket (resembling a pink peplum/mini-skirt).
    - In **`P3` (`Shirt → Trousers → Jacket`)**, the inner pale pink/off-white shirt remained continuous down the torso with **no exposed bare midriff**, while preserving the blue jeans virtually untouched (`29,801` vs `29,756` px).
  - **Remaining Upper-Body Defects in BOTH `P2` and `P3`**:
    - The pink shirt's pointed **collar and front buttons were erased** during the `category="tops"` denim jacket pass.
    - A faint horizontal neck seam line appeared at the throat, and a tiny sliver of grey basewear peeks on the far left hip beneath the curved pink shirt hem.

### Test 2 — Scarf / Muffler (`07b_grid_test2_scarf.png`)
- **Genuine VTON Probe (`P4`, `04a_vton_probe_scarf_on_outfit.png`) — FAIL**:
  - Passing the maroon fringed scarf (`Item 3065`) with `category="tops"` **completely overwrote the blue denim jacket** and hallucinated a **long-sleeved maroon fringed cardigan/jacket** over the white crop top and pink shirt tail, while encroaching slightly onto the lower neck (`head_l1_diff_vs_mannequin = 16.93`).
  - The blue trousers survived untouched (`29,795` px), proving `category="tops"` is destructive for upper-body accessories. **FASHN VTON 1.5 cannot natively apply scarves.**
- **Explicit Coordinate Placement (`C1a` on `P2`, `C1b` on `P3`) — PARTIAL / STICKER-LIKE**:
  - **What worked**: Preserved the denim jacket, shirt, and trousers 100%; anchored cleanly to DWPose `neck` (`[286, 182]`) and `shoulder_span` (`112 px`); kept mannequin head/chin cleanly in front.
  - **Honest defects**: Looks visibly **pasted-on** (hard dark edges, no cast shadow onto the denim jacket or shirt, mismatched contrast/lighting); a few tiny dark edge specks remain inside the neck loop; covers the jacket's upper lapels rather than draping 3D around the shirt collar (and the shirt collar was already lost in the jacket VTON pass).

### Test 3 — Shoes (`07c_grid_test3_shoes.png`)
- **Genuine VTON Probe (`P5`, `05a_vton_probe_shoes_on_trousers.png`) — COMPLETE FAIL (NO-OP)**:
  - Passing the burgundy sneakers (`Item 3066`) with `category="bottoms"` over `R2` produced **zero footwear** — the mannequin remained **100% barefoot** (`feet_pixels_total = 2,543` vs `2,548` in `R2`; `trouser_pixels = 29,756` identical). FASHN VTON 1.5 ignores shoe inputs entirely.
- **Explicit Coordinate Placement (`C2`, `05b_coord_shoes_on_R2.png`) — FAIL (CUTOUT & PERSPECTIVE DEFECTS)**:
  - **Automated splitting failure**: OpenCV GrabCut did **not** cleanly separate the overlapping rear sneaker from the front sneaker in `Item 3066` (visible clearly in `08c_debug_accessory_cutouts.png` / `07c_grid_test3_shoes.png`). Mirroring the cutout placed **two overlapping sneakers on each foot (4 shoes total)**.
  - **Perspective & grounding failure**: The 3/4 side-angle catalog shoes conflict visually with the straight-on front-facing mannequin legs/ankles, bare mannequin toes/heels still peek slightly around the soles, and there is no ground contact shadow.

### Test 4 — Combined 5-Item Outfit (`07d_grid_test4_combined_outfit.png`)
- **Pure VTON-Only 5-Item Chain (`P6`, `06a_vton_only_combined_5items.png`) — FAIL**:
  - **Survived**: Blue wide-leg trousers (`29,805` px, full ankle length), partial pink shirt tail only, fixed mannequin body/pose/hands/feet/background.
  - **Lost / Distorted**: Blue denim jacket **completely erased** (overwritten by hallucinated maroon fringed cardigan from `P4`); pink shirt collar & upper chest lost (white crop top + exposed midriff); burgundy sneakers **completely absent** (barefoot).
  - **Net Garment Survival**: **~1.5 / 5 items accurately preserved**.
- **Hybrid (`C3a` on `P2`, `C3b` on `P3`) — CLEARLY BETTER GARMENT SURVIVAL, ACCESSORY REALISM NOT PRODUCTION-READY**:
  - `C3b` (built on `P3`: `Shirt → Trousers → Jacket`) preserves the **3 core apparel items** (inner pink shirt body/hem, denim jacket, full-length blue jeans) via genuine VTON while displaying the maroon scarf and burgundy sneakers via coordinate placement.
  - However, the pasted-on scarf lighting and the broken overlapping-sneaker cutout + 3/4 shoe perspective make the accessory overlays **not yet visually acceptable for production**.

---

## 3. Key Takeaways from Stage 3

1. **Lower-body VTON integration (`bottoms`) works reliably** on the fixed female mannequin — full-length wide-leg jeans maintain accurate length (`93–99%`), natural leg proportions, clean waist alignment, and 100% intact bare feet.
2. **`Shirt → Trousers → Jacket` (`P3`) was cleaner than `Shirt → Jacket → Trousers` (`P2`)** in this test because it avoided the hallucinated white crop-top + bare-midriff artifact, though open-jacket `tops` layering over a collared shirt still erases the inner shirt collar.
3. **FASHN VTON 1.5 is strictly an apparel try-on model (`tops`, `bottoms`, `one-pieces`)**:
   - Scarves passed as `tops` overwrite existing outerwear into a hallucinated sweater/cardigan.
   - Shoes passed as `bottoms` are completely ignored (mannequin stays barefoot).
4. **Naive coordinate-based accessory compositing is not sufficient as-is for production**, especially for overlapping 3/4-angle paired shoe photos (needs dedicated single-shoe/front-facing extraction or an inpainting/diffusion-based accessory pass, plus cast shadows and collar-aware layering for scarves).
