# Stylista Backend Setup

## Python Environment

The Stylista backend and ML inference pipeline require **Python 3.12** and use the verified virtual environment at `backend/.venv312`.

- Runtime dependencies (API, database, ML inference, and background removal): `backend/requirements.txt`
- Optional ML training/analysis dependencies: `backend/ml/requirements-ml.txt`
- Optional standalone vision dependency file (included in `backend/requirements.txt`): `backend/requirements-vision.txt`

> **Note:** `scikit-learn==1.6.1` is pinned in `backend/requirements.txt` to match the serialized LightGBM compatibility model (`backend/ml/models/STYLISTA_FINAL_MODEL/stylista_compatibility_model.joblib`).

## Installing Dependencies

From the `backend` directory using Python 3.12:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Configuration

Copy `backend/.env.example` to `backend/.env` and configure `SECRET_KEY` along with the SQL Server settings (`DB_HOST`, `DB_NAME`, `DB_DRIVER`) used by `backend/database.py`.

## Running the API Server

From the `backend` directory:

```powershell
.\.venv312\Scripts\Activate.ps1
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Running Backend ML Tests

From the repository root:

```powershell
.\backend\.venv312\Scripts\python.exe -m unittest discover -s backend/ml/tests -p "test_*.py" -v
```

## Running the API tests

From the `backend` directory (no SQL Server or model download needed; uses SQLite and fakes):

```powershell
.\.venv312\Scripts\python.exe -m unittest discover -s tests -v
```

## Suggestions API (added 04 Dec 2026)

| Endpoint | Purpose |
|---|---|
| `POST /recommendations` | Valid 2/3-piece outfits from the user's own wardrobe. Body: `occasion`, `max_results`, `piece_counts`. Every candidate passes structural validation (`require_complete=True`) before the LightGBM model scores it; ranking adds occasion fit (CLIP text prompt) and the user's likes/dislikes. |
| `POST /recommendations/feedback` | Like, dislike or clear a combination. Feedback gradually adjusts later rankings using outfit combinations, categories, colours and styles; it is scoped to the current user. Occasion suitability feedback remains separate and applies only to the selected occasion. |
| `DELETE /recommendations/feedback` | Clear the current user's feedback. |
| `POST /recommendations/inspiration` | Upload a photo; returns the most similar wardrobe items per category, marking close matches vs alternatives, plus one suggested look. |
| `POST /clothing/detect` | Upload a photo; returns the top-3 category suggestions (CLIP zero-shot) and the dominant colour. Used to pre-fill the add-item form. |
| `PATCH /clothing/{item_id}/laundry-status` | Persist an authenticated user's item as Available (`isInLaundry: false`) or In Laundry (`true`). Laundry items are excluded from outfit recommendations and AI generation. |

New table `dbo.OutfitFeedback` (`migrations/20261204_add_outfit_feedback.sql`, also created by `init_db.py`).
The `Template` and `Style` feedback columns are added by
`migrations/20261206_add_taste_feedback_features.sql` and by the idempotent startup schema check.
Per-item CLIP embeddings and colours are cached in `uploads/features/` so each photo is processed once.

## Garment model (Stylista V4 unified, added 04 Dec 2026)

`ml/models/STYLISTA_V4_UNIFIED/stylista_unified_best.pth` is a MobileNetV2 classifier for 38 classes
(23 Western + 15 desi: kurta, shalwar, dupatta, lehenga, saree, sherwani, khussa, …), preprocessing
"pad to square (white) → 224×224". Reported test accuracy 79.5 % (desi 89.4 %, western 71.0 %).

* `POST /clothing/auto` — upload a photo only; the item is saved with the detected category, a name
  such as "Maroon kurti", the colour and a formality style (casual / semi-formal / festive / bridal).
  The response lists the top-3 categories so the app can ask the user to confirm low-confidence picks.
* Fine class is stored in `ClothingItems.ModelLabel` (added automatically by `init_db.py` / startup).
*   Suggestions use the V4 outfit templates (`ml/inference/stylista_recommender.py`) — desi, western and
  fusion looks scored on colour harmony, pattern balance, formality and dupatta coordination — blended
  with the LightGBM compatibility model, occasion and the user's progressively learned preferences.
  Taste feedback is a bounded ranking signal only; it cannot make an invalid outfit valid or bypass
  occasion-specific restrictions.

## Styled look image (free, local)

`POST /outfits/styled-look {item_ids, variation}` arranges up to 24 of the user's own
garment cut-outs on a flat-lay board (`ml/inference/outfit_board.py`). Board variations
are `editorial`, `layered`, `open`, and `front-tuck`; they are local 2D image
compositions, not AI garment transformations. The optional `style="body"` output
remains available to existing API clients. Results are cached in `uploads/styled_looks/`.
No paid service or API key is required.
