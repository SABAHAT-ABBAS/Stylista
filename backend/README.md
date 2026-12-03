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
