import ml_gate  # first: caps AI threads before torch/onnxruntime load
from fastapi import FastAPI
from sqlalchemy import text
from database import engine
from routers.auth import router as auth_router
from routers.clothing import router as clothing_router
from routers.outfits import router as outfits_router
from routers.recommendations import router as recommendations_router
from routers.composed_looks import router as styled_looks_router
from routers.mannequin_vton import router as mannequin_vton_router
from routers.assistant import router as assistant_router
from routers.planner import router as planner_router

app = FastAPI(
    title="Stylista API",
    description="AI-Powered Personal Wardrobe and Styling Assistant",
    version="1.0.0"
)
app.include_router(auth_router)
app.include_router(clothing_router)
app.include_router(styled_looks_router)
app.include_router(mannequin_vton_router)
app.include_router(outfits_router)
app.include_router(recommendations_router)
app.include_router(assistant_router)
app.include_router(planner_router)


@app.on_event("startup")
def ensure_database_schema() -> None:
    """Add tables/columns/categories introduced by newer versions (idempotent)."""
    try:
        from init_db import create_tables_and_seed

        create_tables_and_seed()
    except Exception as exc:  # the API still starts; /health reports DB state
        print("Database schema check skipped:", exc)

    ml_gate.limit_torch_threads()

    def _relabel() -> None:
        try:
            from routers.clothing import relabel_hijab_photos

            changed = relabel_hijab_photos()
            if changed:
                print(f"Moved {changed} hijab photo(s) from Dupatta to Hijab")
        except Exception as exc:
            print("Hijab relabel skipped:", exc)
        try:  # one-time download of the free garment-parsing + gap-filling models
            from routers.composed_looks import ML_DIR  # noqa: F401  (adds ml/ to sys.path)
            from inference.garment_extraction import download_models

            download_models()  # files only; loaded on first use
        except Exception as exc:
            print("Garment extraction models not ready yet:", exc)

    import threading

    threading.Thread(target=_relabel, daemon=True).start()

@app.get("/")
def home():
    return {
        "message": "Welcome to Stylista API!",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return {
            "status": "Healthy",
            "database": "Connected"
        }

    except Exception as e:
        print("Database error:", e)

        return {
            "status": "Unhealthy",
            "database": "Disconnected"
        }