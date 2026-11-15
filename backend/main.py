from fastapi import FastAPI
from sqlalchemy import text
from database import engine
from routers.auth import router as auth_router
from routers.clothing import router as clothing_router
from routers.outfits import router as outfits_router

app = FastAPI(
    title="Stylista API",
    description="AI-Powered Personal Wardrobe and Styling Assistant",
    version="1.0.0"
)
app.include_router(auth_router)
app.include_router(clothing_router)
app.include_router(outfits_router)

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