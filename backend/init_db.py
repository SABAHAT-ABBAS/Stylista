"""Creates the StylistaDB database, its tables, and the clothing categories.

Safe to run more than once: it only adds what is missing.
"""
import os
import sys

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

load_dotenv()

DB_HOST = os.getenv("DB_HOST", r"localhost\SQLEXPRESS")
DB_NAME = os.getenv("DB_NAME", "StylistaDB")
DB_DRIVER = os.getenv("DB_DRIVER", "ODBC Driver 17 for SQL Server")

CATEGORIES = [
    "Tops", "Bottoms", "Dresses", "Outerwear", "Shoes", "Bags", "Accessories",
    "Kurti", "Kameez", "Shalwar", "Dupatta", "Shalwar Kameez",
    # produced by the V4 garment classifier
    "Lehenga", "Saree", "Saree Blouse", "Gown", "Sherwani", "Kurta (Men)",
    "Khussa", "Waistcoat", "Petticoat", "Palazzo", "Suit", "Hijab",
]


def create_database() -> None:
    master_url = URL.create(
        "mssql+pyodbc",
        host=DB_HOST,
        database="master",
        query={"driver": DB_DRIVER, "Trusted_Connection": "yes", "TrustServerCertificate": "yes"},
    )
    master = create_engine(master_url, isolation_level="AUTOCOMMIT")
    with master.connect() as conn:
        exists = conn.execute(text("SELECT DB_ID(:n)"), {"n": DB_NAME}).scalar()
        if exists is None:
            conn.execute(text(f"CREATE DATABASE [{DB_NAME}]"))
            print(f"Created database {DB_NAME}")
        else:
            print(f"Database {DB_NAME} already exists")
    master.dispose()


def ensure_columns(engine) -> None:
    """Add columns introduced after a table was first created (idempotent)."""
    with engine.begin() as conn:
        conn.execute(text(
            "IF COL_LENGTH('dbo.ClothingItems', 'ModelLabel') IS NULL "
            "ALTER TABLE dbo.ClothingItems ADD ModelLabel nvarchar(50) NULL"
        ))
        conn.execute(text(
            "IF COL_LENGTH('dbo.OutfitFeedback', 'Template') IS NULL "
            "ALTER TABLE dbo.OutfitFeedback ADD Template nvarchar(100) NULL"
        ))
        conn.execute(text(
            "IF COL_LENGTH('dbo.OutfitFeedback', 'Style') IS NULL "
            "ALTER TABLE dbo.OutfitFeedback ADD Style nvarchar(20) NULL"
        ))
        conn.execute(text(
            "IF COL_LENGTH('dbo.ClothingItems', 'Season') IS NULL "
            "ALTER TABLE dbo.ClothingItems ADD Season nvarchar(20) NOT NULL "
            "CONSTRAINT DF_ClothingItems_Season DEFAULT N'all_seasons'"
        ))
        conn.execute(text(
            "UPDATE dbo.ClothingItems SET Season = N'all_seasons' "
            "WHERE Season IS NULL OR LTRIM(RTRIM(Season)) = N''"
        ))
        conn.execute(text(
            "IF COL_LENGTH('dbo.ClothingItems', 'IsInLaundry') IS NULL "
            "ALTER TABLE dbo.ClothingItems ADD IsInLaundry bit NOT NULL "
            "CONSTRAINT DF_ClothingItems_IsInLaundry DEFAULT (0) WITH VALUES"
        ))


def create_tables_and_seed() -> None:
    from database import Base, engine
    import models.user  # noqa: F401
    import models.clothing  # noqa: F401
    import models.outfit  # noqa: F401
    import models.feedback  # noqa: F401
    import models.planner  # noqa: F401
    from models.clothing import ClothingCategory
    from sqlalchemy.orm import Session

    Base.metadata.create_all(bind=engine)
    ensure_columns(engine)
    print("Tables are ready")

    with Session(engine) as db:
        have = {c.CategoryName for c in db.query(ClothingCategory).all()}
        added = [n for n in CATEGORIES if n not in have]
        for name in added:
            db.add(ClothingCategory(CategoryName=name))
        db.commit()
        print(f"Categories added: {added or 'none (already there)'}")


if __name__ == "__main__":
    try:
        create_database()
        create_tables_and_seed()
    except Exception as exc:
        print("\nDATABASE SETUP FAILED:", exc)
        print("Check that SQL Server (SQLEXPRESS) is running: Services app -> 'SQL Server (SQLEXPRESS)' -> Start")
        sys.exit(1)
    print("Database setup complete.")
