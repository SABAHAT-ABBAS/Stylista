
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base
from sqlalchemy.engine import URL

load_dotenv()

Base = declarative_base()

# SQL Server connection configuration
DB_HOST = os.getenv("DB_HOST", r"HP-ELITEBOOK\SQLEXPRESS")
DB_NAME = os.getenv("DB_NAME", "StylistaDB")
DB_DRIVER = os.getenv("DB_DRIVER", "ODBC Driver 17 for SQL Server")

connection_url = URL.create(
    "mssql+pyodbc",
    host=DB_HOST,
    database=DB_NAME,
    query={
        "driver": DB_DRIVER,
        "Trusted_Connection": "yes",
        "TrustServerCertificate": "yes",
    },
)

# Create database engine
engine = create_engine(
    connection_url,
    pool_pre_ping=True
)
from sqlalchemy.orm import sessionmaker

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)
# Test database connection
def test_connection():
    try:
        with engine.connect() as connection:
            result = connection.execute(
                text("SELECT DB_NAME()")
            )
            print("Database connected successfully!")
            print("Connected database:", result.scalar())

    except Exception as e:
        print("Database connection failed!")
        print("Error:", e)


if __name__ == "__main__":
    test_connection()
