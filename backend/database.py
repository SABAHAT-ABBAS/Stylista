
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# SQL Server connection configuration
connection_url = URL.create(
    "mssql+pyodbc",
    host=r"HP-ELITEBOOK\SQLEXPRESS",
    database="StylistaDB",
    query={
        "driver": "ODBC Driver 17 for SQL Server",
        "Trusted_Connection": "yes",
        "TrustServerCertificate": "yes"
    }
)

# Create database engine
engine = create_engine(
    connection_url,
    pool_pre_ping=True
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
