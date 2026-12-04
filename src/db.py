"""Database connection helper. Reads settings from the .env file."""
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()


def get_engine():
    """Create a SQLAlchemy engine for the PostgreSQL database."""
    user = os.environ["POSTGRES_USER"]
    password = os.environ["POSTGRES_PASSWORD"]
    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    db = os.environ["POSTGRES_DB"]
    url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"
    return create_engine(url)


if __name__ == "__main__":
    # Quick connection test: python -m src.db
    with get_engine().connect() as conn:
        print("Connected. SELECT 1 ->", conn.execute(text("SELECT 1")).scalar())
        print(conn.execute(text("SELECT version()")).scalar())
