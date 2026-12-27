
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, make_url
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

DEFAULT_DATABASE_URL = "sqlite:///./twiggy_genie.db"


def database_url_from_env(environ=None) -> str:
    """Resolve the configured database URL while preserving local SQLite default."""
    source = os.environ if environ is None else environ
    return (source.get("TWIGGY_DATABASE_URL") or "").strip() or DEFAULT_DATABASE_URL


def normalize_database_url(database_url: str):
    """Select the installed psycopg 3 dialect and require TLS for PostgreSQL."""
    value = database_url.strip()
    if value.startswith("postgres://"):
        value = "postgresql://" + value[len("postgres://"):]

    url = make_url(value)
    if url.drivername in {"postgres", "postgresql"}:
        url = url.set(drivername="postgresql+psycopg")
    if url.drivername.startswith("postgresql+") and "sslmode" not in url.query:
        url = url.update_query_dict({"sslmode": "require"})
    return url


def engine_options_for_url(database_url: str) -> dict:
    """Return conservative, stale-connection-safe SQLAlchemy pool settings."""
    drivername = normalize_database_url(database_url).drivername
    options = {"pool_pre_ping": True}
    if drivername.startswith("sqlite"):
        options["connect_args"] = {"check_same_thread": False}
    elif drivername.startswith("postgresql+"):
        # Keep each app process's client pool modest; Neon can additionally use
        # its pooled endpoint (hostname contains '-pooler') for many instances.
        options.update({
            "pool_size": 5,
            "max_overflow": 5,
            "pool_timeout": 30,
            "pool_recycle": 300,
        })
    return options


def create_database_engine(database_url: str):
    """Build an engine from the normalized URL and matching pool options."""
    return create_engine(
        normalize_database_url(database_url),
        **engine_options_for_url(database_url),
    )


DATABASE_URL = database_url_from_env()

engine = create_database_engine(DATABASE_URL)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()


def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
