"""Database engine factory and transaction scope supporting TimescaleDB and local SQLite."""

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from nifty_fno.db.schema import Base


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy 2.0 engine, ensuring local SQLite parent directories exist."""
    connect_args = {}
    if database_url.startswith("sqlite:///"):
        raw_path = database_url.removeprefix("sqlite:///")
        if raw_path != ":memory:":
            Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
        connect_args = {"check_same_thread": False}
    return create_engine(database_url, connect_args=connect_args, future=True)


def init_db(engine: Engine, apply_timescale_ddl: bool = False) -> None:
    """Create schema tables and optionally apply TimescaleDB hypertable DDL on PostgreSQL."""
    Base.metadata.create_all(bind=engine)
    if apply_timescale_ddl and engine.dialect.name == "postgresql":
        ddl_path = Path(__file__).resolve().with_name("timescaledb.sql")
        ddl = ddl_path.read_text(encoding="utf-8")
        with engine.begin() as conn:
            conn.execute(text(ddl))


@contextmanager
def session_scope(engine: Engine) -> Iterator[Session]:
    """Provide a transactional SQLAlchemy session."""
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
