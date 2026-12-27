"""Database URL configuration tests; PostgreSQL tests do not connect."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.database import (
    DEFAULT_DATABASE_URL,
    Base,
    create_database_engine,
    database_url_from_env,
    engine_options_for_url,
    normalize_database_url,
)
from backend.models import Dish, Restaurant


class DatabaseConfigurationTests(unittest.TestCase):
    def test_database_url_environment_variable_and_default(self):
        self.assertEqual(database_url_from_env({}), DEFAULT_DATABASE_URL)
        self.assertEqual(
            database_url_from_env({"TWIGGY_DATABASE_URL": "  postgresql://db/app  "}),
            "postgresql://db/app",
        )

    def test_local_default_remains_sqlite(self):
        self.assertEqual(DEFAULT_DATABASE_URL, "sqlite:///./twiggy_genie.db")
        options = engine_options_for_url(DEFAULT_DATABASE_URL)
        self.assertTrue(options["pool_pre_ping"])
        self.assertEqual(
            options["connect_args"], {"check_same_thread": False}
        )
        self.assertNotIn("pool_size", options)

    def test_neon_postgresql_url_uses_psycopg_ssl_and_small_pool(self):
        url = normalize_database_url(
            "postgresql://app:placeholder@ep-example-pooler.us-east-2.aws.neon.tech/twiggy"
            "?sslmode=require&channel_binding=require"
        )
        self.assertEqual(url.drivername, "postgresql+psycopg")
        self.assertEqual(url.query["sslmode"], "require")
        self.assertEqual(url.query["channel_binding"], "require")
        options = engine_options_for_url(
            "postgresql://app:placeholder@ep-example-pooler.us-east-2.aws.neon.tech/twiggy"
        )
        self.assertTrue(options["pool_pre_ping"])
        self.assertEqual(options["pool_size"], 5)
        self.assertEqual(options["max_overflow"], 5)
        self.assertEqual(options["pool_timeout"], 30)
        self.assertEqual(options["pool_recycle"], 300)

    def test_engine_receives_neon_psycopg_url_without_connecting(self):
        captured = {}

        def fake_create_engine(url, **options):
            captured["url"] = url
            captured["options"] = options
            return object()

        with patch("backend.database.create_engine", fake_create_engine):
            result = create_database_engine(
                "postgresql://app:placeholder@ep-example-pooler.neon.tech/twiggy"
            )
        self.assertIsNotNone(result)
        self.assertEqual(captured["url"].drivername, "postgresql+psycopg")
        self.assertEqual(captured["url"].query["sslmode"], "require")
        self.assertEqual(captured["options"]["pool_pre_ping"], True)

    def test_postgres_alias_and_ssl_default_are_normalized(self):
        url = normalize_database_url(
            "postgres://app:placeholder@ep-example.neon.tech/twiggy"
        )
        self.assertEqual(url.drivername, "postgresql+psycopg")
        self.assertEqual(url.query["sslmode"], "require")

    def test_explicit_postgresql_ssl_mode_is_preserved(self):
        url = normalize_database_url(
            "postgresql+psycopg://app:placeholder@db.example/twiggy?sslmode=verify-full"
        )
        self.assertEqual(url.drivername, "postgresql+psycopg")
        self.assertEqual(url.query["sslmode"], "verify-full")

    def test_initializer_seeds_fresh_database_without_reseeding_existing_rows(self):
        from backend import init_db

        test_engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        test_sessions = sessionmaker(bind=test_engine, expire_on_commit=False)
        try:
            with (
                patch.object(init_db, "engine", test_engine),
                patch.object(init_db, "SessionLocal", test_sessions),
                redirect_stdout(StringIO()),
            ):
                init_db.initialize_database()
                with test_sessions() as db:
                    restaurant_count = db.query(Restaurant).count()
                    dish_count = db.query(Dish).count()
                self.assertGreater(restaurant_count, 0)
                self.assertGreater(dish_count, 0)

                init_db.initialize_database()
                with test_sessions() as db:
                    self.assertEqual(db.query(Restaurant).count(), restaurant_count)
                    self.assertEqual(db.query(Dish).count(), dish_count)
        finally:
            Base.metadata.drop_all(test_engine)
            test_engine.dispose()


if __name__ == "__main__":
    unittest.main()
