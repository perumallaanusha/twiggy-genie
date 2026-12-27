#!/bin/sh
set -eu

# The initializer only imports bundled seed data when the restaurants table is
# empty. It does not drop tables or replace an existing imported dataset.
python -m backend.init_db
exec python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
