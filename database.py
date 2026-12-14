"""Storage for users, portfolios and watchlists.

Two backends, same SQL (Turso is SQLite-compatible):
  * Turso (hosted libSQL) when TURSO_DATABASE_URL and TURSO_AUTH_TOKEN are set
    (env vars or Streamlit secrets). Data survives Streamlit Cloud restarts.
  * A local SQLite file otherwise, so the app runs locally with zero setup.

Turso is reached over its HTTP API (/v2/pipeline) with `requests`, so there is no
native driver to install.
"""
import os
import sqlite3
import hashlib
import hmac
import secrets

import pandas as pd
import requests

DB_NAME = os.environ.get(
    "PORTFOLIO_DB_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "portfolio.db"),
)

_PBKDF2_ITERATIONS = 200_000


# --- CONFIG ---

def _setting(name):
    value = os.environ.get(name)
    if value:
        return value
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:
        return None


def _turso_config():
    url, token = _setting("TURSO_DATABASE_URL"), _setting("TURSO_AUTH_TOKEN")
    if not url or not token:
        return None
    url = url.strip().rstrip("/")
    if url.startswith("libsql://"):
        url = "https://" + url[len("libsql://"):]
    return url, token.strip()


def backend_name():
    return "turso" if _turso_config() else "sqlite"


# --- TURSO (HTTP pipeline) ---

# Reuse one keep-alive connection: a fresh TLS handshake per query costs hundreds of ms
_http = requests.Session()

def _to_turso_arg(v):
    if v is None:
        return {"type": "null"}
    if isinstance(v, bool):
        return {"type": "integer", "value": str(int(v))}
    if isinstance(v, int):
        return {"type": "integer", "value": str(v)}
    if isinstance(v, float):
        return {"type": "float", "value": v}
    return {"type": "text", "value": str(v)}


def _from_turso_value(v):
    t = v.get("type")
    if t == "null":
        return None
    if t == "integer":
        return int(v["value"])
    if t == "float":
        return float(v["value"])
    return v.get("value")


def _run_turso(cfg, statements):
    url, token = cfg
    reqs = [{"type": "execute",
             "stmt": {"sql": sql, "args": [_to_turso_arg(p) for p in params]}}
            for sql, params in statements]
    reqs.append({"type": "close"})
    resp = _http.post(f"{url}/v2/pipeline",
                         headers={"Authorization": f"Bearer {token}"},
                         json={"requests": reqs}, timeout=15)
    resp.raise_for_status()
    out = []
    for item in resp.json()["results"][:len(statements)]:
        if item.get("type") != "ok":
            raise RuntimeError(f"Turso error: {item.get('error', {}).get('message', item)}")
        result = item["response"]["result"]
        rows = [tuple(_from_turso_value(v) for v in row) for row in result.get("rows", [])]
        cols = [c.get("name") for c in result.get("cols", [])]
        out.append((cols, rows, result.get("affected_row_count", 0)))
    return out


# --- LOCAL SQLITE ---

def _run_sqlite(statements):
    conn = sqlite3.connect(DB_NAME, check_same_thread=False)
    try:
        out = []
        for sql, params in statements:
            cur = conn.execute(sql, tuple(params))
            cols = [d[0] for d in cur.description] if cur.description else []
            out.append((cols, cur.fetchall(), cur.rowcount))
        conn.commit()
        return out
    finally:
        conn.close()


def _run(*statements):
    """Runs (sql, params) statements in order on one connection.
    Returns a list of (columns, rows, affected_row_count)."""
    cfg = _turso_config()
    return _run_turso(cfg, statements) if cfg else _run_sqlite(statements)


def _rows(sql, *params):
    return _run((sql, params))[0][1]


def _norm(username: str) -> str:
    return username.strip().lower()


# --- PASSWORD HASHING (salted PBKDF2-SHA256) ---

def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def _check_password(password: str, stored: str) -> bool:
    if stored.startswith("pbkdf2_sha256$"):
        _, iters, salt_hex, hash_hex = stored.split("$")
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), int(iters))
        return hmac.compare_digest(digest.hex(), hash_hex)
    # Legacy: unsalted SHA-256 from the first version of the login system
    return hmac.compare_digest(hashlib.sha256(password.encode()).hexdigest(), stored)


# --- SCHEMA ---

def init_db():
    """Creates tables if missing and migrates the old shared (non per-user) tables."""
    _run(("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL
        )""", ()))

    # Old versions stored one portfolio/watchlist shared by everyone (no username column).
    # Keep that data in *_legacy tables instead of silently assigning it to someone.
    for table in ("portfolio", "watchlist"):
        cols = [row[1] for row in _rows(f"PRAGMA table_info({table})")]
        if cols and "username" not in cols:
            _run((f"DROP TABLE IF EXISTS {table}_legacy", ()),
                 (f"ALTER TABLE {table} RENAME TO {table}_legacy", ()))

    _run(("""
        CREATE TABLE IF NOT EXISTS portfolio (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            ticker TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            avg_price REAL NOT NULL,
            UNIQUE(username, ticker)
        )""", ()),
         ("""
        CREATE TABLE IF NOT EXISTS watchlist (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            ticker TEXT NOT NULL,
            UNIQUE(username, ticker)
        )""", ()))


# --- AUTH FUNCTIONS ---

def register_user(username: str, password: str):
    """Returns (success: bool, message: str)."""
    username = _norm(username)
    if not username or not password:
        return False, "Username and password cannot be empty."
    if len(password) < 4:
        return False, "Password must be at least 4 characters."
    _, _, affected = _run((
        "INSERT OR IGNORE INTO users (username, password_hash) VALUES (?, ?)",
        (username, _hash_password(password))))[0]
    if affected == 0:
        return False, "Username already taken."
    return True, "Account created."


def verify_user(username: str, password: str) -> bool:
    username = _norm(username)
    rows = _rows("SELECT password_hash FROM users WHERE username = ?", username)
    if not rows or not _check_password(password, rows[0][0]):
        return False
    # Upgrade legacy unsalted hashes on successful login
    if not rows[0][0].startswith("pbkdf2_sha256$"):
        _run(("UPDATE users SET password_hash = ? WHERE username = ?",
              (_hash_password(password), username)))
    return True


# --- PORTFOLIO FUNCTIONS (per user) ---

def add_stock(username, ticker, quantity, avg_price):
    """Adds a new stock or averages into an existing position (single atomic upsert)."""
    _run(("""
        INSERT INTO portfolio (username, ticker, quantity, avg_price) VALUES (?, ?, ?, ?)
        ON CONFLICT(username, ticker) DO UPDATE SET
            avg_price = (portfolio.quantity * portfolio.avg_price
                         + excluded.quantity * excluded.avg_price)
                        / (portfolio.quantity + excluded.quantity),
            quantity  = portfolio.quantity + excluded.quantity
        """, (username, ticker, int(quantity), float(avg_price))))


def get_portfolio(username):
    """Returns the user's portfolio as a DataFrame (ticker, quantity, avg_price)."""
    rows = _rows("SELECT ticker, quantity, avg_price FROM portfolio "
                 "WHERE username = ? ORDER BY ticker", username)
    return pd.DataFrame(rows, columns=["ticker", "quantity", "avg_price"])


def delete_stock(username, ticker):
    _run(("DELETE FROM portfolio WHERE username = ? AND ticker = ?", (username, ticker)))


def clear_portfolio(username):
    _run(("DELETE FROM portfolio WHERE username = ?", (username,)))


def update_stock(username, ticker, new_quantity, new_avg_price):
    _run(("UPDATE portfolio SET quantity = ?, avg_price = ? WHERE username = ? AND ticker = ?",
          (int(new_quantity), float(new_avg_price), username, ticker)))


# --- WATCHLIST FUNCTIONS (per user) ---

def add_to_watchlist(username, ticker):
    _run(("INSERT OR IGNORE INTO watchlist (username, ticker) VALUES (?, ?)", (username, ticker)))


def get_watchlist(username):
    rows = _rows("SELECT ticker FROM watchlist WHERE username = ? ORDER BY ticker", username)
    return [row[0] for row in rows]


def remove_from_watchlist(username, ticker):
    _run(("DELETE FROM watchlist WHERE username = ? AND ticker = ?", (username, ticker)))
