import os
import sqlite3
import hashlib
import hmac
import secrets

import pandas as pd

DB_NAME = os.environ.get(
    "PORTFOLIO_DB_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "portfolio.db"),
)

_PBKDF2_ITERATIONS = 200_000


def _conn():
    return sqlite3.connect(DB_NAME, check_same_thread=False)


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


def _columns(c, table):
    return [row[1] for row in c.execute(f"PRAGMA table_info({table})")]


def init_db():
    """Creates tables if missing and migrates the old shared (non per-user) tables."""
    conn = _conn()
    c = conn.cursor()

    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL
        )
    ''')

    # Old versions stored one portfolio/watchlist shared by everyone (no username column).
    # Keep that data in *_legacy tables instead of silently assigning it to someone.
    for table in ("portfolio", "watchlist"):
        cols = _columns(c, table)
        if cols and "username" not in cols:
            c.execute(f"DROP TABLE IF EXISTS {table}_legacy")
            c.execute(f"ALTER TABLE {table} RENAME TO {table}_legacy")

    c.execute('''
        CREATE TABLE IF NOT EXISTS portfolio (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            ticker TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            avg_price REAL NOT NULL,
            UNIQUE(username, ticker)
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS watchlist (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            ticker TEXT NOT NULL,
            UNIQUE(username, ticker)
        )
    ''')

    conn.commit()
    conn.close()


# --- AUTH FUNCTIONS ---

def register_user(username: str, password: str):
    """Returns (success: bool, message: str)."""
    username = _norm(username)
    if not username or not password:
        return False, "Username and password cannot be empty."
    if len(password) < 4:
        return False, "Password must be at least 4 characters."
    conn = _conn()
    try:
        conn.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)",
                     (username, _hash_password(password)))
        conn.commit()
        return True, "Account created."
    except sqlite3.IntegrityError:
        return False, "Username already taken."
    finally:
        conn.close()


def verify_user(username: str, password: str) -> bool:
    username = _norm(username)
    conn = _conn()
    try:
        row = conn.execute("SELECT password_hash FROM users WHERE username = ?",
                           (username,)).fetchone()
        if row is None or not _check_password(password, row[0]):
            return False
        # Upgrade legacy unsalted hashes on successful login
        if not row[0].startswith("pbkdf2_sha256$"):
            conn.execute("UPDATE users SET password_hash = ? WHERE username = ?",
                         (_hash_password(password), username))
            conn.commit()
        return True
    finally:
        conn.close()


# --- PORTFOLIO FUNCTIONS (per user) ---

def add_stock(username, ticker, quantity, avg_price):
    """Adds a new stock or averages into an existing position."""
    conn = _conn()
    c = conn.cursor()
    c.execute('SELECT quantity, avg_price FROM portfolio WHERE username = ? AND ticker = ?',
              (username, ticker))
    data = c.fetchone()

    if data:
        old_qty, old_price = data
        new_total_qty = old_qty + quantity
        new_avg_price = ((old_qty * old_price) + (quantity * avg_price)) / new_total_qty
        c.execute('UPDATE portfolio SET quantity = ?, avg_price = ? WHERE username = ? AND ticker = ?',
                  (new_total_qty, new_avg_price, username, ticker))
    else:
        c.execute('INSERT INTO portfolio (username, ticker, quantity, avg_price) VALUES (?, ?, ?, ?)',
                  (username, ticker, quantity, avg_price))
    conn.commit()
    conn.close()


def get_portfolio(username):
    """Returns the user's portfolio as a DataFrame (ticker, quantity, avg_price)."""
    conn = _conn()
    df = pd.read_sql_query(
        "SELECT ticker, quantity, avg_price FROM portfolio WHERE username = ? ORDER BY ticker",
        conn, params=(username,))
    conn.close()
    return df


def delete_stock(username, ticker):
    conn = _conn()
    conn.execute('DELETE FROM portfolio WHERE username = ? AND ticker = ?', (username, ticker))
    conn.commit()
    conn.close()


def clear_portfolio(username):
    conn = _conn()
    conn.execute('DELETE FROM portfolio WHERE username = ?', (username,))
    conn.commit()
    conn.close()


def update_stock(username, ticker, new_quantity, new_avg_price):
    conn = _conn()
    conn.execute('UPDATE portfolio SET quantity = ?, avg_price = ? WHERE username = ? AND ticker = ?',
                 (new_quantity, new_avg_price, username, ticker))
    conn.commit()
    conn.close()


# --- WATCHLIST FUNCTIONS (per user) ---

def add_to_watchlist(username, ticker):
    conn = _conn()
    conn.execute('INSERT OR IGNORE INTO watchlist (username, ticker) VALUES (?, ?)',
                 (username, ticker))
    conn.commit()
    conn.close()


def get_watchlist(username):
    conn = _conn()
    rows = conn.execute('SELECT ticker FROM watchlist WHERE username = ? ORDER BY ticker',
                        (username,)).fetchall()
    conn.close()
    return [row[0] for row in rows]


def remove_from_watchlist(username, ticker):
    conn = _conn()
    conn.execute('DELETE FROM watchlist WHERE username = ? AND ticker = ?', (username, ticker))
    conn.commit()
    conn.close()
