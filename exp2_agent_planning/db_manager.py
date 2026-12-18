# -*- coding: utf-8 -*-
"""实验二 SQLite 账户数据库模块。"""

import hashlib
import hmac
import re
import secrets
import sqlite3
import string
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import SQLITE_DB_PATH

ALLOWED_ROLES = {"USER", "AUDITOR", "ADMIN"}


def hash_password(raw_password: str, salt: Optional[str] = None) -> str:
    salt_val = salt or secrets.token_hex(8)
    digest = hashlib.sha256(f"{salt_val}:{raw_password}".encode("utf-8")).hexdigest()
    return f"sha256${salt_val}${digest}"


def verify_password(raw_password: str, stored_hash: str) -> bool:
    parts = (stored_hash or "").split("$")
    if len(parts) != 3 or parts[0] != "sha256":
        return False
    return hmac.compare_digest(hash_password(raw_password, salt=parts[1]), stored_hash)


def generate_strong_password(length: int = 12) -> str:
    length = max(length, 10)
    specials = "@#!%"
    chars = [
        secrets.choice(string.ascii_uppercase),
        secrets.choice(string.ascii_uppercase),
        secrets.choice(string.ascii_lowercase),
        secrets.choice(string.ascii_lowercase),
        secrets.choice(string.digits),
        secrets.choice(string.digits),
        secrets.choice(specials),
    ]
    pool = string.ascii_letters + string.digits + specials
    chars.extend(secrets.choice(pool) for _ in range(length - len(chars)))
    secrets.SystemRandom().shuffle(chars)
    return "".join(chars)


def sanitize_username_base(raw_name: str, email: str) -> str:
    candidate = re.sub(r"[^a-z0-9_]", "", (raw_name or "").lower())
    if len(candidate) < 3 and "@" in email:
        candidate = re.sub(r"[^a-z0-9_]", "", email.split("@", 1)[0].lower())
    if len(candidate) < 3:
        candidate = f"user_{secrets.token_hex(2)}"
    return candidate[:20]


class SqliteAccountDB:
    def __init__(self, db_path: Path = SQLITE_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    email TEXT NOT NULL UNIQUE,
                    real_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'USER',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_by TEXT NOT NULL DEFAULT 'AGENT',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def create_account(
        self,
        real_name: str,
        email: str,
        role: str = "USER",
        preferred_username: Optional[str] = None,
        created_by: str = "AGENT",
    ) -> Dict[str, Any]:
        clean_email = (email or "").strip().lower()
        clean_name = (real_name or "").strip()
        if not clean_name or "@" not in clean_email:
            return {"success": False, "error": "姓名或邮箱格式不合法"}

        norm_role = (role or "USER").strip().upper()
        if norm_role not in ALLOWED_ROLES:
            norm_role = "USER"

        base_name = sanitize_username_base(preferred_username or clean_name, clean_email)

        with self._connect() as conn:
            existing = conn.execute("SELECT username, role FROM users WHERE email = ?", (clean_email,)).fetchone()
            if existing:
                return {
                    "success": False,
                    "error": f"邮箱 {clean_email} 已绑定账户 {existing['username']}（角色: {existing['role']}）",
                }

            username = base_name
            suffix = 1
            while conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
                username = f"{base_name[:18]}{suffix:02d}"
                suffix += 1

            raw_password = generate_strong_password(12)
            pwd_hash = hash_password(raw_password)
            user_id = str(uuid.uuid4())
            created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            conn.execute(
                """
                INSERT INTO users (id, username, email, real_name, password_hash, role, is_active, created_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (user_id, username, clean_email, clean_name, pwd_hash, norm_role, created_by, created_at),
            )
            conn.commit()

        return {
            "success": True,
            "user_id": user_id,
            "username": username,
            "password": raw_password,
            "email": clean_email,
            "real_name": clean_name,
            "role": norm_role,
            "created_at": created_at,
        }

    def get_by_email_or_username(self, identifier: str) -> Optional[Dict[str, Any]]:
        key = (identifier or "").strip()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, username, email, real_name, role, is_active, created_by, created_at FROM users WHERE username = ? OR email = ?",
                (key, key.lower()),
            ).fetchone()
            return dict(row) if row else None
