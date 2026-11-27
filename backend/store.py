"""Small, persistent local workspace. Video data never goes into Git."""
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('MOTION_DATA', ROOT / 'data')).resolve()
MODELS = Path(os.environ.get('MOTION_MODELS', ROOT / 'models')).resolve()


def now():
    return datetime.now(timezone.utc).isoformat()


def connection():
    DATA.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DATA / 'workspace.sqlite3', timeout=30)
    db.row_factory = sqlite3.Row
    return db


def init():
    with connection() as db:
        db.execute('CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, session_id TEXT, status TEXT, progress REAL, error TEXT, created TEXT)')


def save_session(session):
    with connection() as db:
        db.execute('INSERT OR REPLACE INTO sessions VALUES (?, ?)', (session['id'], json.dumps(session, ensure_ascii=False)))


def session_by_id(session_id):
    with connection() as db:
        row = db.execute('SELECT payload FROM sessions WHERE id=?', (session_id,)).fetchone()
    return json.loads(row['payload']) if row else None


def sessions():
    with connection() as db:
        rows = db.execute('SELECT payload FROM sessions ORDER BY rowid DESC LIMIT 50').fetchall()
    return [json.loads(row['payload']) for row in rows]


def create_job(job_id, session_id):
    with connection() as db:
        db.execute('INSERT INTO jobs VALUES (?, ?, ?, 0, NULL, ?)', (job_id, session_id, 'queued', now()))


def update_job(job_id, status, progress=0, error=None):
    with connection() as db:
        db.execute('UPDATE jobs SET status=?, progress=?, error=? WHERE id=?', (status, progress, error, job_id))


def job_by_id(job_id):
    with connection() as db:
        row = db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
    return dict(row) if row else None


def active_job(session_id):
    with connection() as db:
        row = db.execute("SELECT * FROM jobs WHERE session_id=? AND status IN ('queued','running') LIMIT 1", (session_id,)).fetchone()
    return dict(row) if row else None
