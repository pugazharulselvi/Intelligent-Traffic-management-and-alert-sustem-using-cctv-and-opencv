import sqlite3
import os
from typing import List, Dict, Tuple, Optional

DB_PATH = os.path.join(os.path.dirname(__file__), 'traffic.db')

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS violations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    violation_type TEXT NOT NULL,
    image_path TEXT,
    timestamp TEXT NOT NULL,
    location TEXT,
    notification_status TEXT
);

CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    vehicle_type TEXT NOT NULL,
    image_path TEXT,
    timestamp TEXT NOT NULL,
    date TEXT NOT NULL,
    location TEXT
);

CREATE TABLE IF NOT EXISTS helmet_violations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_path TEXT,
    timestamp TEXT NOT NULL,
    date TEXT NOT NULL,
    location TEXT,
    confidence REAL
);
"""

def init_db(db_path: str = DB_PATH) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute('PRAGMA journal_mode=WAL;')
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


def insert_violation(violation_type: str, image_path: Optional[str], timestamp: str,
                     location: Optional[str] = None, notification_status: str = 'pending',
                     db_path: str = DB_PATH) -> int:
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            'INSERT INTO violations (violation_type, image_path, timestamp, location, notification_status) VALUES (?, ?, ?, ?, ?)',
            (violation_type, image_path, timestamp, location, notification_status)
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def store_detection_image(detection_data: Dict, db_path: str = DB_PATH) -> int:
    """Store vehicle detection image with date information"""
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            'INSERT INTO detections (vehicle_type, image_path, timestamp, date, location) VALUES (?, ?, ?, ?, ?)',
            (detection_data['vehicle_type'], detection_data['image_path'], detection_data['timestamp'], 
             detection_data['date'], detection_data['location'])
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()

def get_detections_by_date(date: str = None, db_path: str = DB_PATH) -> List[Dict]:
    """Get all detections grouped by date"""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        if date:
            cur.execute('SELECT * FROM detections WHERE date = ? ORDER BY timestamp DESC', (date,))
        else:
            cur.execute('SELECT * FROM detections ORDER BY date DESC, timestamp DESC')
        return [dict(row) for row in cur.fetchall()]
    finally:
        conn.close()

def store_helmet_violation(violation_data: Dict, db_path: str = DB_PATH) -> int:
    """Store helmet violation with date information"""
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            'INSERT INTO helmet_violations (image_path, timestamp, date, location, confidence) VALUES (?, ?, ?, ?, ?)',
            (violation_data['image_path'], violation_data['timestamp'], violation_data['date'], 
             violation_data['location'], violation_data.get('confidence', 0.0))
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()

def get_helmet_violations_by_date(date: str = None, db_path: str = DB_PATH) -> List[Dict]:
    """Get all helmet violations grouped by date"""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        if date:
            cur.execute('SELECT * FROM helmet_violations WHERE date = ? ORDER BY timestamp DESC', (date,))
        else:
            cur.execute('SELECT * FROM helmet_violations ORDER BY date DESC, timestamp DESC')
        return [dict(row) for row in cur.fetchall()]
    finally:
        conn.close()

def clear_all_detections(db_path: str = DB_PATH) -> None:
    """Clear all stored detections and helmet violations"""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute('DELETE FROM detections')
        conn.execute('DELETE FROM helmet_violations')
        conn.commit()
    finally:
        conn.close()


def get_violations(limit: int = 100, db_path: str = DB_PATH) -> List[Dict]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        cur.execute('SELECT * FROM violations ORDER BY id DESC LIMIT ?', (limit,))
        rows = cur.fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_stats(db_path: str = DB_PATH) -> Dict[str, int]:
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute('SELECT violation_type, COUNT(*) FROM violations GROUP BY violation_type')
        counts = {row[0]: row[1] for row in cur.fetchall()}
        cur.execute('SELECT COUNT(*) FROM violations')
        total = cur.fetchone()[0]
        counts['total_violations'] = total
        return counts
    finally:
        conn.close()


def get_violation_stats(db_path: str = DB_PATH) -> Dict[str, int]:
    """Compatibility wrapper for violation statistics used by app.py.
    Returns the same structure as get_stats().
    """
    return get_stats(db_path)

# New helpers for clearing specific violations by type
def get_violations_by_types(types: List[str], db_path: str = DB_PATH) -> List[Dict]:
    """Retrieve violations filtered by types."""
    if not types:
        return []
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        placeholders = ','.join(['?'] * len(types))
        query = f'SELECT * FROM violations WHERE violation_type IN ({placeholders})'
        cur = conn.cursor()
        cur.execute(query, tuple(types))
        rows = cur.fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()

def clear_violations_by_types(types: List[str], db_path: str = DB_PATH) -> None:
    """Delete violations filtered by types."""
    if not types:
        return
    conn = sqlite3.connect(db_path)
    try:
        placeholders = ','.join(['?'] * len(types))
        query = f'DELETE FROM violations WHERE violation_type IN ({placeholders})'
        conn.execute(query, tuple(types))
        conn.commit()
    finally:
        conn.close()

def update_violation_status_by_ids(ids: List[int], status: str, db_path: str = DB_PATH) -> int:
    """Update notification_status for specific violation IDs. Returns number of rows updated."""
    if not ids:
        return 0
    conn = sqlite3.connect(db_path)
    try:
        placeholders = ','.join(['?'] * len(ids))
        query = f'UPDATE violations SET notification_status = ? WHERE id IN ({placeholders})'
        cur = conn.cursor()
        cur.execute(query, (status, *ids))
        conn.commit()
        return cur.rowcount if hasattr(cur, 'rowcount') else len(ids)
    finally:
        conn.close()

def get_violations_by_ids(ids: List[int], db_path: str = DB_PATH) -> List[Dict]:
    """Retrieve violations by specific IDs."""
    if not ids:
        return []
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        placeholders = ','.join(['?'] * len(ids))
        query = f'SELECT * FROM violations WHERE id IN ({placeholders})'
        cur = conn.cursor()
        cur.execute(query, tuple(ids))
        rows = cur.fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()