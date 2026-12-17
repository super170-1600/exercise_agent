"""Durable content-addressed responses and run usage, without credentials."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
import threading


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class CallStore:
    """SQLite transactions serialize equal requests across threads/processes.

    A crash after the provider charges but before commit can still repeat a
    request. This store cannot provide remote exactly-once semantics.
    """
    def __init__(self, path):
        self.path = Path(path)

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, scope TEXT, metric TEXT, value REAL)')

    def connect(self):
        return sqlite3.connect(self.path, timeout=600)

    @contextmanager
    def transaction(self):
        self.initialize()
        db = self.connect()
        try:
            db.execute('BEGIN IMMEDIATE')
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def get(db, key):
        row = db.execute('SELECT value FROM cache WHERE key=?', (key,)).fetchone()
        return json.loads(row[0]) if row else None

    @staticmethod
    def put(db, key, value):
        db.execute('INSERT OR REPLACE INTO cache VALUES (?,?)',
                   (key, json.dumps(value, ensure_ascii=False)))


class UsageAccounting:
    """Thread-safe counters; API attempts are physical requests, cache hits are not."""
    def __init__(self):
        self._lock = threading.Lock()
        self.groups = {}

    def add(self, scope, metric, value=1):
        key = json.dumps(scope or {}, sort_keys=True)
        with self._lock:
            group = self.groups.setdefault(key, {})
            group[metric] = group.get(metric, 0) + value

    def snapshot(self):
        with self._lock:
            groups = {k: dict(v) for k, v in self.groups.items()}
        total = {}
        for group in groups.values():
            for key, value in group.items():
                total[key] = total.get(key, 0) + value
        for group in [total, *groups.values()]:
            accepted = group.get('accepted', 0)
            calls = group.get('generation_calls', 0) + group.get('judge_calls', 0)
            group['api_calls_per_accepted'] = calls / accepted if accepted else None
            group['tokens_per_accepted'] = group.get('total_tokens', 0) / accepted if accepted else None
        return {'total': total, 'groups': groups}
