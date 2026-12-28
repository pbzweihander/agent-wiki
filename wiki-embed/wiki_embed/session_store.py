"""Private files behind session search: the CLI's database and a vector cache.

Nothing here logs or raises message text. SQLite errors can quote row values, so
callers only ever see a SessionError with a fixed description.
"""
from contextlib import closing, contextmanager
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sqlite3
import stat
import zlib

import numpy as np

from .core import state_dir

CACHE_VERSION = 1
SIDECARS = ("-wal", "-shm", "-journal")


class SessionError(RuntimeError):
    """A fixed, non-sensitive description that is safe to log and return."""


def hash_field(digest, value):
    digest.update(len(value).to_bytes(8, "big"))
    digest.update(value)


@dataclass(frozen=True)
class Message:
    id: int
    harness: bytes
    session: bytes
    uuid: bytes
    ts: bytes
    role: bytes
    project: bytes
    text: bytes

    def digest(self, scope):
        """The digest in the CLI's message reference, as raw bytes."""
        digest = scope.copy()
        for value in (self.harness, self.session, self.uuid, self.ts, self.role, self.text):
            hash_field(digest, value)
        return digest.digest()


def reference(message, digest):
    return f"v1~{message.id}~{message.ts.decode('utf-8')}~{digest.hex()}"


def _check_file(path):
    # lstat only: opening and closing a database file behind SQLite's back would
    # drop every POSIX lock that this process holds on it.
    meta = path.lstat()
    if not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.geteuid() or meta.st_mode & 0o022:
        raise SessionError("session index is not a private file")
    return meta


def _check_sidecars(path):
    result = {}
    for suffix in SIDECARS:
        try:
            result[suffix] = _check_file(Path(f"{path}{suffix}"))
        except FileNotFoundError:
            pass
    return result


def _check_directory(path):
    meta = path.lstat()
    if not stat.S_ISDIR(meta.st_mode) or meta.st_uid != os.geteuid() or meta.st_mode & 0o022:
        raise SessionError("session state directory is not private")


class SessionDb:
    """Short read-only transactions on sessions.sqlite. Never creates or repairs it."""

    COLUMNS = "id, harness, session_id, uuid, ts, role, project, text"

    def __init__(self, root):
        self.root = Path(root)

    @property
    def path(self):
        return state_dir(self.root) / "sessions.sqlite"

    def scope(self):
        """SHA-256 state that both ends extend with the message fields."""
        digest = hashlib.sha256()
        hash_field(digest, b"agent-wiki/session/v1")
        try:
            for path in (self.root, state_dir(self.root)):
                hash_field(digest, os.fsencode(path.resolve(strict=True)))
        except (OSError, RuntimeError, ValueError):
            raise SessionError("session index is unavailable") from None
        return digest

    @contextmanager
    def _errors(self):
        try:
            yield
        except SessionError:
            raise
        except sqlite3.OperationalError as error:
            busy = getattr(error, "sqlite_errorcode", 0) & 0xff in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
            raise SessionError("session index is busy" if busy else "session index is unavailable") from None
        except (OSError, sqlite3.Error, ValueError, TypeError):
            raise SessionError("session index is unavailable") from None

    @contextmanager
    def _transaction(self):
        path = self.path
        _check_directory(path.parent)
        before = _check_file(path)
        _check_sidecars(path)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.1,
                                     isolation_level=None)) as db:
            # Invalid UTF-8 must neither raise with the text nor hide other rows.
            db.text_factory = bytes
            db.execute("PRAGMA query_only = ON")
            db.execute("PRAGMA trusted_schema = OFF")
            db.execute("BEGIN")
            # Take the shared lock now, so the stamp describes what is read.
            db.execute("SELECT count(*) FROM sqlite_master").fetchone()
            meta = _check_file(path)
            if (meta.st_dev, meta.st_ino) != (before.st_dev, before.st_ino):
                raise SessionError("session index is busy")
            wal = _check_sidecars(path).get("-wal")
            # No ctime: the CLI reapplies mode 0600 every time it opens the file.
            yield db, (meta.st_dev, meta.st_ino, meta.st_size, meta.st_mtime_ns,
                       (wal.st_ino, wal.st_size, wal.st_mtime_ns) if wal else None)

    def stamp(self):
        with self._errors(), self._transaction() as (_, stamp):
            return stamp

    def metadata(self, after, limit=4096):
        """Rows after an id without their text: (id, session, uuid, ts, role, project, bytes)."""
        with self._errors(), self._transaction() as (db, stamp):
            return db.execute(
                "SELECT id, session_id, uuid, ts, role, project, octet_length(text) FROM messages"
                " WHERE id > ? ORDER BY id LIMIT ?", (after, limit)).fetchall(), stamp

    def read(self, ids, budget=None):
        """Current rows by id. A budget in bytes stops early, after at least one row."""
        result, seen, used = {}, 0, 0
        with self._errors(), self._transaction() as (db, stamp):
            for number in ids:
                seen += 1
                row = db.execute(f"SELECT {self.COLUMNS} FROM messages WHERE id = ?", (number,)).fetchone()
                if row is not None and all(type(value) is bytes for value in row[1:]):
                    try:
                        for value in row[1:]:
                            value.decode("utf-8")
                    except UnicodeError:
                        continue
                    result[number] = Message(*row)
                    used += len(row[-1])
                    if budget is not None and used >= budget:
                        break
        return result, seen, stamp


@dataclass(frozen=True)
class Vectors:
    """One message's passages, as int8 rows with a scale each."""
    offsets: np.ndarray
    scales: np.ndarray
    data: np.ndarray


def quantize(vectors, offsets):
    # A quarter of float32, with a cosine error around 1e-3 at 1024 dimensions.
    scales = np.abs(vectors).max(axis=1) / 127
    scales[scales == 0] = 1
    data = np.rint(vectors / scales[:, None]).astype(np.int8)
    return Vectors(np.asarray(offsets, dtype=np.int32), scales.astype(np.float32), data)


class VectorCache:
    """Vectors keyed by message digest; never holds text, ids or paths.

    Used by one thread. A damaged or outdated cache is replaced; one that is not a
    private regular file is refused and left alone.
    """

    def __init__(self, root, model):
        self.root = Path(root)
        self.model = model

    @property
    def path(self):
        return state_dir(self.root) / "session-vectors.sqlite"

    def _prepare(self):
        path = self.path
        meta = path.parent.lstat()
        if not stat.S_ISDIR(meta.st_mode) or meta.st_uid != os.geteuid():
            raise SessionError("session state directory is not private")
        if meta.st_mode & 0o077:
            path.parent.chmod(0o700)
        for suffix in SIDECARS:
            try:
                sidecar = Path(f"{path}{suffix}").lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(sidecar.st_mode) or sidecar.st_uid != os.geteuid():
                raise SessionError("session vector cache is not a private file")
        # No connection of this process is open here, so closing this is harmless.
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o600)
        try:
            meta = os.fstat(fd)
            if not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.geteuid() or meta.st_nlink != 1:
                raise SessionError("session vector cache is not a private file")
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
        return path

    def _open(self, scope):
        db = sqlite3.connect(self._prepare(), timeout=1, isolation_level=None)
        try:
            db.execute("PRAGMA trusted_schema = OFF")
            db.execute("PRAGMA secure_delete = ON")
            db.execute("PRAGMA auto_vacuum = INCREMENTAL")
            db.execute("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS vectors(digest BLOB PRIMARY KEY, offsets BLOB,"
                       " scales BLOB, data BLOB, crc INTEGER)")
            expected = {"version": str(CACHE_VERSION), "model": self.model, "scope": scope}
            found = dict(db.execute("SELECT key, value FROM meta"))
            if not found:
                db.executemany("INSERT INTO meta VALUES (?, ?)", expected.items())
            elif found != expected:
                raise sqlite3.DatabaseError("incompatible session vector cache")
            return db
        except BaseException:
            db.close()
            raise

    @contextmanager
    def _errors(self):
        try:
            yield
        except SessionError:
            raise
        except (OSError, sqlite3.Error, ValueError, TypeError):
            raise SessionError("session vector cache is unavailable") from None

    def _recover(self, action):
        with self._errors():
            try:
                return action()
            except (sqlite3.DatabaseError, ValueError, TypeError) as error:
                # Locks, full disks and I/O trouble do not mean bad content.
                code = getattr(error, "sqlite_errorcode", sqlite3.SQLITE_ERROR) & 0xff
                if code not in (sqlite3.SQLITE_ERROR, sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
                    raise
                for suffix in (*SIDECARS, ""):
                    Path(f"{self.path}{suffix}").unlink(missing_ok=True)
                return action()

    def load(self, scope, store):
        """Fill the store; one bad row fails the whole cache, which is replaced."""
        def action():
            store.clear()
            with closing(self._open(scope)) as db:
                for key, offsets, scales, data, crc in db.execute(
                        "SELECT digest, offsets, scales, data, crc FROM vectors"):
                    if any(type(v) is not bytes for v in (key, offsets, scales, data)) or len(key) != 32:
                        raise ValueError("invalid cached vectors")
                    if zlib.crc32(key + offsets + scales + data) != crc:
                        raise ValueError("invalid cached vectors")
                    item = Vectors(np.frombuffer(offsets, "<i4"), np.frombuffer(scales, "<f4"),
                                   np.frombuffer(data, np.int8).reshape(len(offsets) // 4, -1))
                    if (len(item.scales) != len(item.offsets) or not item.data.size
                            or (item.offsets < 0).any() or not np.isfinite(item.scales).all()):
                        raise ValueError("invalid cached vectors")
                    store.add(key, item)
        return self._recover(action)

    def update(self, scope, added, removed):
        def rows():
            for key, item in added():
                parts = (item.offsets.astype("<i4").tobytes(), item.scales.astype("<f4").tobytes(),
                         item.data.tobytes())
                yield (key, *parts, zlib.crc32(key + b"".join(parts)))

        def action():
            with closing(self._open(scope)) as db:
                db.execute("BEGIN IMMEDIATE")
                db.executemany("DELETE FROM vectors WHERE digest = ?", ((key,) for key in removed))
                db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?, ?)", rows())
                db.execute("COMMIT")
                if removed:
                    db.execute("PRAGMA incremental_vacuum").fetchall()
        self._recover(action)
