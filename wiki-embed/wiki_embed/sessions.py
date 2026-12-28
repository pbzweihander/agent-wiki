"""Semantic search over the CLI's redacted session messages.

Requests read an immutable view and never wait for indexing. One background
thread, woken by requests, follows sessions.sqlite and embeds small batches.
"""
from collections import deque
from dataclasses import dataclass, replace
import logging
import re
import threading
import time

import numpy as np

from .core import CPU_MODEL
from .session_store import SessionDb, SessionError, VectorCache, Vectors, quantize, reference

LOG = logging.getLogger("wiki-embed")

CHUNK_CHARS = 800
CHUNK_STEP = 640
EXCERPT_CHARS = 320  # what the CLI prints from a hit's offset
# About 41,000 characters. Later text stays reachable through the CLI's BM25.
MAX_MESSAGE_CHUNKS = 64
# 1 GiB of raw int8 vectors at 1024 dimensions; newest messages are kept.
MAX_CHUNKS = 1024 * 1024
BLOCK_ROWS = 4096
SCAN_ROWS = 256  # small enough that BLAS stays on one thread and in cache

CANDIDATES = 20
RERANKED = 10
RRF_K = 60

GPU_BATCH, CPU_BATCH = 8, 1
GPU_BURST_SECONDS = 10
GPU_REST_SECONDS = 30
CPU_REST_FACTOR = 4
CPU_WINDOW_SECONDS = 600
READ_BYTES = 4 * 1024 * 1024
SAVE_SECONDS = 5
# A CLI reindex commits an empty table first, so missing messages are hidden at
# once but their vectors survive long enough to be claimed again.
ORPHAN_SECONDS = 300
VERIFY_SECONDS = 600
MAX_FAILURES = 3


class ModelFailure(RuntimeError):
    """Inference failed; the original exception may quote text and is dropped."""


def chunk_offsets(length):
    return range(0, max(length - CHUNK_CHARS, 0) + CHUNK_STEP, CHUNK_STEP) if length else range(0)


# --- ranking -----------------------------------------------------------------

_TOKEN = re.compile(r"[A-Za-z0-9_](?:[A-Za-z0-9_./:-]*[A-Za-z0-9_])?")


def identifiers(query):
    """Tokens that name one exact thing: paths, keys, versions, snake or camel case."""
    result = []
    for match in _TOKEN.finditer(query):
        token = match.group()
        technical = (re.search(r"[_./:]", token) or re.search(r"[a-z][A-Z]", token)
                     or (re.search(r"[0-9]", token) and re.search(r"[A-Za-z-]", token))
                     or ("-" in token and query[:match.start()].endswith("--")))
        if len(token) >= 3 and technical and token not in result:
            result.append(token)
    return result[:16]


def identifier_pattern(token):
    # ASCII boundaries, because a Korean particle can follow directly. A longer
    # dotted or dashed name is a different identifier; a final full stop is not.
    return re.compile(r"(?<![A-Za-z0-9_])(?<![A-Za-z0-9_][.\-])" + re.escape(token)
                      + r"(?![A-Za-z0-9_])(?![.\-][A-Za-z0-9_])", re.IGNORECASE)


def best_offset(text, patterns, terms, dense=None):
    """The passage to rerank and cite: exact identifiers, then vectors, then words."""
    offsets = chunk_offsets(len(text))
    if not offsets:
        return 0

    def around(pattern):
        # Each window overlaps the next by more than any sensible term.
        found = pattern.search(text)
        return offsets[min(found.start() // CHUNK_STEP, len(offsets) - 1)] if found else None

    def score(offset, wanted):
        return sum(p.search(text, offset, offset + CHUNK_CHARS) is not None for p in wanted)

    for wanted in (patterns, terms if dense is None else ()):
        starts = {start for start in map(around, wanted) if start is not None}
        if starts:
            if dense is not None:
                starts.add(dense)
            return max(starts, key=lambda s: (score(s, wanted), s == dense, -s))
    return dense or 0


def excerpt_offset(text, patterns, offset):
    """Where the CLI's excerpt of a passage starts, so that it shows an exact identifier.

    The passage start is kept when that already works or nothing in it matches."""
    end = min(offset + CHUNK_CHARS, len(text))
    first = None
    for pattern in patterns:
        # Two characters past the passage decide whether a name really ends there.
        for found in pattern.finditer(text, offset, end + 2):
            if found.end() > end or found.end() - found.start() > EXCERPT_CHARS:
                continue
            if found.end() <= offset + EXCERPT_CHARS:
                return offset
            if first is None or found.start() < first.start():
                first = found
            break
    if first is None:
        return offset
    # Center it, but do not run past the passage that was ranked.
    margin = (EXCERPT_CHARS - (first.end() - first.start())) // 2
    return max(offset, min(first.start() - margin, end - EXCERPT_CHARS))


@dataclass
class Candidate:
    message: object
    digest: bytes
    text: str
    offset: int
    via: str
    fused: float
    exact: int
    score: float | None = None


# --- vectors -----------------------------------------------------------------

@dataclass(frozen=True)
class View:
    """What one request searches. Published arrays are never written in place,
    apart from rows past the counts that this view already fixed."""
    blocks: tuple = ()
    chunks: int = 0
    slots: int = 0
    chunk_slot: np.ndarray = None
    chunk_offset: np.ndarray = None
    chunk_scale: np.ndarray = None
    slot_start: np.ndarray = None
    slot_id: np.ndarray = None
    slot_session: np.ndarray = None
    slot_project: np.ndarray = None
    digests: list = None
    sessions: dict = None
    projects: dict = None
    stamp: tuple | None = None
    complete: bool = False

    def search(self, query, exclude, project, limit):
        """Best passage per message: [(id, digest, offset)] by descending cosine."""
        if not self.chunks:
            return []
        allowed = self.slot_id[:self.slots] > 0
        hidden = [self.sessions[value] for value in exclude if value in self.sessions]
        if hidden:
            allowed &= ~np.isin(self.slot_session[:self.slots], hidden)
        if project is not None:
            allowed &= self.slot_project[:self.slots] == self.projects.get(project, -1)
        if not allowed.any():
            return []
        if query.shape != (self.blocks[0].shape[1],) or not np.isfinite(query).all():
            raise ModelFailure("invalid query vector")
        scores = np.empty(self.chunks, dtype=np.float32)
        buffer = np.empty((SCAN_ROWS, len(query)), dtype=np.float32)
        for start in range(0, self.chunks, SCAN_ROWS):
            end = min(start + SCAN_ROWS, self.chunks)
            first = start % BLOCK_ROWS
            part = buffer[:end - start]
            np.copyto(part, self.blocks[start // BLOCK_ROWS][first:first + end - start])
            np.dot(part, query, out=scores[start:end])
        scores *= self.chunk_scale[:self.chunks]
        best = np.full(self.slots, -np.inf, dtype=np.float32)
        np.maximum.at(best, self.chunk_slot[:self.chunks], scores)
        best[~allowed] = -np.inf
        count = min(limit, int(allowed.sum()))
        top = np.argpartition(-best, count - 1)[:count]
        result = []
        for slot in sorted(top.tolist(), key=lambda s: (-best[s], self.slot_id[s])):
            start = self.slot_start[slot]
            end = self.slot_start[slot + 1] if slot + 1 < self.slots else self.chunks
            chunk = start + int(np.argmax(scores[start:end]))
            result.append((int(self.slot_id[slot]), self.digests[slot], int(self.chunk_offset[chunk])))
        return result


def _room(array, used, extra, dtype):
    if array is not None and len(array) >= used + extra:
        return array
    grown = np.zeros(max(1024, used + extra, 2 * used), dtype=dtype)
    if used:
        grown[:used] = array[:used]
    return grown


class VectorStore:
    """Append-only blocks. Only the indexing thread mutates it."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.view = View(digests=[], sessions={}, projects={})
        self.slot = {}

    def add(self, digest, vectors, row=None):
        v = self.view
        count = len(vectors.offsets)
        if v.blocks and vectors.data.shape[1] != v.blocks[0].shape[1]:
            raise ValueError("inconsistent vector size")
        blocks, done = list(v.blocks), 0
        while done < count:
            first = (v.chunks + done) % BLOCK_ROWS
            if first == 0:
                blocks.append(np.empty((BLOCK_ROWS, vectors.data.shape[1]), dtype=np.int8))
            size = min(BLOCK_ROWS - first, count - done)
            blocks[-1][first:first + size] = vectors.data[done:done + size]
            done += size
        arrays = {}
        for name, dtype, values in (("chunk_slot", np.int32, v.slots),
                                    ("chunk_offset", np.int32, vectors.offsets),
                                    ("chunk_scale", np.float32, vectors.scales)):
            arrays[name] = _room(getattr(v, name), v.chunks, count, dtype)
            arrays[name][v.chunks:v.chunks + count] = values
        identity = self._identity(row)
        for name, dtype, value in (("slot_start", np.int64, v.chunks), ("slot_id", np.int64, identity[0]),
                                   ("slot_session", np.int32, identity[1]),
                                   ("slot_project", np.int32, identity[2])):
            arrays[name] = _room(getattr(v, name), v.slots, 1, dtype)
            arrays[name][v.slots] = value
        v.digests.append(digest)
        self.slot[digest] = v.slots
        self.view = replace(v, blocks=tuple(blocks), chunks=v.chunks + count, slots=v.slots + 1,
                            **arrays)

    def _identity(self, row):
        if row is None:
            return 0, -1, -1
        v = self.view
        return (row.id, v.sessions.setdefault(row.session, len(v.sessions)),
                v.projects.setdefault(row.project, len(v.projects)))

    def assign(self, rows):
        """Point every vector at its current row; those without one are hidden."""
        v = replace(self.view, sessions={}, projects={})
        self.view = v
        if not v.slots:
            return
        values = [self._identity(rows.get(digest)) for digest in v.digests]
        ids, sessions, projects = zip(*values)
        self.view = replace(v, slot_id=np.array(ids, np.int64), slot_session=np.array(sessions, np.int32),
                            slot_project=np.array(projects, np.int32))

    def remove(self, digests, rows):
        """Rebuild without some vectors. Old views stay valid for their requests."""
        old = self.view
        self.clear()
        for slot, digest in enumerate(old.digests):
            if digest not in digests:
                self.add(digest, self.get(old, slot), rows.get(digest))

    @staticmethod
    def get(view, slot):
        start = int(view.slot_start[slot])
        end = int(view.slot_start[slot + 1]) if slot + 1 < view.slots else view.chunks
        data = np.stack([view.blocks[i // BLOCK_ROWS][i % BLOCK_ROWS] for i in range(start, end)])
        return Vectors(view.chunk_offset[start:end], view.chunk_scale[start:end], data)


# --- index -------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Row:
    id: int
    digest: bytes
    session: bytes
    project: bytes
    ts: bytes
    chunks: int
    truncated: bool


@dataclass
class Work:
    """Messages being embedded. Finished batches survive a change of tier."""
    rows: list
    offsets: list
    texts: list
    vectors: list


class SessionIndex:
    """`host` lends models: encode_sessions(texts) returns None without a tier."""

    def __init__(self, root, host, clock=time.monotonic):
        self.db = SessionDb(root)
        self.cache = VectorCache(root, CPU_MODEL)
        self.host = host
        self.clock = clock
        self.cond = threading.Condition()
        self.gate = threading.BoundedSemaphore(2)
        self.requested = False
        self.stopped = False
        self.last_request = float("-inf")
        self.view = View()
        # Everything below belongs to the indexing thread.
        self.vectors = VectorStore()
        self.meta = {}     # id -> hash of its metadata
        self.rows = {}     # id -> Row
        self.wanted = {}   # digest -> Row, within the size limit
        self.pending = deque()
        self.failures = {}
        self.orphans = {}  # digest -> when it went missing
        self.unsaved = set()
        self.unpruned = set()
        self.work = None
        self.loaded = self.stale = False
        self.verify = True
        self.verified_at = self.synced_at = float("-inf")
        self.stamp = None
        self.limited = False
        self.saved_at = float("-inf")
        self.rest_until = float("-inf")
        self.gpu_busy = 0.0
        self.gpu_rest = None
        self.retries = 0

    # Requests

    def wake(self, verify=False):
        with self.cond:
            self.requested = True
            self.last_request = self.clock()
            self.verify = self.verify or verify
            self.cond.notify_all()

    def stop(self):
        with self.cond:
            self.stopped = True
            self.cond.notify_all()

    def check_scope(self, claimed):
        scope = self.db.scope()
        if scope.hexdigest() != claimed:
            raise SessionError("session scope mismatch")
        return scope

    def search(self, request, scope, encode, rerank=None):
        """`encode` and `rerank` run a model; no transaction or lock is held meanwhile."""
        query = request["query"]
        exclude = {value.encode() for value in request["exclude"]}
        project = None if request["project"] is None else request["project"].encode()
        view = self.view
        dense = []
        if view.chunks:
            # Spare rows replace any that changed since the view was built.
            dense = view.search(np.asarray(encode(query), dtype=np.float32), exclude, project, 2 * CANDIDATES)
        lexical = {number: rank for rank, number in enumerate(request["lexical"], 1)}
        rows, _, stamp = self.db.read(dict.fromkeys([*(d[0] for d in dense), *lexical]))
        rows = {number: row for number, row in rows.items()
                if row.session not in exclude and project in (None, row.project)}
        digests = {number: row.digest(scope) for number, row in rows.items()}
        current = [(number, offset) for number, digest, offset in dense if digests.get(number) == digest]
        if any(number in digests and digests[number] != digest for number, digest, _ in dense):
            # The database changed under the index, or an edit kept its metadata.
            self.wake(verify=True)
        ranks = {number: (rank, offset) for rank, (number, offset) in enumerate(current[:CANDIDATES], 1)}
        patterns = [identifier_pattern(token) for token in identifiers(query)]
        words = dict.fromkeys(word for word in re.findall(r"\w+", query) if len(word) > 1)
        terms = [re.compile(re.escape(word), re.IGNORECASE) for word in list(words)[:32]]
        candidates = []
        for number in dict.fromkeys([*ranks, *lexical]):
            if number not in rows:
                continue
            text = rows[number].text.decode("utf-8")
            rank, offset = ranks.get(number, (None, None))
            fused = sum(1 / (RRF_K + r) for r in (rank, lexical.get(number)) if r is not None)
            via = "both" if rank and number in lexical else "dense" if rank else "bm25"
            exact = sum(p.search(text) is not None for p in patterns)
            candidates.append(Candidate(rows[number], digests[number], text,
                                        best_offset(text, patterns, terms, offset), via, fused, exact))
        candidates.sort(key=lambda c: (-c.exact, -c.fused, c.message.id))
        mode = "dense" if ranks else "bm25"
        head = candidates[:RERANKED]
        if rerank is not None and head:
            scores = np.asarray(rerank(query, [c.text[c.offset:c.offset + CHUNK_CHARS] for c in head]))
            if scores.shape != (len(head),) or not np.isfinite(scores).all():
                raise ModelFailure("invalid reranker scores")
            for candidate, score in zip(head, scores):
                candidate.score = float(score)
            # A cross-encoder must not bury a message with the exact identifier.
            head.sort(key=lambda c: (-c.exact, -c.score, -c.fused, c.message.id))
            candidates[:RERANKED] = head
            mode = "reranked"
        candidates = candidates[:request["n"]]
        latest = self.db.stamp()
        if latest != stamp:
            rows, _, latest = self.db.read([c.message.id for c in candidates])
            candidates = [c for c in candidates if c.message.id in rows
                          and rows[c.message.id].project == c.message.project
                          and rows[c.message.id].digest(scope) == c.digest]
        return {"mode": mode, "partial": not (view.complete and view.stamp == latest),
                "hits": [{"id": c.message.id, "ref": reference(c.message, c.digest),
                          "offset": excerpt_offset(c.text, patterns, c.offset), "via": c.via, "reranked": c.score is not None} for c in candidates]}

    # Indexing thread

    def run(self):
        delay = None
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.stopped or self.requested, timeout=delay)
                if self.stopped:
                    break
                requested, self.requested = self.requested, False
            try:
                delay = self.step(requested)
                self.retries = 0
            except SessionError as error:
                delay = self._failed(str(error))
            except Exception as error:
                # The message or traceback could carry conversation text.
                delay = self._failed(type(error).__name__)
        self._save_quietly()

    def _failed(self, reason):
        self.retries += 1
        self.stale = True
        if self.retries == 1:
            LOG.warning("Session index: %s", reason)
        self._save_quietly()
        # A missing database only comes back through the CLI, which then asks again.
        return min(5 * self.retries, 60) if self.retries <= 5 else None

    def _save_quietly(self):
        try:
            self._save()
        except SessionError as error:
            LOG.warning("Session index: %s", error)

    def step(self, requested=False):
        """Do one bounded piece of work and return the delay before the next."""
        scope = self.db.scope()
        if not self.loaded:
            try:
                self.cache.load(scope.hexdigest(), self.vectors)
            except SessionError as error:
                # Search still works from memory when nothing can be persisted.
                LOG.warning("Session index: %s", error)
                self.vectors.clear()
            self.loaded = True
        # An index that keeps changing must not turn into a busy loop of scans.
        if requested or (self.stale and self.clock() - self.synced_at >= 0.5):
            self._sync(scope)
        self._prune()
        delay = self._embed(scope)
        if delay is None or self.clock() - self.saved_at >= SAVE_SECONDS:
            self._save_quietly()
        if self.stale:
            return min(delay, 0.5) if delay is not None else 0.5
        if delay is None and self.orphans:
            return max(0.0, min(self.orphans.values()) + ORPHAN_SECONDS - self.clock())
        return delay

    def _publish(self):
        # Skipped, oversized and overflowing messages keep the index partial.
        complete = not (self.pending or self.work or self.limited or self.stale) and self.stamp is not None
        self.view = replace(self.vectors.view, stamp=self.stamp, complete=complete)

    def _sync(self, scope):
        self.synced_at = self.clock()
        before = self.db.stamp()
        with self.cond:
            forced, self.verify = self.verify, False
        if before == self.stamp and not forced:
            self.stale = False
            self._publish()
            return
        verify = forced or self.clock() - self.verified_at >= VERIFY_SECONDS
        try:
            meta, after = {}, 0
            while True:
                page, _ = self.db.metadata(after)
                for row in page:
                    meta[row[0]] = hash(row[1:])
                if not page or self.stopped:
                    break
                after = page[-1][0]
            rows = {} if verify else {n: self.rows[n] for n, value in meta.items()
                                      if n in self.rows and self.meta.get(n) == value}
            missing = [number for number in meta if number not in rows]
            while missing and not self.stopped:
                found, seen, _ = self.db.read(missing[:1000], READ_BYTES)
                del missing[:seen]
                for number, m in found.items():
                    count = len(chunk_offsets(len(m.text.decode("utf-8"))))
                    rows[number] = Row(number, m.digest(scope), m.session, m.project, m.ts,
                                       min(count, MAX_MESSAGE_CHUNKS), count > MAX_MESSAGE_CHUNKS)
            stable = self.db.stamp() == before and not self.stopped
        except BaseException:
            with self.cond:
                self.verify = self.verify or forced
            raise
        if verify and stable:
            self.verified_at = self.clock()
        self.meta, self.rows = meta, rows
        self.stamp, self.stale = (before, False) if stable else (None, True)
        if verify and not stable:
            with self.cond:
                self.verify = True
        # Newest first, both for the size limit and for what to embed next.
        self.wanted, self.limited, total = {}, False, 0
        self.pending.clear()
        # Work in progress finishes, or queues its rows again, by itself.
        working = {row.digest for row in self.work.rows} if self.work else set()
        for row in sorted(rows.values(), key=lambda r: (r.ts, r.id), reverse=True):
            if not row.chunks:
                continue
            if total + row.chunks > MAX_CHUNKS:
                self.limited = True
                break
            total += row.chunks
            self.limited = self.limited or row.truncated
            if row.digest in self.wanted:
                continue
            self.wanted[row.digest] = row
            if row.digest not in self.vectors.slot and row.digest not in working:
                if self.failures.get(row.digest, 0) >= MAX_FAILURES:
                    self.limited = True
                else:
                    self.pending.append(row)
        self.vectors.assign(self.wanted)
        now = self.clock()
        self.orphans = {digest: self.orphans.get(digest, now)
                        for digest in self.vectors.slot if digest not in self.wanted}
        self._publish()
        LOG.info("session index: %d messages, %d pending", len(rows), len(self.pending))

    def _prune(self):
        now = self.clock()
        expired = {digest for digest, since in self.orphans.items() if now - since >= ORPHAN_SECONDS}
        if not expired or self.stale:
            return
        # Confirm against the database as it is now, not as last requested.
        if self.db.stamp() != self.stamp:
            self.stale = True
            return
        self.vectors.remove(expired, self.wanted)
        for digest in expired:
            del self.orphans[digest]
            self.unsaved.discard(digest)
        self.unpruned |= expired
        self._publish()

    def _save(self):
        if not self.unsaved and not self.unpruned:
            return
        self.saved_at = self.clock()
        view, slot = self.vectors.view, self.vectors.slot
        self.cache.update(self.db.scope().hexdigest(),
                          lambda: ((digest, self.vectors.get(view, slot[digest])) for digest in self.unsaved),
                          self.unpruned)
        self.unsaved, self.unpruned = set(), set()

    def _next_work(self, scope):
        rows, chunks = [], 0
        while self.pending and chunks < GPU_BATCH:
            row = self.pending[0]
            retried = row.digest in self.failures
            if retried and rows:
                break
            rows.append(self.pending.popleft())
            chunks += row.chunks
            if retried:
                break
        try:
            found, _, _ = self.db.read([row.id for row in rows])
        except SessionError:
            self.pending.extendleft(reversed(rows))
            raise
        work = Work([], [], [], [])
        for row in rows:
            message = found.get(row.id)
            if message is None or message.digest(scope) != row.digest:
                # A verified resync decides what replaced it.
                with self.cond:
                    self.verify = True
                self.stale = True
                continue
            text = message.text.decode("utf-8")
            offsets = chunk_offsets(len(text))[:MAX_MESSAGE_CHUNKS]
            work.rows.append(row)
            work.offsets.append(offsets)
            work.texts.extend(text[start:start + CHUNK_CHARS] for start in offsets)
        return work if work.rows else None

    def _embed(self, scope):
        if self.work is None and not self.pending:
            return None
        now = self.clock()
        if now < self.rest_until:
            return self.rest_until - now
        if self.gpu_rest is not None:
            # Our own load hides everyone else's, so stop until the policy has
            # seen the card without us before starting another burst.
            if self.host.gpu_quiet_since(self.gpu_rest) or now - self.gpu_rest >= GPU_REST_SECONDS:
                self.gpu_rest = None
            else:
                return 0.5
        tier = self.host.session_tier()
        if tier is None:
            return 1.0
        if tier == "cpu" and now - self.last_request >= CPU_WINDOW_SECONDS:
            return None
        if self.work is None:
            self.work = self._next_work(scope)
            if self.work is None:
                self._publish()
                return 0.0
        work = self.work
        done = sum(map(len, work.vectors))
        batch = work.texts[done:done + (GPU_BATCH if tier == "gpu" else CPU_BATCH)]
        try:
            encoded = self.host.encode_sessions(tier, batch)
            if encoded is None:
                return 0.2
            vectors, seconds = encoded
            vectors = np.asarray(vectors, dtype=np.float32)
            width = (work.vectors or self.vectors.view.blocks or (vectors,))[0].shape[-1]
            if vectors.shape != (len(batch), width) or not width or not np.isfinite(vectors).all():
                raise ModelFailure("invalid passage vectors")
            work.vectors.append(vectors)
            if done + len(batch) == len(work.texts):
                self._finish(work)
        except ModelFailure:
            self.work = None
            for row in work.rows:
                self.failures[row.digest] = self.failures.get(row.digest, 0) + 1
                if self.failures[row.digest] < MAX_FAILURES:
                    self.pending.append(row)
                else:
                    self.limited = True
            self._publish()
            LOG.warning("Session index: %s embedding failed", tier)
            return 5.0
        if tier == "gpu":
            self.gpu_busy += seconds
            if self.gpu_busy >= GPU_BURST_SECONDS:
                self.gpu_busy, self.gpu_rest = 0.0, self.clock()
        else:
            self.rest_until = self.clock() + CPU_REST_FACTOR * seconds
        return 0.0

    def _finish(self, work):
        vectors, first = np.concatenate(work.vectors), 0
        for row, offsets in zip(work.rows, work.offsets):
            item = quantize(vectors[first:first + len(offsets)], offsets)
            first += len(offsets)
            current = self.wanted.get(row.digest)
            if current is not None and row.digest not in self.vectors.slot:
                self.vectors.add(row.digest, item, current)
                self.unsaved.add(row.digest)
            self.failures.pop(row.digest, None)
        self.work = None
        self._publish()
        if not self.pending:
            LOG.info("session index: %d passages ready", self.vectors.view.chunks)
