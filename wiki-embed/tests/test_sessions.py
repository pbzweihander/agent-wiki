from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import socket
import sqlite3
import stat
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from wiki_embed import sessions
from wiki_embed.core import CPU_MODEL, GPU_MODEL, cache_path, state_dir
from wiki_embed.daemon import Daemon, Server, Tier
from wiki_embed.policy import Reading
from wiki_embed.protocol import MAX_LINE, decode_request, encode_message
from wiki_embed.session_store import SessionError, Vectors, quantize
from wiki_embed.sessions import (CHUNK_CHARS, CHUNK_STEP, MAX_MESSAGE_CHUNKS, ModelFailure, SessionIndex,
                                 EXCERPT_CHARS, VectorStore, best_offset, chunk_offsets, excerpt_offset,
                                 identifier_pattern, identifiers)

SECRET = "zebra-canary"
# Copied from agent-wiki/src/sessions.rs, including the late columns.
SCHEMA = """
create table messages(id integer primary key, session_id text, uuid text, ts text, role text,
  project text, branch text, path text, text text);
create index messages_session_ts on messages(session_id, ts, id);
alter table messages add column harness text not null default 'claude';
alter table messages add column originator text not null default '';
alter table messages add column source text not null default '';
create unique index messages_uuid on messages(uuid);
"""
TOPICS = {"cache": 0, "캐시": 0, "network": 1, "네트워크": 1, "pierogi": 2}


class FakeModel:
    """Each topic word is one axis, so a query matches passages in any language."""

    def __init__(self, tier="cpu"):
        self.name = GPU_MODEL if tier == "gpu" else CPU_MODEL
        self.encoded, self.queries, self.reranked = [], [], []
        self.closed = False
        self.fail_encode = self.fail_query = self.fail_rerank = None
        self.scores = None

    def vector(self, text):
        result = np.full(8, 0.01, dtype=np.float32)
        for word, axis in TOPICS.items():
            if word in text.lower():
                result[axis] = 1
        return result / np.linalg.norm(result)

    def encode_passages(self, texts):
        if self.fail_encode:
            self.fail_encode(texts)
        self.encoded.extend(texts)
        return np.stack([self.vector(text) for text in texts])

    def encode_query(self, query):
        self.queries.append(query)
        if self.fail_query:
            raise self.fail_query
        return self.vector(query)

    def rerank(self, query, texts):
        self.reranked.append(list(texts))
        if self.fail_rerank:
            raise self.fail_rerank
        if self.scores:
            return np.array([self.scores(text) for text in texts], dtype=np.float32)
        return -np.arange(len(texts), dtype=np.float32)

    def close(self):
        self.closed = True


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class SessionCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name).resolve()
        environment = {"HOME": str(self.home)}
        patcher = patch.dict(os.environ, environment, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.root = self.home / "wiki"
        (self.root / "pages/knowledge").mkdir(parents=True)
        self.state = state_dir(self.root)
        self.state.mkdir(mode=0o700)
        self.path = self.state / "sessions.sqlite"
        self.cache = self.state / "session-vectors.sqlite"
        self.create()
        self.clock = Clock()
        self.model = FakeModel()
        self.daemon = self.new_daemon(self.model)

    def create(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript(SCHEMA)
        self.path.chmod(0o600)

    def new_daemon(self, cpu=None, gpu=None):
        daemon = Daemon(self.root, no_gpu=True)
        daemon.sessions.clock = self.clock
        if cpu:
            daemon.cpu = Tier("cpu", cpu)
        if gpu:
            daemon.gpu = Tier("gpu", gpu)
            daemon.gpu_wanted.set()
        return daemon

    def execute(self, sql, *args):
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(sql, args).fetchall()

    def add(self, text, session="s1", project="alpha", harness="claude", role="user", ts=None, uuid=None):
        with closing(sqlite3.connect(self.path)) as db, db:
            number = db.execute("select coalesce(max(id), 0) + 1 from messages").fetchone()[0]
            ts = ts or f"2026-01-01T{number // 3600 % 24:02}:{number // 60 % 60:02}:{number % 60:02}.000Z"
            db.execute("insert into messages(id, session_id, uuid, ts, role, project, branch, path, text, harness)"
                       " values (?,?,?,?,?,?,'','/private/path',?,?)",
                       (number, session, uuid or f"u{number}", ts, role, project, text, harness))
        return number

    def scope(self, root=None, state=None):
        digest = hashlib.sha256()
        for value in (b"agent-wiki/session/v1", os.fsencode(root or self.root), os.fsencode(state or self.state)):
            digest.update(len(value).to_bytes(8, "big") + value)
        return digest

    def reference(self, number):
        row = self.execute("select harness, session_id, uuid, ts, role, text from messages where id = ?", number)[0]
        digest = self.scope()
        for value in row:
            value = value.encode()
            digest.update(len(value).to_bytes(8, "big") + value)
        return f"v1~{number}~{row[3]}~{digest.hexdigest()}"

    def request(self, query, lexical=(), exclude=(), project=None, n=40, scope=None):
        return decode_request(encode_message({
            "op": "session_search", "query": query, "scope": scope or self.scope().hexdigest(),
            "lexical": list(lexical), "exclude": list(exclude), "project": project, "n": n}))

    def search(self, *args, daemon=None, **kwargs):
        response = (daemon or self.daemon).handle(self.request(*args, **kwargs))
        self.assertEqual(set(response), {"ok", "tier", "results"})
        self.assertEqual(set(response["results"]), {"mode", "partial", "hits"})
        for hit in response["results"]["hits"]:
            self.assertEqual(set(hit), {"id", "ref", "offset", "via", "reranked"})
        return response["results"]

    def ids(self, *args, **kwargs):
        return [hit["id"] for hit in self.search(*args, **kwargs)["hits"]]

    def drain(self, daemon=None, requested=True):
        """Run the indexing thread's steps with its waits on a fake clock."""
        index = (daemon or self.daemon).sessions
        if requested:
            index.wake()
        for _ in range(5000):
            delay = index.step(requested)
            requested = False
            if delay is None or (not index.pending and index.work is None and not index.stale):
                index._save()
                return index
            self.clock.now += delay
        self.fail("indexing did not settle")

    def cached(self):
        with closing(sqlite3.connect(self.cache)) as db:
            return {row[0] for row in db.execute("select digest from vectors")}


class ProtocolTests(SessionCase):
    def test_limits_and_types(self):
        valid = {"op": "session_search", "query": "q", "scope": "0" * 64, "lexical": [2, 1],
                 "exclude": [], "project": None, "n": 40}
        self.assertEqual(decode_request(encode_message(valid | {"path": "/etc/passwd"})), valid)
        self.assertEqual(decode_request(encode_message(valid | {"lexical": list(range(1, 21)), "exclude": ["a"] * 4,
                                                                "project": ""}))["project"], "")
        bad = [("query", v) for v in (None, "", "  ", 3, "\ud800")]
        bad += [("scope", v) for v in (None, "0" * 63, "A" * 64, "0" * 64 + "\n")]
        bad += [("lexical", v) for v in (None, [0], [-1], [True], [1.0], ["1"], [1, 1], [2 ** 63], list(range(1, 22)))]
        bad += [("exclude", v) for v in (None, "a", [1], ["a"] * 5, ["\udfff"])]
        bad += [("project", v) for v in (1, ["a"], "\ud800")]
        bad += [("n", v) for v in (None, 0, 41, True, 1.0, "3")]
        for key, value in bad:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError) as caught:
                decode_request((json.dumps(valid | {key: value}) + "\n").encode())
            self.assertTrue(str(caught.exception).startswith(key))
        for key in valid:
            if key != "op":
                with self.subTest(missing=key), self.assertRaises(ValueError):
                    decode_request(encode_message({k: v for k, v in valid.items() if k != key}))

    def test_scope_mismatch_is_refused_without_reading(self):
        number = self.add("cache")
        for scope in (self.scope(root=self.home / "other").hexdigest(), self.scope(state="/x").hexdigest(), "0" * 64):
            with self.assertRaisesRegex(SessionError, "^session scope mismatch$"):
                self.search("cache", [number], scope=scope)
        self.assertEqual(self.model.queries, [])

    def test_scope_resolves_aliases(self):
        number = self.add("cache")
        alias = self.home / "alias"
        alias.symlink_to(self.root)
        with patch.dict(os.environ, {"AGENT_WIKI_STATE_DIR": str(self.home / "alias/../wiki-state")}):
            daemon = Daemon(alias, no_gpu=True)
            daemon.cpu = Tier("cpu", self.model)
            self.assertEqual(self.ids("cache", [number], daemon=daemon), [number])


class ChunkTests(unittest.TestCase):
    def test_windows_cover_everything_and_overlap(self):
        for length, expected in ((0, []), (1, [0]), (800, [0]), (801, [0, 640]), (1440, [0, 640]),
                                 (1441, [0, 640, 1280])):
            self.assertEqual(list(chunk_offsets(length)), expected)
        self.assertGreater(CHUNK_CHARS, CHUNK_STEP)

    def test_identifiers_and_boundaries(self):
        self.assertEqual(identifiers("왜 journal.max_bytes를 cache_v2.sqlite 로? 2026-12-27 readOnly --no-semantic"),
                         ["journal.max_bytes", "cache_v2.sqlite", "2026-12-27", "readOnly", "no-semantic"])
        self.assertEqual(identifiers("a well-known plain question. 한국어"), [])
        pattern = identifier_pattern("cache_v2.sqlite")
        for text in ("cache_v2.sqlite를", "(cache_v2.sqlite)", "open cache_v2.sqlite.", "/a/cache_v2.sqlite", "CACHE_V2.SQLITE"):
            self.assertTrue(pattern.search(text), text)
        for text in ("cache_v2.sqlite3", "cache_v2.sqlite.bak", "my-cache_v2.sqlite", "cache_v2_sqlite", "xcache_v2.sqlite"):
            self.assertFalse(pattern.search(text), text)
        self.assertTrue(identifier_pattern("no-semantic").search("use --no-semantic here"))

    def test_best_offset_counts_characters(self):
        text = "가" * 1500 + " journal.max_bytes " + "나" * 1500
        patterns = [identifier_pattern("journal.max_bytes")]
        offset = best_offset(text, patterns, [], dense=0)
        self.assertEqual(offset, 1280)
        self.assertIn("journal.max_bytes", text[offset:offset + CHUNK_CHARS])
        self.assertEqual(best_offset(text, patterns, [], dense=1280), 1280)
        self.assertEqual(best_offset(text, [], [], dense=640), 640)
        self.assertEqual(best_offset(text, [], []), 0)


class ExcerptTests(unittest.TestCase):
    TOKEN = "cache_v2.sqlite"

    def offset(self, text, start=0, tokens=(TOKEN,)):
        result = excerpt_offset(text, [identifier_pattern(token) for token in tokens], start)
        self.assertTrue(start <= result < min(start + CHUNK_CHARS, len(text)))
        return result

    def place(self, position, length=2000, token=TOKEN, fill="🌊"):
        return fill * position + token + fill * (length - position - len(token))

    def test_every_position_in_a_passage(self):
        size = len(self.TOKEN)
        for start in (0, 640):
            for position in range(CHUNK_CHARS + 1):
                text = self.place(start + position)
                result = self.offset(text, start)
                if position + size <= EXCERPT_CHARS or position + size > CHUNK_CHARS:
                    self.assertEqual(result, start, position)
                else:
                    self.assertIn(self.TOKEN, text[result:result + EXCERPT_CHARS], position)
                    self.assertLessEqual(result + EXCERPT_CHARS, start + CHUNK_CHARS)

    def test_match_at_the_end_of_a_short_last_passage(self):
        text = "가" * 1100 + self.TOKEN
        self.assertEqual(self.offset(text, 640), len(text) - EXCERPT_CHARS)

    def test_passage_edges_are_not_word_boundaries(self):
        size = len(self.TOKEN)
        # The passage ends right after the name, but the message continues it.
        for suffix in ("3", ".bak", "-old", "_x"):
            text = "가" * (CHUNK_CHARS - size) + self.TOKEN + suffix + "나" * 500
            self.assertEqual(self.offset(text), 0, suffix)
        for suffix in ("를 ", ". ", ".", ""):
            text = "가" * (CHUNK_CHARS - size) + self.TOKEN + suffix
            self.assertEqual(self.offset(text), CHUNK_CHARS - EXCERPT_CHARS, suffix)
        # The passage starts inside a longer name; the real match comes later.
        for prefix in ("x", "my-", "a."):
            text = "가" * (640 - len(prefix)) + prefix + self.TOKEN + "나" * 400 + self.TOKEN + "다" * 500
            result = self.offset(text, 640)
            self.assertGreater(result, 640)
            self.assertIn("나" + self.TOKEN + "다", text[result:result + EXCERPT_CHARS])

    def test_longer_names_and_visible_matches_keep_the_offset(self):
        text = "가" * 400 + self.TOKEN + ".bak" + "나" * 500
        self.assertEqual(self.offset(text), 0)
        # One visible identifier is enough, whichever the query names first.
        text = "readOnly " + "가" * 500 + self.TOKEN + "나" * 500
        for tokens in ((self.TOKEN, "readOnly"), ("readOnly", self.TOKEN)):
            self.assertEqual(self.offset(text, tokens=tokens), 0)
        self.assertEqual(self.offset(text, tokens=()), 0)

    def test_identifier_length_limit(self):
        for size in (EXCERPT_CHARS - 1, EXCERPT_CHARS):
            token = "a_" + "b" * (size - 2)
            for position in (1, 300, CHUNK_CHARS - size):
                text = self.place(position, token=token)
                result = self.offset(text, tokens=(token,))
                self.assertIn(token, text[result:result + EXCERPT_CHARS])
        token = "a_" + "b" * (EXCERPT_CHARS - 1)
        self.assertEqual(self.offset(self.place(300, token=token), tokens=(token,)), 0)
        # A name too long to show does not stop a shorter one from being shown.
        text = token + " " + "가" * 200 + self.TOKEN + "나" * 200
        result = self.offset(text, tokens=(token, self.TOKEN))
        self.assertIn(self.TOKEN, text[result:result + EXCERPT_CHARS])


class VectorTests(unittest.TestCase):
    def test_quantized_scan_matches_exact_ranking_across_blocks(self):
        rng = np.random.default_rng(1)
        vectors = rng.normal(size=(300, 64)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        with patch.object(sessions, "BLOCK_ROWS", 7), patch.object(sessions, "SCAN_ROWS", 7):
            store = VectorStore()
            rows, owner = {}, []
            for number in range(100):
                part = vectors[3 * number:3 * number + 3]
                key = number.to_bytes(32, "big")
                rows[key] = sessions.Row(number + 1, key, b"s", b"p", b"", 3, False)
                store.add(key, quantize(part, [0, 640, 1280]), rows[key])
            old = store.view
            query = vectors[100]
            exact = (vectors @ query).reshape(100, 3)
            expected = [(int(i) + 1, int(exact[i].argmax()) * 640) for i in np.argsort(-exact.max(axis=1))[:5]]
            self.assertEqual([(n, o) for n, _, o in store.view.search(query, set(), None, 5)], expected)
            store.remove({(expected[0][0] - 1).to_bytes(32, "big")}, rows)
            self.assertEqual([(n, o) for n, _, o in store.view.search(query, set(), None, 4)], expected[1:])
            # A request that started earlier keeps a consistent view.
            self.assertEqual([(n, o) for n, _, o in old.search(query, set(), None, 5)], expected)
        self.assertLess(np.abs(quantize(vectors, range(300)).data * quantize(vectors, range(300)).scales[:, None]
                               - vectors).max(), 0.003)
        self.assertTrue(np.isfinite(quantize(np.zeros((1, 4), np.float32), [0]).scales).all())


class SearchTests(SessionCase):
    def test_first_request_uses_lexical_and_later_ones_find_paraphrases(self):
        lexical = self.add("cache words")
        semantic = self.add("캐시 정리", session="s2", harness="codex", role="assistant")
        first = self.search("cache", [lexical])
        self.assertEqual((first["mode"], first["partial"]), ("bm25", True))
        self.assertEqual(self.model.encoded, [])
        self.drain()
        found = self.search("cache", [lexical])
        self.assertEqual((found["mode"], found["partial"]), ("dense", False))
        self.assertEqual({h["id"]: h["via"] for h in found["hits"]}, {lexical: "both", semantic: "dense"})
        self.assertEqual(found["hits"][0]["id"], lexical)
        for hit in found["hits"]:
            self.assertEqual(hit["ref"], self.reference(hit["id"]))
            self.assertFalse(hit["reranked"])
        # Works when the CLI's own search found nothing at all.
        self.assertEqual(set(self.ids("캐시")), {lexical, semantic})
        self.assertEqual(self.ids("캐시", n=1), [lexical])

    def test_empty_database_is_an_answer_and_a_missing_one_is_not(self):
        found = self.search("cache")
        self.assertEqual((found["mode"], found["hits"]), ("bm25", []))
        self.drain()
        self.assertFalse(self.search("cache")["partial"])
        self.path.unlink()
        with self.assertRaisesRegex(SessionError, "^session index is unavailable$"):
            self.search("cache")
        self.assertFalse(self.path.exists())

    def test_filters_apply_to_both_sources(self):
        same_name = [self.add("cache a", session="same", harness=h, project=p)
                     for h, p in (("claude", "alpha"), ("codex", "beta"))]
        other = self.add("cache b", session="other", project="beta")
        everything = [*same_name, other]
        self.drain()
        self.assertEqual(set(self.ids("cache", everything)), set(everything))
        self.assertEqual(self.ids("cache", everything, exclude=["same", "absent"]), [other])
        self.assertEqual(set(self.ids("cache", everything, project="beta")), {same_name[1], other})
        self.assertEqual(self.ids("cache", everything, project="beta", exclude=["same"]), [other])
        self.assertEqual(self.ids("cache", everything, project="bet"), [])
        self.assertEqual(self.ids("cache", [999]), sorted(everything))

    def test_offset_is_in_characters_of_the_best_passage(self):
        text = "😀가" * 700 + "네트워크" + "나" * 100
        number = self.add(text)
        self.drain()
        hit = self.search("network")["hits"][0]
        self.assertEqual((hit["id"], hit["offset"]), (number, 1280 - CHUNK_STEP))
        self.assertIn("네트워크", text[hit["offset"]:hit["offset"] + CHUNK_CHARS])

    def test_long_message_is_capped_and_reported_partial(self):
        self.add("cache " * 20000)
        self.drain()
        self.assertEqual(len(self.model.encoded), MAX_MESSAGE_CHUNKS)
        self.assertTrue(self.search("cache")["partial"])

    def test_rrf_prefers_agreement(self):
        numbers = [self.add(text, session=f"s{i}") for i, text in
                   enumerate(["network cache", "cache", "nothing", "pierogi"])]
        self.drain()
        # Lexical first place alone loses to a message that both methods found.
        self.assertEqual(self.ids("cache", [numbers[2], numbers[1]])[0], numbers[1])

    def test_changed_deleted_and_shifted_rows(self):
        edited, deleted, kept = (self.add(f"cache {i}", session=f"s{i}") for i in range(3))
        self.drain()
        self.execute("update messages set text = 'pierogi' where id = ?", edited)
        self.execute("delete from messages where id = ?", deleted)
        found = self.search("cache", [edited, deleted, kept])
        # The stale vector is dropped, though the CLI still proposed the row.
        self.assertEqual({h["id"]: h["via"] for h in found["hits"]}, {edited: "bm25", kept: "both"})
        self.assertTrue(found["partial"])
        self.assertEqual(found["hits"][-1]["ref"], self.reference(found["hits"][-1]["id"]))
        self.drain()
        self.assertEqual(self.model.encoded.count("pierogi"), 1)
        self.assertEqual(self.ids("pierogi")[0], edited)
        # The same messages under different row ids need no new embedding.
        self.execute("update messages set id = id + 100")
        encoded = len(self.model.encoded)
        self.assertEqual(self.ids("cache"), [])
        self.drain()
        self.assertEqual(self.ids("cache")[0], kept + 100)
        self.assertEqual(len(self.model.encoded), encoded)

    def test_same_length_edit_is_never_returned_as_a_vector_hit(self):
        number = self.add("cache one")
        self.drain()
        self.execute("update messages set text = 'pierogi 1' where id = ?", number)
        self.drain()  # the cheap scan cannot see this edit
        self.assertEqual(self.ids("cache"), [])
        self.drain()
        self.assertEqual(self.ids("pierogi"), [number])

    def test_row_replaced_during_inference_is_dropped(self):
        first, second = self.add("cache 1"), self.add("cache 2", session="s2")
        self.drain()
        gpu = FakeModel("gpu")

        def rerank(query, texts):
            # No transaction may be open here, or this write would time out.
            self.execute("update messages set text = 'replaced' where id = ?", first)
            return np.zeros(len(texts), dtype=np.float32)

        gpu.rerank = rerank
        self.daemon.gpu = Tier("gpu", gpu)
        found = self.search("cache", [first, second])
        self.assertEqual([h["id"] for h in found["hits"]], [second])
        self.assertTrue(found["partial"])

    def test_bad_rows_do_not_hide_others(self):
        good = self.add("cache")
        bad = self.add("x")
        self.execute("update messages set text = cast(x'ff63616368' as text) where id = ?", bad)
        null = self.add("y")
        self.execute("update messages set project = null where id = ?", null)
        self.drain()
        self.assertEqual(self.ids("cache", [bad, null, good]), [good])


class RerankTests(SessionCase):
    def setUp(self):
        super().setUp()
        self.gpu = FakeModel("gpu")

    def use_gpu(self):
        self.daemon.gpu = Tier("gpu", self.gpu)
        self.daemon.gpu_wanted.set()

    def test_reranker_reorders_ten_and_keeps_the_rest(self):
        numbers = [self.add(f"cache {i}", session=f"s{i}") for i in range(15)]
        self.use_gpu()
        self.drain()
        self.gpu.scores = lambda text: float(text.split()[-1])
        found = self.search("cache", numbers)
        self.assertEqual(found["mode"], "reranked")
        self.assertEqual([h["id"] for h in found["hits"]], numbers[:10][::-1] + numbers[10:])
        self.assertEqual([h["reranked"] for h in found["hits"]], [True] * 10 + [False] * 5)
        self.assertEqual(len(self.gpu.reranked[0]), 10)

    def test_exact_identifier_survives_a_hostile_reranker(self):
        exact = self.add("왜 journal.max_bytes를 바꿨는지", session="exact")
        others = [self.add(f"journal.max_bytes_old cache {i}", session=f"s{i}") for i in range(12)]
        self.use_gpu()
        self.drain()
        self.gpu.scores = lambda text: -100.0 if "바꿨는지" in text else 100.0
        self.assertEqual(self.ids("journal.max_bytes cache", [*others, exact])[0], exact)
        self.gpu.scores = lambda text: 100.0 if "바꿨는지" in text else -100.0
        self.assertNotEqual(self.ids("cache", [*others[:9], exact])[-1], exact)

    def test_lexical_only_passage_is_the_matching_one(self):
        self.use_gpu()
        text = "가" * 2000 + " cache_v2.sqlite 손상 " + "나" * 2000
        number = self.add(text)
        found = self.search("cache_v2.sqlite", [number])
        self.assertEqual(found["mode"], "reranked")
        self.assertIn("cache_v2.sqlite", self.gpu.reranked[0][0])
        self.assertIn("cache_v2.sqlite", text[found["hits"][0]["offset"]:][:CHUNK_CHARS])
        self.assertEqual(self.search("cache")["mode"], "bm25")

    def test_excerpt_changes_only_the_offset(self):
        text = "😀" * 1100 + " cache_v2.sqlite 손상 " + "나" * 1000
        number = self.add(text)
        self.add("cache_v2.sqlite cache", session="s2")
        self.drain()
        for gpu in (False, True):
            if gpu:
                self.use_gpu()
            found = self.search("cache_v2.sqlite", [number])
            with patch.object(sessions, "excerpt_offset", side_effect=lambda text, patterns, offset: offset):
                plain = self.search("cache_v2.sqlite", [number])
            hit = next(h for h in found["hits"] if h["id"] == number)
            self.assertIn("cache_v2.sqlite", text[hit["offset"]:][:EXCERPT_CHARS])
            self.assertEqual([h["offset"] for h in plain["hits"] if h["id"] == number], [640])
            for result in (found, plain):
                for h in result["hits"]:
                    del h["offset"]
            self.assertEqual(found, plain)
        # The model still reads the whole passage from its own start.
        self.assertEqual(self.gpu.reranked[0], self.gpu.reranked[1])
        self.assertIn(text[640:640 + CHUNK_CHARS], self.gpu.reranked[0])

    def test_gpu_failures_fall_back_to_cpu_without_leaking(self):
        number = self.add("cache")
        self.drain()
        cases = [("fail_query", RuntimeError(SECRET)), ("fail_rerank", RuntimeError(SECRET)),
                 ("scores", lambda text: float("nan"))]
        for name, value in cases:
            with self.subTest(name=name):
                self.gpu = FakeModel("gpu")
                setattr(self.gpu, name, value)
                self.use_gpu()
                with patch.object(sessions.LOG, "warning") as log:
                    response = self.daemon.handle(self.request(SECRET + " cache", [number]))
                self.assertEqual((response["tier"], response["results"]["mode"]), ("cpu", "dense"))
                self.assertNotIn(SECRET, repr(log.call_args_list))
                self.assertIsNone(self.daemon.gpu)
                self.assertTrue(self.daemon.gpu_failed)
                self.assertEqual(self.daemon.cpu.searches, 0)

    def test_database_trouble_does_not_blame_the_gpu(self):
        self.use_gpu()
        self.path.unlink()
        with self.assertRaises(SessionError):
            self.search("cache")
        self.assertIsNotNone(self.daemon.gpu)
        self.assertEqual(self.daemon.gpu.searches, 0)

    def test_no_model_and_congestion_have_fixed_errors(self):
        self.daemon.cpu = None
        with self.assertRaisesRegex(SessionError, "^session models are unavailable$"):
            self.search("cache")
        for _ in range(2):
            self.assertTrue(self.daemon.sessions.gate.acquire(blocking=False))
        with self.assertRaisesRegex(SessionError, "^session search is busy$"):
            self.search("cache")

    def test_cpu_failure_is_an_error_with_no_detail(self):
        self.add("cache")
        self.drain()
        self.model.fail_query = RuntimeError(SECRET)
        with self.assertLogs("wiki-embed", "WARNING") as logs, self.assertRaises(SessionError) as caught:
            self.search("cache")
        self.assertNotIn(SECRET, str(caught.exception) + "".join(logs.output))


class IndexTests(SessionCase):
    def test_restart_reuses_vectors_and_stores_no_text(self):
        self.add(f"cache {SECRET}", session="private-session", project="private-project")
        self.drain()
        self.assertEqual(stat.S_IMODE(self.cache.stat().st_mode), 0o600)
        raw = self.cache.read_bytes()
        for value in (SECRET, "private-session", "private-project", "/private/path", str(self.home)):
            self.assertNotIn(value.encode(), raw)
        self.assertFalse(cache_path(self.root, CPU_MODEL).exists())
        self.assertEqual(self.daemon.handle({"op": "status"})["chunks"], 0)
        again = FakeModel()
        daemon = self.new_daemon(again)
        self.drain(daemon)
        self.assertEqual(again.encoded, [])
        self.assertEqual(len(self.search("cache", daemon=daemon)["hits"]), 1)

    def test_append_embeds_and_reads_only_new_messages(self):
        for i in range(5):
            self.add(f"cache {i}")
        self.drain()
        read = self.daemon.sessions.db.read
        new = self.add("cache new")
        with patch.object(self.daemon.sessions.db, "read", side_effect=read) as calls:
            self.drain()
            self.assertEqual({n for call in calls.call_args_list for n in call.args[0]}, {new})
            calls.reset_mock()
            self.drain()
            calls.assert_not_called()
        self.assertEqual(len(self.model.encoded), 6)

    def test_global_passage_limit(self):
        self.assertEqual(sessions.MAX_CHUNKS, 1_048_576)

    def test_newest_first_and_size_limit(self):
        numbers = [self.add(f"cache {i}", ts=f"2026-01-0{8 - i}T00:00:00.000Z") for i in range(3)]
        with patch.object(sessions, "MAX_CHUNKS", 3):
            self.drain()
            self.assertEqual(self.model.encoded, ["cache 0", "cache 1", "cache 2"])
            found = self.search("cache")
            self.assertFalse(found["partial"])
            self.assertEqual({h["id"] for h in found["hits"]}, set(numbers))

            newest = self.add("cache newest", ts="2026-01-09T00:00:00.000Z")
            self.drain()
            found = self.search("cache")
            self.assertTrue(found["partial"])
            self.assertEqual({h["id"] for h in found["hits"]}, {newest, *numbers[:2]})

    def test_deleted_vectors_are_removed_after_a_grace_period(self):
        gone, kept = self.add("cache 1"), self.add("cache 2")
        self.drain()
        before = self.cached()
        gone_key = bytes.fromhex(self.reference(gone).rsplit("~", 1)[1])
        self.assertIn(gone_key, before)
        self.execute("delete from messages where id = ?", gone)
        index = self.drain()
        self.assertEqual(self.cached(), before)
        delay = index.step()
        self.assertGreater(delay, 0)
        self.clock.now += delay
        index.step()
        index._save()
        self.assertEqual(self.cached(), before - {gone_key})
        self.assertNotIn(gone_key, self.cache.read_bytes())
        self.assertEqual(self.ids("cache"), [kept])

    def test_reindex_through_an_empty_database_keeps_vectors(self):
        self.add("cache 1", uuid="a")
        self.add("cache 2", uuid="b")
        rows = self.execute("select * from messages")
        self.drain()
        self.path.unlink()
        self.create()
        self.drain()
        self.assertEqual(self.search("cache")["hits"], [])
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany(f"insert into messages values ({','.join('?' * 12)})", rows)
        self.drain()
        self.assertEqual(len(self.ids("cache")), 2)
        self.assertEqual(len(self.model.encoded), 2)

    def test_damaged_and_incompatible_caches_are_rebuilt(self):
        self.add("cache")
        self.drain()

        def sql(statement):
            def damage():
                with closing(sqlite3.connect(self.cache)) as db, db:
                    db.execute(statement)
            return damage

        cases = [lambda: self.cache.write_bytes(b"not a database" * 100),
                 lambda: self.cache.write_bytes(self.cache.read_bytes()[:5000]),
                 sql("update vectors set data = zeroblob(length(data))"),
                 sql("update vectors set offsets = 'text'"),
                 sql("update meta set value = '0' where key = 'version'"),
                 sql("update meta set value = 'other' where key = 'model'"),
                 sql("alter table vectors rename column data to other")]
        for number, damage in enumerate(cases):
            with self.subTest(number=number):
                damage()
                model = FakeModel()
                daemon = self.new_daemon(model)
                self.drain(daemon)
                self.assertEqual(model.encoded, ["cache"])
                self.assertEqual(len(self.cached()), 1)

    def test_unsafe_cache_is_refused_but_search_still_works(self):
        target = self.home / "target"
        target.write_text("keep")
        self.add("cache")
        for kind in ("symlink", "directory", "fifo", "sidecar"):
            with self.subTest(kind=kind):
                path = self.cache if kind != "sidecar" else Path(f"{self.cache}-journal")
                {"symlink": lambda: path.symlink_to(target), "sidecar": lambda: path.symlink_to(target),
                 "directory": path.mkdir, "fifo": lambda: os.mkfifo(path)}[kind]()
                daemon = self.new_daemon(FakeModel())
                daemon.sessions.wake()
                with self.assertLogs("wiki-embed", "WARNING"):
                    for _ in range(4):
                        self.clock.now += daemon.sessions.step(True) or 0
                self.assertEqual(len(self.ids("cache", daemon=daemon)), 1)
                self.assertEqual(target.read_text(), "keep")
                path.rmdir() if kind == "directory" else path.unlink()

    def test_unsafe_databases_are_refused(self):
        self.add("cache")
        real = self.path.rename(self.home / "real.sqlite")
        makers = {"symlink": lambda: self.path.symlink_to(real), "directory": self.path.mkdir,
                  "fifo": lambda: os.mkfifo(self.path), "garbage": lambda: self.path.write_bytes(b"x" * 5000)}
        for kind, make in makers.items():
            with self.subTest(kind=kind):
                make()
                with self.assertRaisesRegex(SessionError, "^session index is"):
                    self.search("cache", [1])
                self.path.rmdir() if kind == "directory" else self.path.unlink()
        real.rename(self.path)
        self.path.chmod(0o666)
        with self.assertRaisesRegex(SessionError, "private"):
            self.search("cache")
        self.path.chmod(0o600)
        self.state.chmod(0o777)
        with self.assertRaisesRegex(SessionError, "private"):
            self.search("cache")
        self.state.chmod(0o700)
        Path(f"{self.path}-journal").symlink_to(self.home / "nowhere")
        with self.assertRaisesRegex(SessionError, "private"):
            self.search("cache")

    def test_locked_database_fails_quickly_and_recovers(self):
        number = self.add("cache")
        with closing(sqlite3.connect(self.path, isolation_level=None)) as writer:
            writer.execute("begin exclusive")
            started = time.monotonic()
            with self.assertRaisesRegex(SessionError, "^session index is busy$"):
                self.search("cache", [number])
            self.assertLess(time.monotonic() - started, 1)
            writer.execute("rollback")
        self.assertEqual(self.ids("cache", [number]), [number])

    def test_reading_does_not_drop_another_connections_lock(self):
        # POSIX locks belong to the process: a stray open and close would free it.
        self.add("cache")
        with closing(sqlite3.connect(self.path, isolation_level=None)) as holder:
            holder.execute("begin")
            holder.execute("select * from messages").fetchall()
            self.daemon.sessions.db.stamp()
            code = ("import sqlite3,sys\ndb=sqlite3.connect(sys.argv[1],timeout=0,isolation_level=None)\n"
                    "try: db.execute('begin exclusive')\nexcept sqlite3.OperationalError: print('locked')")
            import subprocess
            import sys
            result = subprocess.run([sys.executable, "-c", code, str(self.path)], capture_output=True, text=True)
            self.assertEqual(result.stdout.strip(), "locked")

    def test_one_poisonous_message_does_not_stop_the_rest(self):
        for i in range(4):
            self.add(f"cache {i}")

        def fail(texts):
            if any("cache 2" in text for text in texts):
                raise RuntimeError(SECRET)

        gpu = FakeModel("gpu")
        gpu.fail_encode = self.model.fail_encode = fail
        self.daemon.gpu = Tier("gpu", gpu)
        self.daemon.gpu_wanted.set()
        with self.assertLogs("wiki-embed", "WARNING") as logs:
            index = self.drain()
        self.assertNotIn(SECRET, "".join(logs.output))
        self.assertIsNone(self.daemon.gpu)
        self.assertEqual(index.vectors.view.slots, 3)
        self.assertTrue(self.search("cache")["partial"])

    def test_cpu_rests_and_stops_without_recent_requests(self):
        for i in range(3):
            self.add(f"cache {i}")
        index = self.daemon.sessions
        index.wake()
        with patch.object(self.daemon, "encode_sessions", side_effect=lambda tier, texts: (
                self.model.encode_passages(texts), 2.0)):
            index.step(True)
            self.assertEqual(len(self.model.encoded), 1)
            self.assertEqual(index.step(), 8.0)
            self.assertEqual(len(self.model.encoded), 1)
            self.clock.now += sessions.CPU_WINDOW_SECONDS
            self.assertIsNone(index.step())
            self.assertEqual(len(self.model.encoded), 1)
            index.wake()
            index.step(True)
        self.assertEqual(len(self.model.encoded), 2)

    def test_gpu_bursts_wait_for_a_quiet_reading(self):
        for i in range(30):
            self.add(f"cache {i}")
        gpu = FakeModel("gpu")
        self.daemon.gpu = Tier("gpu", gpu)
        self.daemon.gpu_wanted.set()
        index = self.daemon.sessions
        with patch.object(self.daemon, "encode_sessions", side_effect=lambda tier, texts: (
                gpu.encode_passages(texts), 6.0)):
            index.step(True)
            index.step()
            self.assertEqual(len(gpu.encoded), 16)
            self.assertEqual(index.step(), 0.5)
            self.assertEqual(len(gpu.encoded), 16)
            self.daemon.gpu_quiet_at = self.clock.now + 1
            index.step()
            self.assertEqual(len(gpu.encoded), 24)

    def test_tier_change_keeps_finished_batches(self):
        self.add("cache " * 1000)  # ten passages
        gpu = FakeModel("gpu")
        self.daemon.gpu = Tier("gpu", gpu)
        self.daemon.gpu_wanted.set()
        self.daemon.sessions.wake()
        self.daemon.sessions.step(True)
        self.assertEqual(len(gpu.encoded), 8)
        self.daemon._withdraw_gpu()
        self.drain(requested=False)
        self.assertEqual(len(self.model.encoded), 2)

    def start_long_message(self, daemon=None):
        """Leave a ten-passage message half embedded."""
        number = self.add("cache " * 1000)
        index = (daemon or self.daemon).sessions
        self.assertIsNone(index.work)
        self.clock.now = max(self.clock.now, index.rest_until)  # the CPU rests after each batch
        index.wake()
        index.step(True)
        self.assertIsNotNone(index.work)
        return number, index

    def test_resync_does_not_repeat_work_in_progress(self):
        for tier in ("cpu", "gpu"):
            with self.subTest(tier=tier):
                self.execute("delete from messages")
                self.cache.unlink(missing_ok=True)
                model = FakeModel(tier)
                daemon = self.new_daemon(**{tier: model})
                long, index = self.start_long_message(daemon)
                expected = 10
                for i in range(3):
                    self.add(f"memory {tier} {i}")
                    expected += 1
                    index.wake()
                    index._sync(index.db.scope())
                    self.assertFalse(index.view.complete)
                    self.assertEqual(len(index.pending), i + 1)
                self.drain(daemon)
                self.assertEqual(len(model.encoded), expected)
                self.assertTrue(index.view.complete)
                self.assertEqual((index.view.slots, index.view.chunks), (4, expected))
                self.assertEqual(len(self.cached()), 4)
                self.assertIn(long, self.ids("cache", daemon=daemon))

    def test_resync_with_only_work_in_progress_completes_with_it(self):
        _, index = self.start_long_message()
        index.wake(verify=True)
        index._sync(index.db.scope())
        self.assertFalse(index.pending)
        self.assertFalse(index.view.complete)
        while index.work:
            self.clock.now += index.step()
        # Published by the last batch, without another step.
        self.assertTrue(index.view.complete)
        self.assertEqual(len(self.model.encoded), 10)

    def test_resync_keeps_shared_work(self):
        gpu = FakeModel("gpu")
        daemon = self.new_daemon(gpu=gpu)
        self.add("cache " * 1000, ts="2026-01-01T00:00:00.000Z")
        self.add("memory short", ts="2026-01-02T00:00:00.000Z")
        index = daemon.sessions
        index.wake()
        index.step(True)
        self.assertEqual(len(index.work.rows), 2)
        self.add("memory new")
        self.drain(daemon)
        self.assertEqual(len(gpu.encoded), 12)
        self.assertTrue(index.view.complete)

    def test_message_edited_or_deleted_while_in_progress(self):
        number, index = self.start_long_message()
        self.execute("update messages set text = 'memory edited' where id = ?", number)
        self.drain()
        self.assertEqual(self.model.encoded.count("memory edited"), 1)
        self.assertEqual((index.view.slots, index.view.complete), (1, True))
        self.assertEqual(self.ids("memory"), [number])
        self.execute("delete from messages")
        number, index = self.start_long_message()
        self.execute("delete from messages")
        self.drain()
        self.assertTrue(index.view.complete)
        self.assertEqual(self.ids("cache"), [])

    def test_message_deleted_and_restored_while_in_progress(self):
        number, index = self.start_long_message()
        row = self.execute("select * from messages")[0]
        self.execute("delete from messages")
        index.wake()
        index._sync(index.db.scope())
        self.assertFalse(index.wanted)
        self.execute(f"insert into messages values ({','.join('?' * len(row))})", *row)
        self.drain()
        self.assertEqual(len(self.model.encoded), 10)
        self.assertTrue(index.view.complete)
        self.assertEqual(self.ids("cache"), [number])

    def test_failure_after_a_resync_is_retried_within_the_limit(self):
        for broken, attempts in ((1, 1), (99, sessions.MAX_FAILURES)):
            with self.subTest(broken=broken):
                self.execute("delete from messages")
                self.cache.unlink(missing_ok=True)
                model = FakeModel()
                daemon = self.new_daemon(model)
                long, index = self.start_long_message(daemon)
                failed = []

                def fail(texts):
                    if "cache" in texts[0] and len(failed) < broken:
                        failed.append(1)
                        raise RuntimeError(SECRET)

                model.fail_encode = fail
                new = self.add("memory new")
                with self.assertLogs("wiki-embed", "WARNING"):
                    self.drain(daemon)
                self.assertEqual(len(failed), attempts)
                self.assertEqual(index.view.complete, broken == 1)
                self.assertEqual(index.view.slots, 2 if broken == 1 else 1)
                self.assertIn(new, self.ids("memory", daemon=daemon))

    def test_background_batch_waits_for_hooks_and_searches(self):
        for name in ("users", "searches", "indexing"):
            with self.subTest(name=name):
                self.model.encoded.clear()
                setattr(self.daemon.cpu, name, 1)
                thread = threading.Thread(target=self.daemon.encode_sessions, args=("cpu", ["x"]))
                thread.start()
                thread.join(0.15)
                self.assertTrue(thread.is_alive())
                self.assertEqual(self.model.encoded, [])
                with self.daemon.lock:
                    setattr(self.daemon.cpu, name, 0)
                    self.daemon.lock.notify_all()
                thread.join(2)
                self.assertEqual(self.model.encoded, ["x"])
        self.assertEqual(self.daemon.cpu.background, 0)


class DaemonTests(SessionCase):
    def wait_for(self, predicate):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.01)
        self.fail("background work did not reach the expected state")

    def test_real_threads_and_socket(self):
        with closing(sqlite3.connect(self.state / "index.sqlite")) as db:
            db.executescript("CREATE TABLE files(id, path, mtime_ns, size, blocked);"
                             "CREATE TABLE sections(file_id, heading, start_line, end_line);")
        number = self.add(f"캐시 {SECRET}")
        models = {}
        encoding, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def factory(tier):
            models[tier] = FakeModel(tier)

            def block(texts):
                encoding.set()
                release.wait(5)
            models[tier].fail_encode = block
            return models[tier]

        daemon = Daemon(self.root, factory=factory, poll=lambda: Reading(20, 5), compute_poll=lambda: {})
        daemon.start()
        self.addCleanup(daemon.stop)
        self.wait_for(lambda: daemon.gpu is not None and daemon.cpu is not None)
        # Session embedding starts with a request, never at login.
        self.assertFalse(encoding.wait(0.3))
        runtime = self.home / "run"
        runtime.mkdir()
        server = Server(runtime / "s", daemon)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

        def ask(message):
            with socket.socket(socket.AF_UNIX) as connection:
                connection.settimeout(5)
                connection.connect(str(runtime / "s"))
                connection.sendall(encode_message(message))
                with connection.makefile("rb") as stream:
                    return stream.readline(MAX_LINE + 1)

        request = self.request("cache")
        with self.assertNoLogs("wiki-embed", "WARNING"):
            self.assertEqual(json.loads(ask(request)), {"ok": True, "tier": "gpu", "results": {
                "mode": "bm25", "partial": True, "hits": []}})
            self.assertTrue(encoding.wait(3))
            # Indexing is stuck in a model call; requests still answer.
            started = time.monotonic()
            self.assertTrue(json.loads(ask(request | {"lexical": [number]}))["results"]["hits"])
            self.assertLess(time.monotonic() - started, 1)
            release.set()
            self.wait_for(lambda: daemon.sessions.view.complete)
            raw = ask(request)
        self.assertEqual(json.loads(raw), {"ok": True, "tier": "gpu", "results": {
            "mode": "reranked", "partial": False, "hits": [
                {"id": number, "ref": self.reference(number), "offset": 0, "via": "dense", "reranked": True}]}})
        self.assertNotIn(SECRET.encode(), raw)
        self.assertEqual(models["cpu"].encoded, [])
        self.assertEqual(json.loads(ask(request | {"scope": "0" * 64})),
                         {"ok": False, "error": "session scope mismatch"})
        self.path.write_bytes(b"x" * 5000)
        self.assertEqual(json.loads(ask(request)), {"ok": False, "error": "session index is unavailable"})
        # Page requests are untouched and never see session text.
        self.assertEqual(json.loads(ask({"op": "search", "query": "cache", "n": 5}))["results"], [])

    def test_stop_saves_finished_vectors(self):
        self.add("cache 1")
        self.daemon.sessions.clock = time.monotonic
        thread = threading.Thread(target=self.daemon.sessions.run)
        thread.start()
        self.search("cache")
        self.wait_for(lambda: self.daemon.sessions.view.chunks == 1)
        self.daemon.sessions.stop()
        thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(self.cached()), 1)


if __name__ == "__main__":
    unittest.main()
