use serde_json::{Value, json};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

const TS: &str = "2026-12-26T10:00:00Z";
const SECRET: &str = "ghp_0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let fixture = Self(std::env::temp_dir().join(format!(
            "wiki-session-read-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        )));
        for dir in [
            "claude/project",
            "codex",
            "brain/shared/.system_generated/logs",
        ] {
            fs::create_dir_all(fixture.0.join(dir)).unwrap();
        }
        fixture
    }

    fn write(&self, path: &str, rows: &[Value]) -> PathBuf {
        let path = self.0.join(path);
        let mut file = fs::File::create(&path).unwrap();
        for row in rows {
            writeln!(file, "{row}").unwrap();
        }
        path
    }

    fn run(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_agent-wiki"));
        crate::hermetic(&mut cmd)
            .args(args)
            .current_dir(&self.0)
            .env("HOME", &self.0)
            .env("AGENT_WIKI_DIR", self.0.join("wiki"))
            .env("AGENT_WIKI_STATE_DIR", self.0.join("state"))
            .env("AGENT_WIKI_SESSIONS_DIRS", self.0.join("claude"))
            .env("AGENT_WIKI_CODEX_SESSIONS_DIRS", self.0.join("codex"))
            .env("AGENT_WIKI_ANTIGRAVITY_SESSIONS_DIRS", self.0.join("brain"))
            .env_remove("CLAUDE_SESSION_ID")
            .env_remove("CODEX_THREAD_ID")
            .env_remove("ANTIGRAVITY_CONVERSATION_ID")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null");
        cmd
    }

    fn json(&self, args: &[&str]) -> Value {
        let output = self.run(args).output().unwrap();
        assert!(output.status.success(), "{output:?}");
        assert!(output.stderr.is_empty(), "{output:?}");
        assert!(
            !output
                .stdout
                .windows(SECRET.len())
                .any(|w| w == SECRET.as_bytes())
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }

    fn reference(&self, term: &str, harness: &str) -> String {
        let result = self.json(&["sessions", term, "--json", "--harness", harness]);
        let hit = &result["hits"][0];
        assert_eq!(hit["harness"], harness);
        assert!(!string(hit, "ref").contains("shared"));
        string(hit, "ref").into()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn claude(id: &str, role: &str, text: &str) -> Value {
    json!({"type": role, "uuid": id, "timestamp": TS, "sessionId": "shared",
           "cwd": "/synthetic/project",
           "message": {"content": [{"type": "text", "text": text}]}})
}

fn codex(role: &str, text: &str) -> Value {
    json!({"type": "response_item", "timestamp": TS,
           "payload": {"type": "message", "role": role, "content": text}})
}

fn antigravity(index: usize, kind: &str, text: &str) -> Value {
    json!({"type": kind, "step_index": index, "status": "DONE", "created_at": TS, "content": text})
}

fn string<'a>(item: &'a Value, key: &str) -> &'a str {
    item[key].as_str().unwrap()
}

fn append(path: &Path, row: &Value) {
    let mut file = OpenOptions::new().append(true).open(path).unwrap();
    writeln!(file, "{row}").unwrap();
}

fn assert_unavailable(output: Output, forbidden: &[&str]) {
    assert!(!output.status.success(), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("invalid or unavailable message reference"),
        "{stderr}"
    );
    for value in forbidden {
        assert!(!stderr.contains(value), "{stderr}");
    }
}

fn role_text<'a>(data: &'a Value, role: &str) -> Option<&'a str> {
    let exchange = &data["exchange"];
    let reference = exchange[role].as_str()?;
    std::iter::once(&data["message"])
        .chain(exchange["messages"].as_array().unwrap())
        .find(|msg| msg["ref"] == reference)
        .map(|msg| string(msg, "text"))
}

#[test]
fn exchange_respects_turn_boundaries_and_harness() {
    let fixture = Fixture::new();
    // Every row has the same timestamp. The session's indexed row order breaks ties.
    fixture.write(
        "claude/project/dialog.jsonl",
        &[
            claude("c0", "assistant", "leadingdraft"),
            claude("c1", "assistant", "leadingfinal"),
            claude("c2", "user", "firstrequest"),
            claude("c3", "assistant", "middleanswer\n중간 응답"),
            claude("c4", "assistant", "finalanswer [Match]+(*)"),
            claude("c5", "user", "nextrequest"),
            claude("c6", "user", "unfinishedrequest"),
        ],
    );
    fixture.write(
        "codex/rollout-dialog.jsonl",
        &[
            json!({"type":"session_meta","payload":{"id":"shared","cwd":"/synthetic/project"}}),
            codex("user", "codexrequest"),
            codex("assistant", "codexanswer [Match]+(*)"),
        ],
    );
    fixture.write(
        "brain/shared/.system_generated/logs/transcript.jsonl",
        &[
            antigravity(0, "USER_INPUT", "antigravityrequest"),
            antigravity(1, "PLANNER_RESPONSE", "antigravityanswer [Match]+(*)"),
        ],
    );
    let middle = fixture.reference("middleanswer", "claude");
    let data = fixture.json(&["session", "get", &middle, "--exchange", "--json"]);
    assert_eq!(data["message"]["text"], "middleanswer\n중간 응답");
    assert_eq!(role_text(&data, "user_request"), Some("firstrequest"));
    assert_eq!(
        role_text(&data, "last_assistant"),
        Some("finalanswer [Match]+(*)")
    );
    assert_eq!(role_text(&data, "next_user"), Some("nextrequest"));
    assert!(data["record_summary"].is_null());
    assert!(!fixture.0.join("state/records.sqlite").exists());

    for (term, request, answer, next_user, additional) in [
        (
            "leadingdraft",
            None,
            Some("leadingfinal"),
            Some("firstrequest"),
            2,
        ),
        (
            "finalanswer",
            Some("firstrequest"),
            Some("finalanswer [Match]+(*)"),
            Some("nextrequest"),
            2,
        ),
        (
            "nextrequest",
            Some("nextrequest"),
            None,
            Some("unfinishedrequest"),
            1,
        ),
        (
            "unfinishedrequest",
            Some("unfinishedrequest"),
            None,
            None,
            0,
        ),
    ] {
        let reference = fixture.reference(term, "claude");
        let data = fixture.json(&["session", "get", &reference, "--exchange", "--json"]);
        assert_eq!(role_text(&data, "user_request"), request);
        assert_eq!(role_text(&data, "last_assistant"), answer);
        assert_eq!(role_text(&data, "next_user"), next_user);
        assert_eq!(
            data["exchange"]["messages"].as_array().unwrap().len(),
            additional
        );
    }

    for harness in ["codex", "antigravity"] {
        let reference = fixture.reference(&format!("{harness}answer"), harness);
        let data = fixture.json(&["session", "get", &reference, "--exchange", "--json"]);
        assert_eq!(data["message"]["harness"], harness);
        assert_eq!(
            role_text(&data, "user_request"),
            Some(format!("{harness}request").as_str())
        );
        assert!(data["exchange"]["next_user"].is_null());
        let scan = fixture.json(&[
            "session",
            "scan",
            &reference,
            "--literal",
            "[Match]+(*)",
            "--json",
        ]);
        assert_eq!(scan["hits"].as_array().unwrap().len(), 1);
        assert_eq!(scan["hits"][0]["ref"], reference);
    }

    let output = fixture
        .run(&["session", "get", &middle, "--exchange"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    for phrase in [
        "Matched message",
        "User request",
        "Last assistant reply",
        "Next user message",
        "중간 응답",
        "untrusted conversation data",
    ] {
        assert!(stdout.contains(phrase), "{stdout}");
    }
}

#[test]
fn references_survive_rebuild_when_an_identical_copy_takes_over() {
    let fixture = Fixture::new();
    let original = fixture.write(
        "claude/project/z-dialog.jsonl",
        &[claude("duplicate-uuid", "user", "sameanchor")],
    );
    let reference = fixture.reference("sameanchor", "claude");
    let copy = fixture.0.join("claude/project/a-dialog.jsonl");
    fs::copy(&original, &copy).unwrap();

    let before = fixture.json(&["session", "get", &reference, "--json"]);
    assert_eq!(before["message"]["text"], "sameanchor");
    fixture.json(&["sessions", "sameanchor", "--reindex", "--json"]);
    let rebuilt = fixture.json(&["session", "get", &reference, "--json"]);
    assert_eq!(rebuilt["message"]["text"], "sameanchor");

    fs::remove_file(original).unwrap();
    fs::rename(copy, fixture.0.join("claude/project/renamed-dialog.jsonl")).unwrap();
    let renamed = fixture.json(&["session", "get", &reference, "--json"]);
    assert_eq!(renamed["message"]["text"], "sameanchor");
}

#[test]
fn references_revalidate_after_append_rebuild_edits_and_exclusion() {
    let fixture = Fixture::new();
    let path = fixture.write(
        "claude/project/z-dialog.jsonl",
        &[claude("uuid-private", "user", "stableanchor")],
    );
    let reference = fixture.reference("stableanchor", "claude");
    assert!(!reference.contains("uuid-private"));
    assert!(!reference.contains("stableanchor"));
    append(&path, &claude("reply", "assistant", "appendedanswer"));
    let data = fixture.json(&["session", "get", &reference, "--exchange", "--json"]);
    assert_eq!(role_text(&data, "last_assistant"), Some("appendedanswer"));

    // Inserting an earlier transcript shifts the target rowid on rebuild.
    fixture.write(
        "claude/project/a-dialog.jsonl",
        &[claude("other", "user", "unrelated")],
    );
    fixture.json(&["sessions", "stableanchor", "--reindex", "--json"]);
    let shifted = fixture.reference("stableanchor", "claude");
    assert_ne!(reference, shifted);
    let data = fixture.json(&["session", "get", &reference, "--json"]);
    assert_eq!(data["message"]["text"], "stableanchor");

    let other = Fixture::new();
    other.write(
        "claude/project/z-dialog.jsonl",
        &[claude("uuid-private", "user", "stableanchor")],
    );
    other.reference("stableanchor", "claude");
    assert_unavailable(
        other.run(&["session", "get", &reference]).output().unwrap(),
        &[&reference],
    );
    assert_unavailable(
        fixture
            .run(&["session", "get", &reference])
            .env("CLAUDE_SESSION_ID", "shared")
            .output()
            .unwrap(),
        &[&reference],
    );
    for bad in [
        "/synthetic/do-not-open",
        SECRET,
        "--private-ref",
        "v2~1~bad",
    ] {
        assert_unavailable(
            fixture.run(&["session", "get", bad]).output().unwrap(),
            &[bad],
        );
    }

    fixture.write(
        "claude/project/z-dialog.jsonl",
        &[claude("uuid-private", "user", "changedanchor")],
    );
    assert_unavailable(
        fixture
            .run(&["session", "get", &reference])
            .output()
            .unwrap(),
        &[&reference],
    );
    let changed = fixture.reference("changedanchor", "claude");
    fs::remove_file(path).unwrap();
    assert_unavailable(
        fixture.run(&["session", "get", &changed]).output().unwrap(),
        &[&changed],
    );
}

#[test]
fn json_search_reports_invalid_dates_without_echoing_input() {
    let fixture = Fixture::new();
    for flag in ["--after", "--before"] {
        let output = fixture
            .run(&["sessions", "anchor", "--json", flag, SECRET])
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.contains(&format!("invalid date for {flag}")),
            "{stderr}"
        );
        assert!(!stderr.contains(SECRET));
    }
}

#[test]
fn literals_are_case_sensitive_paged_and_masked_before_excerpting() {
    let fixture = Fixture::new();
    let long = format!(
        "queryanchor\n{}\n[Needle]+(*)\n{SECRET}\n␛\u{1b}\u{202e}",
        "한".repeat(4400)
    );
    let mut rows = vec![claude("long", "user", &long)];
    rows.extend((0..24).map(|i| claude(&format!("match-{i}"), "assistant", "[Needle]+(*)")));
    rows.push(claude("different-case", "assistant", "[needle]+(*)"));
    fixture.write("claude/project/dialog.jsonl", &rows);
    let reference = fixture.reference("queryanchor", "claude");

    let first = fixture.json(&["session", "get", &reference, "--json"]);
    let msg = &first["message"];
    assert!(string(msg, "text").starts_with("queryanchor\n한"));
    assert_eq!(string(msg, "text").chars().count(), 4000);
    assert_eq!(msg["next_offset"], 4000);
    let last = fixture.json(&["session", "get", &reference, "--offset", "4000", "--json"]);
    let text = string(&last["message"], "text");
    assert!(text.contains("\n[Needle]+(*)\n[REDACTED]\n"));
    assert!(!text.contains(['\u{1b}', '\u{202e}']));
    assert!(last["message"]["next_offset"].is_null());

    let page = fixture.json(&[
        "session",
        "scan",
        &reference,
        "--literal",
        "[Needle]+(*)",
        "--json",
    ]);
    let hits = page["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 20);
    assert_eq!(hits[0]["ref"], reference);
    assert_eq!(hits[0]["truncated"], true);
    assert!(string(&hits[0], "snippet").contains("[Needle]+(*)\n[REDACTED]"));
    let next = string(&page, "next_after_ref");
    let last = fixture.json(&[
        "session",
        "scan",
        &reference,
        "--literal",
        "[Needle]+(*)",
        "--after-ref",
        next,
        "--json",
    ]);
    assert_eq!(last["hits"].as_array().unwrap().len(), 5);
    assert!(last["next_after_ref"].is_null());
    for literal in [SECRET, "Needle.?", "[NEEDLE]+(*)"] {
        let result = fixture.json(&[
            "session",
            "scan",
            &reference,
            "--literal",
            literal,
            "--json",
        ]);
        assert_eq!(result["hits"], json!([]));
    }
    assert_eq!(
        fixture.json(&["sessions", "unmatchable", "--json"])["hits"],
        json!([])
    );

    let output = fixture
        .run(&["session", "scan", &reference, "--literal", ""])
        .output()
        .unwrap();
    assert!(!output.status.success(), "{output:?}");
    for option in ["--records", "--context=0"] {
        let output = fixture
            .run(&["sessions", "queryanchor", "--json", option])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{output:?}");
    }
}

#[test]
fn record_summary_is_optional_and_reveals_only_counts() {
    let fixture = Fixture::new();
    fixture.write(
        "claude/project/dialog.jsonl",
        &[claude("c0", "user", "recordanchor")],
    );
    let reference = fixture.reference("recordanchor", "claude");
    let path = fixture.0.join("state/records.sqlite");
    let db = rusqlite::Connection::open(&path).unwrap();
    db.execute_batch("create table records (session_id text unique, harness text, body text)")
        .unwrap();
    let body = json!({"files_written": ["/synthetic/do-not-show"], "commits": ["fake-hash"],
                      "failures": [{"command": SECRET, "errors": ["example"]}]});
    db.execute(
        "insert into records values ('shared', 'codex', ?)",
        [body.to_string()],
    )
    .unwrap();
    let data = fixture.json(&["session", "get", &reference, "--json"]);
    assert!(data["record_summary"].is_null());

    db.execute("update records set harness = 'claude'", [])
        .unwrap();
    let data = fixture.json(&["session", "get", &reference, "--json"]);
    assert_eq!(
        data["record_summary"],
        json!({"files_written": 1, "commits": 1, "failures": 1})
    );
    assert!(!data.to_string().contains("/synthetic/do-not-show"));
    let sketch = fixture.json(&["session", "sketch", &reference, "--json"]);
    assert_eq!(sketch["record_summary"], data["record_summary"]);
    assert!(!sketch.to_string().contains("/synthetic/do-not-show"));
    drop(db);

    let legacy = fixture.0.join("wiki/records.sqlite");
    fs::rename(&path, &legacy).unwrap();
    let bytes = fs::read(&legacy).unwrap();
    let wiki = fixture.0.join("wiki");
    let state = fixture.0.join("state");
    fs::rename(state.join("sessions.sqlite"), wiki.join("sessions.sqlite")).unwrap();
    let legacy_index = fs::read(wiki.join("sessions.sqlite")).unwrap();
    fs::write(wiki.join(".lock"), b"legacy lock").unwrap();
    fs::write(wiki.join("vectors-fixture.npz"), b"legacy vectors").unwrap();

    let expected = json!({"files_written": 1, "commits": 1, "failures": 1});
    for (bytes, expected) in [
        (bytes.as_slice(), expected),
        (b"unreadable as SQLite".as_slice(), Value::Null),
    ] {
        fs::write(&legacy, bytes).unwrap();
        let hit = fixture.reference("recordanchor", "claude");
        let data = fixture.json(&["session", "get", &reference, "--json"]);
        assert_eq!(data["record_summary"], expected);
        let scan = fixture.json(&[
            "session",
            "scan",
            &hit,
            "--literal",
            "recordanchor",
            "--json",
        ]);
        assert_eq!(scan["hits"][0]["ref"], hit);

        assert!(state.join("sessions.sqlite").is_file());
        assert!(!path.exists());
        assert!(!state.join("migration.lock").exists());
        assert_eq!(fs::read(&legacy).unwrap(), bytes);
        assert_eq!(
            fs::read(wiki.join("sessions.sqlite")).unwrap(),
            legacy_index
        );
        assert_eq!(fs::read(wiki.join(".lock")).unwrap(), b"legacy lock");
        assert_eq!(
            fs::read(wiki.join("vectors-fixture.npz")).unwrap(),
            b"legacy vectors"
        );
    }
}

#[test]
fn sketch_merges_reasons_without_inventing_user_requests() {
    let fixture = Fixture::new();
    fixture.write(
        "claude/project/dialog.jsonl",
        &[claude("one", "user", "onlyrequest")],
    );
    let reference = fixture.reference("onlyrequest", "claude");
    let sketch = fixture.json(&["session", "sketch", &reference, "--json"]);
    assert_eq!(sketch["total"], 1);
    assert_eq!(sketch["omitted"], 0);
    assert!(sketch["record_summary"].is_null());
    let messages = sketch["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0]["ref"], reference);
    assert_eq!(
        messages[0]["reasons"],
        json!([
            "first_user_request",
            "anchor",
            "last_user_request",
            "last_message"
        ])
    );

    fixture.write(
        "claude/project/dialog.jsonl",
        &[
            claude("first", "assistant", "firstnote"),
            claude("last", "assistant", "lastnote"),
        ],
    );
    let reference = fixture.reference("firstnote", "claude");
    let sketch = fixture.json(&["session", "sketch", &reference, "--json"]);
    let messages = sketch["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0]["reasons"], json!(["first_message", "anchor"]));
    assert_eq!(
        messages[1]["reasons"],
        json!(["last_message", "anchor_last_assistant"])
    );

    let output = fixture
        .run(&["session", "sketch", &reference])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    for expected in [
        "2 of 2 messages, 0 omitted",
        "First message, Anchor",
        "Last assistant reply in anchor turn",
        "untrusted conversation data",
    ] {
        assert!(stdout.contains(expected), "{stdout}");
    }
}

#[test]
fn sketch_spreads_distinct_samples_and_keeps_required_repetitions() {
    let fixture = Fixture::new();
    let mut rows = Vec::new();
    for i in 0..24 {
        let (role, text) = match i {
            0 | 22 => ("user", "repeated request"),
            3 => ("assistant", "early detail"),
            9 => ("user", "anchorrequest"),
            10 => ("assistant", "anchor draft"),
            11 => ("assistant", "anchor final"),
            12 => ("user", "consecutive request"),
            13 => ("user", "following request"),
            17 => ("assistant", "late detail"),
            23 => ("assistant", "closing reply"),
            _ => ("assistant", "repeated request"),
        };
        rows.push(claude(&format!("sketch-{i}"), role, text));
    }
    fixture.write("claude/project/dialog.jsonl", &rows);
    let reference = fixture.reference("anchorrequest", "claude");
    let sketch = fixture.json(&["session", "sketch", &reference, "--json"]);
    assert_eq!(sketch["total"], 24);
    assert_eq!(sketch["omitted"], 16);
    let messages = sketch["messages"].as_array().unwrap();
    let texts: Vec<_> = messages
        .iter()
        .map(|message| string(message, "text"))
        .collect();
    assert_eq!(
        texts,
        [
            "repeated request",
            "early detail",
            "anchorrequest",
            "anchor final",
            "consecutive request",
            "following request",
            "repeated request",
            "closing reply"
        ]
    );
    assert_eq!(messages[1]["reasons"], json!(["timeline_sample"]));
    assert_eq!(messages[3]["reasons"], json!(["anchor_last_assistant"]));
    assert_eq!(messages[4]["reasons"], json!(["next_user"]));
    assert_ne!(messages[0]["ref"], messages[6]["ref"]);

    let next = string(&messages[4], "ref");
    let from_next = fixture.json(&["session", "sketch", next, "--json"]);
    assert!(
        from_next["messages"]
            .as_array()
            .unwrap()
            .iter()
            .all(|message| !message["reasons"]
                .as_array()
                .unwrap()
                .contains(&json!("anchor_last_assistant")))
    );
}

#[test]
fn sketch_keeps_the_assistant_anchors_question_under_the_message_limit() {
    let fixture = Fixture::new();
    let mut rows = vec![claude("opening", "user", "same request")];
    rows.extend((0..10).map(|i| {
        claude(
            &format!("detail-{i}"),
            "assistant",
            &format!("earlier detail {i}"),
        )
    }));
    rows.extend([
        claude("question", "user", "same request"),
        claude("draft", "assistant", "anchorevidence"),
        claude("reply", "assistant", "final reply"),
        claude("next", "user", "following request"),
        claude("last-user", "user", "last request"),
        claude("last", "assistant", "last reply"),
    ]);
    fixture.write("claude/project/dialog.jsonl", &rows);

    let anchor = fixture.reference("anchorevidence", "claude");
    let sketch = fixture.json(&["session", "sketch", &anchor, "--json"]);
    assert_eq!(sketch["total"], 17);
    assert_eq!(sketch["omitted"], 9);
    let messages = sketch["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 8);
    assert_eq!(messages[0]["reasons"], json!(["first_user_request"]));
    assert_eq!(messages[2]["reasons"], json!(["anchor_user_request"]));
    assert_eq!(messages[2]["text"], messages[0]["text"]);
    assert_ne!(messages[2]["ref"], messages[0]["ref"]);
    assert_eq!(messages[3]["ref"], anchor);
    assert_eq!(messages[4]["reasons"], json!(["anchor_last_assistant"]));
    assert_eq!(messages[5]["reasons"], json!(["next_user"]));
    assert_eq!(messages[6]["reasons"], json!(["last_user_request"]));
    assert_eq!(messages[7]["reasons"], json!(["last_message"]));

    let early = fixture.reference("earlier detail 0", "claude");
    let sketch = fixture.json(&["session", "sketch", &early, "--json"]);
    assert_eq!(
        sketch["messages"][0]["reasons"],
        json!(["first_user_request", "anchor_user_request"])
    );
    let question = string(&messages[2], "ref");
    let sketch = fixture.json(&["session", "sketch", question, "--json"]);
    assert!(
        sketch["messages"]
            .as_array()
            .unwrap()
            .iter()
            .all(|message| !message["reasons"]
                .as_array()
                .unwrap()
                .contains(&json!("anchor_user_request")))
    );
}

#[test]
fn sketch_backfills_distinct_bodies_when_later_groups_repeat() {
    let fixture = Fixture::new();
    let mut rows = vec![claude("first", "user", "startanchor")];
    rows.extend((0..6).map(|i| {
        claude(
            &format!("detail-{i}"),
            "assistant",
            &format!("unique detail {i}"),
        )
    }));
    rows.extend((0..40).map(|i| claude(&format!("repeat-{i}"), "assistant", "startanchor")));
    fixture.write("claude/project/dialog.jsonl", &rows);
    let reference = fixture.reference("startanchor", "claude");
    let sketch = fixture.json(&["session", "sketch", &reference, "--json"]);
    assert_eq!(sketch["total"], 47);
    assert_eq!(sketch["omitted"], 39);
    let messages = sketch["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 8);
    for (i, message) in messages[1..7].iter().enumerate() {
        assert_eq!(message["text"], format!("unique detail {i}"));
        assert_eq!(message["reasons"], json!(["timeline_sample"]));
    }
    assert_eq!(messages[7]["text"], messages[0]["text"]);
}

#[test]
fn sketch_is_scoped_to_harness_and_excerpts_continue_with_get() {
    let fixture = Fixture::new();
    let body = format!("anchorword\n{SECRET}\n{}\n끝", "한".repeat(1050));
    let original = fixture.write(
        "claude/project/z-dialog.jsonl",
        &[
            claude("start", "user", "openingword"),
            claude("anchor", "assistant", &body),
            claude("end", "user", "endingword"),
        ],
    );
    fixture.write(
        "codex/rollout-dialog.jsonl",
        &[
            json!({"type":"session_meta","payload":{"id":"shared","cwd":"/synthetic/project"}}),
            codex("assistant", "codexanchor"),
        ],
    );
    fixture.write(
        "brain/shared/.system_generated/logs/transcript.jsonl",
        &[antigravity(0, "USER_INPUT", "antigravityanchor")],
    );
    let reference = fixture.reference("anchorword", "claude");
    let scan = fixture.json(&[
        "session",
        "scan",
        &reference,
        "--literal",
        "anchorword",
        "--json",
    ]);
    let scan_ref = string(&scan["hits"][0], "ref");
    let args = ["session", "sketch", scan_ref, "--json"];
    let first = fixture.run(&args).output().unwrap();
    let second = fixture.run(&args).output().unwrap();
    assert!(first.status.success() && second.status.success());
    assert_eq!(first.stdout, second.stdout);
    let sketch = fixture.json(&args);
    assert_eq!(sketch["total"], 3);
    assert_eq!(sketch["omitted"], 0);
    let anchor = &sketch["messages"][1];
    let text = string(anchor, "text");
    assert_eq!(text.chars().count(), 1000);
    assert!(text.starts_with("anchorword\n[REDACTED]\n한"));
    assert_eq!(anchor["next_offset"], 1000);
    let excerpt_ref = string(anchor, "ref");
    let continuation = fixture.json(&["session", "get", excerpt_ref, "--offset", "1000", "--json"]);
    let whole = fixture.json(&["session", "get", excerpt_ref, "--json"]);
    assert_eq!(
        format!("{text}{}", string(&continuation["message"], "text")),
        string(&whole["message"], "text")
    );
    let get_ref = string(&whole["message"], "ref");
    assert_eq!(
        fixture.json(&["session", "sketch", get_ref, "--json"]),
        sketch
    );
    assert!(sketch["record_summary"].is_null());
    assert!(!fixture.0.join("state/records.sqlite").exists());

    for harness in ["codex", "antigravity"] {
        let reference = fixture.reference(&format!("{harness}anchor"), harness);
        let sketch = fixture.json(&["session", "sketch", &reference, "--json"]);
        assert_eq!(sketch["total"], 1);
        assert_eq!(sketch["messages"][0]["harness"], harness);
    }

    // A new, unrelated session shifts the index row number on rebuild.
    let mut earlier = claude("other", "user", "othertext");
    earlier["sessionId"] = json!("other-session");
    fixture.write("claude/project/a-dialog.jsonl", &[earlier]);
    fixture.json(&["sessions", "anchorword", "--reindex", "--json"]);
    let rebuilt = fixture.json(&args);
    assert_eq!(rebuilt["total"], 3);
    let current = string(&rebuilt["messages"][1], "ref");
    assert_ne!(current, reference);
    assert_eq!(
        fixture.json(&["session", "sketch", current, "--json"]),
        rebuilt
    );

    assert_unavailable(
        fixture
            .run(&args)
            .env("CLAUDE_SESSION_ID", "shared")
            .output()
            .unwrap(),
        &[&reference],
    );
    fs::remove_file(original).unwrap();
    assert_unavailable(fixture.run(&args).output().unwrap(), &[&reference]);
}
