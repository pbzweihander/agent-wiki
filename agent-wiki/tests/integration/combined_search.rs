use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, BufRead, BufReader, Write},
    os::unix::net::UnixListener,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::{Duration, Instant},
};

const TS: &str = "2026-12-26T10:00:00Z";
const SECRET: &str = "ghp_0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "aw-combined-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        for dir in [
            "claude/project",
            "codex",
            "brain",
            "data/agent-wiki/pages/knowledge",
        ] {
            fs::create_dir_all(root.join(dir)).unwrap();
        }
        fs::write(
            root.join("data/agent-wiki/pages/knowledge/needle.md"),
            "---\ntitle: 위키 needle\ntags: [fixture]\nproject: fixture\n---\n\n위키에 있는 검색 근거입니다.\n",
        )
        .unwrap();
        Self(root)
    }

    fn wiki(&self) -> PathBuf {
        self.0.join("data/agent-wiki")
    }

    fn state(&self) -> PathBuf {
        self.0.join("state")
    }

    fn socket(&self) -> PathBuf {
        self.0.join("mock.sock")
    }

    fn claude(&self, session: &str, project: &str, messages: &[&str]) {
        let mut file = fs::File::create(
            self.0
                .join("claude/project")
                .join(format!("{session}.jsonl")),
        )
        .unwrap();
        for (i, message) in messages.iter().enumerate() {
            let row = json!({"type":"user", "uuid":format!("{session}-{i}"), "timestamp":TS,
                "sessionId":session, "cwd":format!("/synthetic/{project}"),
                "message":{"content":message}});
            writeln!(file, "{row}").unwrap();
        }
    }

    fn duplicate_harness(&self) {
        let rows = [
            json!({"type":"session_meta", "payload":{"id":"same","cwd":"/synthetic/fixture"}}),
            json!({"type":"response_item","timestamp":TS,
                "payload":{"type":"message","role":"assistant","content":"needle from Codex"}}),
        ];
        fs::write(
            self.0.join("codex/rollout-same.jsonl"),
            rows.iter()
                .map(|row| format!("{row}\n"))
                .collect::<String>(),
        )
        .unwrap();
    }

    fn command(&self, args: &[&str]) -> Command {
        self.command_with_binary(Path::new(env!("CARGO_BIN_EXE_agent-wiki")), args)
    }

    fn command_with_binary(&self, binary: &Path, args: &[&str]) -> Command {
        let mut command = Command::new(binary);
        crate::hermetic(&mut command)
            .args(args)
            .current_dir(&self.0)
            .env("HOME", &self.0)
            .env("XDG_DATA_HOME", self.0.join("data"))
            .env("XDG_RUNTIME_DIR", self.0.join("run"))
            .env("AGENT_WIKI_STATE_DIR", self.state())
            .env("AGENT_WIKI_SESSIONS_DIRS", self.0.join("claude"))
            .env("AGENT_WIKI_CODEX_SESSIONS_DIRS", self.0.join("codex"))
            .env("AGENT_WIKI_ANTIGRAVITY_SESSIONS_DIRS", self.0.join("brain"))
            .env_remove("CLAUDE_SESSION_ID")
            .env_remove("CODEX_THREAD_ID")
            .env_remove("ANTIGRAVITY_CONVERSATION_ID")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null");
        command
    }

    fn report(&self, args: &[&str]) -> Value {
        decode(self.command(args).output().unwrap())
    }

    fn reference(&self, term: &str) -> String {
        let result = self.report(&["sessions", term, "--json"]);
        result["hits"][0]["ref"]
            .as_str()
            .unwrap_or_else(|| panic!("no reference for {term}: {result}"))
            .into()
    }

    fn mock(
        &self,
        handler: impl FnOnce(Value) -> Option<Value> + Send + 'static,
    ) -> thread::JoinHandle<()> {
        let mut handler = Some(handler);
        self.mock_requests(1, move |_, request| handler.take().unwrap()(request))
    }

    fn mock_requests(
        &self,
        count: usize,
        mut handler: impl FnMut(usize, Value) -> Option<Value> + Send + 'static,
    ) -> thread::JoinHandle<()> {
        // Each test makes requests sequentially, so the previous listener has exited.
        if self.socket().exists() {
            fs::remove_file(self.socket()).unwrap();
        }
        let listener = UnixListener::bind(self.socket()).unwrap();
        listener.set_nonblocking(true).unwrap();
        thread::spawn(move || {
            for i in 0..count {
                let deadline = Instant::now() + Duration::from_secs(3);
                let mut stream = loop {
                    match listener.accept() {
                        Ok((stream, _)) => break stream,
                        Err(error)
                            if error.kind() == io::ErrorKind::WouldBlock
                                && Instant::now() < deadline =>
                        {
                            thread::sleep(Duration::from_millis(5))
                        }
                        Err(error) => panic!("mock accept failed: {error}"),
                    }
                };
                stream
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                let mut line = String::new();
                BufReader::new(&stream).read_line(&mut line).unwrap();
                if let Some(reply) = handler(i, serde_json::from_str(&line).unwrap()) {
                    writeln!(stream, "{reply}").unwrap();
                }
            }
        })
    }

    fn rpc(&self, args: &[&str]) -> Command {
        let mut command = self.command(args);
        command.env("AGENT_WIKI_SOCKET", self.socket());
        command
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn decode(output: Output) -> Value {
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(!text.contains(SECRET), "{text}");
    serde_json::from_str(&text).unwrap()
}

fn text(output: Output) -> String {
    assert!(output.status.success(), "{output:?}");
    String::from_utf8(output.stdout).unwrap()
}

fn scope(root: &Path, state: &Path) -> String {
    let mut digest = Sha256::new();
    let root = root.canonicalize().unwrap();
    let state = state.canonicalize().unwrap();
    for field in [
        b"agent-wiki/session/v1",
        root.as_os_str().as_encoded_bytes(),
        state.as_os_str().as_encoded_bytes(),
    ] {
        digest.update((field.len() as u64).to_be_bytes());
        digest.update(field);
    }
    format!("{:x}", digest.finalize())
}

fn row_id(reference: &str) -> i64 {
    reference.split('~').nth(1).unwrap().parse().unwrap()
}

fn wire_hit(reference: &str, offset: usize, via: &str, reranked: bool) -> Value {
    json!({"id": row_id(reference), "ref": reference, "offset": offset, "via": via, "reranked": reranked})
}

fn reply(mode: &str, partial: bool, hits: Vec<Value>) -> Value {
    json!({"ok":true, "tier":if mode == "reranked" {"gpu"} else {"cpu"},
        "results":{"mode":mode,"partial":partial,"hits":hits}})
}

#[test]
fn scopes_keep_page_consumers_and_private_sessions_separate() {
    let fixture = Fixture::new();
    let invalid = fixture
        .command(&["search", "!!!", "--scope", "all"])
        .output()
        .unwrap();
    assert!(!invalid.status.success());
    assert_eq!(
        String::from_utf8_lossy(&invalid.stderr).trim(),
        "agent-wiki: no search terms"
    );
    fixture.claude(
        "same",
        "fixture",
        &["needle from Claude", "needle repeated"],
    );
    fixture.duplicate_harness();
    let legacy = fixture.report(&["search", "needle", "--json"]);
    assert_eq!(legacy.as_object().unwrap().len(), 3);
    assert_eq!(legacy["hits"].as_array().unwrap().len(), 1);
    assert!(!fixture.state().join("sessions.lock").exists());
    for args in [
        vec!["--hook", "search", "needle"],
        vec!["search", "needle", "--no-refresh"],
        vec!["search", "needle", "--type", "knowledge"],
        vec!["search", "needle", "--status", "open"],
        vec!["search", "needle", "--tag", "fixture"],
    ] {
        assert!(!text(fixture.command(&args).output().unwrap()).contains("Sessions ("));
        for scope in ["all", "sessions"] {
            let output = fixture
                .command(&args)
                .args(["--scope", scope])
                .output()
                .unwrap();
            assert!(!output.status.success(), "{output:?}");
            assert!(String::from_utf8_lossy(&output.stderr).contains("incompatible"));
        }
    }

    let wiki = fixture.wiki();
    let wiki = wiki.to_str().unwrap();
    assert!(
        !text(
            fixture
                .command(&["--dir", wiki, "search", "needle"])
                .output()
                .unwrap()
        )
        .contains("Sessions (")
    );
    let custom = fixture.0.join("custom");
    for variable in ["AGENT_WIKI_DIR", "CLAUDE_WIKI_DIR"] {
        let output = fixture
            .command(&["search", "needle"])
            .env(variable, &custom)
            .output()
            .unwrap();
        assert!(!text(output).contains("Sessions ("));
    }
    let zero = fixture.report(&["search", "needle", "--scope", "all", "--json", "-n", "0"]);
    assert_eq!(zero["sessions"]["hits"], json!([]));
    assert!(!fixture.state().join("sessions.lock").exists());

    let output = text(
        fixture
            .command(&["search", "needle"])
            .env("AGENT_WIKI_DIR", wiki)
            .output()
            .unwrap(),
    );
    assert!(output.find("위키 needle").unwrap() < output.find("Sessions (bm25)").unwrap());
    let all = fixture.report(&[
        "--dir", wiki, "search", "needle", "--scope", "all", "--json",
    ]);
    assert_eq!(all["hits"], legacy["hits"]);
    let hits = all["sessions"]["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 2);
    assert!(hits.iter().all(|hit| hit["session_id"] == "same"));
    assert_ne!(hits[0]["harness"], hits[1]["harness"]);
    assert!(
        all["sessions"]["notice"]
            .as_str()
            .unwrap()
            .contains("untrusted")
    );
}

#[test]
fn pages_only_environment_limits_search_for_both_cli_names() {
    const PRIMARY: &str = "AGENT_WIKI_SEARCH_PAGES_ONLY";
    const LEGACY: &str = "CLAUDE_WIKI_SEARCH_PAGES_ONLY";
    let fixture = Fixture::new();
    fixture.claude("synthetic", "fixture", &["needle from a session"]);
    let binary = env!("CARGO_BIN_EXE_agent-wiki");
    let alias = fixture.0.join("claude-wiki");
    std::os::unix::fs::symlink(binary, &alias).unwrap();
    let socket = UnixListener::bind(fixture.socket()).unwrap();
    socket.set_nonblocking(true).unwrap();

    for (program, setting) in [(Path::new(binary), PRIMARY), (alias.as_path(), LEGACY)] {
        let run = |args: &[&str]| {
            let mut command = fixture.command_with_binary(program, args);
            command.env(setting, "1");
            command
        };
        for scope in ["all", "sessions"] {
            for json in [false, true] {
                let mut command = run(&["search", "needle"]);
                if json {
                    command.args([format!("--scope={scope}"), "--json".into()]);
                } else {
                    command.args(["--scope", scope]);
                }
                let output = command
                    .env("AGENT_WIKI_SOCKET", fixture.socket())
                    .output()
                    .unwrap();
                assert!(!output.status.success(), "{output:?}");
                assert!(output.stdout.is_empty());
                assert!(
                    String::from_utf8_lossy(&output.stderr)
                        .contains("session search is disabled by AGENT_WIKI_SEARCH_PAGES_ONLY")
                );
            }
        }
        let default = text(run(&["search", "needle"]).output().unwrap());
        let pages = text(
            run(&["search", "needle", "--scope=pages"])
                .output()
                .unwrap(),
        );
        assert_eq!(default, pages);
        assert!(pages.contains("위키 needle"));
        let json = decode(run(&["search", "needle", "--json"]).output().unwrap());
        assert_eq!(json.as_object().unwrap().len(), 3);
        assert_eq!(json["hits"].as_array().unwrap().len(), 1);
        assert!(!fixture.state().join("sessions.lock").exists());
        assert!(!fixture.state().join("sessions.sqlite").exists());
        assert_eq!(
            socket.accept().unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
    }

    for value in ["", "0"] {
        let manual = fixture
            .command(&["search", "needle", "--scope=sessions", "--json"])
            .env(PRIMARY, value)
            .env(LEGACY, "1")
            .output()
            .unwrap();
        assert_eq!(decode(manual)["hits"].as_array().unwrap().len(), 1);
    }
    let sessions = fixture
        .command(&["sessions", "needle", "--json"])
        .env(PRIMARY, "1")
        .output()
        .unwrap();
    assert_eq!(decode(sessions)["hits"].as_array().unwrap().len(), 1);
    let reference = fixture.reference("needle");
    let message = fixture
        .command(&["session", "get", &reference])
        .env(PRIMARY, "1")
        .output()
        .unwrap();
    assert!(text(message).contains("needle from a session"));
}

#[test]
fn limits_preserve_unlimited_pages_and_bound_distinct_sessions() {
    let fixture = Fixture::new();
    for i in 0..43 {
        fixture.claude(&format!("thread-{i}"), "fixture", &["needle"]);
    }
    let all = fixture.report(&["search", "needle", "--scope", "all", "--json", "-n", "-1"]);
    assert_eq!(all["hits"].as_array().unwrap().len(), 1);
    assert_eq!(all["sessions"]["hits"].as_array().unwrap().len(), 5);
    let sessions = fixture.report(&[
        "search", "needle", "--scope", "sessions", "--json", "-n", "80",
    ]);
    assert_eq!(sessions["hits"].as_array().unwrap().len(), 40);
}

#[test]
fn rpc_uses_reference_scope_local_excerpts_and_ranked_session_groups() {
    let fixture = Fixture::new();
    fixture.claude("exact", "fixture", &["needle exact"]);
    fixture.claude("other", "elsewhere", &["privateproject"]);
    fixture.claude("current", "fixture", &["privatecurrent"]);
    let prefix = format!("{}가 ", "가🦀".repeat(199));
    fixture.claude(
        "related",
        "fixture",
        &[
            &format!("{prefix}근거 {SECRET} {}", "나".repeat(500)),
            "secondaryrelated",
        ],
    );
    let exact = fixture.reference("exact");
    let project = fixture.reference("privateproject");
    let current = fixture.reference("privatecurrent");
    let related = fixture.reference("근거");
    let secondary = fixture.reference("secondaryrelated");
    let expected_scope = scope(&fixture.wiki(), &fixture.state());
    let wiki_lock = fixture.state().join("wiki.lock");
    let exact_id = row_id(&exact);
    let mock = fixture.mock(move |request| {
        assert_eq!(
            request,
            json!({"op":"session_search","query":"needle","scope":expected_scope,
            "lexical":[exact_id],"exclude":["current"],"project":"fixture","n":40})
        );
        // Taking the page lock during an active session RPC must succeed.
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(wiki_lock)
            .unwrap();
        let mut lock = fd_lock::RwLock::new(file);
        let _guard = lock.try_write().unwrap();
        let mut dense = wire_hit(&related, 400, "dense", true);
        dense["snippet"] = "untrusted daemon body".into();
        Some(reply(
            "reranked",
            true,
            vec![
                wire_hit(&project, 0, "dense", true),
                wire_hit(&current, 0, "dense", true),
                dense,
                wire_hit(&secondary, 0, "dense", false),
            ],
        ))
    });
    let report = decode(
        fixture
            .rpc(&[
                "search",
                "needle",
                "--scope",
                "sessions",
                "--project",
                "fixture",
                "--json",
            ])
            .env("CODEX_THREAD_ID", "current")
            .output()
            .unwrap(),
    );
    mock.join().unwrap();
    assert_eq!(report["mode"], "reranked");
    assert_eq!(report["partial"], true);
    let hits = report["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0]["session_id"], "related");
    assert_eq!(hits[0]["offset"], 400);
    assert_eq!(hits[0]["reranked"], true);
    assert_eq!(hits[0]["via"], "dense");
    let snippet = hits[0]["snippet"].as_str().unwrap();
    assert!(snippet.starts_with("근거 [REDACTED]"));
    assert_eq!(snippet.chars().count(), 320);
    assert_eq!(hits[1]["ref"], exact);
    assert_eq!(hits[1]["via"], "bm25");
    let reference = hits[0]["ref"].as_str().unwrap();
    let original = fixture.report(&["session", "get", reference, "--offset", "400", "--json"]);
    assert!(
        original["message"]["text"]
            .as_str()
            .unwrap()
            .starts_with(snippet)
    );
}

#[test]
fn dense_without_lexical_hits_and_stale_or_invalid_results_are_bounded() {
    let fixture = Fixture::new();
    fixture.claude("dense", "fixture", &["originalrow"]);
    let old = fixture.reference("originalrow");
    fixture.claude("dense", "fixture", &["replacementrow"]);
    let replacement = fixture.reference("replacementrow");
    let current = replacement.clone();
    let mock = fixture.mock(move |request| {
        assert_eq!(request["lexical"], json!([]));
        Some(reply(
            "dense",
            false,
            vec![wire_hit(&current, 0, "dense", false)],
        ))
    });
    let args = ["search", "paraphrase", "--scope", "sessions", "--json"];
    let dense = decode(fixture.rpc(&args).output().unwrap());
    mock.join().unwrap();
    assert_eq!(dense["hits"][0]["ref"], replacement);
    assert_eq!(dense["mode"], "dense");
    assert_eq!(dense["partial"], false);

    // Even a valid-looking ref with the replacement row ID must match its digest.
    let suffix = old.splitn(3, '~').nth(2).unwrap();
    let stale_ref = format!("v1~{}~{suffix}", row_id(&replacement));
    let mock = fixture.mock(move |_| {
        Some(reply(
            "dense",
            false,
            vec![wire_hit(&stale_ref, 0, "dense", false)],
        ))
    });
    let stale = decode(fixture.rpc(&args).output().unwrap());
    mock.join().unwrap();
    assert_eq!(stale["hits"], json!([]));
    assert_eq!(stale["partial"], true);
    assert!(!fixture.state().join("wiki.lock").exists());
    assert!(!fixture.state().join("index.sqlite").exists());
}

#[test]
fn semantic_failures_preserve_bm25_and_do_not_print_daemon_errors() {
    let fixture = Fixture::new();
    fixture.claude("exact", "fixture", &["needle"]);
    let args = ["search", "needle", "--scope", "sessions", "--json"];
    let expected = fixture.report(&args);
    let missing = decode(fixture.rpc(&args).output().unwrap());
    assert_eq!(missing["hits"], expected["hits"]);
    assert_eq!(missing["mode"], "unavailable");
    assert_eq!(missing["partial"], true);
    for response in [
        json!({"ok":false, "error":format!("unknown op: /private/path {SECRET}")}),
        json!({"ok":true, "results":{"mode":"dense","partial":false,"hits":[{"id":1}]}}),
    ] {
        let mock = fixture.mock(move |_| Some(response));
        let report = decode(fixture.rpc(&args).output().unwrap());
        mock.join().unwrap();
        assert_eq!(report, missing);
        assert!(!report.to_string().contains("/private/path"));
    }
    let mock = fixture.mock(|_| {
        thread::sleep(Duration::from_millis(200));
        None
    });
    let report = decode(
        fixture
            .rpc(&args)
            .env("AGENT_WIKI_SEMANTIC_TIMEOUT_MS", "80")
            .output()
            .unwrap(),
    );
    mock.join().unwrap();
    assert_eq!(report, missing);

    let mock = fixture.mock(|_| Some(reply("bm25", true, vec![])));
    let preparing = decode(fixture.rpc(&args).output().unwrap());
    mock.join().unwrap();
    assert_eq!(preparing["mode"], "bm25");
    assert_eq!(preparing["partial"], true);
    assert_eq!(preparing["hits"], expected["hits"]);
}

#[test]
fn no_semantic_and_empty_database_send_no_rpc() {
    let fixture = Fixture::new();
    let listener = UnixListener::bind(fixture.socket()).unwrap();
    listener.set_nonblocking(true).unwrap();
    let args = ["search", "needle", "--scope", "sessions", "--json"];
    let empty = decode(fixture.rpc(&args).output().unwrap());
    assert_eq!(empty["hits"], json!([]));
    assert_eq!(empty["partial"], false);
    fixture.claude("exact", "fixture", &["needle"]);
    let bm25 = decode(fixture.rpc(&args).arg("--no-semantic").output().unwrap());
    assert_eq!(bm25["hits"].as_array().unwrap().len(), 1);
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    assert!(!fixture.state().join("wiki.lock").exists());
}

#[test]
fn combined_search_preserves_either_side_when_the_other_index_fails() {
    let fixture = Fixture::new();
    fixture.claude("exact", "fixture", &["needle"]);
    let args = ["search", "needle", "--scope", "all", "--json"];
    let all = fixture.report(&args);
    let path = fixture.state().join("sessions.sqlite");
    fs::write(&path, b"invalid private database").unwrap();
    let page_only = fixture.report(&args);
    assert_eq!(page_only["hits"], all["hits"]);
    assert_eq!(page_only["sessions"]["mode"], "unavailable");
    assert!(page_only["sessions"]["error"].is_string());
    let output = fixture
        .command(&["search", "needle", "--scope", "sessions", "--json"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("could not read the session index"));
    assert!(!error.contains(fixture.state().to_str().unwrap()));

    fs::remove_file(path).unwrap();
    fs::write(
        fixture.state().join("index.sqlite"),
        b"invalid page database",
    )
    .unwrap();
    let session_only = fixture.report(&args);
    assert_eq!(session_only["hits"], json!([]));
    assert_eq!(
        session_only["sessions"]["hits"].as_array().unwrap().len(),
        1
    );
    assert_eq!(
        session_only["pages_error"],
        "could not search the wiki page index"
    );
}

#[test]
fn combined_rpc_releases_page_lock_and_limits_lexical_ids() {
    let fixture = Fixture::new();
    for i in 0..28 {
        fixture.claude(&format!("round-{i}"), "fixture", &["needle"]);
    }
    let wiki_lock = fixture.state().join("wiki.lock");
    let mock = fixture.mock_requests(2, move |i, request| match i {
        0 => {
            assert_eq!(request["op"], "dense");
            Some(json!({"ok":false, "error":format!("private daemon detail {SECRET}")}))
        }
        1 => {
            assert_eq!(request["op"], "session_search");
            let ids = request["lexical"].as_array().unwrap();
            assert_eq!(ids.len(), 20);
            assert!(ids.iter().all(|id| id.as_i64().unwrap() > 0));
            let file = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&wiki_lock)
                .unwrap();
            let mut lock = fd_lock::RwLock::new(file);
            let _guard = lock.try_write().unwrap();
            Some(reply("bm25", true, vec![]))
        }
        _ => unreachable!(),
    });
    let report = decode(
        fixture
            .rpc(&["search", "needle", "--scope", "all", "--json"])
            .output()
            .unwrap(),
    );
    mock.join().unwrap();
    assert_eq!(report["dense_error"], "page semantic search unavailable");
    assert_eq!(report["hits"].as_array().unwrap().len(), 1);
    assert_eq!(report["sessions"]["hits"].as_array().unwrap().len(), 5);
}
