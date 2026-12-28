//! Search the private, redacted session index independently of wiki pages.
use crate::{
    combined_search::Args,
    search, semantic,
    session_read::{self, Reader, SearchExcerpt, SearchRegion},
    sessions, storage,
};
use anyhow::Result;
use chrono::Utc;
use rusqlite::{Connection, params_from_iter, types::Value};
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, fs, io::Write, path::Path};

const LEXICAL_LIMIT: usize = 20;
const RPC_LIMIT: usize = 40;

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Bm25,
    Dense,
    Reranked,
    #[serde(skip_deserializing)]
    Unavailable,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Self::Bm25 => "bm25",
            Self::Dense => "dense",
            Self::Reranked => "reranked",
            Self::Unavailable => "unavailable",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Via {
    Bm25,
    Dense,
    Both,
}

impl Via {
    fn label(self) -> &'static str {
        match self {
            Self::Bm25 => "bm25",
            Self::Dense => "dense",
            Self::Both => "both",
        }
    }
}

#[derive(Deserialize)]
pub struct Ranked {
    mode: Mode,
    partial: bool,
    hits: Vec<RankedHit>,
}

#[derive(Deserialize)]
struct RankedHit {
    id: i64,
    #[serde(rename = "ref")]
    reference: String,
    offset: usize,
    via: Via,
    reranked: bool,
}

impl Ranked {
    fn valid(&self, lexical: &[i64]) -> bool {
        let mut ids = HashSet::new();
        self.hits.len() <= RPC_LIMIT
            && self.hits.iter().all(|hit| {
                let from_lexical = matches!(hit.via, Via::Bm25 | Via::Both);
                hit.id > 0
                    && ids.insert(hit.id)
                    && from_lexical == lexical.contains(&hit.id)
                    && (self.mode != Mode::Bm25 || hit.via == Via::Bm25)
                    && (self.mode == Mode::Reranked || !hit.reranked)
            })
    }
}

#[derive(Serialize)]
struct Hit {
    #[serde(flatten)]
    excerpt: SearchExcerpt,
    via: Via,
    reranked: bool,
}

#[derive(Serialize)]
pub struct Report {
    hits: Vec<Hit>,
    notice: &'static str,
    mode: Mode,
    partial: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<&'static str>,
}

impl Report {
    fn bm25() -> Self {
        Self {
            hits: Vec::new(),
            notice: session_read::NOTICE,
            mode: Mode::Bm25,
            partial: false,
            error: None,
        }
    }

    pub fn index_error() -> Self {
        Self {
            mode: Mode::Unavailable,
            partial: true,
            error: Some("could not search the session index"),
            ..Self::bm25()
        }
    }

    pub fn print(&self, out: &mut impl Write, always: bool) -> Result<()> {
        if !always && self.hits.is_empty() && !self.partial {
            return Ok(());
        }
        writeln!(out, "Sessions ({})", self.mode.label())?;
        writeln!(out, "  {}", self.notice)?;
        if let Some(error) = self.error {
            writeln!(out, "  {error}")?;
        } else if self.partial {
            writeln!(out, "  Session search results are partial.")?;
        }
        if self.hits.is_empty() && !self.partial {
            writeln!(out, "  No session messages match.")?;
        }
        for hit in &self.hits {
            let SearchExcerpt {
                meta,
                snippet,
                offset,
                ..
            } = &hit.excerpt;
            writeln!(
                out,
                "  [{} {} {} · {}{}] {}",
                meta.harness,
                meta.role,
                meta.ts,
                hit.via.label(),
                if hit.reranked { ", reranked" } else { "" },
                meta.session_id.replace('\n', " "),
            )?;
            writeln!(out, "    {} (offset {offset})", meta.reference)?;
            writeln!(out, "    {}", snippet.replace('\n', " "))?;
        }
        Ok(())
    }
}

pub(super) struct Selection<'a> {
    project: &'a Option<String>,
    excluded: Vec<String>,
}

impl Selection<'_> {
    pub(super) fn permits(&self, project: &str, session_id: &str) -> bool {
        self.project
            .as_deref()
            .is_none_or(|filter| filter == project)
            && !self.excluded.iter().any(|id| id == session_id)
    }
}

struct LexicalHit {
    id: i64,
    snippet: String,
}

fn lexical_hits(
    db: &Connection,
    terms: &str,
    selection: &Selection<'_>,
    limit: usize,
) -> Result<Vec<LexicalHit>> {
    let mut filter = String::new();
    let mut values = vec![Value::Text(terms.into())];
    if let Some(project) = selection.project {
        filter += " and m.project = ?";
        values.push(project.clone().into());
    }
    for id in &selection.excluded {
        filter += " and m.session_id != ?";
        values.push(id.clone().into());
    }
    values.extend(sessions::relevance_params(selection.project, Utc::now()));
    let order = sessions::relevance_order("messages_fts", "m.project", "m.ts");
    let mut stmt = db.prepare(&format!(
        "select m.id, m.harness, m.session_id, snippet(messages_fts, 0, '', '', '', 40)
         from messages_fts join messages m on m.id = messages_fts.rowid
         where messages_fts match ? and m.id > 0 and m.role in ('user', 'assistant')
         and m.harness in ('claude', 'codex', 'antigravity'){filter}
         order by {order}, m.ts, m.id"
    ))?;
    let mut rows = stmt.query(params_from_iter(values))?;
    let mut hits = Vec::new();
    let mut keys = HashSet::new();
    while let Some(row) = rows.next()? {
        let first_in_session = keys.insert((row.get::<_, String>(1)?, row.get::<_, String>(2)?));
        if hits.len() < LEXICAL_LIMIT || first_in_session {
            hits.push(LexicalHit {
                id: row.get(0)?,
                snippet: row.get(3)?,
            });
        }
        if hits.len() >= LEXICAL_LIMIT && keys.len() >= limit {
            break;
        }
    }
    Ok(hits)
}

pub fn run(root: &Path, args: &Args, cap: usize) -> Result<Report> {
    let limit = usize::try_from(args.n).unwrap_or(cap).min(cap);
    if limit == 0 {
        return Ok(Report::bm25());
    }
    let terms = search::fts_query(&args.terms);
    if terms.is_empty() {
        return Err(session_read::InputError::NoTerms.into());
    }
    search_index(root, args, &terms, limit).map_err(session_read::public_error)
}

fn search_index(root: &Path, args: &Args, terms: &str, limit: usize) -> Result<Report> {
    // The reference scope includes the canonical wiki root. A session-only
    // search needs that directory, but does not initialize the page store.
    if !root.try_exists()? {
        fs::create_dir_all(root)?;
    }
    let mut lock = storage::lock(root, "sessions.lock")?;
    let _guard = lock.write()?;
    let db = sessions::open_for_read(root)?;
    let reader = Reader::new(root, &db)?;
    let selection = Selection {
        project: &args.filters.project,
        excluded: sessions::excluded_session_ids(None).collect(),
    };
    let lexical = lexical_hits(&db, terms, &selection, limit)?;
    let mut report = Report::bm25();
    let mut seen = HashSet::new();
    let ids: Vec<_> = lexical
        .iter()
        .take(LEXICAL_LIMIT)
        .map(|hit| hit.id)
        .collect();
    if !args.no_semantic
        && (!lexical.is_empty()
            || db.query_row("select exists(select 1 from messages)", [], |row| {
                row.get(0)
            })?)
        && let Some(ranked) = semantic::session_search(
            args.terms.join(" "),
            reader.scope(),
            ids.clone(),
            selection.excluded.clone(),
            selection.project.clone(),
            RPC_LIMIT,
        )
    {
        match ranked {
            Ok(ranked) if ranked.valid(&ids) => {
                report.mode = ranked.mode;
                report.partial = ranked.partial;
                for hit in ranked.hits {
                    // The server ranks rows but cannot supply printable content.
                    // Look up the current row by ID and check its full reference.
                    let excerpt = reader.search_excerpt(
                        hit.id,
                        Some(&hit.reference),
                        &selection,
                        SearchRegion::Offset(hit.offset),
                    )?;
                    if let Some(excerpt) = excerpt {
                        push(
                            &mut report,
                            &mut seen,
                            limit,
                            excerpt,
                            hit.via,
                            hit.reranked,
                        );
                    } else {
                        report.partial = true;
                    }
                }
            }
            _ => {
                report.mode = Mode::Unavailable;
                report.partial = true;
                report.error = Some("session semantic search unavailable; showing keyword matches");
            }
        }
    }
    for hit in lexical {
        if report.hits.len() >= limit {
            break;
        }
        if let Some(excerpt) = reader.search_excerpt(
            hit.id,
            None,
            &selection,
            SearchRegion::Fragment(&hit.snippet),
        )? {
            push(&mut report, &mut seen, limit, excerpt, Via::Bm25, false);
        }
    }
    Ok(report)
}

fn push(
    report: &mut Report,
    seen: &mut HashSet<(String, String)>,
    limit: usize,
    excerpt: SearchExcerpt,
    via: Via,
    reranked: bool,
) {
    if report.hits.len() < limit && seen.insert(excerpt.key.clone()) {
        report.hits.push(Hit {
            excerpt,
            via,
            reranked,
        });
    }
}
