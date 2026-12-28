//! Keep the page and session searches independent, including their locks and errors.
use crate::{ensure_layout, index, open_lock, search, session_search};
use anyhow::{Result, bail};
use clap::{Args as ClapArgs, ValueEnum};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, Write},
    path::Path,
};

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Scope {
    All,
    Pages,
    Sessions,
}

#[derive(ClapArgs)]
pub struct Args {
    #[arg(required = true)]
    pub terms: Vec<String>,
    #[arg(short, default_value_t = 10, allow_negative_numbers = true)]
    pub n: i64,
    #[command(flatten)]
    pub filters: search::Filters,
    /// Use only BM25 ranking for pages and sessions
    #[arg(long)]
    pub no_semantic: bool,
    #[arg(long)]
    pub json: bool,
    /// Read the existing page index as is: no lock, migration or reindexing
    #[arg(long)]
    no_refresh: bool,
    /// Search both sources, only wiki pages, or only session messages
    #[arg(long)]
    scope: Option<Scope>,
}

impl Args {
    fn scope(&self, root: &Path, hook: bool, dir: bool) -> Result<Scope> {
        if crate::compat::var_os("AGENT_WIKI_SEARCH_PAGES_ONLY").is_some_and(|value| value == "1") {
            if matches!(self.scope, Some(Scope::All | Scope::Sessions)) {
                bail!("session search is disabled by AGENT_WIKI_SEARCH_PAGES_ONLY");
            }
            return Ok(Scope::Pages);
        }
        let page_filter = self.filters.kind.is_some()
            || self.filters.status.is_some()
            || self.filters.tag.is_some();
        let page_only = self.no_refresh || hook || page_filter;
        if let Some(scope) = self.scope {
            if page_only && scope != Scope::Pages {
                bail!(
                    "session search is incompatible with --hook, --no-refresh, --type, --status and --tag"
                );
            }
            return Ok(scope);
        }
        if page_only || self.json || dir {
            return Ok(Scope::Pages);
        }
        let default = crate::default_wiki_root();
        let canonical = |path: &Path| fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let custom = root != default && canonical(root) != canonical(&default);
        Ok(if custom { Scope::Pages } else { Scope::All })
    }
}

fn pages(
    root: &Path,
    args: &Args,
    combined: bool,
    out: &mut impl Write,
    err: &mut impl Write,
) -> Result<()> {
    if args.no_refresh {
        if let Some(db) = index::open_read_only(root)? {
            return search::search(root, &db, args, combined, out, err);
        }
        writeln!(
            err,
            "agent-wiki: no index yet under {}; run the command without --no-refresh to build it",
            root.display()
        )?;
        if args.json {
            writeln!(out, "{}", empty_pages())?;
        }
        return Ok(());
    }
    let mut lock = open_lock(root)?;
    let _guard = lock.write()?;
    ensure_layout(root)?;
    let mut db = index::open(root)?;
    index::refresh(root, &mut db)?;
    search::search(root, &db, args, combined, out, err)
}

fn empty_pages() -> Value {
    json!({"hits": [], "dense": "disabled", "lexical": false})
}

pub fn run(root: &Path, args: &Args, hook: bool, dir: bool) -> Result<i32> {
    let scope = args.scope(root, hook, dir)?;
    let mut out = io::stdout().lock();
    let mut err = io::stderr().lock();
    match scope {
        Scope::Pages => pages(root, args, false, &mut out, &mut err)?,
        Scope::Sessions => {
            let sessions = session_search::run(root, args, 40)?;
            if args.json {
                writeln!(out, "{}", serde_json::to_string(&sessions)?)?;
            } else {
                sessions.print(&mut out, true)?;
            }
        }
        Scope::All => return all(root, args, &mut out, &mut err),
    }
    Ok(0)
}

fn all(root: &Path, args: &Args, out: &mut impl Write, err: &mut impl Write) -> Result<i32> {
    if search::fts_query(&args.terms).is_empty() {
        bail!("no search terms");
    }
    const PAGES_ERROR: &str = "could not search the wiki page index";
    let mut page_output = Vec::new();
    let mut page_notes = Vec::new();
    let page_result = pages(root, args, true, &mut page_output, &mut page_notes);
    let sessions = session_search::run(root, args, 5);
    let failed = page_result.is_err() && sessions.is_err();
    let sessions = sessions.unwrap_or_else(|_| session_search::Report::index_error());
    if args.json {
        let mut report = if page_result.is_ok() {
            serde_json::from_slice(&page_output)?
        } else {
            let mut report = empty_pages();
            report["pages_error"] = PAGES_ERROR.into();
            report
        };
        report["sessions"] = serde_json::to_value(sessions)?;
        writeln!(out, "{report}")?;
    } else {
        if page_result.is_ok() {
            out.write_all(&page_output)?;
            err.write_all(&page_notes)?;
        } else {
            writeln!(err, "agent-wiki: {PAGES_ERROR}")?;
        }
        sessions.print(out, false)?;
    }
    Ok(i32::from(failed))
}
