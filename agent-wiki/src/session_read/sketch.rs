use super::{Anchor, COLUMNS, Message, MessageView, NOTICE, Reader, print_json, print_message};
use crate::records;
use anyhow::Result;
use rusqlite::{params, params_from_iter};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    path::Path,
};

const MESSAGE_LIMIT: usize = 8;
const EXCERPT_CHARS: usize = 1_000;

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum Reason {
    FirstUserRequest,
    FirstMessage,
    Anchor,
    LastUserRequest,
    LastMessage,
    AnchorUserRequest,
    AnchorLastAssistant,
    NextUser,
    TimelineSample,
}

impl Reason {
    fn label(self) -> &'static str {
        match self {
            Self::FirstUserRequest => "First user request",
            Self::FirstMessage => "First message",
            Self::Anchor => "Anchor",
            Self::LastUserRequest => "Last user request",
            Self::LastMessage => "Last message",
            Self::AnchorUserRequest => "User request in anchor turn",
            Self::AnchorLastAssistant => "Last assistant reply in anchor turn",
            Self::NextUser => "Next user message",
            Self::TimelineSample => "Timeline sample",
        }
    }
}

#[derive(Serialize)]
struct Excerpt {
    #[serde(flatten)]
    message: MessageView,
    reasons: Vec<Reason>,
}

#[derive(Serialize)]
struct Sketch {
    total: i64,
    omitted: i64,
    messages: Vec<Excerpt>,
    record_summary: Option<records::Summary>,
    notice: &'static str,
}

type Picks = BTreeMap<i64, Vec<Reason>>;
type BodyHash = [u8; 32];

fn body_hash(text: &str) -> BodyHash {
    Sha256::digest(text.as_bytes()).into()
}

/// Sample the ordered index with a fixed number of streaming queries. First
/// take one distinct body per equal-width band of message positions, then
/// backfill any gaps in chronological order with distinct bodies.
fn sample(reader: &Reader<'_>, anchor: &Anchor, total: i64, picks: &mut Picks) -> Result<()> {
    let slots = MESSAGE_LIMIT - picks.len();
    if slots == 0 || total == picks.len() as i64 {
        return Ok(());
    }
    let placeholders = placeholders(picks.len());
    let mut hashes = HashSet::new();
    let mut stmt = reader.db.prepare(&format!(
        "select text from messages where id in ({placeholders})"
    ))?;
    let mut rows = stmt.query(params_from_iter(picks.keys()))?;
    while let Some(row) = rows.next()? {
        let body = row
            .get_ref(0)?
            .as_str()
            .map_err(|e| super::row_error(0, e))?;
        hashes.insert(body_hash(body));
    }

    let mut stmt = reader.db.prepare(
        "select id, text from messages where session_id = ? and harness = ? order by ts, id",
    )?;
    for spread in [true, false] {
        if picks.len() == MESSAGE_LIMIT {
            break;
        }
        let mut rows = stmt.query(params![anchor.session_id, anchor.harness])?;
        let mut position = 0_u128;
        let mut last_band = None;
        while let Some(row) = rows.next()? {
            let band = position * slots as u128 / total as u128;
            position += 1;
            let id: i64 = row.get(0)?;
            if (spread && last_band == Some(band)) || picks.contains_key(&id) {
                continue;
            }
            let body = row
                .get_ref(1)?
                .as_str()
                .map_err(|e| super::row_error(1, e))?;
            if hashes.insert(body_hash(body)) {
                picks.insert(id, vec![Reason::TimelineSample]);
                last_band = Some(band);
                if picks.len() == MESSAGE_LIMIT {
                    break;
                }
            }
        }
    }
    Ok(())
}

fn placeholders(count: usize) -> String {
    vec!["?"; count].join(", ")
}

impl Reader<'_> {
    fn sketch(&self, root: &Path, anchor: &Anchor) -> Result<Sketch> {
        let (total, first, first_user, last_user, last): (i64, i64, Option<i64>, Option<i64>, i64) =
            self.db.query_row(
                "select count(*),
                    (select id from messages where session_id = ?1 and harness = ?2
                     order by ts, id limit 1),
                    (select id from messages where session_id = ?1 and harness = ?2 and role = 'user'
                     order by ts, id limit 1),
                    (select id from messages where session_id = ?1 and harness = ?2 and role = 'user'
                     order by ts desc, id desc limit 1),
                    (select id from messages where session_id = ?1 and harness = ?2
                     order by ts desc, id desc limit 1)
                 from messages where session_id = ?1 and harness = ?2",
                params![anchor.session_id, anchor.harness],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?)),
            )?;
        let exchange = self.exchange_ids(anchor)?;
        let (first_id, first_reason) = first_user
            .map(|id| (id, Reason::FirstUserRequest))
            .unwrap_or((first, Reason::FirstMessage));
        let mut picks = Picks::new();
        for (id, reason) in [
            (Some(first_id), first_reason),
            (Some(anchor.id), Reason::Anchor),
            (last_user, Reason::LastUserRequest),
            (Some(last), Reason::LastMessage),
            (
                exchange.user_request.filter(|&id| id != anchor.id),
                Reason::AnchorUserRequest,
            ),
            (exchange.last_assistant, Reason::AnchorLastAssistant),
            (exchange.next_user, Reason::NextUser),
        ] {
            if let Some(id) = id {
                picks.entry(id).or_default().push(reason);
            }
        }
        sample(self, anchor, total, &mut picks)?;
        let mut stmt = self.db.prepare(&format!(
            "select {COLUMNS} from messages where id in ({}) order by ts, id",
            placeholders(picks.len())
        ))?;
        let mut rows = stmt.query(params_from_iter(picks.keys()))?;
        let mut messages = Vec::with_capacity(picks.len());
        while let Some(row) = rows.next()? {
            let msg = Message::read(row)?;
            messages.push(Excerpt {
                message: self.excerpt(&msg, 0, EXCERPT_CHARS),
                reasons: picks[&msg.id].clone(),
            });
        }
        Ok(Sketch {
            total,
            omitted: total - messages.len() as i64,
            messages,
            record_summary: records::summary(root, &anchor.harness, &anchor.session_id),
            notice: NOTICE,
        })
    }
}

pub(super) fn run(root: &Path, reader: &Reader<'_>, anchor: &Anchor, json: bool) -> Result<()> {
    let sketch = reader.sketch(root, anchor)?;
    if json {
        return print_json(&sketch);
    }

    println!(
        "Session sketch: {} of {} messages, {} omitted",
        sketch.messages.len(),
        sketch.total,
        sketch.omitted
    );
    for excerpt in &sketch.messages {
        let label = excerpt
            .reasons
            .iter()
            .map(|reason| reason.label())
            .collect::<Vec<_>>()
            .join(", ");
        print_message(&label, &excerpt.message);
    }
    super::print_record_summary(sketch.record_summary.as_ref());
    println!("[{}]", sketch.notice);
    Ok(())
}
