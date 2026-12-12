//! `grep` — regex search across files in the workspace.
//!
//! Coding-harness baseline tool (issue #1205): a first-class
//! file-navigation primitive that lets the agent search for a regex
//! across the workspace without falling through to `shell`. Uses the
//! same path-sandboxing + rate-limiting as `file_read`.

use super::gate::{FsGate, gate_for_context};
use async_trait::async_trait;
use regex::Regex;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tinytools::ToolRunContext;
use tinytools::{PermissionLevel, Tool, ToolCallOptions, ToolResult};
use walkdir::WalkDir;

const DEFAULT_MAX_MATCHES: usize = 200;
const MAX_LINE_BYTES: usize = 2_000;
const MAX_FILE_BYTES: u64 = 5 * 1024 * 1024;

/// Search file contents with a regular expression.
#[derive(Debug)]
pub struct GrepTool {
    gate: Arc<dyn FsGate>,
}

impl GrepTool {
    /// Create the tool.
    #[must_use]
    pub fn new(gate: Arc<dyn FsGate>) -> Self {
        Self { gate }
    }
}

#[async_trait]
impl Tool for GrepTool {
    fn name(&self) -> &'static str {
        "grep"
    }

    fn description(&self) -> &'static str {
        "Search file contents in the workspace with a regular expression. \
         Returns up to `max_matches` matches (default 200) as `path:line:text` lines."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regular expression (Rust `regex` crate syntax)."
                },
                "path": {
                    "type": "string",
                    "description": "Optional sub-path to restrict the search to (relative to workspace).",
                    "default": "."
                },
                "max_matches": {
                    "type": "integer",
                    "description": "Cap on matches returned (default 200).",
                    "minimum": 1
                },
                "case_insensitive": {
                    "type": "boolean",
                    "description": "If true, compile the regex with the `i` flag.",
                    "default": false
                }
            },
            "required": ["pattern"]
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    /// Pure read — safe to fan out across parallel `grep` calls.
    fn is_concurrency_safe(&self, _args: &serde_json::Value) -> bool {
        true
    }

    async fn execute(&self, args: serde_json::Value) -> anyhow::Result<ToolResult> {
        self.execute_in_context(args, None).await
    }

    async fn execute_with_context(
        &self,
        args: serde_json::Value,
        _options: ToolCallOptions,
        context: Option<&dyn ToolRunContext>,
    ) -> anyhow::Result<ToolResult> {
        self.execute_in_context(args, context).await
    }
}

impl GrepTool {
    async fn execute_in_context(
        &self,
        args: serde_json::Value,
        context: Option<&dyn ToolRunContext>,
    ) -> anyhow::Result<ToolResult> {
        let pattern = args
            .get("pattern")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("Missing 'pattern' parameter"))?;
        let sub_path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        let max_matches = args
            .get("max_matches")
            .and_then(serde_json::Value::as_u64)
            .map_or(DEFAULT_MAX_MATCHES, |n| (n as usize).max(1));
        let case_insensitive = args
            .get("case_insensitive")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);

        if self.gate.is_rate_limited() {
            return Ok(ToolResult::error(
                "Rate limit exceeded: too many actions in the last hour",
            ));
        }
        if !self.gate.record_action() {
            return Ok(ToolResult::error(
                "Rate limit exceeded: action budget exhausted",
            ));
        }

        let regex = match build_regex(pattern, case_insensitive) {
            Ok(r) => r,
            Err(e) => return Ok(ToolResult::error(format!("Invalid regex: {e}"))),
        };

        let path_policy = gate_for_context(&self.gate, context, "grep");

        // Security check: validate path string, resolve symlinks, confirm workspace containment.
        let resolved_root = match path_policy.validate_path(sub_path).await {
            Ok(p) => p,
            Err(msg) => return Ok(ToolResult::error(msg)),
        };

        let workspace = path_policy.action_dir().to_path_buf();
        let result = tokio::task::spawn_blocking(move || {
            scan_for_matches(
                &resolved_root,
                &workspace,
                path_policy.as_ref(),
                &regex,
                max_matches,
            )
        })
        .await
        .map_err(|e| anyhow::anyhow!("scan task failed: {e}"))?;

        let (matches, scanned, truncated) = result;
        let header = if truncated {
            format!(
                "{} match(es) (truncated at {max_matches}); scanned {scanned} file(s)",
                matches.len()
            )
        } else {
            format!("{} match(es); scanned {scanned} file(s)", matches.len())
        };

        let mut body = String::with_capacity(matches.len() * 80 + header.len() + 1);
        body.push_str(&header);
        for m in &matches {
            body.push('\n');
            body.push_str(m);
        }
        Ok(ToolResult::success(body))
    }
}

fn build_regex(pattern: &str, case_insensitive: bool) -> Result<Regex, regex::Error> {
    if case_insensitive {
        regex::RegexBuilder::new(pattern)
            .case_insensitive(true)
            .build()
    } else {
        Regex::new(pattern)
    }
}

/// Walk `root` and return `path:line:text` matches.
///
/// Every file is checked with [`FsGate::paths_string_allowed`] (one batch call
/// per search) before it is read, on the same path string the readers would
/// be handed, so `grep` never reads a file `file_read` would refuse (host
/// internal state, forbidden trees). A batch answer of the wrong length
/// refuses every file.
fn scan_for_matches(
    root: &Path,
    workspace: &Path,
    gate: &dyn FsGate,
    regex: &Regex,
    max_matches: usize,
) -> (Vec<String>, usize, bool) {
    let mut files: Vec<(PathBuf, String)> = Vec::new();
    for entry in WalkDir::new(root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| !is_skipped(e.file_name().to_string_lossy().as_ref()))
        .filter_map(std::result::Result::ok)
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        if meta.len() > MAX_FILE_BYTES {
            continue;
        }
        let path = entry.path().to_path_buf();
        let display = match path.strip_prefix(workspace) {
            // Only Windows separators become `/`; on Unix a backslash is part
            // of the file name and the gate must see it as `file_read` does.
            Ok(rel) if cfg!(windows) => rel.to_string_lossy().replace('\\', "/"),
            Ok(rel) => rel.to_string_lossy().into_owned(),
            Err(_) => path.to_string_lossy().to_string(),
        };
        files.push((path, display));
    }

    let displays: Vec<String> = files.iter().map(|(_, display)| display.clone()).collect();
    let verdicts = gate.paths_string_allowed(&displays);
    if verdicts.len() != files.len() {
        log::warn!(
            "[tools:grep] gate answered {} verdict(s) for {} file(s); reading none",
            verdicts.len(),
            files.len()
        );
        files.clear();
    }

    let mut matches: Vec<String> = Vec::new();
    let mut scanned = 0usize;
    let mut truncated = false;
    'outer: for ((path, display), allowed) in files.into_iter().zip(verdicts) {
        if !allowed {
            log::trace!("[tools:grep] file filtered by policy: '{display}'");
            continue;
        }
        let Ok(contents) = std::fs::read_to_string(&path) else {
            continue;
        };
        scanned += 1;
        let rel = path.strip_prefix(workspace).unwrap_or(&path);
        for (lineno, line) in contents.lines().enumerate() {
            if regex.is_match(line) {
                // `MAX_LINE_BYTES` is a BYTE budget — use the byte-aware
                // helper. The earlier migration to `truncate_with_suffix`
                // mis-typed this as a char budget; for multi-byte text
                // (CJK / emoji) the rendered line could balloon to ~3×
                // the intended cap. Per CodeRabbit critical review on
                // PR #1549.
                let display_line = super::text::truncate_at_byte_boundary(line, MAX_LINE_BYTES);
                matches.push(format!("{}:{}:{}", rel.display(), lineno + 1, display_line));
                if matches.len() >= max_matches {
                    truncated = true;
                    break 'outer;
                }
            }
        }
    }
    (matches, scanned, truncated)
}

fn is_skipped(name: &str) -> bool {
    matches!(
        name,
        ".git" | "node_modules" | "target" | ".next" | "dist" | "build" | ".cache"
    )
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "extra_tests.rs"]
mod extra_tests;
