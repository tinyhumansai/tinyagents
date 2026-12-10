//! Tool: `read_diff` — structured git diff output for the Critic archetype.

use super::gate::{FsGate, gate_for_context};
use super::git_operations::config::{IGNORE_DIRTY_SUBMODULES, run_vetted_git};
use super::git_operations::repository;
use async_trait::async_trait;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;
use tinytools::ToolRunContext;
use tinytools::{PermissionLevel, Tool, ToolCallOptions, ToolResult};

/// Returns `git diff` output in a structured format.
#[derive(Debug)]
pub struct ReadDiffTool {
    gate: Arc<dyn FsGate>,
    workspace_dir: PathBuf,
}

impl ReadDiffTool {
    #[must_use]
    /// Create the tool.
    pub fn new(gate: Arc<dyn FsGate>, workspace_dir: PathBuf) -> Self {
        Self {
            gate,
            workspace_dir,
        }
    }

    fn workspace_dir_for_context(&self, context: Option<&dyn ToolRunContext>) -> PathBuf {
        if let Some(workspace) = context.and_then(|ctx| ctx.workspace()) {
            tracing::debug!(
                workspace_root = %workspace.root.display(),
                policy_id = %workspace.policy_id,
                "[read_diff] using TinyAgents workspace descriptor as workspace dir"
            );
            return workspace.root.clone();
        }
        self.workspace_dir.clone()
    }
}

#[async_trait]
impl Tool for ReadDiffTool {
    fn exposure(&self) -> tinytools::ToolExposure {
        tinytools::ToolExposure::Deferred
    }

    fn name(&self) -> &'static str {
        "read_diff"
    }

    fn description(&self) -> &'static str {
        "Get the git diff of current changes. Can diff staged, unstaged, or against a \
         specific base branch/commit. Returns file paths and hunks."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "properties": {
                "base": {
                    "type": "string",
                    "description": "Base ref to diff against (e.g. 'main', 'HEAD~3'). Default: unstaged changes."
                },
                "staged": {
                    "type": "boolean",
                    "description": "Show staged changes only (--cached). Default: false."
                },
                "path_filter": {
                    "type": "string",
                    "description": "Limit diff to a specific path or glob."
                }
            }
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    async fn execute(&self, args: serde_json::Value) -> anyhow::Result<ToolResult> {
        self.execute_with_context(args, ToolCallOptions::default(), None)
            .await
    }

    async fn execute_with_context(
        &self,
        args: serde_json::Value,
        _options: ToolCallOptions,
        context: Option<&dyn ToolRunContext>,
    ) -> anyhow::Result<ToolResult> {
        let workspace_dir = self.workspace_dir_for_context(context);
        if let Some(location) = repository::locate(&workspace_dir).await {
            let path_policy = gate_for_context(&self.gate, context, "read_diff");
            if let Err(refusal) =
                repository::authorize(path_policy.as_ref(), &workspace_dir, &location, false).await
            {
                return Ok(ToolResult::error(refusal));
            }
        }

        let base = args.get("base").and_then(|v| v.as_str());
        let staged = args
            .get("staged")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let path_filter = args.get("path_filter").and_then(|v| v.as_str());

        if base.is_some_and(|b| b.starts_with('-')) {
            return Ok(ToolResult::error(
                "Invalid base: a ref cannot start with '-'",
            ));
        }

        let mut git_args = vec![
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            IGNORE_DIRTY_SUBMODULES,
            "--stat",
            "-p",
        ];

        if staged {
            git_args.push("--cached");
        }

        if let Some(base) = base {
            git_args.push(base);
        }

        if let Some(pf) = path_filter {
            git_args.push("--");
            git_args.push(pf);
        }

        tracing::debug!(
            workspace = %workspace_dir.display(),
            ?git_args,
            "[read_diff] running git diff"
        );

        let output = match run_vetted_git(&workspace_dir, &git_args).await {
            Ok(output) => output,
            Err(error) => return Ok(ToolResult::error(error.to_string())),
        };

        if output.status.success() {
            let diff = String::from_utf8_lossy(&output.stdout);
            tracing::debug!("[read_diff] success, diff length={}", diff.len());
            if diff.trim().is_empty() {
                Ok(ToolResult::success("No changes found."))
            } else {
                Ok(ToolResult::success(diff.to_string()))
            }
        } else {
            let stderr = String::from_utf8_lossy(&output.stderr);
            tracing::debug!("[read_diff] failed: {stderr}");
            Ok(ToolResult::error(stderr.to_string()))
        }
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
