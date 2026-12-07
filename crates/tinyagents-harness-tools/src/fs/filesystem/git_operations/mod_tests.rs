//! Behavior tests for the `git_operations` tool, driven through a fake [`FsGate`].

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use super::config::NULL_CONFIG_PATH;
use super::*;
use crate::fs::filesystem::test_support::{AutonomyLevel, TestGate, WorkspaceContext};
use tempfile::TempDir;
use tinytools::PermissionLevel;

pub(super) fn test_tool(dir: &std::path::Path) -> GitOperationsTool {
    let security = TestGate::with(dir.to_path_buf(), AutonomyLevel::Supervised, 1_000_000);
    GitOperationsTool::new(security, dir.to_path_buf())
}

#[test]
fn sanitize_git_blocks_injection() {
    let tmp = TempDir::new().unwrap();
    let tool = test_tool(tmp.path());

    // Should block dangerous arguments
    assert!(tool.sanitize_git_args("--exec=rm -rf /").is_err());
    assert!(tool.sanitize_git_args("$(echo pwned)").is_err());
    assert!(tool.sanitize_git_args("`malicious`").is_err());
    assert!(tool.sanitize_git_args("arg | cat").is_err());
    assert!(tool.sanitize_git_args("arg; rm file").is_err());
}

#[test]
fn sanitize_git_blocks_pager_editor_injection() {
    let tmp = TempDir::new().unwrap();
    let tool = test_tool(tmp.path());

    assert!(tool.sanitize_git_args("--pager=less").is_err());
    assert!(tool.sanitize_git_args("--editor=vim").is_err());
}

#[test]
fn sanitize_git_blocks_config_injection() {
    let tmp = TempDir::new().unwrap();
    let tool = test_tool(tmp.path());

    // Exact `-c` flag (config injection)
    assert!(tool.sanitize_git_args("-c core.sshCommand=evil").is_err());
    assert!(tool.sanitize_git_args("-c=core.pager=less").is_err());
}

#[test]
fn sanitize_git_blocks_no_verify() {
    let tmp = TempDir::new().unwrap();
    let tool = test_tool(tmp.path());

    assert!(tool.sanitize_git_args("--no-verify").is_err());
}

#[test]
fn sanitize_git_blocks_redirect_in_args() {
    let tmp = TempDir::new().unwrap();
    let tool = test_tool(tmp.path());

    assert!(tool.sanitize_git_args("file.txt > /tmp/out").is_err());
}

#[test]
fn sanitize_git_cached_not_blocked() {
    let tmp = TempDir::new().unwrap();
    let tool = test_tool(tmp.path());

    // --cached must NOT be blocked by the `-c` check
    assert!(tool.sanitize_git_args("--cached").is_ok());
    // Other safe flags starting with -c prefix
    assert!(tool.sanitize_git_args("-cached").is_ok());
}

#[test]
fn sanitize_git_allows_safe() {
    let tmp = TempDir::new().unwrap();
    let tool = test_tool(tmp.path());

    // Should allow safe arguments
    assert!(tool.sanitize_git_args("main").is_ok());
    assert!(tool.sanitize_git_args("feature/test-branch").is_ok());
    assert!(tool.sanitize_git_args("--cached").is_ok());
    assert!(tool.sanitize_git_args("src/main.rs").is_ok());
    assert!(tool.sanitize_git_args(".").is_ok());
}

/// Parity guard for the worktree-isolation action-dir override (#3376,
/// #4249 08.5). A worktree-isolated worker's git operation MUST resolve its CWD
/// from the carried `WorkspaceDescriptor` (the isolated worktree), never the
/// tool's configured `action_dir`. WITHOUT a descriptor it falls back to
/// `action_dir` — the non-isolated path, byte-identical to before. This encodes
/// the behaviour the deleted `worktree_context.rs` task-local used to provide.
#[test]
fn git_resolves_cwd_from_workspace_descriptor() {
    let action_tmp = TempDir::new().unwrap();
    let worktree_tmp = TempDir::new().unwrap();
    let tool = test_tool(action_tmp.path());

    // WITH a descriptor → the worktree root wins.
    let tool_ctx = WorkspaceContext::at(worktree_tmp.path());
    assert_eq!(
        tool.effective_action_dir_for_context(Some(&tool_ctx)),
        worktree_tmp.path().to_path_buf(),
        "git with a WorkspaceDescriptor must resolve CWD to the worktree root"
    );

    // WITHOUT a descriptor → configured action_dir (non-isolated parity).
    assert_eq!(
        tool.effective_action_dir_for_context(None),
        action_tmp.path().to_path_buf(),
        "git with no descriptor must fall back to the configured action_dir"
    );
}

fn call(operation: &str) -> serde_json::Value {
    json!({ "operation": operation })
}

#[test]
fn write_operations_declare_write_per_call() {
    let tmp = TempDir::new().unwrap();
    let tool = test_tool(tmp.path());
    for args in [
        call("commit"),
        call("add"),
        call("checkout"),
        call("stash"),
        json!({"operation": "stash", "action": "push"}),
        json!({"operation": "stash", "action": "pop"}),
        json!({"operation": "stash", "action": "drop"}),
        call("reset"),
        call("no-such-operation"),
        json!({}),
    ] {
        assert_eq!(
            tool.permission_level_with_args(&args),
            PermissionLevel::Write,
            "{args}"
        );
        assert!(tool.external_effect_with_args(&args), "{args}");
    }
}

#[test]
fn read_operations_declare_read_only_per_call() {
    let tmp = TempDir::new().unwrap();
    let tool = test_tool(tmp.path());
    for args in [
        call("status"),
        call("diff"),
        call("log"),
        call("branch"),
        json!({"operation": "stash", "action": "list"}),
    ] {
        assert_eq!(
            tool.permission_level_with_args(&args),
            PermissionLevel::ReadOnly,
            "{args}"
        );
        assert!(!tool.external_effect_with_args(&args), "{args}");
    }
    assert_eq!(tool.permission_level(), PermissionLevel::ReadOnly);
}

#[tokio::test]
async fn stash_list_is_allowed_in_readonly_mode() {
    let tmp = TempDir::new().unwrap();
    init_git_repo(tmp.path());
    let security = TestGate::with(tmp.path().to_path_buf(), AutonomyLevel::ReadOnly, 1_000_000);
    let tool = GitOperationsTool::new(security, tmp.path().to_path_buf());

    let result = tool
        .execute(json!({"operation": "stash", "action": "list"}))
        .await
        .unwrap();
    assert!(!result.is_error, "{}", result.output());
}

#[tokio::test]
async fn blocks_readonly_mode_for_write_ops() {
    let tmp = TempDir::new().unwrap();
    init_git_repo(tmp.path());

    let security = TestGate::with(tmp.path().to_path_buf(), AutonomyLevel::ReadOnly, 1_000_000);
    let tool = GitOperationsTool::new(security, tmp.path().to_path_buf());

    let result = tool
        .execute(json!({"operation": "commit", "message": "test"}))
        .await
        .unwrap();
    assert!(result.is_error);
    // can_act() returns false for ReadOnly, so we get the "higher autonomy level" message
    assert!(result.output().contains("higher autonomy"));
}

#[tokio::test]
async fn allows_branch_listing_in_readonly_mode() {
    let tmp = TempDir::new().unwrap();
    init_git_repo(tmp.path());

    let security = TestGate::with(tmp.path().to_path_buf(), AutonomyLevel::ReadOnly, 1_000_000);
    let tool = GitOperationsTool::new(security, tmp.path().to_path_buf());

    let result = tool.execute(json!({"operation": "branch"})).await.unwrap();
    // Branch listing must not be blocked by read-only autonomy
    let error_msg = result.output();
    assert!(
        !error_msg.contains("read-only") && !error_msg.contains("higher autonomy"),
        "branch listing should not be blocked in read-only mode, got: {error_msg}"
    );
}

#[tokio::test]
async fn allows_readonly_ops_in_readonly_mode() {
    let tmp = TempDir::new().unwrap();
    let security = TestGate::with(tmp.path().to_path_buf(), AutonomyLevel::ReadOnly, 1_000_000);
    let tool = GitOperationsTool::new(security, tmp.path().to_path_buf());

    // This will fail because there's no git repo, but it shouldn't be blocked by autonomy
    let result = tool.execute(json!({"operation": "status"})).await.unwrap();
    // The error should be about git (not about autonomy/read-only mode)
    assert!(result.is_error, "Expected failure due to missing git repo");
    let error_msg = result.output();
    assert!(
        !error_msg.is_empty(),
        "Expected a git-related error message"
    );
    assert!(
        !error_msg.contains("read-only") && !error_msg.contains("autonomy"),
        "Error should be about git, not about autonomy restrictions: {error_msg}"
    );
}

#[tokio::test]
async fn rejects_missing_operation() {
    let tmp = TempDir::new().unwrap();
    let tool = test_tool(tmp.path());

    let result = tool.execute(json!({})).await.unwrap();
    assert!(result.is_error);
    assert!(result.output().contains("Missing 'operation'"));
}

#[tokio::test]
async fn rejects_unknown_operation() {
    let tmp = TempDir::new().unwrap();
    init_git_repo(tmp.path());

    let tool = test_tool(tmp.path());

    let result = tool.execute(json!({"operation": "push"})).await.unwrap();
    assert!(result.is_error);
    assert!(result.output().contains("Unknown operation"));
}

#[test]
fn truncates_multibyte_commit_message_without_panicking() {
    let long = "🦀".repeat(2500);
    let truncated = GitOperationsTool::truncate_commit_message(&long);

    assert_eq!(truncated.chars().count(), 2000);
}

// ── truncate_commit_message: short messages pass through unchanged ─────────

#[test]
fn truncate_short_message_unchanged() {
    let msg = "Fix the bug";
    assert_eq!(GitOperationsTool::truncate_commit_message(msg), msg);
}

#[test]
fn truncate_exact_2000_chars_unchanged() {
    let msg = "a".repeat(2000);
    let result = GitOperationsTool::truncate_commit_message(&msg);
    assert_eq!(result.chars().count(), 2000);
    assert!(!result.ends_with("..."));
}

#[test]
fn truncate_2001_chars_adds_ellipsis() {
    let msg = "a".repeat(2001);
    let result = GitOperationsTool::truncate_commit_message(&msg);
    assert!(result.ends_with("..."));
    assert_eq!(result.chars().count(), 2000);
}

// ── sanitize_git_args: allow leading dash that is not -c ─────────────────

#[test]
fn sanitize_git_allows_other_flags() {
    let tmp = TempDir::new().unwrap();
    let tool = test_tool(tmp.path());
    assert!(tool.sanitize_git_args("--follow").is_ok());
    assert!(tool.sanitize_git_args("-p").is_ok());
    assert!(tool.sanitize_git_args("-n5").is_ok());
}

// ── schema validation ─────────────────────────────────────────────────────

#[test]
fn schema_has_required_operation() {
    let tmp = TempDir::new().unwrap();
    let tool = test_tool(tmp.path());
    let schema = tool.parameters_schema();
    let required = schema["required"].as_array().unwrap();
    assert!(
        required.contains(&serde_json::json!("operation")),
        "schema required should include 'operation'"
    );
}

#[test]
fn schema_enumerates_operations() {
    let tmp = TempDir::new().unwrap();
    let tool = test_tool(tmp.path());
    let schema = tool.parameters_schema();
    let ops = schema["properties"]["operation"]["enum"]
        .as_array()
        .unwrap();
    let op_names: Vec<&str> = ops.iter().map(|v| v.as_str().unwrap()).collect();
    for expected in [
        "status", "diff", "log", "branch", "commit", "add", "checkout", "stash",
    ] {
        assert!(
            op_names.contains(&expected),
            "schema should include '{expected}'"
        );
    }
}

// ── git_operations tool name / description ────────────────────────────────

#[test]
fn tool_name_and_description() {
    let tmp = TempDir::new().unwrap();
    let tool = test_tool(tmp.path());
    assert_eq!(tool.name(), "git_operations");
    assert_ne!(tool.description().len(), 0);
    assert!(tool.description().contains("Git"));
}

// ── not_in_git_repo returns error (covers the git-repo check) ─────────────

#[tokio::test]
async fn not_in_git_repo_returns_error() {
    let tmp = TempDir::new().unwrap();
    // Do NOT init a git repo
    let tool = test_tool(tmp.path());
    let result = tool.execute(json!({"operation": "status"})).await.unwrap();
    assert!(result.is_error);
    assert!(result.output().contains("Not in a git repository"));
}

/// Suppress the developer's own system/global git config on a raw
/// `std::process::Command`, so a machine-local `init.templateDir` or similar
/// cannot write extra keys into a test repository's `.git/config` and make
/// these tests depend on ambient environment. Mirrors [`hardened_git`]'s two
/// env vars; the production code under test applies its own suppression when
/// it later reads this same config, so this only affects setup.
pub(super) fn hermetic(cmd: &mut std::process::Command) -> &mut std::process::Command {
    cmd.env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", NULL_CONFIG_PATH)
        .env_remove("GIT_CONFIG_PARAMETERS")
        .env_remove("GIT_CONFIG_COUNT")
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_OBJECT_DIRECTORY")
        .env_remove("GIT_COMMON_DIR")
}

/// Initialise a git repo at `path` and fail the test if `git init`
/// itself didn't succeed (so we don't misread later assertion failures
/// as product bugs when the real problem is a missing/broken git).
pub(super) fn init_git_repo(path: &std::path::Path) {
    let output = hermetic(
        std::process::Command::new("git")
            .args(["init"])
            .current_dir(path),
    )
    .output()
    .expect("failed to spawn `git init`");
    assert!(
        output.status.success(),
        "`git init` failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Extract the error text from a Result<ToolResult> — whether the
/// failure came through `Err(anyhow::Error)` or `Ok(ToolResult::error)`.
pub(super) fn error_text(result: &anyhow::Result<ToolResult>) -> String {
    match result {
        Ok(r) => {
            assert!(r.is_error, "expected a tool-error ToolResult");
            r.output().clone()
        }
        Err(e) => e.to_string(),
    }
}

// ── stash: unknown action returns error ────────────────────────────────────

#[tokio::test]
async fn stash_unknown_action_returns_error() {
    let tmp = TempDir::new().unwrap();
    init_git_repo(tmp.path());

    let tool = test_tool(tmp.path());
    let result = tool
        .execute(json!({"operation": "stash", "action": "squash"}))
        .await;
    let msg = error_text(&result);
    assert!(
        msg.contains("Unknown stash action"),
        "expected 'Unknown stash action' in error, got: {msg}"
    );
}

// ── checkout: dangerous characters ────────────────────────────────────────

#[tokio::test]
async fn checkout_rejects_dangerous_branch_names() {
    let tmp = TempDir::new().unwrap();
    init_git_repo(tmp.path());

    let tool = test_tool(tmp.path());

    for dangerous in ["main@{1}", "HEAD^", "v1~2"] {
        let result = tool
            .execute(json!({"operation": "checkout", "branch": dangerous}))
            .await;
        let msg = error_text(&result);
        assert!(
            msg.contains("invalid characters") || msg.contains("Invalid branch"),
            "expected a dangerous-branch rejection for '{dangerous}', got: {msg}"
        );
    }
}

// ── commit: missing message ────────────────────────────────────────────────

#[tokio::test]
async fn commit_missing_message_returns_error() {
    let tmp = TempDir::new().unwrap();
    init_git_repo(tmp.path());

    let tool = test_tool(tmp.path());
    let result = tool.execute(json!({"operation": "commit"})).await;
    let msg = error_text(&result);
    assert!(
        msg.contains("Missing 'message' parameter"),
        "expected missing-message error, got: {msg}"
    );
}

// ── add: missing paths ─────────────────────────────────────────────────────

#[tokio::test]
async fn add_missing_paths_returns_error() {
    let tmp = TempDir::new().unwrap();
    init_git_repo(tmp.path());

    let tool = test_tool(tmp.path());
    let result = tool.execute(json!({"operation": "add"})).await;
    let msg = error_text(&result);
    assert!(
        msg.contains("Missing 'paths' parameter"),
        "expected missing-paths error, got: {msg}"
    );
}
