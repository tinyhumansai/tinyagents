//! Budget, delegation and unreadable-file tests for `grep`.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use super::*;
use crate::fs::filesystem::test_support::{TestGate, WorkspaceContext, WrapGate};
use tempfile::TempDir;

#[test]
fn grep_is_concurrency_safe() {
    let dir = TempDir::new().unwrap();
    let tool = GrepTool::new(TestGate::supervised(dir.path().to_path_buf()));
    assert!(tool.is_concurrency_safe(&json!({})));
}

#[tokio::test]
async fn rate_limit_and_exhausted_budget_are_refused() {
    let dir = TempDir::new().unwrap();
    let limited = GrepTool::new(TestGate::with(
        dir.path().to_path_buf(),
        crate::fs::filesystem::test_support::AutonomyLevel::Supervised,
        0,
    ));
    let r = limited.execute(json!({"pattern": "x"})).await.unwrap();
    assert!(r.output().contains("too many actions in the last hour"));

    let gate = WrapGate::new(TestGate::supervised(dir.path().to_path_buf()))
        .no_budget()
        .arc();
    let r = GrepTool::new(gate)
        .execute(json!({"pattern": "x"}))
        .await
        .unwrap();
    assert!(r.output().contains("action budget exhausted"));
}

#[tokio::test]
async fn non_utf8_files_are_skipped_and_others_still_match() {
    let dir = TempDir::new().unwrap();
    std::fs::write(dir.path().join("bin.dat"), [0xff, 0xfe, 0x00, 0xc3]).unwrap();
    std::fs::write(dir.path().join("t.txt"), "needle here\n").unwrap();
    let tool = GrepTool::new(TestGate::supervised(dir.path().to_path_buf()));
    let ctx = WorkspaceContext::at(dir.path());
    let r = tool
        .execute_with_context(
            json!({"pattern": "needle"}),
            ToolCallOptions::default(),
            Some(&ctx),
        )
        .await
        .unwrap();
    assert!(r.output().contains("t.txt"), "{}", r.output());
    assert!(!r.output().contains("bin.dat"));
}

fn seed_matching(dir: &std::path::Path, n: usize) {
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    for i in 0..n {
        std::fs::write(dir.join(format!("sub/f{i}.txt")), "needle").unwrap();
    }
}

#[tokio::test]
async fn grep_asks_the_gate_once_per_search_before_reading() {
    let dir = TempDir::new().unwrap();
    seed_matching(dir.path(), 12);
    let wrap = WrapGate::new(TestGate::supervised(dir.path().to_path_buf()));
    let calls = wrap.batch_calls();
    let tool = GrepTool::new(wrap.arc());
    let r = tool.execute(json!({"pattern": "needle"})).await.unwrap();
    assert!(!r.is_error, "{}", r.output());
    assert!(
        r.output().starts_with("12 match(es); scanned 12 file(s)"),
        "{}",
        r.output()
    );
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[tokio::test]
async fn grep_reads_no_file_when_the_gate_batch_answer_has_the_wrong_length() {
    let dir = TempDir::new().unwrap();
    seed_matching(dir.path(), 5);
    let wrap = WrapGate::new(TestGate::supervised(dir.path().to_path_buf())).wrong_length_batch();
    let tool = GrepTool::new(wrap.arc());
    let r = tool.execute(json!({"pattern": "needle"})).await.unwrap();
    assert!(!r.is_error, "{}", r.output());
    assert_eq!(r.output().trim(), "0 match(es); scanned 0 file(s)");
}

#[cfg(unix)]
#[tokio::test]
async fn grep_reads_a_unix_file_whose_name_holds_backslashes() {
    let dir = TempDir::new().unwrap();
    std::fs::write(dir.path().join("safe\\..\\notes.txt"), "needle").unwrap();
    let tool = GrepTool::new(TestGate::supervised(dir.path().to_path_buf()));
    let r = tool.execute(json!({"pattern": "needle"})).await.unwrap();
    assert!(!r.is_error, "{}", r.output());
    assert!(
        r.output().starts_with("1 match(es); scanned 1 file(s)"),
        "{}",
        r.output()
    );
}
