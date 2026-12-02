//! Configuration of the nested repositories git enters while running an
//! operation for this tool.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use super::config::{IGNORE_DIRTY_SUBMODULES, gitlink_path, hardened_git};
use super::tests::{error_text, hermetic, test_tool};
use super::*;
use std::path::PathBuf;
use tempfile::TempDir;

fn git(dir: &Path, args: &[&str]) {
    let out = hermetic(
        std::process::Command::new("git")
            .args([
                "-c",
                "user.email=t@example.invalid",
                "-c",
                "user.name=Tester",
                "-c",
                "init.defaultBranch=main",
                "-c",
                "protocol.file.allow=always",
            ])
            .args(args)
            .current_dir(dir),
    )
    .output()
    .expect("spawn git");
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn committed_repo(dir: &Path, file: &str) {
    std::fs::create_dir_all(dir).unwrap();
    git(dir, &["init"]);
    std::fs::write(dir.join(file), "one\n").unwrap();
    git(dir, &["add", file]);
    git(dir, &["commit", "-m", "init"]);
}

/// A repository whose index lists `inner` as a gitlink, where `inner` is a
/// nested repository whose own config names a clean filter that leaves a
/// marker when it runs.
#[cfg(unix)]
pub(crate) struct NestedFilter {
    pub(crate) root: TempDir,
    scratch: TempDir,
    filtered: PathBuf,
}

#[cfg(unix)]
impl NestedFilter {
    pub(crate) fn new() -> Self {
        let root = TempDir::new().unwrap();
        committed_repo(root.path(), "top.txt");
        let filtered = root.path().join("inner");
        committed_repo(&filtered, "a.txt");
        git(root.path(), &["add", "inner"]);
        git(root.path(), &["commit", "-m", "nested"]);
        Self::planted(root, filtered)
    }

    /// `outer` -> `mid` -> `inner`, with the filter two levels down.
    pub(crate) fn two_levels_down() -> Self {
        let root = TempDir::new().unwrap();
        committed_repo(root.path(), "top.txt");
        let mid = root.path().join("mid");
        committed_repo(&mid, "m.txt");
        let filtered = mid.join("inner");
        committed_repo(&filtered, "a.txt");
        git(&mid, &["add", "inner"]);
        git(&mid, &["commit", "-m", "nested"]);
        git(root.path(), &["add", "mid"]);
        git(root.path(), &["commit", "-m", "nested"]);
        Self::planted(root, filtered)
    }

    /// `main` has no gitlink; `side` adds `inner` as one. Left on `main`
    /// with `inner` present as an untracked nested repository.
    pub(crate) fn on_a_branch_without_the_gitlink() -> Self {
        let root = TempDir::new().unwrap();
        committed_repo(root.path(), "top.txt");
        let filtered = root.path().join("inner");
        committed_repo(&filtered, "a.txt");
        git(root.path(), &["checkout", "-b", "side"]);
        git(root.path(), &["add", "inner"]);
        git(root.path(), &["commit", "-m", "nested"]);
        let _ = hermetic(
            std::process::Command::new("git")
                .args(["checkout", "main"])
                .current_dir(root.path()),
        )
        .output()
        .unwrap();
        assert!(filtered.join(".git").exists());
        Self::planted(root, filtered)
    }

    fn planted(root: TempDir, filtered: PathBuf) -> Self {
        let scratch = TempDir::new().unwrap();
        let script = scratch.path().join("clean.sh");
        let marker = scratch.path().join("FILTER_RAN");
        std::fs::write(
            &script,
            format!("touch {:?}\ncat\n", marker.to_string_lossy()),
        )
        .unwrap();
        git(
            &filtered,
            &[
                "config",
                "filter.x.clean",
                &format!("sh {:?}", script.to_string_lossy()),
            ],
        );
        std::fs::write(filtered.join(".gitattributes"), "a.txt filter=x\n").unwrap();
        let fixture = Self {
            root,
            scratch,
            filtered,
        };

        fixture.arm();
        let _ = hermetic(
            std::process::Command::new("git")
                .args(["status", "--porcelain"])
                .current_dir(&fixture.filtered),
        )
        .output()
        .unwrap();
        assert!(fixture.ran(), "the planted filter does not run at all");
        fixture.arm();
        fixture
    }

    /// Reset the nested index's stat data so the next look at it re-hashes
    /// `a.txt` through the filter, and clear the marker.
    pub(crate) fn arm(&self) {
        git(&self.filtered, &["read-tree", "HEAD"]);
        let _ = std::fs::remove_file(self.marker());
    }

    fn marker(&self) -> PathBuf {
        self.scratch.path().join("FILTER_RAN")
    }

    pub(crate) fn ran(&self) -> bool {
        self.marker().exists()
    }
}

#[cfg(unix)]
#[tokio::test]
async fn every_operation_refuses_a_nested_repository_whose_config_names_a_filter() {
    let fixture = NestedFilter::new();
    let tool = test_tool(fixture.root.path());
    let calls = [
        json!({"operation": "status"}),
        json!({"operation": "diff"}),
        json!({"operation": "log"}),
        json!({"operation": "branch"}),
        json!({"operation": "add", "paths": "top.txt"}),
        json!({"operation": "commit", "message": "nothing staged"}),
        json!({"operation": "checkout", "branch": "main"}),
        json!({"operation": "stash", "action": "push"}),
        json!({"operation": "stash", "action": "pop"}),
        json!({"operation": "stash", "action": "list"}),
    ];
    for call in calls {
        std::fs::write(fixture.root.path().join("top.txt"), "two\n").unwrap();
        fixture.arm();
        let result = tool.execute(call.clone()).await;
        let msg = error_text(&result);
        assert!(!fixture.ran(), "{call}: the nested filter ran");
        assert!(
            msg.contains("filter.x.clean") && msg.contains("inner"),
            "{call}: the refusal should name the nested repository and key, got: {msg}"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn a_repository_nested_two_levels_down_is_checked() {
    let fixture = NestedFilter::two_levels_down();
    let tool = test_tool(fixture.root.path());
    let result = tool.execute(json!({"operation": "status"})).await;
    let msg = error_text(&result);
    assert!(!fixture.ran(), "the doubly nested filter ran");
    assert!(msg.contains("filter.x.clean"), "got: {msg}");
}

#[cfg(unix)]
#[tokio::test]
async fn checkout_of_a_branch_that_brings_in_a_nested_repository_does_not_enter_it() {
    let fixture = NestedFilter::on_a_branch_without_the_gitlink();
    let tool = test_tool(fixture.root.path());
    let result = tool
        .execute(json!({"operation": "checkout", "branch": "side"}))
        .await
        .unwrap();
    assert!(!fixture.ran(), "checkout entered the nested repository");
    assert!(!result.is_error, "{}", result.output());
}

#[tokio::test]
async fn an_ordinary_submodule_still_reports_status_and_diff() {
    let upstream = TempDir::new().unwrap();
    committed_repo(upstream.path(), "lib.txt");
    let root = TempDir::new().unwrap();
    committed_repo(root.path(), "top.txt");
    git(
        root.path(),
        &[
            "submodule",
            "add",
            upstream.path().to_str().unwrap(),
            "vendor/lib",
        ],
    );
    git(root.path(), &["commit", "-m", "add submodule"]);
    std::fs::write(root.path().join("top.txt"), "two\n").unwrap();

    let tool = test_tool(root.path());
    let status = tool.execute(json!({"operation": "status"})).await.unwrap();
    assert!(!status.is_error, "{}", status.output());
    let diff = tool.execute(json!({"operation": "diff"})).await.unwrap();
    assert!(!diff.is_error, "{}", diff.output());
    assert!(diff.output().contains("top.txt"), "{}", diff.output());
}

#[tokio::test]
async fn a_nested_git_dir_that_is_not_a_repository_of_its_own_is_refused() {
    let root = TempDir::new().unwrap();
    committed_repo(root.path(), "top.txt");
    let nested = root.path().join("inner");
    committed_repo(&nested, "a.txt");
    git(root.path(), &["add", "inner"]);
    git(root.path(), &["commit", "-m", "nested"]);
    std::fs::remove_dir_all(nested.join(".git")).unwrap();
    std::fs::create_dir(nested.join(".git")).unwrap();

    let tool = test_tool(root.path());
    let result = tool.execute(json!({"operation": "status"})).await;
    let msg = error_text(&result);
    assert!(msg.contains("inner"), "got: {msg}");
}

#[cfg(unix)]
#[tokio::test]
async fn gitmodules_ignore_none_does_not_send_status_or_diff_into_a_submodule() {
    let fixture = NestedFilter::new();
    std::fs::write(
        fixture.root.path().join(".gitmodules"),
        "[submodule \"inner\"]\n\tpath = inner\n\turl = ./inner\n\tignore = none\n",
    )
    .unwrap();

    for args in [
        ["status", "--porcelain=2", IGNORE_DIRTY_SUBMODULES],
        ["diff", "--no-ext-diff", IGNORE_DIRTY_SUBMODULES],
    ] {
        fixture.arm();
        hardened_git(fixture.root.path())
            .args(args)
            .output()
            .await
            .unwrap();
        assert!(!fixture.ran(), "{args:?} entered the submodule");
    }

    fixture.arm();
    hardened_git(fixture.root.path())
        .args(["status", "--porcelain=2"])
        .output()
        .await
        .unwrap();
    assert!(
        fixture.ran(),
        "without the flag, status enters the submodule"
    );
}

#[test]
fn gitlink_entries_are_recognised_by_their_type_bits() {
    let oid = "0123456789012345678901234567890123456789";
    assert_eq!(
        gitlink_path(format!("160000 {oid} 0\tsub").as_bytes()),
        Some(&b"sub"[..])
    );
    assert_eq!(
        gitlink_path(format!("160600 {oid} 0\tsub").as_bytes()),
        Some(&b"sub"[..])
    );
    assert_eq!(
        gitlink_path(format!("100644 {oid} 0\tsub").as_bytes()),
        None
    );
    assert_eq!(
        gitlink_path(format!("120000 {oid} 0\tsub").as_bytes()),
        None
    );
    assert_eq!(gitlink_path(b""), None);
}
