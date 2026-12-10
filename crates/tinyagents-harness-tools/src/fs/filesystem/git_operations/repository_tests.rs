//! Tests of how a directory's repository is resolved and checked against the
//! gate.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use super::super::repository_layouts::{self as layouts, committed_repo, git};
use super::*;
use crate::fs::filesystem::test_support::TestGate;
use tempfile::TempDir;

fn canonical(path: &Path) -> PathBuf {
    path.canonicalize().unwrap()
}

#[tokio::test]
async fn a_repository_without_a_work_tree_still_resolves() {
    let outside = committed_repo();
    let holder = TempDir::new().unwrap();
    git(
        holder.path(),
        &[
            "clone",
            "--bare",
            &outside.path().to_string_lossy(),
            "bare.git",
        ],
    );
    let bare = holder.path().join("bare.git");

    let location = locate(&bare).await.unwrap();
    assert_eq!(location.work_tree, None);
    assert_eq!(canonical(&location.git_dir), canonical(&bare));

    let inside_git_dir = locate(&outside.path().join(".git")).await.unwrap();
    assert_eq!(inside_git_dir.work_tree, None);
}

#[tokio::test]
async fn every_layout_leading_outside_the_allowed_roots_is_refused() {
    for layout in layouts::all() {
        let location = locate(&layout.dir).await.unwrap();
        let gate = TestGate::supervised(layout.allowed.clone());
        let refusal = authorize(gate.as_ref(), &layout.dir, &location, false)
            .await
            .unwrap_err();
        assert!(
            refusal.contains(&layout.outside_marker()),
            "{}: {refusal}",
            layout.name
        );
        assert!(
            refusal.contains(&layout.dir.display().to_string()),
            "{}: {refusal}",
            layout.name
        );

        let granted = TestGate::split(layout.allowed.clone(), vec![layout.outside.clone()]);
        authorize(granted.as_ref(), &layout.dir, &location, true)
            .await
            .unwrap_or_else(|refusal| panic!("{}: {refusal}", layout.name));
    }
}

#[tokio::test]
async fn a_quoted_or_missing_borrowed_store_is_refused() {
    let outside = committed_repo();
    for entry in [
        format!("\"{}\"", outside.path().join(".git/objects").display()),
        "../../no-such-store".to_string(),
    ] {
        let repo = committed_repo();
        std::fs::write(
            repo.path().join(".git/objects/info/alternates"),
            format!("# borrowed\n\n{entry}\n"),
        )
        .unwrap();
        let location = locate(repo.path()).await.unwrap();
        let gate = TestGate::supervised(repo.path().to_path_buf());
        assert!(
            authorize(gate.as_ref(), repo.path(), &location, false)
                .await
                .is_err(),
            "{entry}"
        );
    }
}

#[tokio::test]
async fn a_relative_borrowed_store_inside_the_allowed_roots_is_followed() {
    let root = TempDir::new().unwrap();
    let source = root.path().join("source");
    std::fs::create_dir(&source).unwrap();
    git(&source, &["init", "-b", "main"]);
    git(&source, &["commit", "--allow-empty", "-m", "first"]);
    git(root.path(), &["clone", "--shared", "source", "repo"]);
    let repo = root.path().join("repo");
    std::fs::write(
        repo.join(".git/objects/info/alternates"),
        "../../../source/.git/objects\n",
    )
    .unwrap();

    let location = locate(&repo).await.unwrap();
    let gate = TestGate::supervised(root.path().to_path_buf());
    authorize(gate.as_ref(), &repo, &location, true)
        .await
        .unwrap();

    let narrow = TestGate::supervised(repo.clone());
    assert!(
        authorize(narrow.as_ref(), &repo, &location, false)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn a_read_only_repository_passes_the_read_check_and_fails_the_write_check() {
    let repo = committed_repo();
    let location = locate(repo.path()).await.unwrap();
    let gate = TestGate::with_read_only_root(repo.path().to_path_buf(), repo.path().to_path_buf());

    authorize(gate.as_ref(), repo.path(), &location, false)
        .await
        .unwrap();
    let refusal = authorize(gate.as_ref(), repo.path(), &location, true)
        .await
        .unwrap_err();
    assert!(refusal.contains("may not write"), "{refusal}");
}

#[cfg(unix)]
#[tokio::test]
async fn a_primary_object_store_in_a_read_only_root_fails_the_write_check() {
    let repo = committed_repo();
    let shared = TempDir::new().unwrap();
    let objects = repo.path().join(".git/objects");
    std::fs::rename(&objects, shared.path().join("objects")).unwrap();
    std::os::unix::fs::symlink(shared.path().join("objects"), &objects).unwrap();
    let location = locate(repo.path()).await.unwrap();
    let gate =
        TestGate::with_read_only_root(repo.path().to_path_buf(), shared.path().to_path_buf());

    authorize(gate.as_ref(), repo.path(), &location, false)
        .await
        .unwrap();
    let refusal = authorize(gate.as_ref(), repo.path(), &location, true)
        .await
        .unwrap_err();
    assert!(refusal.contains("may not write"), "{refusal}");
}

#[tokio::test]
async fn an_alternates_listing_that_is_not_valid_utf8_is_refused() {
    let repo = committed_repo();
    let mut listing = b"../../other/objects\n".to_vec();
    listing.extend_from_slice(&[0xff, 0xfe, b'\n']);
    std::fs::write(repo.path().join(".git/objects/info/alternates"), listing).unwrap();
    let location = locate(repo.path()).await.unwrap();
    let gate = TestGate::supervised(repo.path().to_path_buf());

    let refusal = authorize(gate.as_ref(), repo.path(), &location, false)
        .await
        .unwrap_err();
    assert!(refusal.contains("not valid UTF-8"), "{refusal}");
}

#[tokio::test]
async fn an_alternates_listing_that_cannot_be_read_is_refused() {
    let repo = committed_repo();
    std::fs::create_dir(repo.path().join(".git/objects/info/alternates")).unwrap();
    let location = locate(repo.path()).await.unwrap();
    let gate = TestGate::supervised(repo.path().to_path_buf());

    let refusal = authorize(gate.as_ref(), repo.path(), &location, false)
        .await
        .unwrap_err();
    assert!(refusal.contains("cannot be read"), "{refusal}");
}
