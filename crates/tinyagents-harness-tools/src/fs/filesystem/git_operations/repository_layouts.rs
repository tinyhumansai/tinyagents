//! Repository layouts shared by the git tools' tests: a directory inside the
//! allowed root whose repository, as git resolves it, lives somewhere else.

#![allow(clippy::expect_used, clippy::unwrap_used, missing_docs)]

use std::path::{Path, PathBuf};

use tempfile::TempDir;

use super::tests::hermetic;

/// A directory the session is allowed to use and the repository it was not
/// asked about.
#[derive(Debug)]
pub(crate) struct Layout {
    pub(crate) name: &'static str,
    /// The only folder the session is granted.
    pub(crate) allowed: PathBuf,
    /// Where the tool runs git; inside `allowed`.
    pub(crate) dir: PathBuf,
    /// The repository outside `allowed`.
    pub(crate) outside: PathBuf,
    _keep: Vec<TempDir>,
}

impl Layout {
    /// The unique directory name of the outside repository, as it shows up in
    /// a refusal.
    pub(crate) fn outside_marker(&self) -> String {
        self.outside
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned()
    }
}

pub(crate) fn git(dir: &Path, args: &[&str]) -> String {
    let out = hermetic(
        std::process::Command::new("git")
            .args(["-c", "user.email=t@example.invalid", "-c", "user.name=T"])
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
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// A repository on `main` with one commit of `a.txt`.
pub(crate) fn committed_repo() -> TempDir {
    let tmp = TempDir::new().unwrap();
    git(tmp.path(), &["init", "-b", "main"]);
    std::fs::write(tmp.path().join("a.txt"), "one\n").unwrap();
    git(tmp.path(), &["add", "a.txt"]);
    git(tmp.path(), &["commit", "-m", "outside commit"]);
    tmp
}

pub(crate) fn head(repo: &Path) -> String {
    git(repo, &["rev-parse", "HEAD"])
}

fn layout(name: &'static str, root: TempDir, dir: PathBuf, outside: TempDir) -> Layout {
    Layout {
        name,
        allowed: root.path().to_path_buf(),
        dir,
        outside: outside.path().to_path_buf(),
        _keep: vec![root, outside],
    }
}

/// `.git` is a file naming a git directory outside the allowed root.
pub(crate) fn pointer_file() -> Layout {
    let outside = committed_repo();
    let root = TempDir::new().unwrap();
    std::fs::write(
        root.path().join(".git"),
        format!("gitdir: {}\n", outside.path().join(".git").display()),
    )
    .unwrap();
    let dir = root.path().to_path_buf();
    layout("pointer file", root, dir, outside)
}

/// `.git` is a directory whose `commondir` names a git directory outside the
/// allowed root.
pub(crate) fn common_dir_pointer() -> Layout {
    let outside = committed_repo();
    let root = TempDir::new().unwrap();
    let git_dir = root.path().join(".git");
    std::fs::create_dir(&git_dir).unwrap();
    std::fs::write(git_dir.join("HEAD"), "ref: refs/heads/main\n").unwrap();
    std::fs::write(
        git_dir.join("commondir"),
        format!("{}\n", outside.path().join(".git").display()),
    )
    .unwrap();
    let dir = root.path().to_path_buf();
    layout("commondir pointer", root, dir, outside)
}

/// A repository inside the allowed root that borrows objects from one
/// outside it.
pub(crate) fn borrowed_objects() -> Layout {
    let outside = committed_repo();
    let root = TempDir::new().unwrap();
    git(
        root.path(),
        &[
            "clone",
            "--shared",
            &outside.path().to_string_lossy(),
            "repo",
        ],
    );
    let dir = root.path().join("repo");
    layout("borrowed objects", root, dir, outside)
}

/// A repository that borrows from a second one inside the allowed root, which
/// in turn borrows from one outside it.
pub(crate) fn chained_borrowed_objects() -> Layout {
    let outside = committed_repo();
    let root = TempDir::new().unwrap();
    git(
        root.path(),
        &[
            "clone",
            "--shared",
            &outside.path().to_string_lossy(),
            "mid",
        ],
    );
    git(root.path(), &["clone", "--shared", "mid", "repo"]);
    let dir = root.path().join("repo");
    layout("chained borrowed objects", root, dir, outside)
}

/// `.git` is a symlink to a git directory outside the allowed root.
#[cfg(unix)]
pub(crate) fn symlinked_git_dir() -> Layout {
    let outside = committed_repo();
    let root = TempDir::new().unwrap();
    std::os::unix::fs::symlink(outside.path().join(".git"), root.path().join(".git")).unwrap();
    let dir = root.path().to_path_buf();
    layout("symlinked .git", root, dir, outside)
}

/// The allowed root is a subdirectory of a repository that is not allowed.
pub(crate) fn ancestor_repository() -> Layout {
    let outside = committed_repo();
    let dir = outside.path().join("sub");
    std::fs::create_dir(&dir).unwrap();
    Layout {
        name: "ancestor repository",
        allowed: dir.clone(),
        dir,
        outside: outside.path().to_path_buf(),
        _keep: vec![outside],
    }
}

/// A linked worktree inside the allowed root whose main checkout is outside.
pub(crate) fn linked_worktree_of_outside_repository() -> Layout {
    let outside = committed_repo();
    let root = TempDir::new().unwrap();
    let dir = root.path().join("wt");
    git(
        outside.path(),
        &["worktree", "add", "-b", "side", &dir.to_string_lossy()],
    );
    layout("linked worktree", root, dir, outside)
}

pub(crate) fn all() -> Vec<Layout> {
    vec![
        pointer_file(),
        common_dir_pointer(),
        borrowed_objects(),
        chained_borrowed_objects(),
        #[cfg(unix)]
        symlinked_git_dir(),
        ancestor_repository(),
        linked_worktree_of_outside_repository(),
    ]
}
