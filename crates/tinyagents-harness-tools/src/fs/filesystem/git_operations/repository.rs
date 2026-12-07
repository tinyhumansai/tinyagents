//! Which repository git resolves for a directory, and whether the host allows
//! a tool to use it.
//!
//! Git alone decides which repository a directory belongs to: it walks up to
//! an ancestor, follows a `.git` pointer file, a `commondir` file and the
//! object stores listed in `objects/info/alternates`. A tool that runs git in
//! a directory therefore asks the [`FsGate`] about every one of those
//! locations first.

use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};

use super::config::hardened_git;
use crate::fs::filesystem::gate::FsGate;

/// The locations git resolved for a directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RepositoryLocation {
    /// Root of the work tree the directory is in; `None` when it is in none
    /// (a bare repository, or inside the git directory itself).
    pub(crate) work_tree: Option<PathBuf>,
    /// The git directory of this checkout.
    pub(crate) git_dir: PathBuf,
    /// The git directory shared by every checkout of the repository.
    pub(crate) common_dir: PathBuf,
}

/// Ask git which repository `dir` belongs to.
///
/// `None` when git finds no repository there.
pub(crate) async fn locate(dir: &Path) -> Option<RepositoryLocation> {
    let output = hardened_git(dir)
        .args([
            "rev-parse",
            "--path-format=absolute",
            "--absolute-git-dir",
            "--git-common-dir",
            "--is-inside-work-tree",
            "--show-toplevel",
        ])
        .output()
        .await
        .ok()?;
    // Outside a work tree git prints the first three answers and then fails
    // on `--show-toplevel`, so the exit status is not the signal here.
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut lines = stdout.lines();
    let git_dir = PathBuf::from(lines.next()?);
    let common_dir = PathBuf::from(lines.next()?);
    let work_tree = match (lines.next(), lines.next()) {
        (Some("true"), Some(top_level)) => Some(PathBuf::from(top_level)),
        _ => None,
    };
    Some(RepositoryLocation {
        work_tree,
        git_dir,
        common_dir,
    })
}

/// Confirm the host allows a git command run in `dir` to use `location`.
///
/// The work tree, both git directories and every object store the repository
/// borrows from must pass the read question; with `write`, the work tree and
/// both git directories must pass the write question too.
///
/// # Errors
///
/// Returns the message shown to the model, naming `dir` and the location the
/// host refused.
pub(crate) async fn authorize(
    gate: &dyn FsGate,
    dir: &Path,
    location: &RepositoryLocation,
    write: bool,
) -> Result<(), String> {
    let mut checked = HashSet::new();
    let directories = [
        location.work_tree.as_ref(),
        Some(&location.git_dir),
        Some(&location.common_dir),
    ];
    for directory in directories.into_iter().flatten() {
        if !checked.insert(directory.clone()) {
            continue;
        }
        let path = directory.to_string_lossy();
        gate.validate_path(&path)
            .await
            .map_err(|reason| refusal(dir, directory, "read", &reason))?;
        if write {
            gate.validate_parent_path(&path)
                .await
                .map_err(|reason| refusal(dir, directory, "write", &reason))?;
        }
    }

    let mut pending = vec![location.common_dir.join("objects")];
    while let Some(store) = pending.pop() {
        if !checked.insert(store.clone()) {
            continue;
        }
        gate.validate_path(&store.to_string_lossy())
            .await
            .map_err(|reason| refusal(dir, &store, "read", &reason))?;
        pending.extend(borrowed_stores(&store).await);
    }
    Ok(())
}

/// The object stores `store` lists in its `info/alternates`, relative entries
/// resolved against `store` as git does. A quoted entry is not unquoted, so
/// it names a path that does not exist and the gate refuses it.
async fn borrowed_stores(store: &Path) -> Vec<PathBuf> {
    let Ok(listing) = tokio::fs::read_to_string(store.join("info").join("alternates")).await else {
        return Vec::new();
    };
    listing
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| without_parent_steps(&store.join(line)))
        .collect()
}

/// Fold `..` steps into the path textually, the way git normalises a listed
/// store before opening it.
fn without_parent_steps(path: &Path) -> PathBuf {
    let mut folded = PathBuf::new();
    for component in path.components() {
        match component {
            Component::ParentDir => {
                folded.pop();
            }
            Component::CurDir => {}
            other => folded.push(other),
        }
    }
    folded
}

fn refusal(dir: &Path, location: &Path, access: &str, reason: &str) -> String {
    format!(
        "Refusing to run git in {}: its repository uses {}, which this session may not \
         {access}. Grant that location to use git here. ({reason})",
        dir.display(),
        location.display()
    )
}

#[cfg(test)]
#[path = "repository_tests.rs"]
mod tests;
