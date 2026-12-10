//! Unit tests for `driver` helpers: turn timeout resolution, permission
//! posture, PATH construction, and bounded stderr accumulation.

use super::*;
use tinyagents_storage_kit::{Scope, StorageBackend};
use tinystoragedrivers_testkit::MemoryBackend;

fn storage_pair(
    name: &str,
) -> (
    tinyagents_storage_kit::ScopedStorage,
    Arc<SessionStore>,
    tinyagents_storage_kit::primitives::Kv,
) {
    let storage = MemoryBackend::new()
        .for_scope(&Scope::new(name).unwrap())
        .unwrap();
    let sessions = Arc::new(SessionStore::new(storage.documents()).unwrap());
    let settings = super::super::settings::store(storage.documents()).unwrap();
    (storage, sessions, settings)
}

#[test]
fn missing_session_error_is_recognized_precisely() {
    let msg = "No conversation found with session ID: 1234";
    assert!(is_missing_session_error(msg, "1234"));
    assert!(is_missing_session_error(&format!("Error: {msg}\n"), "1234"));
    // Different session, quoted phrase, or extra text must not match.
    assert!(!is_missing_session_error(msg, "9999"));
    assert!(!is_missing_session_error(
        &format!("tool stderr: {msg}"),
        "1234"
    ));
    assert!(!is_missing_session_error(&format!("{msg}\nboom"), "1234"));
    assert!(!is_missing_session_error("authentication_failed", "1234"));
}

#[cfg(unix)]
mod retry {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    /// Fake `claude`: logs its args, fails `--resume` with `$FAIL_MSG` on
    /// stderr, and answers `--session-id` runs with a result event.
    fn fake_cli(dir: &std::path::Path, fail_msg: &str) -> PathBuf {
        let bin = dir.join("claude");
        let script = format!(
            "#!/bin/sh\ncat >/dev/null\necho \"$@\" >> '{log}'\n\
             case \"$*\" in *--resume*) echo '{fail_msg}' >&2; exit 1;; esac\n\
             echo '{{\"type\":\"result\",\"subtype\":\"success\",\"result\":\"ok\"}}'\n",
            log = dir.join("calls.log").display(),
        );
        std::fs::write(&bin, script).unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        bin
    }

    async fn drive(
        dir: &std::path::Path,
        store: Arc<SessionStore>,
        settings_store: tinyagents_storage_kit::primitives::Kv,
        bin: PathBuf,
    ) -> anyhow::Result<ChatResponse> {
        let messages = vec![ChatMessage::user("hi")];
        run_turn(TurnContext {
            bin_path: bin,
            workspace_dir: dir.to_path_buf(),
            project_dir: dir.join("project"),
            thread_id: "t1".into(),
            persist_session: true,
            model: "m".into(),
            append_system_prompt: None,
            messages: &messages,
            session_store: store,
            settings_store,
            stream: None,
            anthropic_api_key: None,
            mcp_provider: None,
        })
        .await
    }

    const SAVED: &str = "11111111-1111-4111-8111-111111111111";

    #[tokio::test]
    async fn missing_resumed_session_clears_mapping_and_retries_as_new() {
        let dir = tempfile::tempdir().unwrap();
        let (_storage, store, settings_store) = storage_pair("driver-retry-one");
        store.set("t1", SAVED).await.unwrap();
        let bin = fake_cli(
            dir.path(),
            &format!("No conversation found with session ID: {SAVED}"),
        );
        drive(dir.path(), store.clone(), settings_store, bin)
            .await
            .expect("retry succeeds");
        let log = std::fs::read_to_string(dir.path().join("calls.log")).unwrap();
        let lines: Vec<&str> = log.lines().collect();
        assert_eq!(lines.len(), 2, "one resume then one retry: {log}");
        assert!(lines[0].contains("--resume"));
        assert!(lines[1].contains("--session-id") && !lines[1].contains("--resume"));
        let new_id = store
            .get("t1")
            .await
            .unwrap()
            .expect("new mapping persisted");
        assert_ne!(new_id, SAVED);
    }

    #[tokio::test]
    async fn unrelated_failure_keeps_mapping_and_does_not_retry() {
        let dir = tempfile::tempdir().unwrap();
        let (_storage, store, settings_store) = storage_pair("driver-retry-two");
        store.set("t1", SAVED).await.unwrap();
        let bin = fake_cli(dir.path(), "authentication_failed");
        assert!(
            drive(dir.path(), store.clone(), settings_store, bin)
                .await
                .is_err()
        );
        let log = std::fs::read_to_string(dir.path().join("calls.log")).unwrap();
        assert_eq!(log.lines().count(), 1);
        assert_eq!(store.get("t1").await.unwrap().as_deref(), Some(SAVED));
    }
}

#[test]
fn write_mcp_http_config_emits_http_url_with_bearer_header() {
    let dir = tempfile::tempdir().expect("tempdir");
    let addr: std::net::SocketAddr = "127.0.0.1:54321".parse().unwrap();
    let path = write_mcp_http_config(dir.path(), addr, "tok-abc123").expect("write config");
    let raw = std::fs::read_to_string(&path).expect("read config");
    let v: serde_json::Value = serde_json::from_str(&raw).expect("valid json");
    let server = &v["mcpServers"]["openhuman"];
    assert_eq!(
        server["type"], "http",
        "MCP transport must be http (out-of-jail)"
    );
    assert_eq!(server["url"], "http://127.0.0.1:54321/");
    // The loopback server is authenticated — the config must carry the bearer.
    assert_eq!(server["headers"]["Authorization"], "Bearer tok-abc123");
    // It must NOT spawn a stdio child (the old jailed path).
    assert!(server.get("command").is_none());
}

#[cfg(unix)]
fn group_and_other_bits(path: &std::path::Path) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path)
        .expect("metadata")
        .permissions()
        .mode()
        & 0o077
}

#[cfg(unix)]
#[test]
fn turn_scratch_dir_and_files_are_owner_only() {
    let scratch = create_scratch_dir().expect("scratch dir");
    let addr: std::net::SocketAddr = "127.0.0.1:54321".parse().unwrap();
    let config = write_mcp_http_config(scratch.path(), addr, "tok-abc123").expect("write config");
    let args = append_system_prompt_args(scratch.path(), Some("system prompt")).expect("prompt");
    let prompt = std::path::Path::new(&args[1]);

    assert_eq!(group_and_other_bits(scratch.path()), 0);
    assert_eq!(group_and_other_bits(&config), 0);
    assert_eq!(group_and_other_bits(prompt), 0);
}

#[test]
fn ephemeral_calls_disable_session_persistence_and_durable_calls_keep_resume_args() {
    let mut ephemeral = vec!["-p".to_string()];
    append_session_args(&mut ephemeral, false, true, "unused-id");
    assert!(ephemeral.contains(&"--no-session-persistence".to_string()));
    assert!(
        !ephemeral
            .iter()
            .any(|arg| arg == "--session-id" || arg == "--resume")
    );

    let mut new_conversation = Vec::new();
    append_session_args(&mut new_conversation, true, true, "conversation-id");
    assert_eq!(new_conversation, ["--session-id", "conversation-id"]);

    let mut resumed_conversation = Vec::new();
    append_session_args(&mut resumed_conversation, true, false, "conversation-id");
    assert_eq!(resumed_conversation, ["--resume", "conversation-id"]);
}

#[test]
fn child_path_prepends_cli_dir_and_keeps_inherited_entries() {
    let _env = super::super::ENV_TEST_LOCK.blocking_lock();
    struct PathRestore(Option<std::ffi::OsString>);
    impl Drop for PathRestore {
        fn drop(&mut self) {
            match self.0.take() {
                Some(path) => super::super::test_set_env("PATH", path),
                None => super::super::test_remove_env("PATH"),
            }
        }
    }

    let _restore = PathRestore(std::env::var_os("PATH"));
    let inherited = std::env::join_paths([
        std::path::Path::new("/usr/bin"),
        std::path::Path::new("/bin"),
    ])
    .expect("valid test paths");
    super::super::test_set_env("PATH", inherited);

    let combined = child_path_with_user_bins(std::path::Path::new("/Users/test/.local/bin/claude"));
    let dirs: Vec<PathBuf> = std::env::split_paths(&combined).collect();

    assert_eq!(
        dirs.first().map(|p| p.as_path()),
        Some(std::path::Path::new("/Users/test/.local/bin"))
    );
    assert!(dirs.iter().any(|p| p == std::path::Path::new("/usr/bin")));
    assert!(dirs.iter().any(|p| p == std::path::Path::new("/bin")));
    let cli_idx = dirs
        .iter()
        .position(|p| p == std::path::Path::new("/Users/test/.local/bin"))
        .expect("CLI directory");
    let usr_idx = dirs
        .iter()
        .position(|p| p == std::path::Path::new("/usr/bin"))
        .expect("inherited directory");
    assert!(
        cli_idx < usr_idx,
        "CLI dir must come before inherited /usr/bin"
    );
    assert!(!dirs.iter().any(|p| p.as_os_str().is_empty()));
}

#[test]
fn large_system_prompt_is_written_to_file_instead_of_argv() {
    let dir = tempfile::tempdir().expect("tempdir");
    let prompt = "system instruction\n".repeat(2_500);
    assert!(prompt.len() > 32_767);

    let args = append_system_prompt_args(dir.path(), Some(&prompt)).expect("prompt args");

    assert_eq!(args[0], "--append-system-prompt-file");
    assert_eq!(args.len(), 2);
    assert!(!args.iter().any(|arg| arg.contains(&prompt)));
    assert_eq!(
        std::fs::read_to_string(&args[1]).expect("read prompt file"),
        prompt
    );
}

#[test]
fn empty_system_prompt_does_not_add_an_argument() {
    let dir = tempfile::tempdir().expect("tempdir");
    let args = append_system_prompt_args(dir.path(), Some("  \n ")).expect("prompt args");

    assert!(args.is_empty());
    assert!(!dir.path().join("append-system-prompt.txt").exists());
}

#[test]
fn system_prompt_write_error_is_propagated() {
    let dir = tempfile::tempdir().expect("tempdir");
    let not_a_directory = dir.path().join("file");
    std::fs::write(&not_a_directory, "occupied").expect("write blocking file");

    let error = append_system_prompt_args(&not_a_directory, Some("system prompt"))
        .expect_err("non-directory parent must fail");

    assert!(!error.to_string().is_empty());
}

#[cfg(target_os = "macos")]
#[test]
fn seatbelt_profile_denies_whole_openhuman_root_not_just_subdir() {
    // Driver passes the per-user subdir; the jail must deny the WHOLE
    // `.openhuman-staging` tree (so root-level core.token/credentials are
    // protected), not just the subdir.
    let ws = std::path::Path::new("/Users/test/.openhuman-staging/users/abc/workspace");
    let p = seatbelt_profile(ws);
    assert!(
        p.contains("(allow default)"),
        "CC does everything by default"
    );
    assert!(p.contains("(deny file-write*"), "must deny writes");
    assert!(
        p.contains("(deny file-read*"),
        "must deny reads (no token exfil)"
    );
    // Denied path is the ROOT, not the per-user subdir.
    assert!(
        p.contains("/Users/test/.openhuman-staging\""),
        "deny subpath must be the .openhuman root: {p}"
    );
    assert!(
        !p.contains("users/abc"),
        "deny must NOT be scoped to the narrow subdir: {p}"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn openhuman_internal_root_walks_up_to_dotopenhuman() {
    let r = openhuman_internal_root(std::path::Path::new(
        "/Users/x/.openhuman/users/id/workspace/memory",
    ));
    assert_eq!(r, std::path::Path::new("/Users/x/.openhuman"));
    // Fallback: no `.openhuman*` ancestor → returns the input.
    let r2 = openhuman_internal_root(std::path::Path::new("/tmp/custom/ws"));
    assert_eq!(r2, std::path::Path::new("/tmp/custom/ws"));
}

#[cfg(target_os = "macos")]
#[test]
fn seatbelt_available_honors_opt_out() {
    let _env = super::super::ENV_TEST_LOCK.blocking_lock();
    let prev = std::env::var("OPENHUMAN_CLAUDE_CODE_SANDBOX").ok();
    super::super::test_set_env("OPENHUMAN_CLAUDE_CODE_SANDBOX", "0");
    assert!(
        !seatbelt_available(),
        "explicit opt-out must disable the jail"
    );
    match prev {
        Some(v) => super::super::test_set_env("OPENHUMAN_CLAUDE_CODE_SANDBOX", v),
        None => super::super::test_remove_env("OPENHUMAN_CLAUDE_CODE_SANDBOX"),
    }
}

#[tokio::test]
async fn full_access_defaults_off_and_opts_in_via_env() {
    let _env = super::super::ENV_TEST_LOCK.lock().await;
    // Empty workspace (no persisted toggle) → file layer resolves to OFF.
    let (_storage, _sessions, settings_store) = storage_pair("driver-settings-env");
    let key = "OPENHUMAN_CLAUDE_CODE_PERMISSION_MODE";
    let prev = std::env::var(key).ok();
    super::super::test_remove_env(key);
    assert!(
        !claude_code_full_access(&settings_store).await,
        "default posture must be acceptEdits (full access OFF)"
    );
    super::super::test_set_env(key, "bypass");
    assert!(
        claude_code_full_access(&settings_store).await,
        "explicit opt-in (`bypass`) enables full access"
    );
    super::super::test_set_env(key, "acceptEdits");
    assert!(
        !claude_code_full_access(&settings_store).await,
        "acceptEdits env override keeps the default (limited) posture"
    );
    match prev {
        Some(v) => super::super::test_set_env(key, v),
        None => super::super::test_remove_env(key),
    }
}

#[tokio::test]
async fn full_access_reads_persisted_toggle_when_env_unset() {
    use super::super::settings::{self, ClaudeCodeSettings};
    let _env = super::super::ENV_TEST_LOCK.lock().await;
    let (_storage, _sessions, settings_store) = storage_pair("driver-settings-persisted");
    let key = "OPENHUMAN_CLAUDE_CODE_PERMISSION_MODE";
    let prev = std::env::var(key).ok();
    super::super::test_remove_env(key);

    settings::save(&settings_store, &ClaudeCodeSettings { full_access: true })
        .await
        .unwrap();
    assert!(
        claude_code_full_access(&settings_store).await,
        "persisted toggle ON must enable full access when env is unset"
    );

    // Env override beats the persisted toggle.
    super::super::test_set_env(key, "acceptEdits");
    assert!(
        !claude_code_full_access(&settings_store).await,
        "env override OFF must beat a persisted ON toggle"
    );

    match prev {
        Some(v) => super::super::test_set_env(key, v),
        None => super::super::test_remove_env(key),
    }
}

/// `String::truncate` takes a byte index and panics when it is not a character
/// boundary, so bounding the stderr accumulator with `acc.truncate(16_384)`
/// aborted the drain task whenever a multi-byte character straddled the cap.
/// The join is `unwrap_or_default()`, so the operator saw `stderr=` and lost
/// the whole error output for that turn.
#[test]
fn push_bounded_never_splits_a_character() {
    // "aéb" is 4 bytes: a=0, é=1..2, b=3. A cap of 2 lands *inside* 'é', so the
    // helper must back up to byte 1 -- `String::truncate(2)` would panic here.
    let mut acc = String::new();
    super::push_bounded(&mut acc, "aéb", 2);
    assert_eq!(acc, "a", "must back up to the boundary, not split it");

    // A cap of 3 lands exactly on a boundary, so nothing is given up needlessly.
    let mut acc = String::new();
    super::push_bounded(&mut acc, "aéb", 3);
    assert_eq!(acc, "aé");
    assert!(acc.len() <= 3);

    // The same, driven the way the reader does it: many small chunks over the cap.
    let mut acc = String::new();
    for _ in 0..600 {
        super::push_bounded(&mut acc, "日本語テキスト", 1024);
    }
    assert!(acc.len() <= 1024);
    // The real assertion: it is still valid UTF-8 and did not panic getting here.
    assert!(std::str::from_utf8(acc.as_bytes()).is_ok());
}

#[test]
fn push_bounded_keeps_everything_below_the_cap() {
    let mut acc = String::new();
    super::push_bounded(&mut acc, "hello ", 64);
    super::push_bounded(&mut acc, "world", 64);
    assert_eq!(acc, "hello world");
}

#[test]
fn push_bounded_handles_an_ascii_cap_exactly() {
    let mut acc = String::new();
    super::push_bounded(&mut acc, "abcdef", 3);
    assert_eq!(acc, "abc");
}

#[test]
fn parse_error_events_produce_a_log_line() {
    let ev = ClaudeCodeEvent::ParseError {
        line: "{not json".to_string(),
        reason: "expected value at line 1 column 2".to_string(),
    };
    let msg = parse_error_log_line(&ev).expect("a ParseError must be reported");
    assert!(msg.contains("expected value at line 1 column 2"), "{msg}");
    assert!(msg.contains("9 bytes"), "{msg}");
}

#[test]
fn other_events_produce_nothing() {
    let ev = ClaudeCodeEvent::Error {
        message: "boom".to_string(),
    };
    assert!(parse_error_log_line(&ev).is_none());
}

/// An unparsable line can be a well-formed event of an unknown type, so it
/// can hold the prompt, the reply, or a credential. None of it is quoted.
#[test]
fn the_line_itself_is_never_quoted() {
    let ev = ClaudeCodeEvent::ParseError {
        line: r#"{"type":"secret_leak","api_key":"sk-ant-not-in-the-log"}"#.to_string(),
        reason: "unknown event type `secret_leak`".to_string(),
    };
    let msg = parse_error_log_line(&ev).unwrap();
    assert!(!msg.contains("sk-ant-not-in-the-log"), "{msg}");
    assert!(!msg.contains("api_key"), "{msg}");
}

/// Size is reported instead of content, so a truncated stream still reads
/// differently from a chatty one.
#[test]
fn the_size_of_the_line_is_reported() {
    let ev = ClaudeCodeEvent::ParseError {
        line: "x".repeat(5_000),
        reason: "trailing characters".to_string(),
    };
    assert!(parse_error_log_line(&ev).unwrap().contains("5000 bytes"));
}

#[test]
fn the_shape_of_the_line_is_reported() {
    let shape = |line: &str| {
        parse_error_log_line(&ClaudeCodeEvent::ParseError {
            line: line.to_string(),
            reason: "r".to_string(),
        })
        .unwrap()
    };
    assert!(shape(r#"  {"type":"x"}"#).contains("json object"));
    assert!(shape("[1,2]").contains("json array"));
    assert!(shape("panic: claude-code crashed").contains("non-json"));
    assert!(shape("   ").contains("blank"));
}

// ---- nonzero exit with a structured stdout error (openhuman#5712) ----

#[cfg(unix)]
async fn run_fake_claude(
    stdout: &str,
    stderr: &str,
    exit_code: i32,
    api_key: Option<&str>,
) -> anyhow::Result<ChatResponse> {
    let dir = tempfile::tempdir().expect("tempdir");
    let bin = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src/providers/claude_code/fixtures/fake-claude");
    let project_dir = dir.path().join("project");
    std::fs::create_dir_all(&project_dir).expect("project dir");
    std::fs::write(project_dir.join(".fake-claude-stdout"), stdout).expect("stdout fixture");
    std::fs::write(project_dir.join(".fake-claude-stderr"), stderr).expect("stderr fixture");
    std::fs::write(project_dir.join(".fake-claude-exit"), exit_code.to_string())
        .expect("exit fixture");
    let messages = [ChatMessage::user("hello")];
    let (_storage, session_store, settings_store) = storage_pair("driver-fake-claude");
    run_turn(TurnContext {
        bin_path: bin,
        workspace_dir: dir.path().join("ws"),
        project_dir,
        thread_id: "t-5712".into(),
        model: "sonnet".into(),
        append_system_prompt: None,
        messages: &messages,
        session_store,
        settings_store,
        stream: None,
        anthropic_api_key: api_key.map(str::to_string),
        persist_session: false,
        mcp_provider: None,
    })
    .await
}

#[cfg(unix)]
#[tokio::test]
async fn nonzero_exit_surfaces_structured_stdout_error() {
    let err = run_fake_claude(
        r#"{"type":"result","subtype":"success","is_error":true,"result":"Invalid API key - please run /login"}
"#,
        "",
        1,
        None,
    )
    .await
    .expect_err("nonzero exit must fail");
    let text = err.to_string();
    assert!(
        text.contains("Invalid API key - please run /login"),
        "{text}"
    );
    assert!(text.contains("exit Some(1)"), "{text}");
}

#[cfg(unix)]
#[tokio::test]
async fn nonzero_exit_surfaces_error_event_message() {
    let err = run_fake_claude(
        r#"{"type":"error","error":"model not found"}
"#,
        "",
        2,
        None,
    )
    .await
    .expect_err("nonzero exit must fail");
    assert!(err.to_string().contains("model not found"), "{err}");
}

#[cfg(unix)]
#[tokio::test]
async fn nonzero_exit_without_stdout_error_falls_back_to_stderr() {
    let err = run_fake_claude("", "boom on stderr\n", 1, None)
        .await
        .expect_err("nonzero exit must fail");
    let text = err.to_string();
    assert!(text.contains("stderr=boom on stderr"), "{text}");
}

#[cfg(unix)]
#[tokio::test]
async fn nonzero_exit_stdout_error_keeps_secrets_out() {
    let err = run_fake_claude(
        r#"{"type":"result","is_error":true,"result":"auth failed for key sk-ant-live-key-1234 and my-configured-secret"}
"#,
        "",
        1,
        Some("my-configured-secret"),
    )
    .await
    .expect_err("nonzero exit must fail");
    let text = err.to_string();
    assert!(text.contains("auth failed"), "{text}");
    assert!(!text.contains("sk-ant-live-key-1234"), "{text}");
    assert!(!text.contains("my-configured-secret"), "{text}");
}

#[test]
fn stdout_error_is_bounded() {
    let long = "e".repeat(STDOUT_ERROR_CAP * 3);
    let message = nonzero_exit_message(Some(1), Some(&long), "", None);
    assert!(message.len() < STDOUT_ERROR_CAP + 128, "{}", message.len());
}

#[test]
fn sk_keys_are_redacted_after_separators() {
    for raw in [
        "key:sk-ant-abc123 failed",
        "token=sk-ant-abc123",
        "https://x.test/?k=sk-ant-abc123&y=1",
        "\"sk-ant-abc123\"",
        "ANTHROPIC_API_KEY=sk-ant-abc123,",
    ] {
        let out = sanitize_cli_message(raw, None);
        assert!(!out.contains("abc123"), "{raw} -> {out}");
        assert!(out.contains("[redacted]"), "{raw} -> {out}");
    }
    assert_eq!(
        sanitize_cli_message("task-force ask-me sk-", None),
        "task-force ask-me sk-"
    );
}

#[test]
fn configured_key_embedded_in_larger_token_is_redacted() {
    let out = sanitize_cli_message("bad my-secret_suffix and pre-my-secret.", Some("my-secret"));
    assert!(!out.contains("my-secret"), "{out}");
}

#[cfg(unix)]
#[tokio::test]
async fn zero_exit_is_error_result_is_sanitized_and_bounded() {
    let big = "x".repeat(5_000);
    let stdout = format!(
        r#"{{"type":"result","subtype":"success","is_error":true,"result":"bad key topsecret99 sk-ant-zzz {big}"}}
"#
    );
    let err = run_fake_claude(&stdout, "", 0, Some("topsecret99"))
        .await
        .expect_err("is_error must fail");
    let text = err.to_string();
    assert!(
        !text.contains("topsecret99") && !text.contains("sk-ant-zzz"),
        "{text}"
    );
    assert!(text.len() < 2_300, "len {}", text.len());
}

#[cfg(unix)]
#[tokio::test]
async fn nonzero_exit_stderr_fallback_is_redacted_and_bounded() {
    let stderr = format!(
        "auth failed key=topsecret99 sk-ant-live-1234 {}\n",
        "x".repeat(5_000)
    );
    let err = run_fake_claude("", &stderr, 1, Some("topsecret99"))
        .await
        .expect_err("nonzero exit must fail");
    let text = err.to_string();
    assert!(
        !text.contains("topsecret99") && !text.contains("sk-ant-live-1234"),
        "{text}"
    );
    assert!(text.len() < 2_300, "len {}", text.len());
}

#[cfg(unix)]
#[tokio::test]
async fn nonzero_exit_surfaces_object_error_message_sanitized() {
    let err = run_fake_claude(
        r#"{"type":"error","error":{"message":"denied for topsecret99 sk-ant-xyz"}}
"#,
        "",
        2,
        Some("topsecret99"),
    )
    .await
    .expect_err("nonzero exit must fail");
    let text = err.to_string();
    assert!(text.contains("denied for"), "{text}");
    assert!(
        !text.contains("topsecret99") && !text.contains("sk-ant-xyz"),
        "{text}"
    );
}

#[cfg(unix)]
mod structured_exit {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[tokio::test]
    async fn nonzero_exit_with_structured_missing_session_error_retries() {
        let dir = tempfile::tempdir().unwrap();
        let saved = "11111111-1111-4111-8111-111111111111";
        let (_storage, store, settings_store) = storage_pair("driver-structured-exit");
        store.set("t1", saved).await.unwrap();
        let bin = dir.path().join("claude");
        let script = format!(
            "#!/bin/sh\ncat >/dev/null\ncase \"$*\" in *--resume*) echo '{{\"type\":\"result\",\"subtype\":\"error_during_execution\",\"errors\":[\"No conversation found with session ID: {saved}\"]}}'; exit 1;; esac\necho '{{\"type\":\"result\",\"subtype\":\"success\",\"result\":\"ok\"}}'\n"
        );
        std::fs::write(&bin, script).unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let messages = vec![ChatMessage::user("hi")];
        run_turn(TurnContext {
            bin_path: bin,
            workspace_dir: dir.path().to_path_buf(),
            project_dir: dir.path().join("project"),
            thread_id: "t1".into(),
            persist_session: true,
            model: "m".into(),
            append_system_prompt: None,
            messages: &messages,
            session_store: store.clone(),
            settings_store,
            stream: None,
            anthropic_api_key: None,
            mcp_provider: None,
        })
        .await
        .expect("retry succeeds");
        assert_ne!(store.get("t1").await.unwrap().as_deref(), Some(saved));
    }
}

// ---- one session shared by several callers (openhuman#5877) ----

/// Single-quote `s` for embedding in a `/bin/sh` script.
#[cfg(unix)]
fn sh_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

/// Text of every user message the stub CLI received (one JSON object per line;
/// the `---` separators the stub writes are skipped).
#[cfg(unix)]
fn received_user_texts(log: &str) -> Vec<String> {
    log.lines()
        .filter(|l| l.starts_with('{'))
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).expect("stdin line is json");
            v["message"]["content"]
                .as_array()
                .expect("content blocks")
                .iter()
                .filter_map(|b| b["text"].as_str())
                .collect::<Vec<_>>()
                .join("")
        })
        .collect()
}

/// Repeated calls on one thread (sequential services or loop iterations) carry
/// the same pending user turn. The CLI must receive its text once. Concurrent
/// callers are covered at the store level (`claim_delivered`).
#[cfg(unix)]
#[tokio::test]
async fn shared_session_receives_a_pending_user_turn_once() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().expect("tempdir");
    let log = dir.path().join("stdin.log");
    let bin = dir.path().join("claude");
    std::fs::write(
        &bin,
        format!(
            "#!/bin/sh\ncat >> {log}\necho '---' >> {log}\necho '{{\"type\":\"result\",\"subtype\":\"success\"}}'\n",
            log = sh_quote(&log.display().to_string())
        ),
    )
    .expect("script");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    let (_storage, store, settings_store) = storage_pair("driver-shared-session");
    let messages = [ChatMessage::user("UNIQUE-PENDING-TURN")];

    for _ in 0..3 {
        run_turn(TurnContext {
            bin_path: bin.clone(),
            workspace_dir: dir.path().join("ws"),
            project_dir: dir.path().join("project"),
            thread_id: "t-5877".into(),
            persist_session: true,
            model: "sonnet".into(),
            append_system_prompt: None,
            messages: &messages,
            session_store: store.clone(),
            settings_store: settings_store.clone(),
            stream: None,
            anthropic_api_key: None,
            mcp_provider: None,
        })
        .await
        .expect("turn");
    }

    let logged = std::fs::read_to_string(&log).expect("log");
    let texts = received_user_texts(&logged);
    assert_eq!(
        texts
            .iter()
            .filter(|t| t.as_str() == "UNIQUE-PENDING-TURN")
            .count(),
        1,
        "pending user turn was re-sent to the shared session:\n{logged}"
    );
    assert_eq!(texts.len(), 3, "every call still ran the CLI");
    assert!(texts[1].contains("already delivered"), "{texts:?}");
    assert_eq!(logged.matches("---").count(), 3);
}
