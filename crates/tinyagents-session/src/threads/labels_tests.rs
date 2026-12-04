use super::*;

#[test]
fn legacy_label_spellings_collapse_into_current_buckets_without_duplicates() {
    let labels = vec![
        "work".to_string(),
        "general".to_string(),
        "worker".to_string(),
        "agent-task".to_string(),
        "custom".to_string(),
    ];
    assert_eq!(normalize_labels(labels), vec!["general", "tasks", "custom"]);
}

#[test]
fn default_labels_follow_the_thread_id_namespace() {
    assert_eq!(infer_labels("proactive:morning_briefing"), vec!["briefing"]);
    assert_eq!(infer_labels("proactive:other"), vec!["notification"]);
    assert_eq!(infer_labels("thread-1"), vec!["general"]);
}

#[test]
fn a_large_label_list_normalises_in_linear_time() {
    let labels: Vec<String> = (0..100_000).map(|i| format!("label-{i}")).collect();
    let expected = labels.clone();
    let started = std::time::Instant::now();
    let normalized = normalize_labels(labels);
    assert!(
        started.elapsed() < std::time::Duration::from_secs(10),
        "took {:?}",
        started.elapsed()
    );
    assert_eq!(normalized, expected);
}

#[test]
fn duplicates_keep_the_first_occurrence_order() {
    let labels = ["b", "a", "b", "worker", "c", "a", "tasks"]
        .map(String::from)
        .to_vec();
    assert_eq!(normalize_labels(labels), vec!["b", "a", "tasks", "c"]);
}
