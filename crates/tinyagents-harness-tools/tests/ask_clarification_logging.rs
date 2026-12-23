//! Keep this test in its own binary. Other tests can register the same
//! tracing callsite on a thread without our subscriber and disable the event.

use serde_json::json;
use tinyagents_harness_tools::AskClarificationTool;
use tinytools::Tool;

#[derive(Default)]
struct RecordedEvents(std::sync::Mutex<Vec<String>>);

struct FieldText<'a>(&'a mut String);

impl tracing::field::Visit for FieldText<'_> {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.0.push_str(&format!(" {}={value:?}", field.name()));
    }
}

struct Recorder(std::sync::Arc<RecordedEvents>);

impl tracing::Subscriber for Recorder {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        let mut text = String::new();
        event.record(&mut FieldText(&mut text));
        self.0.0.lock().unwrap().push(text);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

#[tokio::test]
async fn the_question_text_is_not_logged() {
    let events = std::sync::Arc::new(RecordedEvents::default());
    let question = "Should I email my-private-contact about the résumé?";
    let _guard = tracing::subscriber::set_default(Recorder(events.clone()));
    let result = AskClarificationTool::new()
        .execute(json!({ "question": format!("  {question}  ") }))
        .await
        .unwrap();
    assert_eq!(result.output(), question);

    let events = events.0.lock().unwrap();
    let length = format!("question_len={}", question.len());
    assert!(
        events
            .iter()
            .flat_map(|event| event.split_whitespace())
            .any(|field| field == length),
        "expected the trimmed question length in {events:?}"
    );
    for event in events.iter() {
        assert!(!event.contains("my-private-contact"), "{event}");
    }
}
