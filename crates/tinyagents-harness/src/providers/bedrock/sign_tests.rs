use super::*;
#[test]
fn the_service_region_session_and_body_are_signed() {
    let credentials = aws_credential_types::Credentials::new(
        "test-id",
        "test-secret",
        Some("test-token".into()),
        None,
        "test",
    );
    for (base, service) in [
        (
            "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1",
            "bedrock",
        ),
        (
            "https://bedrock-mantle.us-east-1.api.aws/v1",
            "bedrock-mantle",
        ),
    ] {
        let ep = Endpoint::parse(base).unwrap();
        let url = format!("{base}/chat/completions");
        let time = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        let signed = ep.sign(&credentials, &url, Some("{}"), time).unwrap();
        assert!(
            signed
                .iter()
                .any(|(key, value)| key == "x-amz-security-token" && value == "test-token")
        );
        let authorization = |headers: Vec<(String, String)>| {
            headers
                .into_iter()
                .find(|(key, _)| key == "authorization")
                .unwrap()
                .1
        };
        let signature = authorization(signed);
        assert!(signature.contains(&format!("/us-east-1/{service}/aws4_request")));
        let changed = ep.sign(&credentials, &url, Some("{ }"), time).unwrap();
        assert_ne!(signature, authorization(changed));
    }
}
