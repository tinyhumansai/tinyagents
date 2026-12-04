use super::*;

async fn read_from(body: &'static [u8], limit: usize) -> CappedBody {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let _ = socket.read(&mut buf).await;
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let _ = socket.write_all(head.as_bytes()).await;
        let _ = socket.write_all(body).await;
        let _ = socket.shutdown().await;
    });
    let response = reqwest::get(format!("http://{addr}/")).await.unwrap();
    read_capped(response, limit).await.unwrap()
}

#[tokio::test]
async fn a_body_within_the_limit_is_read_whole() {
    let body = read_from(b"hello", 5).await;
    assert_eq!(body.text, "hello");
    assert!(!body.truncated);
}

#[tokio::test]
async fn a_body_over_the_limit_is_cut_and_flagged() {
    let body = read_from(b"hello world", 5).await;
    assert_eq!(body.text, "hello");
    assert!(body.truncated);
}

#[tokio::test]
async fn a_cut_inside_a_character_drops_the_partial_character() {
    let body = read_from("ab\u{e9}cd".as_bytes(), 3).await;
    assert_eq!(body.text, "ab");
    assert!(body.truncated);
}

#[tokio::test]
async fn invalid_bytes_inside_the_kept_prefix_are_replaced() {
    let body = read_from(b"a\xffb", 10).await;
    assert_eq!(body.text, "a\u{fffd}b");
    assert!(!body.truncated);
}

#[tokio::test]
async fn an_incomplete_suffix_after_invalid_bytes_is_dropped() {
    let body = read_from(b"\xffa\xc3\xa9z", 3).await;
    assert_eq!(body.text, "\u{fffd}a");
    assert!(body.truncated);
}
