//! Response bodies read up to a byte limit.

/// A response body decoded as UTF-8 (lossily), at most `limit` bytes long.
pub(super) struct CappedBody {
    pub(super) text: String,
    /// Whether the server sent more than `limit` bytes; the rest was not read.
    pub(super) truncated: bool,
}

/// Read `response` chunk by chunk and stop once `limit` bytes are held, so a
/// large or endless body costs at most `limit` bytes of memory.
pub(super) async fn read_capped(
    mut response: reqwest::Response,
    limit: usize,
) -> reqwest::Result<CappedBody> {
    let mut bytes = Vec::new();
    let mut truncated = false;
    while let Some(chunk) = response.chunk().await? {
        let room = limit - bytes.len();
        if chunk.len() > room {
            bytes.extend_from_slice(&chunk[..room]);
            truncated = true;
            break;
        }
        bytes.extend_from_slice(&chunk);
    }
    if truncated {
        let mut start = 0;
        while let Err(e) = std::str::from_utf8(&bytes[start..]) {
            match e.error_len() {
                Some(len) => start += e.valid_up_to() + len,
                None => {
                    bytes.truncate(start + e.valid_up_to());
                    break;
                }
            }
        }
    }
    Ok(CappedBody {
        text: String::from_utf8_lossy(&bytes).into_owned(),
        truncated,
    })
}

#[cfg(test)]
#[path = "body_tests.rs"]
mod tests;
