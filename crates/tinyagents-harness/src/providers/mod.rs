//! Model adapters available directly from the TinyAgents harness.

#[cfg(feature = "bedrock")]
pub mod bedrock;

#[cfg(feature = "claude-code")]
pub mod claude_agent_sdk;
#[cfg(feature = "claude-code")]
pub mod claude_code;
