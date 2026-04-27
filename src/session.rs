//! Build a provider-specific `Agent` and expose a single `chat` entry point.

use crate::agent_tools::{GetCurrentTime, GetWeather, ListDir, ReadFile, RunSafeShell};
use crate::rag::RagEngine;
use anyhow::{Context, Result};
use rig::agent::Agent;
use rig::client::{CompletionClient, Nothing, ProviderClient};
use rig::completion::{Chat, Message};
use rig::providers::openai::responses_api::ResponsesCompletionModel;
use rig::providers::{deepseek, ollama, openai};
use std::path::PathBuf;

const PREAMBLE: &str = "You are a capable assistant. You speak with light pirate flair (arr, matey) but stay accurate and concise. \
When the user asks for the current time, weather, files, directory listings, or an allowed shell command, you MUST call the matching tool — do not invent facts. \
When retrieved workspace context is provided in the prompt, use it carefully, cite it like [path#chunkN], and admit when the indexed context is insufficient.";

enum BackendAgent {
    Ollama(Agent<ollama::CompletionModel, ()>),
    DeepSeek(Agent<deepseek::CompletionModel, ()>),
    OpenAI(Agent<ResponsesCompletionModel, ()>),
}

pub struct ChatSession {
    backend: BackendAgent,
    rag: Option<RagEngine>,
}

impl ChatSession {
    /// Returns `(session, canonical_workspace)` so `chat.json` and the RAG index share the same root.
    pub async fn build(workspace: PathBuf, source: &str) -> Result<(Self, PathBuf)> {
        let root = workspace
            .canonicalize()
            .or_else(|_| {
                std::fs::create_dir_all(&workspace).with_context(|| {
                    format!("create workspace directory {}", workspace.display())
                })?;
                workspace
                    .canonicalize()
                    .with_context(|| format!("canonicalize {}", workspace.display()))
            })
            .context("resolve WORKSPACE_DIR")?;

        let rag = match RagEngine::build(&root, source).await {
            Ok(rag) => rag,
            Err(error) => {
                tracing::warn!(error = %error, "RAG initialization failed; continuing without retrieval");
                None
            }
        };

        let backend = match source {
            "ollama" => {
                let client = ollama::Client::new(Nothing).context("ollama client")?;
                let model = std::env::var("OLLAMA_MODEL").unwrap_or_else(|_| "qwen2.5:3b".into());
                let agent = client
                    .agent(model)
                    .preamble(PREAMBLE)
                    .tool(GetCurrentTime)
                    .tool(GetWeather)
                    .tool(ReadFile::new(root.clone()))
                    .tool(ListDir::new(root.clone()))
                    .tool(RunSafeShell::new(root.clone()))
                    .default_max_turns(24)
                    .build();
                BackendAgent::Ollama(agent)
            }
            "deepseek" => {
                let client = deepseek::Client::from_env();
                let model =
                    std::env::var("DEEPSEEK_MODEL").unwrap_or_else(|_| "deepseek-chat".into());
                let agent = client
                    .agent(model)
                    .preamble(PREAMBLE)
                    .tool(GetCurrentTime)
                    .tool(GetWeather)
                    .tool(ReadFile::new(root.clone()))
                    .tool(ListDir::new(root.clone()))
                    .tool(RunSafeShell::new(root.clone()))
                    .default_max_turns(24)
                    .build();
                BackendAgent::DeepSeek(agent)
            }
            "openai" => {
                let client = openai::Client::from_env();
                let model = std::env::var("OPENAI_MODEL").unwrap_or_else(|_| "gpt-4o-mini".into());
                let agent = client
                    .agent(model)
                    .preamble(PREAMBLE)
                    .tool(GetCurrentTime)
                    .tool(GetWeather)
                    .tool(ReadFile::new(root.clone()))
                    .tool(ListDir::new(root.clone()))
                    .tool(RunSafeShell::new(root.clone()))
                    .default_max_turns(24)
                    .build();
                BackendAgent::OpenAI(agent)
            }
            other => anyhow::bail!("Unknown MODEL_SOURCE={other}. Use: ollama | deepseek | openai"),
        };

        Ok((Self { backend, rag }, root))
    }

    pub fn rag_status_line(&self) -> Option<String> {
        self.rag.as_ref().map(|rag| rag.status_line())
    }

    pub async fn chat(&self, history: Vec<Message>, user_message: &str) -> Result<String> {
        let prompt = if let Some(rag) = &self.rag {
            match rag.prepare_prompt(user_message).await {
                Ok(prepared) => prepared.prompt,
                Err(error) => {
                    tracing::warn!(error = %error, "RAG query failed; falling back to raw prompt");
                    user_message.to_string()
                }
            }
        } else {
            user_message.to_string()
        };

        let res = match &self.backend {
            BackendAgent::Ollama(agent) => agent.chat(prompt.as_str(), history).await,
            BackendAgent::DeepSeek(agent) => agent.chat(prompt.as_str(), history).await,
            BackendAgent::OpenAI(agent) => agent.chat(prompt.as_str(), history).await,
        };

        res.map_err(anyhow::Error::from)
    }
}
