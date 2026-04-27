//! CLI agent: persistent chat history, optional demo prompts, rig tools.

mod agent_tools;
mod chat;
mod rag;
mod session;

use anyhow::Result;
use chat::Conversation;
use session::ChatSession;
use std::io::Write;
use std::path::PathBuf;

#[tokio::main]
async fn main() -> Result<()> {
    dotenvy::dotenv().ok();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let workspace: PathBuf = std::env::var("WORKSPACE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::current_dir().expect("cwd"));

    let source = std::env::var("MODEL_SOURCE").unwrap_or_else(|_| "ollama".into());
    let (session, workspace) = ChatSession::build(workspace, source.as_str()).await?;

    let chat_path = workspace.join("chat.json");
    let mut conversation = Conversation::load(&chat_path)?;

    if std::env::var("RAG_STARTER_DEMO").as_deref() == Ok("1") {
        tracing::info!("running three demo prompts (Day 3 style)");
        for q in [
            "What is 2 + 2? One short sentence.",
            "Name one color. One word.",
            "Say hello in pirate speak. One short line.",
        ] {
            let history = conversation.rig_history();
            match session.chat(history, q).await {
                Ok(reply) => {
                    println!("\n[q] {q}\n[a] {reply}\n");
                    conversation.push_user(q);
                    conversation.push_assistant(reply);
                }
                Err(e) => {
                    return Err(e);
                }
            }
        }
        conversation.save(&chat_path)?;
    }

    println!("Chat session (pirate-flavored assistant with tools). Type 'quit' or 'exit' to leave.");
    println!("Workspace: {}", workspace.display());
    println!("MODEL_SOURCE={source}\n");
    if let Some(status) = session.rag_status_line() {
        println!("{status}\n");
    }

    let stdin = std::io::stdin();
    loop {
        print!("you> ");
        std::io::stdout().flush().ok();
        let mut line = String::new();
        if stdin.read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line.eq_ignore_ascii_case("quit") || line.eq_ignore_ascii_case("exit") {
            break;
        }

        let history = conversation.rig_history();
        match session.chat(history, line).await {
            Ok(reply) => {
                println!("bot> {reply}\n");
                conversation.push_user(line);
                conversation.push_assistant(reply);
                conversation.save(&chat_path)?;
            }
            Err(e) => {
                tracing::error!(error = %e, "chat failed");
                eprintln!("error: {e:#}");
            }
        }
    }

    conversation.save(&chat_path)?;
    Ok(())
}
