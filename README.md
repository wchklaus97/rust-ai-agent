# rust-ai-agent

Interactive CLI agent in Rust ([rig](https://github.com/0xPlaygrounds/rig)): pirate-flavored system prompt, **persistent** `chat.json`, **workspace RAG** over local text files, and **tools** (time, weather, read/list files under a workspace, allowlisted shell).

## Prerequisites

Pick one backend:

- **Ollama** (default): `brew install ollama`, then `ollama serve` and `ollama pull qwen2.5:3b`
- **DeepSeek**: API key → `export DEEPSEEK_API_KEY=...`
- **OpenAI**: API key → `export OPENAI_API_KEY=...`

## Run

```bash
cp .env.example .env   # optional; or export keys in the shell
export WORKSPACE_DIR="$PWD"
cargo run
```

## Environment

| Variable | Default | Meaning |
| ---------- | --------- | --------- |
| `MODEL_SOURCE` | `ollama` | `ollama` \| `deepseek` \| `openai` |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Ollama model name |
| `DEEPSEEK_MODEL` | `deepseek-chat` | DeepSeek model id |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model id |
| `WORKSPACE_DIR` | current dir | Sandbox for `read_file`, `list_directory`, `run_safe_shell`; `chat.json` is stored here |
| `RAG_STARTER_DEMO` | unset | Set to `1` to run three demo prompts once at startup, then continue to the REPL |
| `RAG_ENABLE` | `1` | Enable semantic retrieval over workspace files |
| `RAG_REINDEX` | `0` | Force rebuild of `rag_index.json` on startup |
| `RAG_EMBEDDING_SOURCE` | `MODEL_SOURCE` except `deepseek -> openai` | `openai` or `ollama` |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model used for RAG |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | Ollama embedding model used for RAG |
| `RAG_CHUNK_CHARS` | `900` | Chunk size for indexed workspace text |
| `RAG_CHUNK_OVERLAP` | `200` | Overlap between adjacent chunks |
| `RAG_TOP_K` | `4` | Max retrieved chunks per question |
| `RAG_MIN_SCORE` | `0.20` | Minimum cosine similarity for retrieved chunks |

Type `quit` or `exit` to stop. History is saved to `WORKSPACE_DIR/chat.json` after each reply.

## Workspace RAG

On startup the app indexes text-like files in the workspace (`.md`, `.txt`, `.rs`, `.toml`, `.json`, `.yaml`, `.yml`), writes embeddings to `WORKSPACE_DIR/rag_index.json`, and reuses that index until the workspace files or RAG config change.

## Tools

| Tool | Purpose |
| ------ | --------- |
| `get_current_time` | Local time (RFC3339) |
| `get_weather` | Open-Meteo (city name) |
| `read_file` | Read UTF-8 text under workspace (relative path) |
| `list_directory` | List names in a directory under workspace |
| `run_safe_shell` | Runs only: `ls`, `pwd`, `date`, `echo`, `whoami`, `uname` (cwd = workspace) |

## Build

The first `cargo build` compiles many crates; later builds are fast.

## Troubleshooting

- **Connection refused** with Ollama: start `ollama serve` and ensure the model is pulled.
