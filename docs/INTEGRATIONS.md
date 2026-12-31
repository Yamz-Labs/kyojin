# Use Kyojin from your tools

Kyojin serves the OpenAI API at `http://localhost:8080/v1` (`kyojin launch`). No key is checked: use any string.
Get the served model name and its context window with `curl localhost:8080/v1/models` (`id`, `max_model_len`).
Start with `kyojin launch --served-id kyojin` to use the snippets below as they are.

## `kyojin connect`

With the server running, one command writes the configuration of a coding agent:

```bash
kyojin connect claude     # Claude Code   ~/.claude/settings.json
kyojin connect opencode   # opencode      ~/.config/opencode/opencode.json
kyojin connect codex      # Codex         ~/.codex/config.toml
kyojin connect hermes     # Hermes        ~/.hermes/config.yaml
```

- It only prints the configuration. Add `--write` to merge it into the file; your other settings are kept.
- The model name and the context window are read from the server. `--model` and `--ctx` replace them, `--url` names another server.
- The agent needs the real window to know when to shorten a long conversation. Run the command again after you change the model or `-c`.
- Without `-c` the window varies slightly with the memory free at start-up: for an agent that saves it (as `kyojin connect` does), start the
  server with `-c N` to keep the same window across restarts.
- If no server answers, the command says so and uses the model name `kyojin`; the window is then left out (32768 for Hermes) unless you give `--ctx`.
- `CLAUDE_CONFIG_DIR`, `XDG_CONFIG_HOME`, `CODEX_HOME` and `HERMES_HOME` are followed when set. `--config FILE` names another file.

## Several models (llama-swap)

One Kyojin server serves one model. [llama-swap](https://github.com/mostlygeek/llama-swap) (MIT, installed separately) sits in front:
it starts the server of the model a request names, stops the previous one, and unloads an idle one.

`llama-swap.yaml`, with two catalog models (`kyojin launch --list-models`):

```yaml
healthCheckTimeout: 600     # seconds a model may take to load
models:
  qwen3.8-27b:
    cmd: kyojin launch --model-id qwen3.8-27b --served-id qwen3.8-27b --no-download --port ${PORT}
    ttl: 900                # unload after 15 idle minutes
    unloadTimeout: 60       # time to stop cleanly and save conversations
  nanbeige-4.3-3b:
    cmd: kyojin launch --model-id nanbeige-4.3-3b --served-id nanbeige-4.3-3b --no-download --port ${PORT}
    ttl: 900
    unloadTimeout: 60
```

```bash
llama-swap -config llama-swap.yaml -listen 127.0.0.1:8080
```

- Download each model first: run its `cmd` once without `--no-download` and with a real port, then stop it with Ctrl-C.
- If `kyojin` is not on the `PATH` of llama-swap, write its full path in `cmd`.
- The model name in a request chooses the server. llama-swap does not report the context window, so give it to `kyojin connect`:
  `kyojin connect claude --url http://localhost:8080 --model qwen3.8-27b --ctx 65536`.
  Replace `65536` with the `up to` value of the `context:` line the server prints at start-up.
- Tried with llama-swap v286 and two small test models on CPU: swap, idle unload, `/v1/chat/completions` (also streamed),
  `/v1/messages`, `count_tokens` and `/v1/responses`.

## Open WebUI

Settings -> Connections -> OpenAI API: URL `http://localhost:8080/v1`, key `none`. From Docker, use `http://host.docker.internal:8080/v1`.

```bash
docker run -d -p 3000:8080 -e OPENAI_API_BASE_URL=http://host.docker.internal:8080/v1 -e OPENAI_API_KEY=none ghcr.io/open-webui/open-webui:main
```

## Claude Code

Kyojin serves the Anthropic Messages API natively at `/v1/messages`, so Claude Code needs no proxy:

```bash
kyojin connect claude --write
```

For a server with the model `my-model` and a window of 65536 tokens, this writes:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://localhost:8080",
    "ANTHROPIC_AUTH_TOKEN": "none",
    "ANTHROPIC_MODEL": "my-model",
    "ANTHROPIC_SMALL_FAST_MODEL": "my-model",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "my-model",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "my-model",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "my-model",
    "ANTHROPIC_DEFAULT_FABLE_MODEL": "my-model",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "65536",
    "OPENAI_BASE_URL": "http://localhost:8080/v1",
    "OPENAI_API_KEY": "none",
    "OPENAI_MODEL": "my-model"
  }
}
```

Without `CLAUDE_CODE_MAX_CONTEXT_TOKENS`, Claude Code assumes a window of 1M tokens for a model it does not know and runs into the server's limit.
It compacts the conversation about 33K tokens before the window, and its own prompt takes 15K to 25K tokens.
Leave `-c` out: one conversation can then grow as far as the memory allows. `-c N` fixes the window at N for everyone.
Setting `CLAUDE_CODE_MAX_OUTPUT_TOKENS` to `8192` in the same block delays compaction by about 12K tokens, at the price of shorter replies.
The variable has no effect on a model name that Claude Code recognizes, so do not give the server a `--model-id` that contains `claude`.

The same server also exposes OpenAI-compatible `/v1/chat/completions` at `http://localhost:8080/v1`.

## opencode

```bash
kyojin connect opencode --write
```

This adds two providers, `kyojin` (OpenAI API) and `kyojin-anthropic` (Anthropic API), with the window in `limit.context`.
`kyojin/<model>` becomes the default model unless your file already names one; otherwise start with `opencode run -m kyojin/<model>` or pick it with `/models`.
A config file with comments cannot be merged: run the command without `--write` and copy the block.

## Codex

```bash
kyojin connect codex --write
```

```toml
model = "my-model"
model_provider = "kyojin"
model_context_window = 65536

[model_providers.kyojin]
name = "Kyojin"
base_url = "http://localhost:8080/v1"
wire_api = "responses"
```

Codex talks to `/v1/responses` only. In an existing `config.toml`, your comments and other settings stay, and a `model` or `model_provider` that is replaced is kept as a comment above the new line.
Codex warns that it has no metadata for the model; this is expected with a local model.

## Cline (VS Code)

Provider `OpenAI Compatible`, Base URL `http://localhost:8080/v1`, API key `none`, Model ID `kyojin`.

## Continue

`~/.continue/config.yaml`:

```yaml
models:
  - name: Kyojin
    provider: openai
    model: kyojin
    apiBase: http://localhost:8080/v1
    apiKey: none
    roles: [chat, edit, apply]
```

## Cursor

Settings -> Models -> OpenAI API Key: any string; Override OpenAI Base URL: `http://localhost:8080/v1`; add the custom model `kyojin`.
Cursor sends requests from its own servers for some features: for those, expose the port through a tunnel or use the editor features that call the endpoint directly.

## Hermes

`kyojin connect hermes --write`, or by hand in `~/.hermes/config.yaml`:

```yaml
custom_providers:
  - name: Kyojin
    base_url: http://localhost:8080/v1
    models:
      kyojin:
        context_length: 65536   # the `up to` value of the `context:` line the server prints
```

Then pick `kyojin` with `/model`.

## Notes

- Tool calling works as in the OpenAI API (`tools`, `tool_choice`); reasoning arrives in `reasoning_content`.
- Leave `-c` out: one conversation can then grow as far as the memory allows. `-c N` fixes the window at N for everyone.
- Long agent sessions benefit from the disk KV tier (`--kv-disk DIR`; on by default on the Mac).
- Reasoning models: `reasoning_effort` in the request limits the thinking; set a generous `max_tokens` (12288 or more) for one-shot pages and code.

## Web pages, tunnels and host names

A web page of another site cannot use the server: it gets a 403. Programs, desktop applications, browser extensions, `/ui`, pages on `localhost`, IP addresses,
`mymac` / `mymac.local` and https tunnels are served without any setting. If you reach the server over plain http under a public name
(`http://gpu.example.com:8080/ui`, or a Prometheus that scrapes that name), start it with `KYOJIN_ALLOWED_HOSTS=gpu.example.com`.
A script that reads `/health`, `/v1/stats` or `/metrics` through a tunnel needs that setting too, or the request header `Sec-Fetch-Site: none`.
This is not a password: whoever can reach the port can use the server.
