# LLM Providers

Frontier Insight talks to LLMs through a unified `LLMClient.chat()`
surface that routes to four transports: VSCode bridge, HTTP direct,
CLI exec, and HTTP via local proxy. Pick the one that matches how
you want to authenticate and which models you want to reach.

## TL;DR — which one to pick

| Your situation | Use this | Why |
|---|---|---|
| You have GitHub Copilot and use VSCode | **`vscode_extension`** | Sanctioned `vscode.lm.*` API; picks up every model your Copilot Chat picker exposes (Copilot GPT family, Claude / Gemini when your subscription includes them); no extra API keys; calls show up in your Copilot usage dashboard. |
| You want headless runs (overnight fleets, CI) | **`claude_cli`** / **`codex_cli`** | Reuses the CLI's own OAuth (`claude auth login`, `codex login`). One-time sign-in, then zero ongoing config. `gemini_cli` is no longer a reliable third option here — see the provider matrix note below. |
| You have API keys and want full control | **`openai`** / **`gemini`** | Standard HTTP-direct via the OpenAI-compatible interface. |
| You're running everything locally | **`ollama`** / **`vllm`** | Self-hosted; zero API spend. |

## The headline: VSCode integration

Most users should start with `vscode_extension`. It's the path where
the integration story is strongest and the cost story is simplest:

- **One sanctioned API** (`vscode.lm.selectChatModels` +
  `model.sendRequest`). No reverse-engineered proxies, no scraped
  tokens.
- **One subscription** (your GitHub Copilot Chat plan) covers every
  model the Copilot picker federates — Copilot's GPT family today,
  plus Anthropic Claude 3.5/4 and Google Gemini families when your
  plan includes them. Whatever you pick in the Copilot Chat model
  dropdown, Frontier Insight uses *that exact model*.
- **Premium-request budget** is the only cost surface — same one
  you'd hit typing into Copilot Chat manually.

In Copilot Chat:

```
@fi /start <config.yaml>
```

The chat participant runs the quest from a config that names a commission
file (`fi new` in a terminal writes one to fill in). Every LLM call streams through the
`vscode.lm` bridge to your selected model.

## Provider matrix

| `provider.name` | Transport | Auth | Models reachable | ToS / risk |
|---|---|---|---|---|
| `vscode_extension` | VSCode bridge | VSCode Copilot Chat sign-in | Whatever your Copilot subscription exposes (GPT family + Claude/Gemini families when federated) | ✅ Sanctioned via `vscode.lm` |
| `openai` | HTTP direct | `OPENAI_API_KEY` env | GPT family on the OpenAI API | ✅ Sanctioned |
| `codex` | HTTP direct | `OPENAI_API_KEY` env | Same as `openai`, separate alias for legacy YAMLs | ✅ Sanctioned |
| `gemini` | HTTP direct | `GEMINI_API_KEY` env | Gemini on Google's OpenAI-compat endpoint | ✅ Sanctioned |
| `ollama` | HTTP direct (local) | none | Whatever models you've pulled locally | ✅ Self-hosted |
| `vllm` | HTTP direct (local) | none | Local vLLM-served models | ✅ Self-hosted |
| `claude_cli` | CLI exec | `claude auth login` (Pro/Max OAuth) | Claude family via Anthropic's CLI | ✅ Sanctioned |
| `codex_cli` | CLI exec | `codex login` (ChatGPT Plus/Pro OAuth) | OpenAI Codex CLI's model selection | ✅ Sanctioned |
| `gemini_cli` | CLI exec | `gemini` OAuth / Google AI key | Gemini via `@google/gemini-cli` | ⚠️ Google has been migrating individual-account OAuth sign-in to Antigravity; verified live this session — a previously-working individual account now gets `Code Assist for individuals... migrate to the Antigravity suite` and the CLI exits rc=1 before ever reaching FI. A Workspace/enterprise account or an `AI_STUDIO`/`GEMINI_API_KEY` login may still work; use `antigravity_cli` or the direct `gemini` (API-key) provider instead if yours doesn't. |
| `copilot_cli` | CLI exec | `gh auth login` (Copilot sub) | Copilot subscription models; `copilot help config` lists the ones your subscription offers | Answer-only: every tool off, prompt on stdin, images attached as files. Slower than an HTTP model (about 3x in one measured quest); token counts are FI's estimates, use is billed to the Copilot subscription's quota. |
| `claude_code` | HTTP via proxy | `claude auth login` + spawned wrapper | Anthropic via `claude-code-openai-wrapper` | ⚠️ Third-party wrapper |
| `github_copilot_cli` | HTTP via proxy | `gh auth login` + spawned `copilot-api` | Copilot models via reverse-engineered proxy | ⚠️ Against ToS spirit (use `vscode_extension` instead) |
| `github_copilot_vscode` | HTTP via proxy | VSCode Copilot extension + spawned `copilot-api` | Copilot models via reverse-engineered proxy | ⚠️ Against ToS spirit (use `vscode_extension` instead) |

### Which providers can see images

The same applies to the figures FI reads from the papers (`knowledge.read_figures`, on by default), which are sent to the model set for the step `figures`. The visual check's AI step (`output.visual_check_ai: true`; off by default) sends page screenshots of the paper, slides and poster (and of `slides.pptx`, when LibreOffice is installed) to the configured provider. Where a provider cannot take images, the check runs on its measurements alone and its report says so.

- **HTTP providers** (`ollama`, `vllm`, `openai`, `gemini`, …) send the screenshots as image parts. The model itself must accept images; checked with `gemma4:31b-cloud` on Ollama.
- **`claude_cli`** sends them inline in a stream-json turn. Checked with `haiku`.
- **`vscode_extension`** hands them to `vscode.lm` as image data. This needs a VS Code build that has `LanguageModelDataPart.image` and a chat model with image input. VS Code does not say in advance whether a model takes images: `@fi /probe image` sends the selected model one small test image the same way and says whether it read it, and, if the request fails, whether FI would recognise the error as *cannot read images*.
- **`codex_cli`** passes each screenshot as a temporary file with `codex exec -i`. Checked with `gpt-5.6-luna` under the answer-only flags below: it named the colour of a test image.
- **`antigravity_cli`** (agy) takes only text in its input, so each image is saved to a temporary folder that agy is given access to (`--add-dir`) and the prompt names each file, in order; agy opens them with its own file viewer. Checked with `gemini-3.8-flash-high`: it named the shapes and colours of a test image.
- **`copilot_cli`** passes each screenshot with `--attachment <file>`. Checked with every tool off: in a single call the model named the colour and text of a test image, and in one measured quest the paper placed 3 figures with FI's captions.
- **`gemini_cli`:** measurements only for now; a quest that must read figures with it stops and asks for a model that can.

## Answer-only CLI calls

FI asks a CLI provider for an answer, not for work on your machine. Started
with their defaults, `codex` and `claude` are agents: one codex call inside a
quest node read the user's personal skills, ran shell commands and made 8 web
searches, 1.35M tokens for a single answer. FI therefore starts both
answer-only:

| Turned off | `codex_cli` | `claude_cli` |
|---|---|---|
| Web search | `-c web_search=disabled` | `--tools ""` (no built-in tool at all) |
| Shell and code execution | `--disable shell_tool`, `unified_exec`, `code_mode_host`; sandbox `-s read-only` | `--tools ""` |
| MCP servers | not loaded (`--ignore-user-config`) | `--strict-mcp-config` |
| Skills, plugins, apps | `--disable skill_search`, `plugins`, `apps` | `--disable-slash-commands`, `--safe-mode` |
| Subagents, browser and computer use, image generation and viewing, tool suggestions | `--disable multi_agent`, `browser_use`, `computer_use`, `image_generation`, `view_image`, `tool_suggest` | `--tools ""` |
| Memory and personal settings | `--disable memories`; `~/.codex/config.toml` not read | `CLAUDE.md`, auto-memory, hooks and other customisations off (`--safe-mode`) |
| Saved sessions | `--ephemeral` | `--no-session-persistence` |

Every CLI call, for every CLI provider, runs in a new, empty temporary
directory that is removed when the call ends, also after an error or a
timeout; codex is pointed at it with `-C`. A CLI no longer inherits FI's own
working directory (often a repository checkout) and cannot read what is there.
FI's own files for the call, such as codex's answer file and the visual check's
screenshots, are passed by absolute path from outside that directory.

**`antigravity_cli` (agy)** has no command-line switch that turns its tools off (`--mode plan` and `--sandbox` do not), and it follows your own `~/.gemini/antigravity-cli/settings.json`, which is often `"toolPermission": "always-proceed"`: in real quests one agy answer ran dozens of shell commands, downloaded a paper, read FI's own source and cost over a million tokens. FI therefore gives every agy call a temporary home folder of its own (removed when the call ends) holding FI's settings: tools that need approval are refused (a non-interactive call cannot ask), and shell commands, file writes, web-page fetches and MCP tools are refused outright; agy cannot read files outside the workspace it has for that call, except the images FI hands it. Your own agy settings are neither used nor changed, except the model you chose there, which is kept (`provider.model` still overrides it); the sign-in still is (checked on Windows, where agy keeps it in the system keyring). If an agy call fails, the error lines of agy's own log for that call are added to FI's message, since that log is removed with the call. Each request also tells agy its tools are off. **Web search cannot be turned off this way**: no setting reaches it, so an agy answer may still draw on a web search. Measured on the same questions: a figure reading went from over 600,000 tokens to about 27,000, with no command run.

**`codex_cli` does not read `~/.codex/config.toml`.** Custom model providers,
profiles, MCP servers and every other setting in that file are not used by
FI's calls; the `codex login` sign-in still is. Choose the model with
`provider.model` — left blank, codex uses its own default model, not the
`model` in config.toml — and the reasoning level with
`provider.reasoning_effort`. A model you can reach only through a custom
provider defined in config.toml cannot be used through `codex_cli`.

**As the coding agent** (`engine.code_writer: agent`, or `auto`, the default, when the tool is installed), `codex_cli` and `antigravity_cli` are run *with* their
tools, since writing and running the code is the agent's job: Codex in its own `workspace-write` sandbox (files
written only in the agent's folder, web search off), agy with edits and commands accepted and web pages, MCP
servers and files outside its folder refused, in a settings home of the quest's own (your own agy settings are not
used, except the model you chose; its web search cannot be turned off). The step whose provider decides it is
`implement` (`provider.node_providers.implement`, else the main provider); any other provider uses the Claude
command-line tool. Python the agent runs is not confined by either CLI, so FI's watch on the quest folder applies
to every agent.

A model can still ask for a tool: `claude_cli` answers each such call with
"No such tool available" and nothing runs, and `codex_cli` has no tool to call.
A model can also *describe* running a command it never ran — in one check
Haiku wrote out an `echo hello` result while claude's event stream held no tool
call — so a CLI answer is text, not evidence that anything was executed.

**`claude_cli` bills the account its environment names.** With no `ANTHROPIC_API_KEY`
set, the Claude CLI uses your Claude subscription. With `ANTHROPIC_API_KEY` set
(by your shell, or by a `.env` file FI loads at launch) it bills that API account
instead, and a quest then stops when the API balance is empty although your
subscription still has room. FI does not remove the key or change which account is
used; it says which one at the start of the quest, in `run.log` and on the console
("the Claude CLI will bill the API account (ANTHROPIC_API_KEY is set)" or "the
Claude CLI will use your Claude subscription"), and the key itself is never
printed. When the CLI reports an empty balance (`Credit balance is too low`), the
stop says that the API account's balance is empty, not that a usage limit was
reached, and that removing `ANTHROPIC_API_KEY` (from the environment and from any
`.env` file) makes the CLI use your subscription.

**`claude_cli` runs without the prompt cache.** By default Claude Code stores every
prompt in a one-hour cache, which is billed at twice the normal input price, and
FI's calls almost never send the same prompt again: over 49 Sonnet quests, 45.5M
tokens were written to the cache and 10.2M read back, and the same calls without
the cache would have cost about 29% less. FI therefore sets
`DISABLE_PROMPT_CACHING=1` for each claude call. The answers are the same;
only the price changes. If you set any of Claude Code's own caching variables
yourself (`DISABLE_PROMPT_CACHING`, `FORCE_PROMPT_CACHING_5M`,
`ENABLE_PROMPT_CACHING_1H`, or a per-model `DISABLE_PROMPT_CACHING_*`), FI leaves
your choice as it is.

Measured through FI's own client with a prompt asking the model to list the
directory, run `echo hello` and search the web. `codex_cli`
(`gpt-5.6-luna`, `reasoning_effort: low`): without these flags codex ran one
command and one web search and used 81,196 input tokens; with them its event
stream held no command, web-search, MCP or subagent item, it answered
`NO TOOLS`, and it used 12,988 input tokens. `claude_cli` (`claude-haiku-4-5`)
started with no tools, MCP servers or skills and no memory path, and reported
no web search or fetch. Its start-up event still names the installed plugins
and the built-in agents, but lists no tool, skill or MCP server from them, and
with no tools there is no way to start an agent.

**`copilot_cli`** runs with no tool at all (`--available-tools=` with nothing
listed), without the built-in GitHub MCP servers (`--disable-builtin-mcps`) and
without `AGENTS.md` or other custom instructions (`--no-custom-instructions`);
`-s` prints the answer alone. The prompt goes on stdin, so there is no
command-line length limit and no input cap (a 60,112-character prompt was
answered correctly). Copilot CLI 1.0.95 was used for the checks. In one full
quest on `claude-sonnet-4.6` it made 105 model calls and wrote a correct
paper, about 3x slower than an HTTP model (single calls took 10 seconds to 17
minutes; the slowest were code-change calls). The CLI does not report token
use, so the counts FI shows are its own estimates; use is billed to your
Copilot subscription's quota. The models it offers depend on the subscription:
`copilot help config` lists them (one account was offered `claude-haiku-4.5`,
`claude-sonnet-4.6`, `claude-opus-4.8`, `gpt-5.3-codex` and `mai-code-1.1-flash`).

Not restricted yet — these run in the empty directory, but their tools are on:

- **`gemini_cli`** keeps `--yolo`. The Gemini CLI no longer signs in
  individual Google accounts, so it could not be checked either.

Not checked: whether codex still reads a global `~/.codex/AGENTS.md`; that file
was empty on the machine these flags were checked on.

## Per-node model routing

Different nodes of the research DAG can use different models. Set it
by hand-editing the YAML below. In VSCode the
field is a menu rather than a text box: it lists the models your VSCode
offers, has one entry for the five light nodes below, and can set a
single node. Either way gets you the same YAML:

```yaml
provider:
  name: vscode_extension
  model: gpt-5                  # global default
  node_models:
    cross_check:    gpt-4o-mini
    write:          claude-3-5-sonnet
    review:         gpt-5
    review_panel.statistician: claude-3-5-sonnet
    review_panel.devil_advocate: gpt-4o
    review_moderator: gpt-4o-mini
```

For the VSCode-extension transport, each `model_hint` is resolved through
`vscode.lm.selectChatModels`: by id first, then by family, Copilot models
first and then any other vendor VSCode lists (an Ollama server, a
bring-your-own-key endpoint). If the hint matches nothing, the call uses the
model selected in your Chat picker and the chat says so in one line, so the
quest keeps running on a model you chose rather than one FI guessed.

**Which model a `vscode_extension` quest uses.** A quest started or resumed
from the VS Code chat (`@fi /start`, `/fleet`, `/resume`) uses the
model selected in the chat panel: it replaces `provider.model` from the
config for that run, and `run.log` and the quest's trace say so ("the chat
panel's model claude-opus-5 replaces gpt-5.6-luna from config.yaml"). A
step's own `node_models` entry is kept. With the picker on *Auto* no model is
named and the config's stays. A run started from a terminal or the web page
has no chat panel, so it uses `provider.model` from the config. Whatever was asked for,
`run.log` names the model that answered the first call (as VS Code reports
it; not with the picker on *Auto*, which names no model), warns when it is not the one the config names, and
warns when it is not the model that answered the quest's earlier calls (the
results before and after were then made by different models; the trace
records the change). `.fi/cost.jsonl` names the model that answered each
call.

**A model's reasoning over the VS Code connection.** Copilot returns a Claude
model's thinking only when the request asks for it, through Copilot's own
undocumented model option `_enableThinking`. FI asks by default on every
step's call and keeps what comes back in `.fi/thinking.jsonl`; Opus returns a
summary of its thinking, not the full text. The option is internal to
Copilot and may stop working in any Copilot release. A model that refuses it
is asked again once without it (the quest goes on; `run.log` says so once).
An OpenAI (GPT) model returns no reasoning text through VS Code in the Copilot
version checked (Copilot Chat 0.68, VS Code 1.140): FI sends
`includeEncryptedThinking: true`, which makes Copilot pass the model's
reasoning on, but Copilot's own request to OpenAI never asks for the reasoning
summary (it asks only for the encrypted state), so the part arrives with no text
in it. Checked live: `gpt-5.4`, `gpt-5.4-mini` and `gpt-5-mini` returned 0
characters on a question that needs several steps, while `claude-haiku-4.5`
returned 387 and `kimi-k3` 90. This is a limit of Copilot and VS Code (the
thinking-part API is still a proposal, microsoft/vscode#246993), not of FI.
`run.log` says so once, with the route that works: the `codex_cli` connection
saves OpenAI's reasoning summary. The option stays on, so the text arrives if a
later Copilot starts asking for the summary.
**A model from another VS Code extension** (for example the Ollama extension,
vendor `ollama-models`) returns no reasoning either: that extension passes on
only the answer and tool calls, never a thinking part (read in its source,
`ollama.ollama` 0.0.12, `out/provider.js`), whatever model runs behind it. It
also reports nothing while a model is still thinking, so a slow model and a stuck
one look the same to FI, which gives up after 180 s with an error that names the
model (`bridge stalled: no part from ollama-models/<model> for 180 s`). To keep a
local model's reasoning, use FI's own `ollama` connection (it calls Ollama's
native API with `think`). Checked with `gemma4:31b-cloud` through the Ollama
extension: five answers in 2 to 25 s with no reasoning; one earlier request had
stalled for 180 s without a part while the extension host was freezing (see
below), a stall that did not come back and has no proven cause.
**An older FI extension.** The extension tells FI which bridge protocol it
speaks (`protocol` on every answer; the "persistent bridge listening" line in
the Output panel shows it). An extension that is older than the FI using it
(one built before FI asked for reasoning sends none) is said once in `run.log` and on
the console: "The FI extension in VS Code is older than this FI; update it (the
.vsix in vscode-frontier-insight/) and reload the window." The quest goes on.
**VS Code's extension host freezing.** In the logs of one session the host was
reported unresponsive about every five minutes and was ended three times in a
minute and a half (exit code 0, about 30 s after each start). The only
extension profiled was `RobBos.copilot-token-tracker`, whose time went to
synchronous file reads (`readSessionEvents`, `readFileSync`); no FI code ran at
those moments. The three endings were not profiled, so that extension is the
suspect, not a proven cause.
**FI's own `ollama` connection streams the thinking call.** When the reasoning is
kept, FI calls Ollama's native chat API with `think` and reads the answer as it
arrives, so a model that thinks for a long time is not mistaken for a stalled
one. Two limits apply: the silence between two pieces of the stream may not
exceed the step's HTTP timeout (`provider.http_timeout_s`, or
`provider.node_http_timeout_s` for that step), and the whole call may not run
longer than four times that timeout. A model whose thinking keeps arriving is
cut off only by the second. A call that hits either limit is tried again; when
every try of a step ends in a timeout, the quest's failure card says the model
needs longer than FI's limit for one answer and names the setting to raise.
`output.save_thinking: false` stops asking. The chat's per-step line
(`... N thinking ...`) shows how many characters of thinking arrived.

**A reasoning that goes round in circles is cut and asked again without
reasoning.** A model that thinks at length can fall into a loop and repeat the
same lines until its context is full (one real call ran 32 minutes and used the
model's whole context). FI watches the reasoning as it streams in: when the end
of it is one block of up to 60 lines repeated ten times in a row (at least 400
characters), or one stretch of up to 800 characters repeated ten times, FI stops
reading at once, discards that reasoning, and asks the same request one more
time without reasoning; that answer is used. A reasoning that uses up all the
room there was and ends without an answer gets the same single retry. The
thresholds are far above anything an ordinary derivation does: of 85 reasoning
texts kept by earlier quests, only the one real loop is flagged (after about
15,000 characters). The retry is made once per call and never repeats. `run.log`
says it once per step, in plain words ("The model's reasoning at the step `plan`
went round in circles (the same N lines repeated R times), so FI asked again
without reasoning; this step's reasoning is not kept."), and nothing for that
call is written to `.fi/thinking.jsonl`.

**Sampling while the model thinks.** When FI asks Ollama to think it does not
send its own per-step temperature (0 for deciding steps, 0.2 for others): long
reasoning at temperature 0 is prone to loops, so the model's own recommended
sampling (its Modelfile defaults) is used. If you set `provider.fixed_temperature`
(or a `temperature` in `provider.extra_body`), that value is sent as before.
`run.log` says which one was used, once per model; a call that does not ask for
reasoning is unchanged. Each streamed call also leaves one `run.log` line on when
its first output, its thinking and its answer began and how long it took.

**Which connections return a model's reasoning.** `output.save_thinking` (on by
default) keeps whatever reasoning a connection hands back in
`.fi/thinking.jsonl`. Most connections return none unless they are asked, so
with the setting on FI asks wherever the connection has a way to; with
`output.save_thinking: false` it asks for nothing and keeps nothing. The model
and `provider.reasoning_effort` are never changed by this. What comes back is
what the provider chooses to show: often a summary, never a guarantee, and a
model that did not reason on a step (a very short question, a low effort level)
returns nothing for it.

| Connection | How FI asks | Where it comes back | Notes |
|---|---|---|---|
| `ollama` | Calls Ollama's own `/api/chat` with `think` (the `reasoning_effort` level if you set one, else on). Its OpenAI-compatible `/v1` endpoint never returns reasoning, whatever is sent | `message.thinking` | A model that cannot think, or a request with an image or an `extra_body`, uses the `/v1` call as before. Checked with `gemma4:31b-cloud`: no reasoning on `/v1`, a few hundred characters on `/api/chat`; a named level (`low`) made that model return none, so leave `reasoning_effort` unset to see its thinking |
| `openai`, `vllm`, other OpenAI-compatible servers | Nothing to ask: the server decides | `reasoning_content`, `reasoning` or `reasoning_text` on the message (streamed or not) | OpenAI's own chat endpoint does not return reasoning text; a vLLM server needs its `--reasoning-parser`. Not probed here except Kimi |
| Kimi / Moonshot (`openai`) | Thinking is on unless `extra_body` turns it off | `reasoning_content` | `examples/kimi_moonshot/config.yaml` keeps thinking on (`fixed_temperature: 1`), so its reasoning is saved; `extra_body: {thinking: {type: disabled}}` with `fixed_temperature: 0.6` turns it off. Checked on `kimi-k2.6` |
| `gemini` (HTTP) | Not asked | The OpenAI-compatible endpoint puts thoughts inside the answer text | Not read: separating them from the answer is not done. Not probed |
| `claude_cli` | `--settings '{"showThinkingSummaries":true}'` for the call only | `thinking_delta` events of the stream | Without it a non-interactive Claude call sends each thinking block with an empty text (checked on Claude Code 2.1.287, Haiku) |
| `codex_cli` | `-c model_reasoning_summary="detailed"` | `item.completed` events of type `reasoning` | A short summary, not the full chain; Codex sends none for a step the model did not reason about (checked with `gpt-6-luna`: with the setting a reasoning item at effort `high`, none at `low`) |
| `vscode_extension` | Copilot's `_enableThinking` (and `includeEncryptedThinking` for GPT), see above | Thinking parts of the reply | Checked live: Claude (`claude-haiku-4.5`, Opus, Sonnet) and `kimi-k3` return a summary; every OpenAI model returns none; a model from another extension (Ollama) returns none |
| `gemini_cli` | Cannot | Its output has no reasoning in it (the `stream-json` events are init, message, tool use and result) | `run.log` says so once |
| `antigravity_cli` (agy) | Cannot | Its stream reports only how many tokens the model spent thinking (329 in one check), not the text | `run.log` says so once |
| `copilot_cli` | Not read | The CLI is called for its answer only, and its output carries no reasoning | `run.log` says so once |
| `claude_code`, `github_copilot_cli`, `github_copilot_vscode` (proxies) | Not asked | The proxy returns only the answer, as far as FI reads it | Not probed here (none installed). `reasoning_content` from a proxy would be kept |

Where a connection cannot return reasoning, `run.log` says so once in plain
words instead of repeating "returned no reasoning" at every step.

**Which nodes.** Five nodes were measured on a cheaper model:
`cross_check`, `select_skills`, `slides`, `poster` and a literature-screening
step FI no longer has. On one simulation topic, three runs each (codex, `terra` on
every node against the same with these five on `luna`, effort pinned),
the cheaper arm used about 15% fewer tokens in every one of the three
pairs, and the paper, slide and poster scores did not drop (paper mean
90.5 against 86.4, slides 85.8 against 85.9, poster 86.8 against 87.4).
Three runs per arm cannot show a drop under about ten points, so that is
"not seen", not "ruled out". Every other node is untested on a cheaper
model. Nothing is set for you, and what a cheaper model saves in money
depends on your provider's prices, which FI does not know.

`poster` / `slides` / `speech` are valid `node_models` keys too. `poster`
and `slides` pour an already-written paper into a fixed template and are
two of the measured five; `speech` does the same kind of work but was not
measured:

```yaml
provider:
  name: claude_cli
  model: claude-sonnet-4-6       # global default
  node_models:
    poster: claude-haiku-4-5
    slides: claude-haiku-4-5
    speech: claude-haiku-4-5
```

`figures` is a key too: the step that reads values off the papers' figures
(`knowledge.read_figures`). It needs a model that takes images. Measured on
the ResNet paper's result plots, a mid-size model read the curves to within
the tick precision and the smallest was several points off, so try yours on
a paper you know before relying on a cheap one.

Unset, all four use the primary model like any other node — no
behavior change until you opt in. There is no automatic "pick a cheap
model for me": the string you set here is passed straight to whichever
provider is already active, exactly like every other `node_models`
entry, so the model name still has to be one that provider's current
catalogue actually has. Model catalogues drift — verified live while
building this: `antigravity_cli` rejected `gemini-2.5-flash` outright
("model gemini-2.5-flash is not recognized... Available models: Gemini
3.8 Flash / 3.7 Flash / 3.6 Flash / ..."; the working id was
`gemini-3.6-flash-low`, from `agy models`). Check your provider's own
model-list command before setting a cheap-tier override, rather than
copying a model name from elsewhere.

## A step on another provider

`node_models` changes the model inside the one provider you chose. To send a few steps to a different provider (a
different company's model, its own address and key), name them under `provider.node_providers`, with the same step
names as `node_models`:

```yaml
provider:
  name: ollama
  model: gemma4:31b                    # every step not named below
  base_url: https://ollama.com/v1
  api_key_env: OLLAMA_API_KEY
  node_providers:
    implement:                         # the step that writes the simulation
      name: openai                     # Moonshot speaks the OpenAI protocol
      model: kimi-k3
      base_url: https://api.moonshot.ai/v1
      api_key_env: MOONSHOT_API_KEY
      fixed_temperature: 1             # kimi-k3 accepts only temperature 1
    oracle_review: { name: openai, model: kimi-k3, base_url: https://api.moonshot.ai/v1, api_key_env: MOONSHOT_API_KEY, fixed_temperature: 1 }
```

**With a small model, let a stronger one read and write.** Measured on one study, one blind grade out of 100 each: the
small model did every step and a stronger one only read its plan and code, 76; the same results written up by the
stronger model, 85; the stronger model for every step, 89. A small model that checks its own plan does not find its
own faults. So name at least the reading steps (`design_review`, `oracle_review`, `code_review`), `claim_check` and
`write` for the stronger model.

An entry needs `name` and `model`; it may also set `base_url`, `api_key_env`, `fixed_temperature`, `extra_body`,
`reasoning_effort` and `fallback` (providers to try when this one fails), each meaning what it means for `provider`.
Only the entry's own values go to its provider: the main provider's temperature, request fields and reasoning level
are never sent to it, and its key and address are never sent to the main provider. Timeouts, retries, per-step output
limits, `.fi/model_calls.jsonl`, the reasoning kept in `.fi/thinking.jsonl` and the cost log work as for every other
step, and name the provider and model that really answered.

Keys follow `node_models`: an exact step name first, then the part before the first dot, so `oracle_review` also
covers `oracle_review.recompute`. The steps that write or repair the simulation are `implement`, `implement_outline`,
`implement_seed`, `implement_protocol`, `implement_oracle`, `implement_figures`, `execute_reflect` and `improve`; each
is its own key (`implement` does not cover `implement_oracle`). A step named in both `node_models` and
`node_providers` uses `node_providers`; run.log says so once. A step in `provider.node_ensemble` keeps asking its
models on the main provider.

At the start of a run, run.log says one line per step: `[provider] the step `implement` uses kimi-k3 on openai (...)`.
Before anything is spent, a key that is not set for a step's provider stops the launch with the variable's name, and
the provider's free model list is asked whether its server answers and has the model. A review on another provider
counts as a different model for the known-answer check review (`oracle_review`): the same model name on two
providers still counts as one model. The key is read from the environment only; no key goes in the config.

## Long answers are streamed

A reasoning model can think for many minutes before its first word, and a plain request that long with no bytes
times out. So every direct HTTP provider's chat calls (`openai`, `codex`, `gemini`, `ollama`, `vllm`, and a step on
its own provider under `node_providers`) are streamed: the answer and the model's reasoning arrive as they are made.
The step's HTTP timeout (`provider.http_timeout_s`, or `provider.node_http_timeout_s.<step>`) limits the **silence**
between two pieces, and a piece of the model's reasoning counts as a piece; a keep-alive comment does not. The whole
call is also bounded, at four times that timeout. A server that does not take streaming (it answers with the whole
reply, or refuses the request) keeps working: FI sends that request whole and does not ask it to stream again. The
proxy providers are not streamed. When a step times out on every try, quest_failed.md names the provider and model that
served that step and the setting to change for it. `run.log` gets one line for each streamed call on when its first
output, its thinking and its answer began and how long it took.

## When the provider's server is down or busy

A provider sometimes answers with a server error for a few minutes (an HTTP
5xx such as 502, 503 or 504, or 520–529 from the Cloudflare front many
providers sit behind) or asks FI to slow down (HTTP 429). For every
provider except the CLI ones and the VS Code extension (so `openai`, `codex`,
`gemini`, `ollama`, `vllm`, any OpenAI-compatible `base_url` such as
Moonshot/Kimi, and the local proxies `claude_code` and `github_copilot_*`),
FI then tries the call up to six times, waiting about 10, 20, 40, 60 and 90
seconds in between (each wait varied a little, so parallel quests do not all
come back at once): three to four and a half minutes of waiting before the
step fails. When the provider says how long to wait (its `Retry-After`
answer, if it is two minutes or less), FI waits that long instead after a
429, and at least that long after a server error; one call never waits more
than five minutes in all. Each wait leaves one line in the quest's `run.log`,
for example:

```
[execute_reflect] the model call failed (kimi over HTTP, model kimi-k3), attempt 2 of 6: the provider's server is down or busy (HTTP 521): ...; trying again in 21s
```

A dropped connection or a read timeout on its own keeps the shorter budget
(four attempts, at most 20 seconds apart); so does a request that took longer
than the Cloudflare front allows (HTTP 524), since the same request is as
slow next time. A request the provider rejects (HTTP 400–499 other than 429)
and a 429 that says the account's quota, credit or monthly allowance is used
up are not tried again: waiting cannot fix them, so the step fails at once
with the provider's message. To keep a quest going through a longer outage,
name a second provider in `provider.fallback`: while that provider is
working, FI does not wait out the outage but moves on to it after the four
quick attempts.

These waits are built in; no setting changes them. The CLI providers and the
VS Code extension keep their own retries: a CLI makes four attempts (30–90
seconds apart when it reports that its model's server has no capacity), and
the VS Code connection six, at most a minute apart. The same
applies whichever interface started the quest: the command line, the web page
or VS Code with a YAML that names one of these providers.

## Retry model escalation (opt-in)

By default a retried call uses the same model as the first attempt. FI
never switches models on its own: which models a quest pays for is your
choice, and a model name is only valid for its own provider.

The `claude` CLI can switch on its own, though: when the model you named
declines a request, the CLI hands the request to another model, which can
cost far more (a call of a Haiku quest was answered by a Fable model at
about twelve times Haiku's price), and with a fallback model set up for the
CLI it also switches when the model is unavailable. FI reads which model wrote each answer from the CLI's own output
and records it truthfully in `.fi/model_calls.jsonl`. Whenever the CLI
switched, FI says so in `.fi/run.log` (every time, not only the first). After
a refusal it asks the model you named once more with the CLI's switching
turned off. If it answers, its answer is used; the other model's answer was
still paid for and is recorded as such. If it declines again, or the switch
was for another reason, the other model's answer is used and run.log says
that the call cost that model's price. A reply that is only a refusal is never
used as an answer: the quest stops so you can pick another model for the step.

A smaller model can stall on a long code-generation prompt (the `implement`
and `write` nodes): it spends the whole time budget in extended thinking and
never writes an answer, and retrying the same prompt on a stronger model
gets past it. To get that behaviour, name the stronger model for the nodes
you want it on:

```yaml
provider:
  name: <your CLI provider>
  model: <your primary model>
  node_model_fallbacks:
    implement: <your stronger model>
    write: <your stronger model>
```

Attempt 1 always uses your primary model (or that node's `node_models`
entry); attempt 2 and later use the fallback for that node. It applies to
the CLI providers (`claude_cli`, `codex_cli`, `copilot_cli`, `gemini_cli`,
`antigravity_cli`); the string is passed straight to that provider's CLI, so
it has to be a model that provider accepts. Providers named in
`provider.fallback` do not inherit the map, for the same reason.

## Reasoning effort

`provider.reasoning_effort` sets how hard the model reasons before it
answers. Leave it unset (the default) and FI sends nothing, so each
provider keeps its own default: `claude_cli` uses its own setting,
`antigravity_cli` uses the level in the name of the model you chose for agy
(e.g. `Gemini 3.1 Pro (High)`; see [Answer-only CLI calls](#answer-only-cli-calls)), `codex_cli` uses codex's built-in default (FI's calls do
not read `~/.codex/config.toml`, so a `model_reasoning_effort` there does
not apply; see [Answer-only CLI calls](#answer-only-cli-calls)), and a local
Ollama model does not think at all. Set it in the YAML.

```yaml
provider:
  name: ollama
  model: gemma4:31b-cloud
  reasoning_effort: high        # minimal | low | medium | high | xhigh | max
```

| `provider.name` | How the level is sent | Levels applied |
|---|---|---|
| `openai`, `codex`, `gemini`, `vllm` | `reasoning_effort` in the chat-completions body | all six, as-is; the model decides which it supports |
| `ollama` | `reasoning_effort` in the chat-completions body | `low`, `medium`, `high` — Ollama answers any other level with a 400 |
| `claude_cli` | `claude --effort <level>` | `low`, `medium`, `high`, `xhigh`, `max` |
| `codex_cli` | `codex exec -c model_reasoning_effort="<level>"` | all six; the model decides which it supports |
| `antigravity_cli` | `agy --effort <level>` | `low`, `medium`, `high` |
| `copilot_cli`, `gemini_cli`, `vscode_extension`, `claude_code`, `github_copilot_cli`, `github_copilot_vscode` | not sent — no setting FI can pass | none |

When a level cannot be applied — the provider has no such setting, or does
not accept that level — FI leaves it out and the quest log says so once,
for example `reasoning_effort=max is not applied on ollama: its server
accepts low, medium, high ...`. The call then runs at the provider's
default instead of failing. A value outside the six levels is rejected when
the config loads. Fallback providers (`provider.fallback`) inherit the level
and follow the same rules.

Measured on `gemma4:31b-cloud` through a local Ollama 0.17.7, one short
arithmetic question sent through FI's client: unset gave 6 completion
tokens and no reasoning text; `high` gave 229 completion tokens and 453
characters of reasoning text, with the same answer. The token log
(`.fi/cost.jsonl`) records those completion tokens, so a higher level costs
more tokens per call.

## Cost expectations

Measured premium-request burn per quest (each is one LLM call against
your subscription budget), counted from the token logs (`.fi/cost.jsonl`)
of 17 complete runs of one SIR simulation quest on gemma4 through Ollama,
with `knowledge.source_routing: manual` and slides and a poster:

| Quest shape | Requests |
|---|---|
| Engine settings of the measured runs (single reviewer, `cross_check_per_finding_k: 3`) | 21–26 |
| Slides, poster, talk script | +1 each |
| Design through review running a second time | 27–33 in four runs of the same quest on older engine versions, not counting slides and poster |
| `knowledge.source_routing: auto` (the default) | +1 per cross-check lookup |
| Reviewer panel of N personas | N + 1 per review round (the personas plus a moderator) instead of 1 |

The spread within 21–26 comes from the model: 0–3 experiment repair
calls, one cross-check call per key finding that found related literature,
and a second write → claim check → review pass when the review asked for
a rewrite. With Copilot Pro (~300 premium requests/month) that is about
10–13 quests of this size a month. Enterprise plans have higher ceilings.

## API-key environment variables

| Provider | Env var | Notes |
|---|---|---|
| `openai`, `codex` | `OPENAI_API_KEY` | Standard |
| `gemini` | `GEMINI_API_KEY` | Google AI Studio key |
| `ollama` | none | local |
| `vllm` | none | local |
| CLI providers (`claude_cli`, `codex_cli`, `gemini_cli`) | none — OAuth via the CLI's own login (for `claude_cli`, an `ANTHROPIC_API_KEY` in the environment makes it bill that API account instead; see above) | reused from the CLI's keychain |
| `vscode_extension` | none — uses VSCode's auth | reused from VSCode's Copilot Chat sign-in |

## Provider warnings at engine init

One warning fires automatically:

- **`github_copilot_cli`** and **`github_copilot_vscode`** — third-party
  reverse-engineered proxy (`copilot-api`). GitHub explicitly warns
  about abuse-detection systems triggering on automated Copilot
  scraping. Use `vscode_extension` (sanctioned) instead.

Both warnings can be silenced with `FI_SUPPRESS_PROXY_WARN=1` if you
genuinely understand the tradeoffs.
