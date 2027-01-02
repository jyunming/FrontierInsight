# Installing Frontier Insight

Three install paths depending on your environment:

1. **Standard** — you have admin (or any) install rights. Use this.
2. **No admin** — corporate laptop without admin. All components install
   per-user with no admin rights.
3. **Fully locked-down** — IT blocks per-user installs of LaTeX. Use the
   built-in tectonic fallback.

All three end at the same place: `pip install` complete, optional system
tools available, and `fi demo` as the first command.

## System requirements

| Component | Requirement | Notes |
|---|---|---|
| Python | 3.11+ | Type hints + LangGraph need it. |
| pip | recent | `python -m pip --version` |
| Git | optional | Needed to clone the repo, or to install straight from GitHub (below). |

Operating systems supported: Windows 10+, macOS 12+ (Intel and Apple
Silicon), Linux (modern distros with glibc). All paths use
`pathlib.Path` and switch on `sys.platform` where needed.

## Path 1 — Standard install

```bash
pip install git+https://github.com/jyunming/FrontierInsight
```

(Frontier Insight is not on PyPI yet; once it is, this becomes `pip install frontier-insight`.) The `fi` command is
now on your PATH. The first step, in any folder:

```bash
fi demo
```

It writes a small example quest, `fi-demo.yaml`, into that folder (never over a file that is there), checks at no
cost that your model can be used (a key the service accepts, a CLI signed in, a local model downloaded: what can be checked without paying for a call), and asks before it runs the
quest for real. If something stops it, it says what and how to fix it. `fi --doctor` shows, in a few seconds, what
else this machine has (LaTeX, a browser for PDFs, Marp, the model providers).

For richer output formats install the optional system tools listed
under [System tools](#system-tools) below.

## Path 2 — No-admin install (Windows User-PATH)

Everything installs into `%LOCALAPPDATA%` and your user PATH. No admin
prompts.

```powershell
# Python (if not already): use the "user installer" from python.org.
# After install, "py -3.11" or "python" works.

# Frontier Insight itself:
pip install --user git+https://github.com/jyunming/FrontierInsight

# Optional system tools (per-user installs). Note that pandoc already
# came along with the pip install above -- a system copy is simply
# preferred over the bundled one when both are present.
winget install JohnMacFarlane.Pandoc     # optional; pip already bundles one
winget install MiKTeX.MiKTeX             # for LaTeX engine (used by pandoc)
npm install -g @marp-team/marp-cli       # for slides.html / slides.pdf
                                         # (slides.pptx needs nothing)
winget install TheDocumentFoundation.LibreOffice  # lets the visual check see slides.pptx

# One-time MiKTeX config: silence missing-package prompts so quests
# don't pop GUI dialogs. Substitute the actual path if different.
& "$env:LOCALAPPDATA\Programs\MiKTeX\miktex\bin\x64\initexmf.exe" `
  --set-config-value=[MPM]AutoInstall=1
```

After install, every quest's PDF compile step will auto-download
missing CTAN packages silently (~30 s on the first quest, instant
thereafter).

## Path 3 — Locked-down environment (tectonic fallback)

When IT blocks per-user MiKTeX installs or when corporate antivirus
quarantines `pdflatex.exe` on first run, use **tectonic** instead.
Tectonic is a single Rust binary (~70 MB) that needs no install step
and self-bootstraps CTAN packages.

```bash
pip install --user git+https://github.com/jyunming/FrontierInsight
fi --install-tectonic       # downloads tectonic into ./tools/, verifies SHA-256
```

After `--install-tectonic` finishes, Frontier Insight automatically
detects the tectonic binary at `<repo>/tools/tectonic` (or
`tools/tectonic.exe` on Windows) and uses it as the LaTeX engine
whenever `pdflatex` isn't on PATH. The very first quest takes ~30 s
extra while tectonic downloads required CTAN packages into
`%LOCALAPPDATA%/TectonicProject/Tectonic/` (or
`~/.cache/TectonicProject/Tectonic/` on POSIX). Subsequent quests
reuse the cache and complete in seconds.

### Prerequisites for `--install-tectonic`

- HTTPS access to `github.com` (release archive download)
- HTTPS access to `ctan.org` (first-run package fetch)
- ~150 MB free disk in the user profile (binary + first-fetch cache)

If your corporate proxy needs explicit configuration:

```powershell
$env:https_proxy = "http://proxy.company.com:8080"
fi --install-tectonic
```

`urllib` honors these standard env vars.

### Airgapped / strict-proxy / no GitHub access

When the target host can't reach `github.com` at all (fully airgapped
lab, deny-by-default proxy, security policy blocks the
`tectonic-typesetting/tectonic` release page), download the binary
elsewhere and hand-carry it over with `--install-tectonic-from`:

```bash
# On a host with internet, fetch the right asset for your target's
# OS+arch from https://github.com/tectonic-typesetting/tectonic/releases
# (e.g. tectonic-0.16.9-x86_64-unknown-linux-musl.tar.gz for Linux).
# Copy the archive to the target host (USB, scp, S3, internal mirror).

# On the airgapped target, pointed at the archive OR the extracted
# binary OR the directory the archive lives in:
fi --install-tectonic-from ~/downloads/tectonic-0.16.9-x86_64-unknown-linux-musl.tar.gz
fi --install-tectonic-from ~/downloads/tectonic         # already-extracted
fi --install-tectonic-from ~/downloads/                 # scans the dir
```

The same atomic-replace flow drops the binary into `tools/`, with no
network call. Sanity-checks the executable header (ELF / Mach-O / PE)
so a wrong-arch tarball can't silently land.

> First-compile CTAN fetch still happens on the airgapped target.
> Either pre-warm it on a connected host (run one PDF compile so
> `~/.cache/TectonicProject/Tectonic/` populates, then rsync that dir
> across) or pre-stage a local CTAN mirror and set
> `TECTONIC_BUNDLE` to point at it.

## System tools (optional)

Each tool is OPTIONAL — Frontier Insight degrades gracefully without
it (you'll get `paper.md` instead of `paper.pdf`, `slides.md` instead
of `slides.html`, etc.). `slides.pptx` is the exception: it is rendered
in-process and needs no system tool at all. Run `fi --doctor` to see
what is present on this machine:

| Tool | Used for | Install |
|---|---|---|
| pandoc | `paper.pdf` (markdown → LaTeX) | **Already installed** — ships as a wheel with Frontier Insight. A system copy (`winget install JohnMacFarlane.Pandoc` / `brew install pandoc` / `apt install pandoc`) takes precedence when present. |
| pdflatex (MiKTeX or TeX Live) | `paper.pdf`, `poster.pdf` | `winget install MiKTeX.MiKTeX` / `brew install --cask mactex` |
| xelatex + a CJK font | `paper.pdf` with Chinese, Japanese or Korean text | XeLaTeX ships with MiKTeX and TeX Live; Windows has CJK fonts built in; Linux: `sudo apt install fonts-noto-cjk` |
| tectonic | LaTeX engine fallback (no-admin) | `fi --install-tectonic` |
| Marp CLI | `slides.html`, `slides.pdf` — **not** needed for `slides.pptx` | `npm install -g @marp-team/marp-cli`, or `fi --install-marp` for a standalone binary on hosts without npm |
| LibreOffice | The visual check of `slides.pptx`: it exports the deck to PDF so the pages can be screenshotted. Without it the pptx is not checked; making the pptx never needs it | `winget install TheDocumentFoundation.LibreOffice` / `brew install --cask libreoffice` / `apt install libreoffice-impress` |
| Blender 5 or newer | A picture of the thing studied at the start of the paper (only with `output.system_schematic: true`; also needs the `claude` command-line tool, as [a model you chose for the study](USAGE.md#outputsystem_schematic-a-picture-of-the-thing-studied)) | `winget install BlenderFoundation.Blender` / `brew install --cask blender` / [blender.org](https://www.blender.org/download/) |
| Node.js | The VSCode extension build | `winget install OpenJS.NodeJS` / nvm |
| Docker Desktop | `execution.sandbox: docker` | docker.com/products/docker-desktop |
| Axon | Knowledge layer (literature search + cross-quest memory) | `pip install axon-rag` |

## Web search (Brave Search API — optional)

FI runs a general web search alongside the academic sources so non-academic
topics (company financials, markets, current events) retrieve real pages
instead of irrelevant papers. It works **with no setup** using the keyless
DuckDuckGo backend, but for materially better relevance + rate limits, add a
[Brave Search API key](https://brave.com/search/api/) (free tier ~2,000
queries/month). This is the same `BRAVE_API_KEY` Axon uses, so one key serves
both.

**Full-page fetch on protected sites (optional).** Many authoritative sources
(IEA, S&P, …) sit behind Cloudflare and return `403` to a plain request, so FI
only sees the search snippet. Install Playwright to let FI render those pages
in a headless browser and recover the full article (controlled by
`knowledge.headless_fetch`, on by default — a no-op until Playwright is
installed):

```bash
pip install playwright
playwright install chromium   # one-time ~110 MB browser download
```

It recovers most blocked pages; the very strictest managed-challenge sites
(e.g. iea.org itself) still block headless browsers — for those, FI falls
back to the snippet, and the site's PDF / open-data version (which FI does
extract) is the reliable path.

**Renders take turns.** However many pages need a browser, FI renders one at
a time. Each render starts its own browser driver process and talks to it
over a pipe, and several of those running at once can break that pipe — a
failure that ends the FI process outright rather than raising, which costs
the whole quest rather than the one page. So a quest with several blocked
pages spends longer in its literature step than it otherwise would, and that
is the intended trade. Only the render waits its turn: the ordinary page
fetches, the open-access lookups and the PDF downloads in the same batch
still run in parallel, and a render that cannot get its turn before the
full-text budget (`knowledge.full_text_fetch_total_s`) runs out keeps the
search snippet and says so in the source failure report.

```bash
# macOS / Linux
export BRAVE_API_KEY=BSA...your-key...

# Windows (PowerShell)
$env:BRAVE_API_KEY = "BSA...your-key..."
```

Or drop it in a **`.env`** file at the repo root (FI loads `.env` at
startup; real environment variables still win over it, and `.env` is
git-ignored). FI reads the `.env` in the folder it runs in and then the one
in its own folder, so a key kept next to `launch.py` also reaches a quest the
VS Code extension runs in another workspace folder. Everything in FI's own
`.env` therefore applies to every quest, wherever it runs; when both files set
the same key, the one in the folder it runs in wins, and a blank line
(`KEY=`) sets nothing:

```env
BRAVE_API_KEY=BSA...your-key...
```

Or set it per-quest in YAML (`knowledge.brave_api_key: BSA...`). Disable web
search entirely with `knowledge.web_search: false`; force a backend with
`knowledge.web_search_backend: brave | duckduckgo` (default `auto` = Brave
when a key is present, else DuckDuckGo).

## Scholarly API keys (OpenAlex, Semantic Scholar — optional, recommended)

**OpenAlex** is FI's main academic index, and arXiv is searched through it
too: arXiv's own query API is throttled for everyone, so FI asks OpenAlex for
the arXiv papers instead and fetches full text from arxiv.org. Since February
2026 OpenAlex gives its full free daily budget only to requests with a key;
without one a machine gets about a tenth of it — roughly 100 searches a day,
and a quest uses dozens. A free key is at [openalex.org](https://openalex.org/).

**Semantic Scholar**'s keyless pool is shared by everyone and answers HTTP 429
most of the time; a free key (request one at
[semanticscholar.org/product/api](https://www.semanticscholar.org/product/api))
gets a dedicated lane.

```bash
export OPENALEX_API_KEY=...your-key...
export SEMANTIC_SCHOLAR_API_KEY=...your-key...
```

Or in `.env` at the repo root, or per quest in YAML
(`knowledge.openalex_api_key`, `knowledge.semantic_scholar_api_key`). An
environment variable wins over YAML. Prefer the environment or `.env`: a key
written into a quest YAML is copied into that quest's `config.yaml`. Both
keys travel in request headers, never in a URL, so they stay out of the
request lines a quest logs; a rate-limited source shows up in the quest's
source failure report (`.fi/source_failures.json`). A search refused with
HTTP 429 is asked again twice, a few seconds apart, before it counts as
failed (not when the source says to wait longer than ten seconds or that its
allowance is used up, as OpenAlex does once its daily budget is spent). After
the literature step, `run.log` says why sources came back without their full
text: how many are not marked free to read, how many are free but gave no
download link, how many free ones FI did not get, which requests failed and
where, and, when OpenAlex was searched, whether `OPENALEX_API_KEY` is unset.

**CORE, OpenAIRE and DOAJ** — the open-access sources FI uses for humanities
and social-science topics — need no key. A free CORE key
([core.ac.uk/services/api](https://core.ac.uk/services/api)) raises CORE's
rate limit: `export CORE_API_KEY=...your-key...`.

**arXiv itself** needs no key. FI queues every request it makes to arxiv.org
(one at a time, 3 s apart, backing off 1 / 2 / 4 minutes on a rate limit) and
caches successful responses for 24 hours under `~/.frontier-insight/cache`.
Set `FI_CACHE_DIR` to put the cache elsewhere (it also holds the queue's lock
file, so point every FI process on a machine at the same directory) or
`FI_ARXIV_CACHE=0` to turn the cache off.

## Air-gapped / no-network machines

The knowledge layer loads two models from Hugging Face on first use —
an embedding model (`sentence-transformers/all-MiniLM-L6-v2`, ~92 MB)
and a reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`, ~92 MB). On a
machine with no internet that download fails and aborts the quest at
startup. To run fully offline, ship the models once from a connected
machine:

1. **On a machine with network**, export the models into a portable
   Hugging Face cache directory:
   ```bash
   python launch.py --export-models ./fi-models
   ```
   This produces `./fi-models/hub/models--.../` (~184 MB).

2. **Copy** `fi-models/` to the offline machine (USB, share, etc.).

3. **On the offline machine**, point the knowledge layer at it and turn
   on offline mode — either per-quest in YAML:
   ```yaml
   knowledge:
     models_dir: /path/to/fi-models
     offline: true
   ```
   …or machine-wide via environment variables (recommended, because the
   Axon sidecar is launched once at startup before any quest YAML is
   read):
   ```bash
   # Windows (PowerShell)
   $env:FI_MODELS_DIR = "C:\path\to\fi-models"; $env:FI_OFFLINE = "1"
   # macOS / Linux
   export FI_MODELS_DIR=/path/to/fi-models FI_OFFLINE=1
   ```

`offline` sets `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE`; `models_dir`
points `HF_HOME` at the local cache. Both the in-process knowledge layer
and the Axon sidecar honour them, so no model load ever touches the
network. The env-var form applies across the CLI, web UI, and VSCode
extension identically. Skill-relevance ranking (the domain-tag matching
that keeps a growing skill library from becoming every quest's candidate
list) loads the same embedding model through a separate call path and
honours `FI_OFFLINE` the same way — it loads from the local cache rather
than skipping the model, so domain-tagged skills keep working on topic
relevance offline too, falling back to lexical-only matching only if the
model genuinely isn't cached.

**What this does *not* cover:**

- **A quest's generated experiment code.** The `execute` node installs
  whatever packages the LLM's code declares (`pip install`, into a fresh,
  fully isolated per-quest venv — it does not inherit this interpreter's
  site-packages, so even an already-installed package is fetched again)
  with no offline/mirror support today. A simulation-based quest on a
  genuinely air-gapped box will fail this step. Two ways around it:
  - Use `--analyze <data-dir>` / `engine.no_simulation: true` for
    analysis of data you already have — that path never generates or
    runs code, so it never calls `pip install`.
  - Set `engine.web_derived_plots: false` if using the no-simulation path
    and you'd rather skip figures than risk the smaller `pip install` the
    `web_plots` node does on its own (it degrades to a figure-less paper
    on failure rather than aborting the quest either way).
- **A local LLM provider genuinely needs no network once its model is
  pulled.** Verified directly: a local Ollama model, once `ollama pull`ed,
  makes zero outbound connections during inference (checked with
  `Get-NetTCPConnection` across a full load-and-generate call — every
  connection stays on `127.0.0.1`). `provider: ollama` pointed at a local
  (not `-cloud`-suffixed) model tag is the one provider path that's
  network-free end to end.

## VSCode extension

The companion VSCode chat extension is published separately. Once
installed in VSCode, typing `@fi` in Copilot Chat gives you the
status streaming, and `/start` / `/resume` / `/summarize` /
`/fleet` chat commands.

```bash
# From the cloned repo, build the .vsix:
cd vscode-frontier-insight
npm install
npm run package      # produces vscode-frontier-insight.vsix

# Install (still inside vscode-frontier-insight/):
code --install-extension vscode-frontier-insight.vsix
```

Reload your VSCode window and `@fi` will appear in the Copilot Chat
participant picker.

## Verifying the install

```bash
fi --help        # console script
fi --doctor      # what this machine has, in a few seconds, no network
fi demo          # writes fi-demo.yaml here, checks your model at no cost, asks before running it
# A run's output lands at outputs/<quest_id>/paper/paper.md
```

If `fi` isn't on PATH after `pip install --user`, your user-scripts
directory isn't on PATH. On Windows that's typically
`%APPDATA%\Python\Python311\Scripts`; on POSIX `~/.local/bin`. Add
it to PATH and re-open your shell.

## Troubleshooting

**A `pip install` did not change anything for FI** — the `pip` on your PATH may belong to a different Python than the one running FI. The first lines of every quest's `run.log` say which one ran: `[env] python=<path>`. Install into exactly that one: `<that path> -m pip install -e .`. In the VSCode extension it is `frontierInsight.pythonPath` (default `python` on PATH).

**Reading a quest's `state.sqlite` on a machine nothing can be copied off** — `python launch.py --dump-state <quest dir>` prints every state key with a preview and the path the quest took, node by node. Read-only, no config needed.

**"`pandoc` not on PATH"** — this should no longer happen: pandoc ships as a wheel with Frontier Insight and is found inside site-packages even when it is not on PATH. If you still see it, the install is incomplete — `pip install --force-reinstall pypandoc_binary`, then `fi --doctor` to confirm. The `.md` is produced either way.

**"`pdflatex not found`"** during pandoc PDF compile — install MiKTeX or run `fi --install-tectonic`.

**MiKTeX pops a GUI prompt every quest** — set `AutoInstall=1` in MiKTeX config (see [Path 2](#path-2--no-admin-install-windows-user-path) above).

**Corporate antivirus quarantines `tectonic.exe`** — ask IT to whitelist the file. The binary is signed by the maintainers; this is usually a one-time approval.

**`fi --install-tectonic` fails with a SHA-256 mismatch** — the release was retagged, or you hit a network MITM. Confirm by retrying. If it persists, file an issue.

**The VSCode extension doesn't show in Copilot Chat** — VSCode caches participants. Run `Developer: Reload Window` from the Command Palette.

## Optional tools, in one place

- *Optional:* a LaTeX engine (MiKTeX / TeX Live, or the no-admin `--install-tectonic`) for typeset PDFs; **with no LaTeX**, any Chromium browser (Edge/Chrome) is enough — FI renders a Computer-Modern-styled PDF that matches the LaTeX look. `--install-marp` adds `slides.html` / `slides.pdf` without npm. LibreOffice lets the visual check screenshot `slides.pptx` too. Run `--doctor` to see what this machine has. To see what a quest held on a machine where files cannot be copied off it, `--dump-state <quest dir>` prints `.fi/state.sqlite` as text (every state key with a preview, and the path the quest took node by node).
