/**
 * PersistentBridge — extension-session-long FI bridge over a
 * per-user OS-managed IPC channel.
 *
 * Distinct from :class:`Bridge` (the per-chat-command class), which
 * is created and torn down inside one ``@fi /start`` invocation and
 * speaks newline-JSON over a TCP socket on ``127.0.0.1:<random>``.
 * The PersistentBridge is started when the extension activates and
 * stays up for the whole VSCode session, so a long-running
 * ``python launch.py --serve`` (or any ``--tool`` subprocess) can
 * connect to it on demand without the user wiring a port.
 *
 * Address resolution is centralised in
 * :func:`./bridge-path.persistentBridgePath`:
 *   POSIX → ``$XDG_RUNTIME_DIR/fi-bridge.sock`` (per-user)
 *   Windows → ``\\\\.\\pipe\\fi-bridge-{USERNAME}`` (per-user)
 *
 * Scope is deliberately narrow: it handles ``lm_request`` only.
 * The dashboard has its own log stream and progress
 * UI, so a review request from a --serve quest never flows
 * through this bridge.
 */
import * as vscode from "vscode";
import * as fs from "fs";
import * as net from "net";
import { persistentBridgePath } from "./bridge-path";
import {
    BRIDGE_PROTOCOL, BridgeMessage, ChatMessageApi, ThinkingCollector, ThinkingRequests, lmDoneMessage, partKind, servedModel, stallMessage,
    thinkingText, toChatMessages,
} from "./lm-messages";

interface LmRequest {
    type: "lm_request";
    id: number;
    node: string;
    messages: BridgeMessage[];
    model_hint: string;
    temperature: number;
    /** Ask the model for its reasoning (Copilot's `_enableThinking`); absent (an older FI) counts as yes. */
    ask_thinking?: boolean;
}

// Inactivity budget for streaming chunks from ``model.sendRequest``.
// Mirrors ``bridge.ts`` (the per-chat-command transport) so both bridges
// behave identically when Copilot's HTTP/2 stream silently stalls
// mid-response. The phrasing ``bridge stalled`` is load-bearing —
// Python's ``_TRANSIENT_BRIDGE_MARKERS`` (core/provider.py) matches on
// it so tenacity retries the request instead of crashing a long quest.
const INACTIVITY_MS = 180_000;

export class PersistentBridge {
    // Which models refused the request for their reasoning, so they are not asked again while the bridge runs.
    private readonly thinkingRequests = new ThinkingRequests();
    private server: net.Server | null = null;
    private clients = new Set<net.Socket>();
    private buffers = new WeakMap<net.Socket, string>();
    private path: string;
    private outputChannel: vscode.OutputChannel;
    // True iff THIS instance successfully bound the socket. ``close()``
    // only unlinks when this is true so a window whose ``listen()``
    // refused (because another window already owned the path) won't
    // delete the live owner's socket on deactivation.
    private ownsSocket = false;

    constructor(outputChannel: vscode.OutputChannel) {
        this.path = persistentBridgePath();
        this.outputChannel = outputChannel;
    }

    /**
     * Start listening. Returns the address the Python side should
     * connect to (caller writes it to a debug log or env var the
     * spawned subprocess inherits). On POSIX this is the socket
     * path; on Windows it's the pipe name.
     *
     * If a stale socket from a crashed previous session exists, we
     * unlink it first. Windows named pipes self-clean on process
     * exit so the unlink dance is POSIX-only.
     */
    async listen(): Promise<string> {
        try {
            return await this.bindAt(persistentBridgePath());
        } catch (err) {
            // Another VS Code window (a second study folder open at the same
            // time) already holds the per-user address. This window takes one
            // of its own, so the `/update` and `/generate` it starts use this
            // window's models and keep working when the other window closes.
            const own = persistentBridgePath(String(process.pid));
            this.outputChannel.appendLine(
                `[fi] the shared bridge address is taken (${err instanceof Error ? err.message : String(err)}); ` +
                `this window uses its own: ${own}`,
            );
            return await this.bindAt(own);
        }
    }

    /** The address this window's bridge is listening on, or undefined when it is not listening. */
    get boundPath(): string | undefined {
        return this.ownsSocket ? this.path : undefined;
    }

    private async bindAt(address: string): Promise<string> {
        this.path = address;
        if (process.platform !== "win32") {
            // POSIX: clear stale socket from a previous crash, but
            // ONLY if it's stale. ``stat.isSocket()`` returns true for
            // ANY AF_UNIX file — including an active listener owned by
            // another VSCode window. Blindly unlinking would silently
            // steal the per-user bridge path: the second window's
            // ``listen()`` deletes the first window's socket, binds in
            // its place, and any new ``--serve`` / ``--tools`` Python
            // subprocess (which resolves the same per-user path) would
            // connect to the wrong window's Copilot session — silent
            // cross-window LLM routing.
            //
            // Probe order:
            //   1. ``connect()`` probe. Live → refuse to bind, throw.
            //      EACCES/EPERM/ENOTSOCK → something foreign at the
            //      path (regular file, dir, other-user socket); refuse
            //      to touch it. ENOENT/ECONNREFUSED → stale or absent.
            //   2. If reached, ``lstat`` to confirm the path is
            //      actually a socket before unlink. A regular file at
            //      the per-user path (created accidentally or
            //      maliciously) must NOT be deleted.
            const liveness = await this.probeSocket(this.path);
            if (liveness === "live") {
                // Never taken over: ``listen()`` binds this window an address of its own instead.
                throw new Error(`another VS Code window is listening at ${this.path}`);
            }
            if (liveness === "foreign") {
                const msg =
                    `Refusing to bind FI bridge socket: path ${this.path} exists but is not a usable socket ` +
                    `(permission denied or not a socket file). Inspect and remove it manually if you trust it.`;
                this.outputChannel.appendLine(`[fi] ${msg}`);
                throw new Error(msg);
            }
            // ``stale`` — probe says no live listener AND no
            // permission/non-socket signal. Confirm via lstat before
            // unlinking; only delete genuine sockets.
            try {
                const st = fs.lstatSync(this.path);
                if (st.isSocket()) {
                    fs.unlinkSync(this.path);
                }
                // Non-socket here is unexpected after probeSocket said
                // "stale" — most plausibly a TOCTOU (something replaced
                // the path between probe and lstat). Leave it alone;
                // the subsequent ``server.listen()`` will fail with
                // EADDRINUSE and the user sees a clear error.
            } catch (e) {
                const code = (e as NodeJS.ErrnoException).code;
                if (code !== "ENOENT") {
                    this.outputChannel.appendLine(
                        `[fi] lstat ${this.path} failed (${code}); leaving any existing file in place`,
                    );
                }
            }
        }
        return new Promise((resolve, reject) => {
            const server = net.createServer((socket) => this.onClient(socket));
            this.server = server;
            server.on("error", (e) => {
                // Windows: a pipe another window holds fails here (EADDRINUSE).
                if (!this.ownsSocket && this.server === server) this.server = null;
                reject(e);
            });
            server.listen(this.path, () => {
                this.ownsSocket = true;
                this.outputChannel.appendLine(
                    `[fi] persistent bridge listening at ${this.path} (bridge protocol ${BRIDGE_PROTOCOL})`,
                );
                resolve(this.path);
            });
        });
    }

    /**
     * Probe what's at ``socketPath`` by attempting an IPC connect.
     * Returns one of three states the caller uses to decide whether
     * to bind, refuse, or clean up:
     *
     *   - ``"live"``    — connect succeeded; a listener is active and
     *                     this instance must NOT touch the path.
     *   - ``"foreign"`` — connect failed with EACCES / EPERM / ENOTSOCK
     *                     (something exists but we can't reach it or
     *                     it's not a socket); refuse to unlink.
     *   - ``"stale"``   — connect failed with ENOENT / ECONNREFUSED /
     *                     ECONNRESET / EADDRNOTAVAIL or no recognised
     *                     error code; path is either absent or a
     *                     crash-leftover socket safe to clean up.
     */
    private probeSocket(socketPath: string): Promise<"live" | "foreign" | "stale"> {
        return new Promise((resolve) => {
            const probe = net.createConnection(socketPath);
            const done = (result: "live" | "foreign" | "stale") => {
                probe.removeAllListeners();
                if (!probe.destroyed) probe.destroy();
                resolve(result);
            };
            probe.once("connect", () => done("live"));
            probe.once("error", (err: NodeJS.ErrnoException) => {
                // Codes that mean "path exists but we can't probe it
                // and definitely can't delete it" → foreign.
                if (err.code === "EACCES" || err.code === "EPERM" || err.code === "ENOTSOCK") {
                    done("foreign");
                } else {
                    // ENOENT / ECONNREFUSED / ECONNRESET /
                    // EADDRNOTAVAIL / anything else → safe to treat as
                    // stale (absent or crash-leftover socket).
                    done("stale");
                }
            });
        });
    }

    async close(): Promise<void> {
        for (const sock of this.clients) {
            if (!sock.destroyed) sock.destroy();
        }
        this.clients.clear();
        if (this.server) {
            await new Promise<void>((resolve) =>
                this.server!.close(() => resolve()),
            );
            this.server = null;
        }
        if (process.platform !== "win32" && this.ownsSocket) {
            // Only unlink the socket this instance bound — a window
            // whose ``listen()`` refused (because another window owned
            // the path) must not delete the live owner's socket on
            // its own deactivation.
            try { fs.unlinkSync(this.path); } catch { /* already gone */ }
            this.ownsSocket = false;
        }
    }

    private onClient(socket: net.Socket): void {
        this.clients.add(socket);
        this.buffers.set(socket, "");
        socket.on("data", (chunk: Buffer) => {
            const prev = this.buffers.get(socket) || "";
            const next = prev + chunk.toString("utf-8");
            const lines = next.split(/\r?\n/);
            this.buffers.set(socket, lines.pop() || "");
            for (const line of lines) {
                if (!line.trim()) continue;
                let msg: unknown;
                try { msg = JSON.parse(line); } catch { continue; }
                this.dispatch(socket, msg).catch((e) => {
                    this.outputChannel.appendLine(
                        `[fi] bridge handler error: ${String(e)}`,
                    );
                });
            }
        });
        socket.on("close", () => {
            this.clients.delete(socket);
            this.buffers.delete(socket);
        });
        socket.on("error", (err) => {
            this.outputChannel.appendLine(
                `[fi] persistent bridge client error: ${err.message}`,
            );
        });
    }

    private async dispatch(socket: net.Socket, msg: unknown): Promise<void> {
        if (!msg || typeof msg !== "object") return;
        const m = msg as { type?: string };
        if (m.type === "lm_request") {
            await this.handleLmRequest(socket, msg as LmRequest);
        } else if (m.type === "list_models") {
            await this.handleListModels(socket, msg as { id: number });
        }
    }

    /**
     * Answer a ``{type:"list_models", id}`` probe with every chat model
     * VSCode exposes to this extension. Used by Python's
     * ``core.provider_models_discover.discover_vscode_extension`` so the
     * picker shows what the user's editor actually has today, not a
     * static trio.
     *
     * This deliberately passes no selector. `selectChatModels()` returns
     * all models when called without one, and models reach VSCode from
     * any extension that registers a
     * `LanguageModelChatProvider` under its own vendor string — an
     * Ollama server behind `vendor: "ollama-models"`, a `llama-server`
     * behind the built-in OpenAI-compatible BYOK provider, and Copilot.
     * Pinning `vendor: "copilot"` here made every one of those invisible
     * to FI no matter how the user had configured it, which is not a
     * cost-discipline measure — it is a blind spot. Choosing what to
     * spend is the picker's job, and it can only offer what this returns.
     *
     * Each model contributes ``{value, label, vendor, family, version}``;
     * the Python side renders ``value`` as the picker option and puts
     * ``vendor`` / ``family`` / ``version`` in the tooltip, so a
     * non-Copilot model is labelled as one rather than looking like a
     * Copilot entry.
     */
    private async handleListModels(
        socket: net.Socket, req: { id: number },
    ): Promise<void> {
        try {
            const models = await vscode.lm.selectChatModels();
            const payload = models.map((m) => ({
                value: m.id,
                label: m.id,
                vendor: m.vendor,
                family: m.family,
                version: m.version,
            }));
            this.send(socket, {
                type: "models", id: req.id, models: payload, protocol: BRIDGE_PROTOCOL,
            });
        } catch (e) {
            const msg = e instanceof Error ? `${e.name}: ${e.message}` : String(e);
            this.send(socket, {
                type: "models_error", id: req.id, error: msg,
            });
        }
    }

    private send(socket: net.Socket, obj: unknown): void {
        if (socket.destroyed) return;
        socket.write(JSON.stringify(obj) + "\n");
    }

    private async handleLmRequest(socket: net.Socket, req: LmRequest): Promise<void> {
        // For the error path: whether this request asked for the model's reasoning, and whether any part arrived.
        let modelKey = "";
        let askedForThinking = false;
        let partsSeen = 0;
        try {
            // Resolve the model by *id* first, then by *family*. The
            // model picker (handleListModels) emits ``value: m.id`` so
            // the user-selected string is an id (e.g.
            // ``gemini-3-flash-preview``) — selecting by family with
            // that string misses any model whose family differs from
            // its id (every versioned/preview Copilot model). Falling
            // through to ``family`` keeps fuzzy hints like ``gpt-5``
            // working when the YAML pre-dates the picker.
            let models: vscode.LanguageModelChat[] = [];
            if (req.model_hint) {
                // Copilot first, by id then family, so a hint that names a
                // Copilot model resolves exactly as it always has.
                models = await vscode.lm.selectChatModels({ vendor: "copilot", id: req.model_hint });
                if (!models.length) {
                    models = await vscode.lm.selectChatModels({ vendor: "copilot", family: req.model_hint });
                }
                // Only then widen to other vendors. A hint is a name the
                // user chose from what the picker listed, so honouring it
                // cannot route a quest somewhere they did not ask for —
                // whereas refusing it means a model FI just offered them
                // is one they cannot actually select.
                if (!models.length) {
                    models = await vscode.lm.selectChatModels({ id: req.model_hint });
                }
                if (!models.length) {
                    models = await vscode.lm.selectChatModels({ family: req.model_hint });
                }
            } else {
                // No hint: Copilot, as before. Nothing has been chosen, so
                // this is the one path where widening really could spend
                // against a provider the user did not intend. It widens
                // only when there is no Copilot at all, where the
                // alternative is not a cheaper call but a failed quest.
                models = await vscode.lm.selectChatModels({ vendor: "copilot" });
                if (!models.length) {
                    models = await vscode.lm.selectChatModels();
                }
            }
            if (!models.length) {
                // Self-diagnosing error: dump every available id|family
                // pair so the next user who hits this knows exactly
                // what they could have picked, without having to
                // re-instrument the extension.
                const all = await vscode.lm.selectChatModels();
                const summary = all.length
                    ? all.map((m) => `${m.vendor}/${m.id}|family=${m.family}`).join(", ")
                    : "(no chat models exposed to this extension)";
                this.send(socket, {
                    type: "lm_error", id: req.id,
                    error: `no model matches hint=${JSON.stringify(req.model_hint)}; available=[${summary}]`,
                });
                return;
            }
            const model = models[0];
            // Align with ``bridge.ts:294-298`` exactly so chat-spawn
            // and --serve transports give the model identical context
            // for the same conversation. ``vscode.lm.*`` has only
            // User / Assistant roles (no System) — both transports
            // therefore collapse ``system`` to ``User``. If we ever
            // want to preserve system-message intent, the fix needs
            // to land in BOTH bridges (e.g., a shared helper that
            // prefixes ``[SYSTEM]`` consistently); diverging here
            // would silently change quest behaviour depending on
            // which transport the user happened to be on.
            const messages = toChatMessages<vscode.LanguageModelChatMessage>(
                req.messages, vscode as unknown as ChatMessageApi,
            );
            const cts = new vscode.CancellationTokenSource();
            // Dispose ``cts`` on every exit path. The original code only
            // disposed inside the streaming try/finally below, so if
            // ``sendRequest`` threw (offline / auth / bad model) we
            // leaked the CancellationTokenSource for the lifetime of
            // the extension host. With one LM request per chat-turn
            // this drips slowly, but it builds up over a long --serve
            // session.
            let res: vscode.LanguageModelChatResponse;
            modelKey = model.id;
            const wantThinking = req.ask_thinking !== false;
            try {
                // With THINKING_REQUEST_OPTIONS (Copilot's `_enableThinking`, and `includeEncryptedThinking` for GPT) when asked (lm-messages.ts ThinkingRequests); a model
                // that refuses it is asked again once without it.
                const sent = await this.thinkingRequests.send(
                    modelKey, wantThinking,
                    (options) => model.sendRequest(messages, options as vscode.LanguageModelChatRequestOptions, cts.token),
                    () => cts.token.isCancellationRequested,
                );
                res = sent.response;
                askedForThinking = sent.asked;
            } catch (sendErr) {
                cts.dispose();
                throw sendErr;
            }
            const declined = wantThinking && !askedForThinking
                ? this.thinkingRequests.declinedReason(modelKey) : undefined;
            let content = "";
            let chunkCount = 0;
            // Race each ``iter.next()`` against an inactivity timer.
            // Without this, a silent Copilot HTTP/2 stall mid-stream
            // hangs ``for await`` forever — and combined with Python's
            // unbounded ``await fut`` in VSCodeBridgeClient.chat, the
            // entire --serve / --tools engine wedges with no recovery.
            // On stall we cancel the underlying request and emit
            // ``lm_error: bridge stalled``; the Python side's
            // ``_TRANSIENT_BRIDGE_MARKERS`` recognises that string and
            // tenacity retries the call.
            // ``res.stream`` (not ``res.text``) so the model's reasoning parts arrive too: FI keeps them in
            // .fi/thinking.jsonl, as it does for the per-quest bridge. Only parts that are known to be text are the answer.
            const iter = (res.stream as AsyncIterable<unknown>)[Symbol.asyncIterator]();
            const thinkingAll = new ThinkingCollector();
            try {
                while (true) {
                    let timer: ReturnType<typeof setTimeout> | undefined;
                    const stallSignal: Promise<{ stalled: true }> = new Promise((resolve) => {
                        timer = setTimeout(
                            () => resolve({ stalled: true }),
                            INACTIVITY_MS,
                        );
                    });
                    let result: IteratorResult<unknown> | { stalled: true };
                    try {
                        result = await Promise.race([iter.next(), stallSignal]);
                    } finally {
                        if (timer) clearTimeout(timer);
                    }
                    if ("stalled" in result) {
                        // Cancel the underlying HTTP/2 request so it
                        // doesn't keep streaming into the void after we
                        // surface the error.
                        cts.cancel();
                        // Phrasing matches bridge.ts so Python's
                        // ``_is_bridge_error_transient`` classifier hits
                        // on "bridge stalled" in either transport.
                        throw new Error(stallMessage(
                            model, INACTIVITY_MS / 1000,
                            `received ${chunkCount} chunks / ${content.length} chars before stall`,
                        ));
                    }
                    if (result.done) break;
                    if (partsSeen++ === 0) this.thinkingRequests.firstPart(modelKey, askedForThinking);
                    const part = result.value as any;
                    const kind = partKind(vscode, part);
                    // A thinking part's value may be a list of strings; it is joined into one.
                    const thought = kind === "thinking" ? thinkingText(part.value) : undefined;
                    if (thought !== undefined) {
                        thinkingAll.add(thought);
                        if (thinkingAll.tellStillWorking()) this.send(socket, { type: "lm_chunk", id: req.id, delta: "" });
                        continue;
                    }
                    if (kind !== "text" || typeof part.value !== "string") continue;
                    const fragment: string = part.value;
                    content += fragment;
                    chunkCount++;
                    this.send(socket, { type: "lm_chunk", id: req.id, delta: fragment });
                }
            } finally {
                cts.dispose();
            }
            // A fresh token: the streaming one is disposed above, and
            // countTokens needs a live one.
            const cts2 = new vscode.CancellationTokenSource();
            // Token counts, as far as this API can supply them.
            //
            // `LanguageModelChatResponse` carries no usage field — the whole
            // `lm` namespace exposes no usage, quota, premium or billing
            // surface, so what Copilot actually charged is not observable
            // from an extension. What IS available is `countTokens`, which
            // uses the model's own tokenizer, and that is far better than the
            // char/4 estimate Python falls back to.
            //
            // Scope, stated so the numbers are not read as more than they
            // are: this counts the text WE send and receive. It cannot see
            // the system prompt and tool schema Copilot wraps around the
            // request, which on the CLI providers turned out to be most of
            // the input (20k-38k tokens on a one-word prompt). So these are
            // real counts of our own traffic, not of the billed call.
            let promptTokens = 0;
            let completionTokens = 0;
            try {
                for (const m of messages) {
                    promptTokens += await model.countTokens(m, cts2.token);
                }
                completionTokens = await model.countTokens(content, cts2.token);
            } catch {
                // countTokens can throw on a disposed model or a cancelled
                // token; accounting must never fail the call that produced a
                // good answer, so fall through with what we have.
            }
            this.send(socket, lmDoneMessage({
                type: "lm_done", id: req.id,
                content,
                total_tokens: promptTokens + completionTokens,
                prompt_tokens: promptTokens,
                completion_tokens: completionTokens,
                // "our traffic only" — the Python side records this so a
                // vscode row is never silently compared against a CLI row
                // that includes the platform's own overhead.
                usage_scope: "sent_only",
                measured: promptTokens > 0,
                // The model selected and sent this request, so FI can record it; the model's own reasoning rides
                // along when there is room (cut to fit). An older FI ignores both.
                served_model: servedModel(model),
                // What this extension is (FI says once when it is older than it expects) and how many reasoning parts
                // came with no text (a GPT model through Copilot: encrypted only).
                protocol: BRIDGE_PROTOCOL,
                ...(thinkingAll.emptyParts ? { thinking_parts_empty: thinkingAll.emptyParts } : {}),
                // This model refused the request for its reasoning, so it was asked without it (FI says so in run.log).
                ...(declined ? { thinking_declined: declined } : {}),
            }, thinkingAll.text, undefined, thinkingAll.total));
            cts2.dispose();
        } catch (e) {
            const raw = e instanceof Error ? `${e.name}: ${e.message}` : String(e);
            // A stream that failed before any part, on a request that asked for the reasoning: the next request goes without it, and
            // the error says so in words FI retries on.
            const msg = this.thinkingRequests.streamFailed(modelKey, askedForThinking, partsSeen, raw);
            this.send(socket, { type: "lm_error", id: req.id, error: msg });
        }
    }
}
