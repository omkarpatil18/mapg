"""One place that decides how the Claude agents reach the model.

    make_claude_client()  ->  anthropic.Anthropic(...)   when CLAUDE_API_KEY is set (default)
                          ->  ClaudeCliClient()          when MAPG_CLAUDE_BACKEND=cli, or when no key is set
                                                         and the `claude` CLI (Claude Code) is on PATH

ClaudeCliClient mimics the one SDK call the agents use, `client.messages.create(model=, max_tokens=,
system=, messages=)`, and returns an object with `.content[0].text`, so the agents need no other change.
The request is served by `claude -p` in print mode, i.e. by the claude.ai subscription the CLI is signed in
to, not by an API key. Base64 image blocks are written to a temporary PNG/JPEG and handed to the model by
path through Claude Code's Read tool (the CLI has no inline-image flag).

Meant for pilots and offline re-queries; a full benchmark should use the SDK. Calls take 10-25 s each.
"""
import base64
import json
from src.multi_agent.jsonutil import loads_lenient
import os
import shutil
import subprocess
import tempfile
import time
from types import SimpleNamespace

# Variables a parent Claude Code session would otherwise leak into the child process.
_STRIP_ENV = ("CLAUDE_CODE_CHILD_SESSION", "CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_MESSAGING_SOCKET",
              "CLAUDE_CODE_MESSAGING_TOKEN", "CLAUDE_PID", "CLAUDECODE")
_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "image/gif": ".gif"}


def _dump_prompt(system, messages, tools=None, response_format=None):
    """MAPG_PROMPT_DUMP=<path>: append the exact text of every request (images as placeholders) as one JSON line, so
    the rendered prompt of each agent can be audited."""
    path = os.environ.get("MAPG_PROMPT_DUMP")
    if not path:
        return
    import json as _json, inspect as _inspect
    def parts(c):
        if isinstance(c, str):
            return [c]
        return [b.get("text", "") if b.get("type") == "text" else f"[{b.get('type')} {len(str(b.get('source', {}).get('data', '')))} b64 chars]" for b in c]
    caller = next((f"{f.filename.split('/')[-1]}:{f.function}" for f in _inspect.stack()[2:6] if "claude_client" not in f.filename), "?")
    rec = {"caller": caller, "system": system if isinstance(system, str) else str(system),
           "messages": [{"role": m["role"], "content": parts(m["content"])} for m in messages],
           "tools": bool(tools), "response_format": bool(response_format)}
    try:
        with open(path, "a") as fh:
            fh.write(_json.dumps(rec, default=str) + "\n")
    except Exception:
        pass


class ClaudeCliClient:
    def __init__(self, claude_bin: str = "claude", timeout_s: int = 300, retries: int = 2, default_model: str = None):
        self.claude_bin = claude_bin
        self.timeout_s = timeout_s
        self.retries = retries
        self.default_model = default_model or os.environ.get("MAPG_CLAUDE_CLI_MODEL")
        self.messages = self  # so that client.messages.create(...) works
        self.n_calls = 0
        self.total_cost_usd = 0.0  # as reported by the CLI; informational only on a subscription

    # --- SDK-shaped entry point -------------------------------------------------------------
    def create(self, model: str, messages, system: str = "", max_tokens: int = 2048, **_ignored):
        texts, images = [], []
        for m in messages:
            if m.get("role") != "user":
                continue
            c = m.get("content")
            if isinstance(c, str):
                texts.append(c)
                continue
            for block in c:
                if block.get("type") == "text":
                    texts.append(block["text"])
                elif block.get("type") == "image":
                    images.append(block["source"])
        tmpdir = tempfile.mkdtemp(prefix="mapg_cli_img_")
        try:
            paths = []
            for k, src in enumerate(images):
                if src.get("type") == "base64":
                    p = os.path.join(tmpdir, f"image_{k}{_EXT.get(src.get('media_type', 'image/png'), '.png')}")
                    with open(p, "wb") as f:
                        f.write(base64.b64decode(src["data"]))
                    paths.append(p)
                elif src.get("type") == "path":  # convenience for callers that already have a file
                    paths.append(src["path"])
            prompt = "\n".join(texts)
            if paths:
                prompt = ("First call the Read tool on " + ("this image file" if len(paths) == 1 else "each of these image files")
                          + ": " + ", ".join(paths) + " and look at it. Then answer for THAT image.\n" + prompt)
            text = self._run(self.default_model or model, system, prompt, allow_read=bool(paths))
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], model=model, stop_reason="end_turn")

    # --- subprocess ---------------------------------------------------------------------------
    def _run(self, model: str, system: str, prompt: str, allow_read: bool) -> str:
        env = {k: v for k, v in os.environ.items() if k not in _STRIP_ENV}
        cmd = [self.claude_bin, "-p", "--model", model, "--output-format", "json", "--no-session-persistence",
               "--permission-mode", "bypassPermissions"]
        if allow_read:
            cmd += ["--allowedTools", "Read"]
        else:
            cmd += ["--tools", ""]  # pure text question: no tools at all
        if system:
            cmd += ["--system-prompt", system]
        cmd.append(prompt)
        last_err = None
        for attempt in range(self.retries + 1):
            try:
                run = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=self.timeout_s)
                if run.returncode != 0:
                    raise RuntimeError(f"claude CLI failed ({run.returncode}): {run.stderr.strip()[:500]}")
                payload = json.loads(run.stdout)
                if payload.get("is_error"):
                    raise RuntimeError(f"claude CLI error: {str(payload.get('result'))[:500]}")
                self.n_calls += 1
                self.total_cost_usd += float(payload.get("total_cost_usd") or 0.0)
                return payload["result"]
            except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError, KeyError) as e:
                last_err = e
                if attempt < self.retries:
                    time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"claude CLI gave up after {self.retries + 1} attempts: {last_err}")


class OpenAIMessagesClient:
    """Serves the Anthropic-shaped `client.messages.create(...)` calls of the Claude agents / GraphEQA planner /
    room naming with an OpenAI model through the Responses API, so a GPT run uses byte-identical prompts, images,
    tool schemas and parsing. Model: $MAPG_OPENAI_MODEL (the `model=` the caller passes, e.g. claude-opus-4-6, is
    ignored). Reasoning models only allow the default temperature, so `temperature` is dropped; reasoning tokens
    count against the output budget, so max_output_tokens = max(max_tokens, $MAPG_OPENAI_MAX_OUT or 16000)."""

    def __init__(self, model: str = None, retries: int = 6):
        from openai import OpenAI
        self.model = model or os.environ.get("MAPG_OPENAI_MODEL", "gpt-6-luna")
        self.effort = os.environ.get("MAPG_OPENAI_EFFORT")  # None -> model default
        self.max_out = int(os.environ.get("MAPG_OPENAI_MAX_OUT", "16000"))
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=600)
        self.retries = retries
        self.messages = self
        self.n_calls = 0

    @staticmethod
    def _content(c, role):
        if isinstance(c, str):
            return [{"type": "output_text" if role == "assistant" else "input_text", "text": c}]
        out = []
        for b in c:
            if b.get("type") == "text":
                out.append({"type": "output_text" if role == "assistant" else "input_text", "text": b["text"]})
            elif b.get("type") == "image":
                src = b["source"]
                out.append({"type": "input_image", "image_url": f"data:{src.get('media_type', 'image/png')};base64,{src['data']}"})
        return out

    def create(self, model: str = None, messages=(), system: str = "", max_tokens: int = 2048, tools=None,
               tool_choice=None, **_ignored):
        _dump_prompt(system, messages, tools)
        kw = dict(model=self.model, input=[{"role": m["role"], "content": self._content(m["content"], m["role"])} for m in messages],
                  max_output_tokens=max(int(max_tokens), self.max_out))
        if system:
            kw["instructions"] = system if isinstance(system, str) else "\n".join(b.get("text", "") for b in system)
        if self.effort:
            kw["reasoning"] = {"effort": self.effort}
        if tools:
            kw["tools"] = [{"type": "function", "name": t["name"], "description": t.get("description", ""),
                            "parameters": t["input_schema"], "strict": False} for t in tools]
            if tool_choice and tool_choice.get("type") == "tool":
                kw["tool_choice"] = {"type": "function", "name": tool_choice["name"]}
            elif tool_choice and tool_choice.get("type") == "any":
                kw["tool_choice"] = "required"
        last = None
        for attempt in range(self.retries):
            try:
                r = self.client.responses.create(**kw)
                self.n_calls += 1
                blocks = []
                for o in r.output:
                    if o.type == "function_call":
                        try:
                            args = loads_lenient(o.arguments)
                        except json.JSONDecodeError:
                            args = o.arguments
                        blocks.append(SimpleNamespace(type="tool_use", name=o.name, input=args, id=o.call_id))
                text = r.output_text or ""
                if text or not blocks:
                    blocks.insert(0, SimpleNamespace(type="text", text=text))
                if r.status == "incomplete" and not text and not any(b.type == "tool_use" for b in blocks):
                    raise RuntimeError(f"incomplete response: {getattr(r, 'incomplete_details', None)}")
                return SimpleNamespace(content=blocks, model=self.model, stop_reason=r.status)
            except Exception as e:  # rate limits, connection errors, incomplete outputs
                last = e
                status = getattr(e, "status_code", None)
                if status is not None and 400 <= status < 500 and status not in (408, 409, 429):
                    raise
                time.sleep(min(60, 5 * 2 ** attempt))
        raise RuntimeError(f"OpenAI ({self.model}) gave up after {self.retries} attempts: {last!r}")


class OpenRouterMessagesClient:
    """Same Anthropic-shaped `messages.create(...)` adapter as OpenAIMessagesClient, served by OpenRouter's
    OpenAI-compatible chat-completions API (e.g. google/gemini-3.7-flash). Model: $MAPG_OPENROUTER_MODEL. Unlike the
    reasoning-only GPT model, temperature is passed through (GraphEQA's 0.2, as for Claude)."""

    def __init__(self, model: str = None, retries: int = 6):
        from openai import OpenAI
        self.model = model or os.environ.get("MAPG_OPENROUTER_MODEL", "google/gemini-3.7-flash")
        self.max_out = int(os.environ.get("MAPG_OPENROUTER_MAX_OUT", "16000"))
        # MAPG_OPENROUTER_BASE_URL points the same adapter at any OpenAI-compatible host (e.g. the ASU RC gateway,
        # https://openai.rc.asu.edu/v1); provider pinning is OpenRouter-only and is dropped for other hosts.
        self.base_url = os.environ.get("MAPG_OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        self.client = OpenAI(base_url=self.base_url, api_key=os.environ["OPENROUTER_API_KEY"], timeout=600)
        self.retries = retries
        self.messages = self
        self.n_calls = 0
        # Optional provider pinning for open-weight models (served by several hosts at different quantisations):
        # MAPG_OPENROUTER_PROVIDER_ORDER=parasail,deepinfra  MAPG_OPENROUTER_QUANT=fp8  -> no fallback to other hosts.
        order = [p.strip() for p in os.environ.get("MAPG_OPENROUTER_PROVIDER_ORDER", "").split(",") if p.strip()]
        quant = [q.strip() for q in os.environ.get("MAPG_OPENROUTER_QUANT", "").split(",") if q.strip()]
        self.provider = {}
        if order:
            self.provider.update(order=order, allow_fallbacks=False)
        if quant:
            self.provider["quantizations"] = quant
        if self.provider and os.environ.get("MAPG_OPENROUTER_REQUIRE_PARAMS", "1") != "0":
            self.provider["require_parameters"] = True  # only hosts that honour tools + tool_choice
        # (=0 for Claude models: no endpoint lists `temperature`, so require_parameters would exclude every host)
        if "openrouter.ai" not in self.base_url:
            self.provider = {}
        self.served_by = {}

    @staticmethod
    def _content(c):
        if isinstance(c, str):
            return c
        out = []
        for b in c:
            if b.get("type") == "text":
                out.append({"type": "text", "text": b["text"]})
            elif b.get("type") == "image":
                src = b["source"]
                out.append({"type": "image_url", "image_url": {"url": f"data:{src.get('media_type', 'image/png')};base64,{src['data']}"}})
        return out

    def create(self, model: str = None, messages=(), system: str = "", max_tokens: int = 2048, tools=None,
               tool_choice=None, temperature=None, response_format=None, **_ignored):
        _dump_prompt(system, messages, tools, response_format)
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system if isinstance(system, str) else "\n".join(b.get("text", "") for b in system)})
        msgs += [{"role": m["role"], "content": self._content(m["content"])} for m in messages]
        kw = dict(model=self.model, messages=msgs, max_tokens=max(int(max_tokens), self.max_out))
        if response_format:  # OpenAI-style structured output (json_schema), enforced by the host at decode time
            kw["response_format"] = response_format
        if temperature is not None:
            kw["temperature"] = temperature
        if tools:
            kw["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                              "parameters": t["input_schema"]}} for t in tools]
            if tool_choice and tool_choice.get("type") == "tool":
                kw["tool_choice"] = {"type": "function", "function": {"name": tool_choice["name"]}}
            elif tool_choice and tool_choice.get("type") == "any":
                kw["tool_choice"] = "required"
        if self.provider:
            kw["extra_body"] = {"provider": self.provider}
        if os.environ.get("MAPG_OPENROUTER_EXTRA_BODY"):   # per-backend request fields, e.g. Qwen non-thinking mode
            kw["extra_body"] = {**kw.get("extra_body", {}), **json.loads(os.environ["MAPG_OPENROUTER_EXTRA_BODY"])}
        last = None
        for attempt in range(self.retries):
            try:
                r = self.client.chat.completions.create(**kw)
                if not getattr(r, "choices", None):
                    raise RuntimeError(f"no choices in response: {getattr(r, 'error', None)}")
                self.n_calls += 1
                host = getattr(r, "provider", None) or (getattr(r, "model_extra", None) or {}).get("provider")
                if host not in self.served_by:
                    print(f"[OpenRouter] {self.model} served by {host}", flush=True)
                self.served_by[host] = self.served_by.get(host, 0) + 1
                msg = r.choices[0].message
                blocks = []
                for tc in (msg.tool_calls or []):
                    try:
                        args = loads_lenient(tc.function.arguments)
                    except json.JSONDecodeError:
                        args = tc.function.arguments
                    blocks.append(SimpleNamespace(type="tool_use", name=tc.function.name, input=args, id=tc.id))
                text = msg.content or ""
                if tools and tool_choice and not blocks:
                    raise RuntimeError("forced tool call missing from response")
                if text or not blocks:
                    blocks.insert(0, SimpleNamespace(type="text", text=text))
                return SimpleNamespace(content=blocks, model=self.model, stop_reason=r.choices[0].finish_reason)
            except Exception as e:  # rate limits, provider errors, empty/malformed responses
                last = e
                status = getattr(e, "status_code", None)
                if status is not None and 400 <= status < 500 and status not in (408, 409, 429):
                    raise
                time.sleep(min(60, 5 * 2 ** attempt))
        raise RuntimeError(f"OpenRouter ({self.model}) gave up after {self.retries} attempts: {last!r}")


def make_claude_client():
    backend = os.environ.get("MAPG_CLAUDE_BACKEND", "").lower()
    if backend == "openai":
        return OpenAIMessagesClient()
    if backend == "openrouter":
        return OpenRouterMessagesClient()
    have_key = "CLAUDE_API_KEY" in os.environ
    if backend == "cli" or (backend == "" and not have_key and shutil.which("claude")):
        return ClaudeCliClient()
    if not have_key:
        raise RuntimeError("CLAUDE_API_KEY must be set (or MAPG_CLAUDE_BACKEND=cli with the `claude` CLI on PATH).")
    import anthropic
    return anthropic.Anthropic(api_key=os.environ["CLAUDE_API_KEY"])
