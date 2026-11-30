"""Judge backends.

A judge backend answers one decision request: given a state (JSON string: original_question and, from round 1 on,
previously_retrieved_evidence) and a dict of candidate questions (question id -> {"type": "noul", "instructions":
{"question", "candidate_title", "candidate_passage"}}), it returns {question id: probability that the candidate
passage states a fact needed to answer the question}. In Python: any callable backend(state, questions) -> dict, or an
object with such an `answer(state, questions)` method. The retrieval core decides what to ask; llavrag.search.CoreJudge
sends the requests (200 candidates each, one at a time).

Backend specs (CLI --judge, env LLAVRAG_JUDGE):
  local              the 4B judge in process (default; weights from the manifest or LLAVRAG_JUDGE_PATH)
  local:/path/dir    a local judge checkpoint directory (HF Qwen3 checkpoint + calib.json)
  https://host/path  your own judge endpoint: the request JSON ({"state", "questions"}) is POSTed to exactly this URL;
                     bearer token from LLAVRAG_JUDGE_API_KEY. https is required, except http:// to localhost,
                     127.0.0.1 or [::1] (for a judge on another machine over plain HTTP, use an SSH tunnel). Redirects
                     are never followed, so the token is sent only to this host.
  plugin:NAME        a factory registered under the Python entry-point group "llavrag.judges", called as
                     factory(role=..., device=..., options=dict) and returning a backend

The default install makes no network calls: `local` runs in process and the HTTP backend is used only when configured.
The HTTP backend sends the question, the evidence passages and the candidate passages (titles and text) to that URL."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

RETRY_STATUS = (408, 429, 500, 502, 503, 504)
LOOPBACK = ("127.0.0.1", "localhost", "::1")


def check_url(url: str, what: str = "--judge") -> str:
    """The URL, if it is https:// (or http:// to a loopback host); SystemExit otherwise."""
    u = urllib.parse.urlparse(url)
    if u.hostname and (u.scheme == "https" or (u.scheme == "http" and u.hostname in LOOPBACK)):
        return url
    raise SystemExit(f"{what}: {url!r} is not allowed: use https:// (plain http:// only for localhost, 127.0.0.1 or "
                     "[::1]; reach another machine through an SSH tunnel)")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A 3xx answer becomes an error instead of a new request (urllib would resend the Authorization header)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HTTPBackend:
    """Client for a judge endpoint that speaks the request/answer format of the llavRAG judge (see the module
    docstring)."""

    def __init__(self, url: str, *, api_key: str | None = None, timeout: float = 600.0, retries: int = 3,
                 model: str | None = None):
        self.url = check_url(url.rstrip("/"))
        self.timeout, self.retries, self.model = timeout, retries, model
        self.headers = {"Content-Type": "application/json", "User-Agent": "llavrag"}
        if api_key:
            self.headers["Authorization"] = "Bearer " + api_key
        host = urllib.parse.urlparse(self.url).hostname or ""
        handlers = [urllib.request.ProxyHandler({})] if host in LOOPBACK else []
        self.opener = urllib.request.build_opener(_NoRedirect(), *handlers)

    def _post(self, payload: dict) -> dict:
        body = json.dumps(payload, ensure_ascii=False).encode()
        attempt = 0
        while True:
            attempt += 1
            try:
                req = urllib.request.Request(self.url, data=body, headers=self.headers, method="POST")
                with self.opener.open(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as error:
                if 300 <= error.code < 400:
                    raise RuntimeError(f"HTTP {error.code} from {self.url}: redirects are not followed; use the final "
                                       "URL") from None
                detail = error.read()[:300].decode("utf-8", "replace")
                if error.code not in RETRY_STATUS or attempt > self.retries:
                    raise RuntimeError(f"HTTP {error.code} from {self.url}: {detail}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if attempt > self.retries:
                    raise RuntimeError(f"{self.url} unreachable after {attempt} attempts: {error}") from None
            time.sleep(min(30, 2 ** (attempt - 1)))

    def __call__(self, state: str, questions: dict) -> dict[str, float]:
        payload = {"state": state, "questions": questions}
        if self.model:
            payload["model"] = self.model
        data = self._post(payload)
        answers = data.get("answers")
        if not isinstance(answers, dict):
            raise ValueError(f"judge response has no answers object: {str(data)[:300]}")
        probs = {}
        for k in questions:
            a = answers.get(k)
            p = None
            if isinstance(a, dict):
                for field in ("prob", "noul"):
                    v = a.get(field)
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1:
                        p = float(v)
                        break
            if p is None:
                raise ValueError(f"judge gave no valid prob/noul for {k}: {a!r}")
            probs[k] = p
        return probs

    def label(self) -> str:
        return f"http {self.url}"

    def close(self):
        pass


class LocalBackend:
    """The in-process 4B judge (llavrag.judge.JudgeEngine)."""

    def __init__(self, engine):
        self.engine = engine

    def __call__(self, state: str, questions: dict) -> dict[str, float]:
        probs, _ = self.engine.handle(state, questions)
        return probs

    def label(self) -> str:
        return f"local [{self.engine.label}]"

    def close(self):
        self.engine.close()


class _Wrapped:
    def __init__(self, obj):
        self.obj = obj

    def __call__(self, state, questions):
        fn = getattr(self.obj, "answer", None) or self.obj
        return fn(state, questions)

    def label(self) -> str:
        fn = getattr(self.obj, "label", None)
        return fn() if callable(fn) else f"plugin {type(self.obj).__name__}"

    def close(self):
        fn = getattr(self.obj, "close", None)
        if callable(fn):
            fn()


def make_judge(spec: str, device: str, *, batch: int | None = None, options: dict | None = None, role: str = "judge"):
    """Build a judge backend from a spec (see module docstring)."""
    options = dict(options or {})
    spec = (spec or "local").strip()
    if spec == "local" or spec.startswith("local:"):
        from . import weights
        from .judge import JudgeEngine
        path = spec.split(":", 1)[1] if spec.startswith("local:") else str(weights.ensure("judge", options.get("quiet", False)))
        bits = options.get("bits")
        engine = JudgeEngine(os.path.expanduser(path), device, batch=batch,
                             bits=bits if bits and bits < 16 else None, cpu_dtype=options.get("cpu_dtype", "float32"))
        return LocalBackend(engine)
    if spec.startswith(("http://", "https://")):
        return HTTPBackend(spec, api_key=os.environ.get(f"LLAVRAG_{role.upper()}_API_KEY"),
                           **{k: v for k, v in options.items() if k in ("timeout", "model") and v is not None})
    if spec.startswith("plugin:"):
        from importlib.metadata import entry_points
        name = spec.split(":", 1)[1]
        eps = [ep for ep in entry_points(group="llavrag.judges") if ep.name == name]
        if not eps:
            raise SystemExit(f"no judge plugin {name!r} in entry-point group 'llavrag.judges'")
        return _Wrapped(eps[0].load()(role=role, device=device, options=options))
    raise SystemExit(f"unknown judge backend {spec!r} (local, local:DIR, https://URL, plugin:NAME)")


def judge_label(judge) -> str:
    fn = getattr(judge, "label", None)
    return fn() if callable(fn) else type(judge).__name__
