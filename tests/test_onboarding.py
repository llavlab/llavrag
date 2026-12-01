"""`llavrag doctor` and `llavrag demo` without model weights or network (CPU, seconds). The demo test builds a real
index of the sample folder and runs the real three-round engine; only the embedder and the judge are stubs, so the
one-pass vs llavRAG comparison is computed from real engine output. Run: pytest -q tests/test_onboarding.py"""
from __future__ import annotations

import io
import json
import re
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_smoke import StubEmbedder

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAVRAG_HOME", str(tmp_path / "home"))
    for k in ("LLAVRAG_JUDGE_PATH", "LLAVRAG_EMBED_PATH", "LLAVRAG_JUDGE_MANIFEST", "LLAVRAG_EMBED_MANIFEST",
              "LLAVRAG_DEVICE", "LLAVRAG_INDEX"):
        monkeypatch.delenv(k, raising=False)


# ------------------------------------------------------------------------------------------------- doctor


def _fake_machine(monkeypatch, *, dev="mlx", chip="Apple M5 Max", ram=137.4, mode_now="resident", mode_full=None,
                  free_disk=500e9, net_ok=True, mbps=50.0):
    from llavrag import backend, doctor
    calls = {"speed": 0, "net": 0}
    monkeypatch.setattr(backend, "resolve", lambda req="auto": dev)
    monkeypatch.setattr(backend, "describe", lambda d: {"mlx": "mlx 0.30.0", "cuda": "torch 2.13 cuda NVIDIA GeForce RTX 3060",
                                                        "cpu": "torch 2.13 cpu"}[d])
    monkeypatch.setattr(doctor, "chip_name", lambda: chip)
    monkeypatch.setattr(doctor, "ram_total_gb", lambda: ram)
    monkeypatch.setattr(doctor, "_run", lambda cmd: "")

    class P:
        def __init__(self, mode):
            self.mode = mode

        def describe(self):
            return f"plan {self.mode}"

    def placement(d, models):
        mem = SimpleNamespace(kind="apple" if d == "mlx" else "cuda", accel_total_gb=ram if d == "mlx" else 12.5,
                              accel_free_gb=90.0 if mode_now == "resident" else 10.0, ram_free_gb=60.0, note="")
        return {"memory": mem, "now": P(mode_now), "full": P(mode_full or mode_now), "mode_now": mode_now,
                "mode_full": mode_full or mode_now}

    monkeypatch.setattr(doctor, "_placement", placement)
    monkeypatch.setattr(doctor.shutil, "disk_usage", lambda p: SimpleNamespace(total=1e12, used=0, free=free_disk))

    def net(url, timeout=8.0):
        calls["net"] += 1
        assert url.startswith("https://huggingface.co/llavapp/llav-4b/resolve/") and url.endswith("/config.json")
        return {"ok": True, "status": 206, "seconds": 0.2} if net_ok else \
            {"ok": False, "status": None, "seconds": 8.0, "error": "timed out"}

    def speed(url, *a, **k):
        calls["speed"] += 1
        return mbps

    monkeypatch.setattr(doctor, "probe_network", net)
    monkeypatch.setattr(doctor, "probe_speed", speed)
    return calls


def _models_present(tmp_path, monkeypatch):
    for k, env in (("judge", "LLAVRAG_JUDGE_PATH"), ("embedder", "LLAVRAG_EMBED_PATH")):
        d = tmp_path / k
        d.mkdir()
        (d / "config.json").write_text("{}")
        if k == "judge":
            (d / "calib.json").write_text("{}")
        monkeypatch.setenv(env, str(d))


def test_doctor_ready_on_verified_mac_with_download_estimate(monkeypatch, capsys):
    from llavrag.cli import main
    calls = _fake_machine(monkeypatch)
    with pytest.raises(SystemExit) as e:
        main(["doctor", "--json"])
    assert e.value.code == 0
    r = json.loads(capsys.readouterr().out)
    assert r["verdict"] == "ready" and r["ready"] and r["backend"] == "mlx"
    st = {c["name"]: c["status"] for c in r["checks"]}
    assert st == {"python": "ok", "system": "ok" if sys.platform in ("darwin", "linux") else "warn", "backend": "ok",
                  "memory": "ok", "disk": "ok", "models": "todo", "network": "ok"}
    assert r["estimate"]["verified"] and "Apple M5 Max" in r["estimate"]["basis"] and "13 s" in r["estimate"]["text"]
    assert r["download"]["bytes"] == sum(r["models"][k]["total_bytes"] for k in ("judge", "embedder"))
    assert 15e9 < r["download"]["bytes"] < 17e9 and r["download"]["mbps"] == 50.0
    assert calls["speed"] == 1   # the speed sample runs only when something is left to download


def test_doctor_text_output_is_short_and_names_hardware(monkeypatch, capsys):
    from llavrag.cli import main
    _fake_machine(monkeypatch, mbps=None)
    with pytest.raises(SystemExit):
        main(["doctor"])
    out = capsys.readouterr().out
    assert "verdict: READY. Next: llavrag demo" in out
    flat = " ".join(out.split())
    assert "measured on an Apple M5 Max" in flat and "first run downloads 16.1 GB once" in flat
    assert max(len(line) for line in out.splitlines()) <= 100
    assert len(out.splitlines()) < 25


def test_doctor_not_ready_lists_exact_fixes(monkeypatch, capsys):
    from llavrag.cli import main
    _fake_machine(monkeypatch, dev="cpu", chip="Intel(R) Xeon(R)", free_disk=5e9, net_ok=False)
    with pytest.raises(SystemExit) as e:
        main(["doctor"])
    assert e.value.code == 1
    out = " ".join(capsys.readouterr().out.split())
    assert "verdict: NOT READY" in out
    assert "Apple Silicon Mac (MLX) or an NVIDIA GPU (CUDA)" in out or "Apple Silicon" in out   # backend fix
    assert "LLAVRAG_HOME" in out                       # disk fix
    assert "llavrag download judge --from DIR" in out  # network fix (models missing)
    assert "tiny tests only" in out                    # honest CPU estimate


def test_doctor_models_present_needs_no_network(tmp_path, monkeypatch, capsys):
    from llavrag import doctor
    _models_present(tmp_path, monkeypatch)
    calls = _fake_machine(monkeypatch, net_ok=False)
    r = doctor.collect()
    st = {c["name"]: c for c in r["checks"]}
    assert st["models"]["status"] == "ok" and st["network"]["status"] == "warn"
    assert "not needed" in st["network"]["detail"] and r["ready"] and r["download"] is None
    assert calls["speed"] == 0
    assert doctor.collect(network=False)["ready"] and calls["net"] == 1   # --offline skips the probe


def test_doctor_bad_model_path_is_a_failure(tmp_path, monkeypatch):
    from llavrag import doctor
    _fake_machine(monkeypatch)
    monkeypatch.setenv("LLAVRAG_JUDGE_PATH", str(tmp_path / "nowhere"))
    r = doctor.collect(network=False)
    assert not r["ready"] and any("LLAVRAG_JUDGE_PATH" in f for f in r["fixes"])


def test_doctor_memory_busy_warns_and_estimates_full_speed(monkeypatch):
    from llavrag import doctor
    _fake_machine(monkeypatch, mode_now="swap", mode_full="resident")
    r = doctor.collect(network=False)
    mem = [c for c in r["checks"] if c["name"] == "memory"][0]
    assert mem["status"] == "warn" and "close them" in mem["fix"]
    assert r["verdict"] == "ready, with notes" and "once enough memory is free" in r["estimate"]["text"]


def test_doctor_partial_download_counts_remaining_bytes(monkeypatch):
    from llavrag import config, doctor, weights
    _fake_machine(monkeypatch)
    m = weights.manifest("judge")
    target = config.models_dir() / m["name"]
    target.mkdir(parents=True)
    big = max(m["files"], key=lambda f: f["size"])
    with open(target / (big["path"] + ".part"), "wb") as f:
        f.truncate(1_000_000_000)
    st = doctor.model_status("judge")
    assert st["via"] == "partial download" and st["missing_bytes"] == st["total_bytes"] - 1_000_000_000
    assert weights.missing_bytes("judge") == st["missing_bytes"]


@pytest.mark.parametrize("dev,chip,mode,gpu,total,verified,needle", [
    ("mlx", "Apple M5 Max", "resident", "", 137.4, True, "about 13 s per question"),
    ("mlx", "Apple M2 Pro", "resident", "", 32.0, False, "not measured on Apple M2 Pro"),
    ("mlx", "Apple M1", "swap", "", 16.0, False, "about 65 s per question"),
    ("cuda", "", "swap", "NVIDIA GeForce RTX 3060", 12.5, True, "about 65 s per question"),
    ("cuda", "", "resident", "NVIDIA GeForce RTX 4090", 24.0, False, "not measured on NVIDIA GeForce RTX 4090"),
    ("cpu", "x86_64", "", "", 0, False, "tiny tests only"),
])
def test_estimate_comes_from_the_verified_rows(dev, chip, mode, gpu, total, verified, needle):
    from llavrag.doctor import estimate
    e = estimate(dev, chip, mode, gpu, total)
    assert e["verified"] is verified and needle in e["text"]
    known = (ROOT / "README.md").read_text()
    speed_doc = ROOT / "docs" / "hardware-and-speed.md"      # in the repository, not in the sdist
    if speed_doc.exists():
        known += speed_doc.read_text()
    for num in re.findall(r"\d+\.\d+ s", e["basis"]):   # every number quoted is in the README or the speed doc
        assert num in known or not speed_doc.exists(), num


# ------------------------------------------------------------------------------------------------- download ETA


def test_progress_eta_and_fetch_prints_eta(tmp_path, monkeypatch, capsys):
    from llavrag import weights
    assert weights._hms(None) == "?" and weights._hms(42) == "42s" and weights._hms(125) == "2m05s"
    assert weights._hms(3725) == "1h02m"
    pr = weights.Progress(1000)
    pr.t0 -= 10
    pr.done = 250
    assert abs(pr.eta() - 30) < 1

    class R:
        status, headers = 200, {"Content-Length": "12000000"}

        def __init__(self):
            self.left = 3

        def read(self, n):
            if not self.left:
                return b""
            self.left -= 1
            return b"x" * 4_000_000

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(weights.urllib.request, "urlopen", lambda req, timeout=None: R())
    clock = iter(range(0, 1000, 3))
    monkeypatch.setattr(weights.time, "time", lambda: float(next(clock)))
    dest = tmp_path / "f.bin"
    prog = weights.Progress(30_000_000)
    weights._fetch("https://example.invalid/f.bin", dest, 12_000_000, quiet=False, progress=prog)
    assert dest.stat().st_size == 12_000_000 and prog.done == 12_000_000
    err = capsys.readouterr().err
    assert "ETA" in err and "all models" in err and "MB/s" in err


# ------------------------------------------------------------------------------------------------- demo


def scripted_judge(bridge_alone: float):
    """A judge stub with the behaviour the showcase is about: the org chart (the bridge fact) only looks relevant once
    the project register is in the evidence. bridge_alone = its p against the question alone."""
    def backend(state, questions):
        st = json.loads(state)
        ev = " ".join(e["passage"] for e in st.get("previously_retrieved_evidence") or [])
        out = {}
        for qid, q in questions.items():
            text = q["instructions"]["candidate_passage"]
            if "Project Kestrel" in text and "Motion Control team" in text:
                p = 0.95
            elif "International travel is approved" in text:
                p = 0.80
            elif "Tomas Lindqvist" in text:
                p = 0.90 if "Motion Control team" in ev else bridge_alone
            elif "Rotterdam" in text:
                p = 0.30
            else:
                p = 0.01
            out[qid] = p
        return out
    return backend


def _demo_env(monkeypatch, bridge_alone=0.03, ready=True, missing=0):
    from llavrag import api, demo, doctor, engine, weights
    from llavrag.embed import DenseSearch
    from llavrag.index import Index, build
    from llavrag.search import default_config, run_question
    seen = {"built": 0, "ensure": []}

    rep = {"verdict": "ready" if ready else "not ready", "ready": ready, "backend": "mlx", "chip": "Apple M5 Max",
           "memory_gb": 128.0, "placement": "judge mlx fp16 (batch 8); embedder mlx fp16", "llavrag": "0.3.0",
           "checks": [{"name": "disk", "status": "ok" if ready else "fail", "detail": "x",
                       "fix": "" if ready else "free 9 GB more"}],
           "estimate": None, "download": {"bytes": missing, "mbps": 50.0, "minutes": 5.4} if missing else None,
           "fixes": [] if ready else ["free 9 GB more"]}
    monkeypatch.setattr(doctor, "collect", lambda device=None, **k: rep)
    monkeypatch.setattr(weights, "missing_bytes", lambda k: missing // 2)
    monkeypatch.setattr(weights, "ensure", lambda k, quiet=False, source=None, progress=None:
                        seen["ensure"].append((k, progress.total)) or Path("/x"))

    def fake_build(paths, index, **kw):
        from llavrag import config
        seen["built"] += 1
        return build([Path(p) for p in paths], config.resolve_index(index), StubEmbedder, embedder_name="stub")

    class FakeSearcher:
        def __init__(self, index_dir, config_overrides=None, **kw):
            self.index = Index(Path(index_dir))
            self.dense = DenseSearch(StubEmbedder(), self.index.vectors)
            self.cfg = default_config(**(config_overrides or {}))

        def search(self, q, top_k=None, log_states=False):
            return run_question(self.index, scripted_judge(bridge_alone), self.dense, q, self.cfg, log_states=log_states)

        def close(self):
            self.index.close()

    monkeypatch.setattr(api, "build_index", fake_build)
    monkeypatch.setattr(engine, "Searcher", FakeSearcher)
    return seen


def test_demo_shows_chain_and_live_one_pass_comparison(monkeypatch, capsys):
    from llavrag.cli import main
    seen = _demo_env(monkeypatch)
    with pytest.raises(SystemExit) as e:
        main(["demo"])
    assert e.value.code == 0 and seen["built"] == 1 and seen["ensure"] == []
    out = capsys.readouterr().out
    assert "already on disk" in out and "5 files, 9 passages" in out
    chain = out[out.index("Evidence chain"):out.index("One search pass")]
    for f in ("projects.txt", "org-chart.docx", "travel-policy.md"):
        assert re.search(rf"[123]\. {re.escape(f)}\s+p=0\.\d{{3}}  ", chain), f
    assert max(len(line) for line in out.splitlines() if not line.lstrip().startswith("{") and "/indexes/" not in line) <= 90
    assert "Tomas Lindqvist, director of the Engineering department" in chain
    assert "One pass found 2 of the 3 facts; llavRAG found all 3." in out
    one = out[out.index("One search pass"):]
    assert "rotterdam-pilot.pdf" in one.split("=>")[0]          # what one pass ranked instead of the bridge
    flat = " ".join(out.split())
    assert re.search(r"org-chart\.docx got p=0\.030 \(rank \d of 9\): it never mentions Project Kestrel", flat)
    assert re.search(r"In round 2 the judge read it again with the evidence found so far \([^)]*projects\.txt[^)]*\): "
                     r"p=0\.900; final p=0\.465", flat)
    assert "claude mcp add llavrag -- " in out and "/plugin install llav-skills@llav" in out
    assert '"mcpServers"' in out and "codex mcp add llavrag" in out


def test_demo_reports_what_happened_when_one_pass_ties(monkeypatch, capsys):
    from llavrag.cli import main
    _demo_env(monkeypatch, bridge_alone=0.85)
    with pytest.raises(SystemExit) as e:
        main(["demo"])
    out = capsys.readouterr().out
    assert e.value.code == 0
    assert "On this run, one pass and llavRAG both found all 3 of the 3 facts in their top 3." in out
    assert "One pass found 2" not in out and "Why: judged against the question alone" not in out


def test_demo_stops_when_doctor_fails(monkeypatch, capsys):
    from llavrag.cli import main
    seen = _demo_env(monkeypatch, ready=False)
    with pytest.raises(SystemExit) as e:
        main(["demo"])
    out = capsys.readouterr().out
    assert e.value.code == 1 and seen["built"] == 0 and "NOT READY" in out and "free 9 GB more" in out


def test_demo_downloads_missing_models_with_one_progress(monkeypatch, capsys):
    from llavrag.cli import main
    seen = _demo_env(monkeypatch, missing=16_000_000_000)
    with pytest.raises(SystemExit):
        main(["demo"])
    out = capsys.readouterr().out
    assert "Downloading the two models once: 16.0 GB, about 5 min at 50 MB/s" in out
    assert seen["ensure"] == [("embedder", 16_000_000_000), ("judge", 16_000_000_000)]


def test_demo_next_steps_from_uvx(monkeypatch):
    from llavrag import demo
    monkeypatch.setattr(demo.sys, "prefix", "/home/u/.cache/uv/archive-v0/abc")
    text = "\n".join(demo.next_steps())
    assert "uv tool install llavrag" in text and "claude mcp add llavrag -- llavrag mcp --index mydocs" in text
    assert '"command": "llavrag"' in text


def test_match_facts_needs_file_and_phrase():
    from llavrag.demo import SHOWCASE, match_facts
    rows = [{"source": "/x/projects.txt", "text": "Project Kestrel ... It is run by the  Motion Control\nteam, and"},
            {"source": "/x/notes.txt", "text": "led by director Tomas Lindqvist"}]
    assert match_facts(rows, SHOWCASE["facts"]) == [0, None, None]


# ------------------------------------------------------------------------------------------------- packaging


def test_sample_folder_ships_in_the_wheel():
    from llavrag.demo import SHOWCASE, sample_dir
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
    inc = cfg["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert inc["examples/docs"] == "llavrag/examples/docs"
    d = sample_dir()
    for f in SHOWCASE["facts"]:
        assert (d / f["file"]).is_file()
    assert sorted(p.name for p in (ROOT / "examples" / "docs").iterdir()) == sorted(p.name for p in d.iterdir())


# ------------------------------------------------------------------------------------------------- one pass + pilot


def _stub_searcher(tmp_path, src, backend, top_k=10):
    """A real llavrag.engine.Searcher over a stub-embedded index, without loading models (judge = `backend`)."""
    from llavrag.embed import DenseSearch
    from llavrag.engine import Searcher
    from llavrag.index import Index, build
    from llavrag.search import default_config
    idx_dir = tmp_path / "idx"
    build([src], idx_dir, StubEmbedder, embedder_name="stub")
    s = Searcher.__new__(Searcher)
    s.index_dir, s.cfg, s.judge = idx_dir, default_config(top_k=top_k), backend
    s.index = Index(idx_dir)
    s.dense = DenseSearch(StubEmbedder(), s.index.vectors)
    return s


def test_one_pass_equals_round0_of_the_full_run(tmp_path):
    from test_smoke import TINY, StubBackend, _question
    from llavrag.onepass import from_full_run
    full_b, one_b = StubBackend(), StubBackend()
    s = _stub_searcher(tmp_path, TINY, full_b)
    for i in (0, 2, 5):
        full_b.requests.clear()
        s.judge = full_b
        res = s.search(_question(i), log_states=True)
        s.judge = one_b
        one_b.requests.clear()
        one = s.one_pass(_question(i))
        assert one["pool"] == res["trace"]["r0"]                    # same pool, same order, same p
        assert one["state"] == res["states"][0]["state"]            # question-only state
        assert one_b.requests == full_b.requests[:1]                # = the first judge request of the full run
        assert one["judgments"] == len(res["trace"]["r0"]) < res["judgments"]
        assert [r["passage_id"] for r in one["results"]] == [r["passage_id"] for r in from_full_run(res, s.index, 10)]
        assert one["tier"] == "one-pass" and len(one["results"]) == 10


def test_compare_adds_round0_ranking_from_the_same_run(tmp_path):
    from llavrag import demo
    s = _stub_searcher(tmp_path, demo.sample_dir(), scripted_judge(0.03), top_k=3)
    res = s.compare(demo.SHOWCASE["question"], top_k=3)
    assert "trace" not in res and "states" not in res
    assert [demo._name(r) for r in res["one_pass"]] == ["projects.txt", "travel-policy.md", "rotterdam-pilot.pdf"]
    assert "org-chart.docx" in [demo._name(r) for r in res["results"]]


def test_search_cli_one_pass_and_compare(tmp_path, monkeypatch, capsys):
    from llavrag import demo, engine
    from llavrag.cli import main
    from llavrag.search import default_config
    s = _stub_searcher(tmp_path, demo.sample_dir(), scripted_judge(0.03))
    s.close = lambda: None
    monkeypatch.setattr(engine, "Searcher", lambda *a, **k: setattr(s, "cfg", default_config(**k["config_overrides"])) or s)
    main(["search", "--compare", "-k", "3", demo.SHOWCASE["question"]])
    out = capsys.readouterr().out
    assert "One search pass (round 0 of the same run" in out and "llavRAG adds: rank" in out and "org-chart" in out
    main(["search", "--one-pass", "--json", "-k", "3", demo.SHOWCASE["question"]])
    r = json.loads(capsys.readouterr().out)
    assert r["tier"] == "one-pass" and [demo._name(x) for x in r["results"]][2] == "rotterdam-pilot.pdf"
    with pytest.raises(SystemExit):
        main(["search", "--one-pass", "--compare", "q"])          # mutually exclusive


def test_pilot_scores_own_questions(tmp_path, monkeypatch, capsys):
    from llavrag import demo, engine
    from llavrag.cli import main
    s = _stub_searcher(tmp_path, demo.sample_dir(), scripted_judge(0.03))
    s.close = lambda: None
    monkeypatch.setattr(engine, "Searcher", lambda *a, **k: s)
    qf = tmp_path / "pilot.jsonl"
    qf.write_text("\n".join(json.dumps(x) for x in [
        {"question": demo.SHOWCASE["question"], "expect": ["projects.txt", "org-chart.docx", "travel-policy.md"]},
        {"question": "Which office handles the battery supplier of Project Osprey?", "expect": ["projects.txt", "vendors.html"]},
        {"question": "Who is the COO?", "expect": ["org-chart.docx", "no-such-file.pdf"]},
        {"question": "Which policy section covers booking?", "expect": [{"file": "travel-policy.md", "contains": "travel desk"}]},
        {"question": "Which policy section covers booking?", "expect": [{"file": "travel-policy.md", "contains": "no such phrase"}]},
    ]) + "\n# comment lines are skipped\n")
    with pytest.raises(SystemExit) as e:
        main(["pilot", str(qf), "-k", "3"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert re.search(r"^\s+1\s+2/3\s+3/3\s+\+ Who approves", out, re.M)
    assert "Every needed source in the top 3:  one pass 0 of 5 questions, llavRAG 1 of 5" in out
    assert "llavRAG found more on 2 question(s), fewer on 0 (+ = 1, 3)" in out
    assert "Win 1: Who approves" in out and "org-chart.docx: llavRAG rank" in out
    assert re.search(r"one pass: p=0\.030, rank \d, outside its top 3", out)
    assert "not in the index (check the names): no-such-file.pdf" in out
    with pytest.raises(SystemExit):
        main(["pilot", str(qf), "-k", "3", "--json"])
    rep = json.loads(capsys.readouterr().out)
    assert rep["summary"]["wins"] == [1, 3] and rep["summary"]["files_found"]["needed"] == 9
    assert rep["rows"][4]["expect"] == ['travel-policy.md ("no such phrase")'] and rep["rows"][4]["llavrag"]["found"] == 0
    assert rep["rows"][0]["one_pass"]["ranks"][1] is None and rep["rows"][0]["llavrag"]["all"]


def test_pilot_input_errors(tmp_path):
    from llavrag.pilot import file_match, load_questions
    bad = tmp_path / "b.jsonl"
    bad.write_text('{"question": "x"}\n')
    with pytest.raises(SystemExit, match="expect"):
        load_questions(str(bad))
    assert file_match("/a/docs/hr/policy.md", "hr/policy.md") and file_match("/a/docs/hr/policy.md", "policy.md")
    assert file_match("/a/docs/hr/Policy.MD", "./hr/policy.md") and not file_match("/a/docs/hr/policy.md", "r/policy.md")


def test_doctor_warns_loudly_without_calib(tmp_path, monkeypatch):
    from llavrag import doctor
    _models_present(tmp_path, monkeypatch)
    (tmp_path / "judge" / "calib.json").unlink()
    _fake_machine(monkeypatch)
    st = {c["name"]: c for c in doctor.collect(network=False)["checks"]}
    assert st["calibration"]["status"] == "warn" and "no Platt mapping" in st["calibration"]["detail"]
    assert "llavrag download judge" in st["calibration"]["fix"]


def test_judge_engine_prints_calib_warning(tmp_path, monkeypatch, capsys):
    from llavrag import judge
    class Fake:
        def __init__(self, *a, **k):
            self.tok, self.label = None, "fake"
    monkeypatch.setattr(judge, "MLXBackend", Fake)
    monkeypatch.setattr(judge, "TorchBackend", Fake)
    e = judge.JudgeEngine(tmp_path, "cpu")
    assert e.calib is None and e.calib_missing.endswith("calib.json")
    assert "llavrag WARNING" in capsys.readouterr().err
    (tmp_path / "calib.json").write_text(json.dumps({"rounds": [1.0, 0.0]}))
    e = judge.JudgeEngine(tmp_path, "cpu")
    assert e.calib and e.calib_missing is None and "WARNING" not in capsys.readouterr().err
