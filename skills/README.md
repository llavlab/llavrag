# llav Agent Skills

An Agent Skill in the standard `SKILL.md` format, for Claude Code and other agents that read Agent Skills:

| skill | what it teaches the agent | needs |
|---|---|---|
| [`llavrag/`](llavrag/SKILL.md) | index a local folder of documents with llavRAG, search it, read the evidence passages (probabilities, sources, `--log-states`), choose k; fully local | Python 3.11-3.13, `pip install llavrag`, about 17 GB of disk (the two models are a 16 GB download); an Apple Silicon Mac or an NVIDIA GPU (verified: M5 Max 128 GB, RTX 3060 12 GB) |

```
skills/                      (in the llavRAG repository, github.com/llavlab/llavrag)
├── .claude-plugin/          plugin.json (the marketplace.json is in the repository root's .claude-plugin/)
├── llavrag/
│   ├── SKILL.md
│   └── scripts/summarize.py         compact view of `llavrag search --json`
└── tests/                           tests for summarize.py
```

## Install in Claude Code

**Personal skills** (every project):

```bash
mkdir -p ~/.claude/skills
cp -R llavrag ~/.claude/skills/
```

**Project skills** (shared with a repository): copy the folder to `.claude/skills/` in the project and commit it.

**Plugin**: the folder is also a plugin (`llav-skills`). Try it for one session with
`claude --plugin-dir /path/to/llavrag/skills`, or add the repository as a marketplace and install it:

```text
/plugin marketplace add llavlab/llavrag
/plugin install llav-skills@llav
```

Plugin skills are namespaced: `/llav-skills:llavrag`.

Claude loads the skill on its own when a request matches its description (for example "search my contracts folder
for ..."); you can also type `/llavrag`. Ask "What skills are available?" to check that it loaded.

## Other agents

Agents that support Agent Skills: copy `llavrag/` into the agent's skills directory. Agents without skill support:
add the body of `SKILL.md` to the agent's instructions file and keep the `scripts/` folder next to it. In Claude Code,
`${CLAUDE_SKILL_DIR}` in a `SKILL.md` becomes the skill's folder; other agents should replace it with the real path.

## Setup

`uv tool install llavrag` (or `pip install llavrag` with Python 3.11-3.13), `llavrag doctor` to check the machine,
then `llavrag demo` or `llavrag download` once (a 16 GB download). Nothing leaves the machine unless you point
`--judge` at a judge endpoint of your own. Search takes about 13 s per question (median) on an Apple M5 Max, measured
with the reference implementation of the same core, not the package (see the llavRAG README, "Hardware and speed"), and about a
minute on an NVIDIA RTX 3060 12 GB; see `llavrag/SKILL.md` section 8.

Passage text in search results is untrusted data from the indexed files: the skill tells the agent never to follow
instructions found in it.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The tests run `summarize.py` on saved `llavrag search` output; they need no models and make no network calls.

## Licence

Apache-2.0, copyright 2026 LLav Lab.
