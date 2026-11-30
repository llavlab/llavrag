# Security policy

## Reporting a vulnerability

Please report security problems privately, not in a public issue:

- by email to **llachat.co@gmail.com** (subject "llavrag security"), or
- through GitHub's private vulnerability reporting: the **Security** tab of github.com/llavlab/llavrag, then
  "Report a vulnerability".

Include the llavrag version (`llavrag --version`), your platform, and the steps or files that reproduce the problem.
We will acknowledge the report, keep you informed while we work on a fix, and credit you in the release notes unless
you prefer otherwise.

## Supported versions

| version | supported |
|---|---|
| 0.3.x | yes |
| earlier (internal builds, never released) | no |

## What the package sends over the network

- **Model download.** `llavrag download` (or the first `index` / `search` without local weights) fetches the judge
  and the embedder from the URLs in `src/llavrag/manifests/` (Hugging Face), or from the `LLAVRAG_JUDGE_URL` /
  `LLAVRAG_EMBED_URL` you set, and checks every file's sha256.
- **A judge endpoint of your own, only if you configure one** (`--judge https://...`): each judge request sends the
  question, the evidence passages found so far and the candidate passages (titles and text) to that URL, with the
  bearer token from `LLAVRAG_JUDGE_API_KEY` if set. https is required except for localhost, and redirects are never
  followed.

Nothing else leaves the machine: indexing, search and the MCP server run locally, and the tests make no network
calls. The README's [Security](README.md#security) section covers untrusted passage text, symbolic links, file-size
caps and file permissions.
