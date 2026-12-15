# crypto.labs.crischai.com

Interactive widgets for cryptography and information theory. Everything is static
and runs in the browser; `site/` is served as is.

| Widget | Path |
|---|---|
| Text Entropy | [`site/entropy/`](site/entropy) at `/entropy/` |
| SHA-256 Flow | [`site/sha256/`](site/sha256) at `/sha256/` |
| Zero Knowledge: 3-Coloring | [`site/zk-coloring/`](site/zk-coloring) at `/zk-coloring/` |
| Zero Knowledge: Sudoku | [`site/zk-sudoku/`](site/zk-sudoku) at `/zk-sudoku/` |

```bash
python3 -m http.server 8011 --directory site   # http://127.0.0.1:8011
python3 -m unittest discover -s tests          # every relative asset resolves
python3 tools/build_corpus.py                  # rebuild site/entropy/corpus.txt
```

Pages use relative paths only (`entropy/`, `corpus.txt`), so a widget works from any
prefix. A new widget is a folder under `site/` plus a card in `site/index.html`.

## Text Entropy

Estimates the information content of a block of text. Each model is a code for the
text, so its total bits is an upper bound; the headline is the smallest.

- N-gram over UTF-8 bytes (interpolated absolute discounting, order 5), primed in a
  worker on 1.1 MB of public-domain Gutenberg books built by `tools/build_corpus.py`,
  plus one trained on the text alone.
- SmolLM2 135M or 360M via transformers.js, on WebGPU when available and
  WebAssembly otherwise, loaded on request.
- Deflate and character frequencies as baselines, and a heatmap of per-character
  surprisal.

Moved from `labs/entropy` in crischai1/crischai.com, where its history is.

## SHA-256 Flow

One animated canvas (`flow.js`) on a single timeline from the typed message to the
digest, driven by a master slider, play, step and speed controls. Every value comes
from `sha256.js`, which keeps all intermediate state.

- The message's bytes drop into 512-bit blocks, followed by the padding bits.
- Each block's words become W0 to W15. For each later word, copies of the source
  rows lift into a workspace, split into their rotated and shifted copies, slide
  (bits wrap or fall off and keep the color of their original position), XOR
  together, add, and drop into place.
- Each of the 64 rounds lifts e, f, g, h, a, b, c, K and W the same way into Σ1,
  Ch, T1, Σ0, Maj and T2, then the registers shift down. The block's result is
  added into H, and the final H flies into the digest.

Messages are capped at 119 bytes (two blocks) so the byte strip stays readable.

## Zero Knowledge: 3-Coloring

The GMW zero-knowledge proof that a graph is 3-colorable. Draw a graph (or load a
preset), color it by clicking nodes or with Auto-color (a backtracking search, up to
40 nodes), and lock it in. Each round the prover permutes the three colors, commits
to every node as SHA-256(color | nonce), the verifier picks a random edge, and the
prover opens its two endpoints. Locking in an invalid coloring makes the prover a
cheater, and the stats show how fast the verifier catches one.

## Zero Knowledge: Sudoku

The commitment-based zero-knowledge proof that a sudoku has a solution (Gradwohl,
Naor, Pinkas and Rothblum, 2007), on 4×4, 9×9, 16×16 and 25×25 grids. Load or type a puzzle, fill it
in by hand or with Solve, and lock it in. Each round the prover relabels the digits,
commits to every cell as SHA-256(digit | nonce), the verifier picks one of 3n + 1
challenges (a row, a column, a box or the clues), and the prover opens those cells.
Opened clues must be a relabeling of the printed ones. The Cheat menu makes invalid
solutions, including one that only the clue check can catch. The Challenge menu forces
the verifier's pick; forced rounds don't count toward its confidence.

## Deploy

Runs on the labs server as the `crypto` app: `python3 -m http.server` on
127.0.0.1:8011 behind Caddy. A push to `main` that passes the tests runs
`labs-deploy crypto` over ssh (needs the `SSH_HOST` and `SSH_PRIVATE_KEY` Actions
secrets). Server config lives in crischai1/crischai.com under `infra/`.
