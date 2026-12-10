# crypto.labs.crischai.com

Interactive widgets for cryptography and information theory. Everything is static
and runs in the browser; `site/` is served as is.

| Widget | Path |
|---|---|
| Text Entropy | [`site/entropy/`](site/entropy) at `/entropy/` |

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

## Deploy

Runs on the labs server as the `crypto` app: `python3 -m http.server` on
127.0.0.1:8011 behind Caddy. A push to `main` that passes the tests runs
`labs-deploy crypto` over ssh (needs the `SSH_HOST` and `SSH_PRIVATE_KEY` Actions
secrets). Server config lives in crischai1/crischai.com under `infra/`.
