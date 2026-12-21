# Personal website

Zander Johnson's personal site. Hosted with GitHub Pages from the `main` branch.

Edit the `LICHESS_BOT`, `ROLES` and `MARQUEE` constants near the top of the script in `index.html` to change links and text.

## The chess bot (`bot/`)

The "Can you beat my bot?" board runs [ChessGame](https://github.com/zanderrjohnson-CS/ChessGame) entirely in the browser, in a Web Worker:

- `engine.js`: the policy network forward pass, the hand-written evaluation and the alpha-beta search (a port of `move_select.py`, `search.py` and `evaluate.py`).
- `weights.i8`, `scales.f32`, `model.json`: the trained network (27.6M parameters), with BatchNorm folded into the convolutions and weights stored as 8-bit integers with one scale per output channel (28 MB instead of 110 MB).
- `chess.js`: chess.js 0.10.3 (BSD-2-Clause) for move generation, with a small `_fast` API added for the search.
- `tools/`: the scripts that made the weight files from `policy_net.pt` (numpy only, no PyTorch needed). Run `convert.py policy_net.pt out.onnx`, then `export_js.py bot/`.
