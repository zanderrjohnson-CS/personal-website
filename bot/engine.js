/*
 * Zander's chess bot, running in the browser (Web Worker).
 *
 * A JavaScript port of github.com/zanderrjohnson-CS/ChessGame:
 *   1. Intuition:   the policy network (6 residual blocks, 27.6M parameters)
 *                   ranks every legal move.
 *   2. Calculation: alpha-beta search (4 plies + capture search) checks them.
 *   Moves within TIE_MARGIN centipawns of the best are decided by the network.
 *
 * The network's weights are stored as 8-bit integers (one scale per output
 * channel) so the download is 28 MB instead of 110 MB.
 */
importScripts("chess.js");

const SEARCH_TIME_MS = 2500;
const SEARCH_MAX_DEPTH = 4;
const MATE_SCORE = 100000;
const INF = 10 * MATE_SCORE;
const TIE_MARGIN = 25;

/* ------------------------------------------------------------------ */
/* Neural network                                                      */
/* ------------------------------------------------------------------ */
let NET = null;

// Streams a file and reports progress against its known decoded size.
// (Content-Length can't be used: GitHub Pages gzips responses, so it is the compressed size.)
async function fetchWithProgress(url, expectedBytes, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error("Could not load " + url);
  if (!res.body) return new Uint8Array(await res.arrayBuffer());
  const chunks = [];
  let got = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress(Math.min(1, got / expectedBytes));
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

async function loadNet() {
  const meta = await (await fetch("model.json")).json();
  const scales = new Float32Array(await (await fetch("scales.f32")).arrayBuffer());
  const lastL = meta.layers[meta.layers.length - 1];
  const raw = await fetchWithProgress("weights.i8", lastL.q + lastL.out * lastL.inp, p => postMessage({ type: "progress", value: p }));
  if (raw.length !== lastL.q + lastL.out * lastL.inp) throw new Error("weights file is incomplete");
  const w = new Int8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  const layers = {};
  for (const L of meta.layers) {
    layers[L.name] = {
      out: L.out, inp: L.inp, k: L.k,
      w: w.subarray(L.q, L.q + L.out * L.inp),
      scale: scales.subarray(L.f, L.f + L.out),
      bias: scales.subarray(L.f + L.out, L.f + 2 * L.out),
    };
  }
  const moveIndex = new Map(meta.moves.map((m, i) => [m, i]));
  NET = { layers, moveIndex, params: meta.params };
}

// im2col buffer for 3x3 convs on an 8x8 board: (channels*9) x 64
function im2col(x, C, k) {
  if (k === 1) return x;
  const cols = new Float32Array(C * 9 * 64);
  let row = 0;
  for (let c = 0; c < C; c++) {
    const base = c * 64;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const o = row * 64;
        for (let y = 0; y < 8; y++) {
          const sy = y + dy;
          if (sy < 0 || sy > 7) continue;
          for (let xx = 0; xx < 8; xx++) {
            const sx = xx + dx;
            if (sx < 0 || sx > 7) continue;
            cols[o + y * 8 + xx] = x[base + sy * 8 + sx];
          }
        }
        row++;
      }
    }
  }
  return cols;
}

function conv(x, L, relu, residual) {
  const C = L.inp / (L.k * L.k);
  const cols = im2col(x, C, L.k);
  const out = new Float32Array(L.out * 64);
  const acc = new Float32Array(64);
  const K = L.inp, w = L.w;
  for (let o = 0; o < L.out; o++) {
    acc.fill(0);
    const wo = o * K;
    for (let k = 0; k < K; k++) {
      const wv = w[wo + k];
      if (wv === 0) continue;
      const ck = k * 64;
      for (let p = 0; p < 64; p++) acc[p] += wv * cols[ck + p];
    }
    const s = L.scale[o], b = L.bias[o], oo = o * 64;
    for (let p = 0; p < 64; p++) {
      let v = acc[p] * s + b;
      if (residual) v += residual[oo + p];
      out[oo + p] = relu && v < 0 ? 0 : v;
    }
  }
  return out;
}

function dense(x, L, relu) {
  const out = new Float32Array(L.out);
  const K = L.inp, w = L.w;
  for (let o = 0; o < L.out; o++) {
    let a = 0;
    const wo = o * K;
    for (let k = 0; k < K; k++) a += w[wo + k] * x[k];
    let v = a * L.scale[o] + L.bias[o];
    out[o] = relu && v < 0 ? 0 : v;
  }
  return out;
}

function forward(input) {
  const Ls = NET.layers;
  let x = conv(input, Ls.c0, true);
  for (let i = 0; i < 6; i++) {
    const h = conv(x, Ls["b" + i + "a"], true);
    x = conv(h, Ls["b" + i + "b"], true, x);
  }
  x = conv(x, Ls.pc, true);
  x = dense(x, Ls.fc1, true);
  return dense(x, Ls.fc2, false);
}

// 16x8x8 encoding, same as board_to_tensor() in chess_model.py
const CH = { p: 0, n: 1, b: 2, r: 3, q: 4, k: 5 };
function boardToTensor(game) {
  const t = new Float32Array(16 * 64);
  const b = game.board(); // row 0 = rank 8, matching "row = 7 - rank"
  for (let r = 0; r < 8; r++)
    for (let c = 0; c < 8; c++) {
      const pc = b[r][c];
      if (pc) t[(CH[pc.type] + (pc.color === "b" ? 6 : 0)) * 64 + r * 8 + c] = 1;
    }
  const f = game.fen().split(" ");
  if (f[1] === "w") t.fill(1, 12 * 64, 13 * 64);
  if (/[KQ]/.test(f[2])) t.fill(1, 13 * 64, 14 * 64);
  if (/[kq]/.test(f[2])) t.fill(1, 14 * 64, 15 * 64);
  if (f[3] !== "-") {
    const col = f[3].charCodeAt(0) - 97, rank = +f[3][1];
    t[15 * 64 + (8 - rank) * 8 + col] = 1;
  }
  return t;
}

/* ------------------------------------------------------------------ */
/* Hand-written evaluation (evaluate.py)                                */
/* ------------------------------------------------------------------ */
const VAL = { p: 100, n: 320, b: 330, r: 500, q: 900, k: 0 };
const PST = {
  p: [0,0,0,0,0,0,0,0,50,50,50,50,50,50,50,50,10,10,20,30,30,20,10,10,5,5,10,25,25,10,5,5,0,0,0,20,20,0,0,0,5,-5,-10,0,0,-10,-5,5,5,10,10,-20,-20,10,10,5,0,0,0,0,0,0,0,0],
  n: [-50,-40,-30,-30,-30,-30,-40,-50,-40,-20,0,0,0,0,-20,-40,-30,0,10,15,15,10,0,-30,-30,5,15,20,20,15,5,-30,-30,0,15,20,20,15,0,-30,-30,5,10,15,15,10,5,-30,-40,-20,0,5,5,0,-20,-40,-50,-40,-30,-30,-30,-30,-40,-50],
  b: [-20,-10,-10,-10,-10,-10,-10,-20,-10,0,0,0,0,0,0,-10,-10,0,5,10,10,5,0,-10,-10,5,5,10,10,5,5,-10,-10,0,10,10,10,10,0,-10,-10,10,10,10,10,10,10,-10,-10,5,0,0,0,0,5,-10,-20,-10,-10,-10,-10,-10,-10,-20],
  r: [0,0,0,0,0,0,0,0,5,10,10,10,10,10,10,5,-5,0,0,0,0,0,0,-5,-5,0,0,0,0,0,0,-5,-5,0,0,0,0,0,0,-5,-5,0,0,0,0,0,0,-5,-5,0,0,0,0,0,0,-5,0,0,0,5,5,0,0,0],
  q: [-20,-10,-10,-5,-5,-10,-10,-20,-10,0,0,0,0,0,0,-10,-10,0,5,5,5,5,0,-10,-5,0,5,5,5,5,0,-5,0,0,5,5,5,5,0,-5,-10,5,5,5,5,5,0,-10,-10,0,5,0,0,0,0,-10,-20,-10,-10,-5,-5,-10,-10,-20],
  k: [-30,-40,-40,-50,-50,-40,-40,-30,-30,-40,-40,-50,-50,-40,-40,-30,-30,-40,-40,-50,-50,-40,-40,-30,-30,-40,-40,-50,-50,-40,-40,-30,-20,-30,-30,-40,-40,-30,-30,-20,-10,-20,-20,-20,-20,-20,-20,-10,20,20,0,0,0,0,20,20,20,30,10,0,0,10,30,20],
};

function evaluate(F) {
  const b = F.board();
  let s = 0;
  for (let i = 0; i < 120; i++) {
    if (i & 0x88) { i += 7; continue; }
    const pc = b[i];
    if (!pc) continue;
    const r = i >> 4, c = i & 7; // r = 0 is rank 8
    if (pc.color === "w") s += VAL[pc.type] + PST[pc.type][r * 8 + c];
    else s -= VAL[pc.type] + PST[pc.type][(7 - r) * 8 + c];
  }
  return F.turn() === "w" ? s : -s;
}

/* ------------------------------------------------------------------ */
/* Alpha-beta search (search.py)                                        */
/* ------------------------------------------------------------------ */
// chess.js move flag bits
const CAPTURE = 2, EP = 8, PROMO = 16;
function orderKey(m) {
  const victim = m.flags & EP ? 100 : (m.captured ? VAL[m.captured] : 0);
  return victim * 10 - VAL[m.piece] + (m.promotion ? VAL[m.promotion] : 0);
}
// MVV-LVA: captures and promotions first, best victim / cheapest attacker first
function ordered(ms) {
  for (const m of ms) { m._t = (m.flags & (CAPTURE | EP | PROMO)) ? 1 : 0; m._k = orderKey(m); }
  return ms.sort((a, b) => (b._t - a._t) || (b._k - a._k));
}

class Timeout extends Error {}

class Searcher {
  constructor(timeMs) { this.timeMs = timeMs; this.nodes = 0; }
  tick() {
    this.nodes++;
    if ((this.nodes & 255) === 0 && performance.now() > this.deadline) throw new Timeout();
  }
  // Draw by insufficient material, fifty-move rule, or threefold repetition.
  // (Stalemate is handled where moves are generated.)
  isDraw(F) {
    const hm = F.halfMoves();
    if (hm >= 100) return true;
    if (F.insufficient()) return true;
    if (hm < 4) return false; // a position can only repeat after 4 reversible plies
    const k = F.key(), h = this.history;
    let n = 0;
    for (let i = h.length - 1; i >= 0 && i >= h.length - hm; i--) if (h[i] === k) n++;
    return n >= 2;
  }
  quiescence(F, alpha, beta) {
    this.tick();
    const stand = evaluate(F);
    if (stand >= beta) return beta;
    if (stand > alpha) alpha = stand;
    for (const m of ordered(F.gen())) {
      if (!m._t) break;
      F.make(m);
      const s = -this.quiescence(F, -beta, -alpha);
      F.undo();
      if (s >= beta) return beta;
      if (s > alpha) alpha = s;
    }
    return alpha;
  }
  negamax(F, depth, alpha, beta, ply) {
    this.tick();
    const moves = F.gen();
    if (moves.length === 0) return F.inCheck() ? -MATE_SCORE + ply : 0;
    if (this.isDraw(F)) return 0;
    if (depth === 0) return this.quiescence(F, alpha, beta);
    let best = -INF;
    this.history.push(F.halfMoves() >= 3 ? F.key() : "");
    try {
      for (const m of ordered(moves)) {
        F.make(m);
        const s = -this.negamax(F, depth - 1, -beta, -alpha, ply + 1);
        F.undo();
        if (s > best) best = s;
        if (s > alpha) alpha = s;
        if (alpha >= beta) break;
      }
    } finally { this.history.pop(); }
    return best;
  }
  // Iterative deepening; returns [[move, score|null], ...] for the deepest finished depth.
  run(F, rootMoves, maxDepth, history) {
    this.deadline = performance.now() + this.timeMs;
    this.history = history.slice();
    this.history.push(F.key());
    let completed = rootMoves.map(m => [m, 0]), depthDone = 0;
    const startPlies = F.plies();
    for (let depth = 1; depth <= maxDepth; depth++) {
      const results = [];
      let alpha = -INF;
      try {
        for (const m of rootMoves) {
          F.make(m);
          const floor = alpha - TIE_MARGIN;
          const s = -this.negamax(F, depth - 1, -INF, -floor, 1);
          F.undo();
          results.push([m, s > floor ? s : null]);
          if (s > alpha) alpha = s;
        }
      } catch (e) {
        if (!(e instanceof Timeout)) throw e;
        while (F.plies() > startPlies) F.undo(); // take back the moves the interrupted search left on the board
        break;
      }
      completed = results;
      depthDone = depth;
      rootMoves = results.slice().sort((a, b) => sortKey(b) - sortKey(a)).map(r => r[0]);
      if (Math.max(...results.filter(r => r[1] !== null).map(r => r[1])) >= MATE_SCORE - 100) break;
    }
    return [completed, depthDone];
  }
}
const sortKey = r => (r[1] === null ? -INF : r[1]);

/* ------------------------------------------------------------------ */
/* choose_move (move_select.py)                                         */
/* ------------------------------------------------------------------ */
function chooseMove(fen, history) {
  const game = new Chess(fen);
  const F = game._fast;
  const t0 = performance.now();
  const logits = forward(boardToTensor(game));
  const netMs = performance.now() - t0;
  const sanOf = new Map(game.moves({ verbose: true }).map(m => [m.from + m.to + (m.promotion || ""), m.san]));
  const uci = m => F.algebraic(m.from) + F.algebraic(m.to) + (m.promotion || "");
  // Underpromotions have no slot: they go last, but the search still checks them.
  const ranked = F.gen().map(m => {
    const u = uci(m);
    const idx = m.promotion && m.promotion !== "q" ? undefined : NET.moveIndex.get(u.slice(0, 4));
    return { m, u, score: idx === undefined ? -Infinity : logits[idx] };
  }).sort((a, b) => b.score - a.score);
  // softmax over legal moves, to show how confident the network is
  const mx = ranked[0].score;
  let z = 0;
  for (const r of ranked) { r.p = isFinite(r.score) ? Math.exp(r.score - mx) : 0; z += r.p; }
  for (const r of ranked) r.p /= z;
  const policyRank = new Map(ranked.map((r, i) => [r.m, i]));

  const searcher = new Searcher(SEARCH_TIME_MS);
  const [results, depth] = searcher.run(F, ranked.map(r => r.m), SEARCH_MAX_DEPTH, history);
  const best = Math.max(...results.filter(r => r[1] !== null).map(r => r[1]));
  const near = results.filter(r => r[1] !== null && r[1] > best - TIE_MARGIN);
  near.sort((a, b) => policyRank.get(a[0]) - policyRank.get(b[0]));
  const [choice, score] = near[0];
  const u = uci(choice);
  return {
    move: { from: u.slice(0, 2), to: u.slice(2, 4), promotion: choice.promotion },
    san: sanOf.get(u),
    score, depth, nodes: searcher.nodes,
    netMs: Math.round(netMs),
    policyRank: policyRank.get(choice) + 1,
    top: ranked.slice(0, 3).map(r => ({ san: sanOf.get(r.u), p: r.p })),
  };
}

onmessage = async e => {
  const d = e.data;
  try {
    if (d.type === "init") {
      if (!NET) await loadNet();
      postMessage({ type: "ready", params: NET.params });
    } else if (d.type === "move") {
      postMessage({ type: "move", id: d.id, ...chooseMove(d.fen, d.history || []) });
    }
  } catch (err) {
    postMessage({ type: "error", message: String(err && err.message || err) });
  }
};
