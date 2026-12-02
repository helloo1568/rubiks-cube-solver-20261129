// EmberSolver — a two-phase Rubik's Cube solver with iterative-deepening length search.
//
// Reads every instance under the input directory (<id>/cube.txt, a 54-letter facelet string in
// Kociemba's order U, R, F, D, L, B) and writes <id>/solution.txt under the output directory:
// a move string in the half-turn metric that solves the cube, as short as the search can make it.
//
// Method: Kociemba's two-phase algorithm over cubie coordinates (twist, flip, slice position for
// phase 1; corner permutation, UD-edge permutation and slice permutation for phase 2), with
// BFS pruning tables for both phases — phase 1 takes the max of all three pairwise tables
// (twist x slice, flip x slice, twist x flip) — and an outer loop that re-searches with a length
// limit one below the best solution so far (the min2phase idea). Improvement budget flows in
// rounds: a lane whose search runs out of budget retries with whatever the lanes that proved
// their floor released, so the nodes concentrate on the decompositions still in play. All budgets
// are node counts, never the clock, so two runs of the same input write byte-identical outputs.
//
// Local run on the practice set:
//   mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Cubie model. Corners URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB; edges UR, UF, UL, UB, DR, DF, DL,
// DB, FR, FL, BL, BR. A move number is face * 3 + power (0 clockwise, 1 half, 2 counter-clockwise)
// with faces in the order U, R, F, D, L, B. The six quarter turns below are the definition of the
// cube's notation (the same cubie permutations the generator and checker share).
// ---------------------------------------------------------------------------
const FACES = 'URFDLB';
const QUARTER = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

/** a * b: the cube a followed by the move (or cube) b, in the checker's composition order. */
function multiply(a, b) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let to = 0; to < 8; to++) {
    const from = b.cp[to];
    cp[to] = a.cp[from];
    co[to] = (a.co[from] + b.co[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = b.ep[to];
    ep[to] = a.ep[from];
    eo[to] = (a.eo[from] + b.eo[to]) % 2;
  }
  return { cp, co, ep, eo };
}

const IDENTITY = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
const MOVE_CUBES = [];
for (let face = 0; face < 6; face++) {
  const q = QUARTER[face];
  const h = multiply(q, q);
  const p = multiply(h, q);
  MOVE_CUBES.push(q, h, p);
}

// Facelet order (Kociemba's net) — the definition of cube.txt, shared with the checker.
const f9 = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [f9('U', 9), f9('R', 1), f9('F', 3)], [f9('U', 7), f9('F', 1), f9('L', 3)],
  [f9('U', 1), f9('L', 1), f9('B', 3)], [f9('U', 3), f9('B', 1), f9('R', 3)],
  [f9('D', 3), f9('F', 9), f9('R', 7)], [f9('D', 1), f9('L', 9), f9('F', 7)],
  [f9('D', 7), f9('B', 9), f9('L', 7)], [f9('D', 9), f9('R', 9), f9('B', 7)],
];
const EDGE_FACELET = [
  [f9('U', 6), f9('R', 2)], [f9('U', 8), f9('F', 2)], [f9('U', 4), f9('L', 2)], [f9('U', 2), f9('B', 2)],
  [f9('D', 6), f9('R', 8)], [f9('D', 2), f9('F', 8)], [f9('D', 4), f9('L', 8)], [f9('D', 8), f9('B', 8)],
  [f9('F', 6), f9('R', 4)], [f9('F', 4), f9('L', 6)], [f9('B', 6), f9('L', 4)], [f9('B', 4), f9('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

/** The cubie cube a facelet string names, or null when it names none. */
function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  const seenC = new Set(), seenE = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const want = s[CORNER_FACELET[i][ori]] + s[CORNER_FACELET[i][(ori + 1) % 3]] + s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.indexOf(want);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j); cp[i] = j; co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.indexOf(a + b), o = 0;
    if (j < 0) { j = EDGE_COLOR.indexOf(b + a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j); ep[i] = j; eo[i] = o;
  }
  return { cp, co, ep, eo };
}

// ---------------------------------------------------------------------------
// Whole-cube rotations, used as extra solver views: a rotated cube's two-phase decomposition uses
// a different slice (the UD slice of the rotated frame is another physical slice of the cube), so
// its length floor differs. A view is built on facelet geometry: every facelet gets a 3D point and
// outward normal from its face's frame; a rotation permutes facelets, the centres' new colours give
// a relabelling that puts the centres back in place, and faceBack maps a rotated-frame face back to
// the original face a solution's moves must be re-expressed in.
// ---------------------------------------------------------------------------
const FACE_FRAMES = [
  (r, c) => [[c - 1, 1, r - 1], [0, 1, 0]],   // U: its bottom row borders F
  (r, c) => [[1, 1 - r, 1 - c], [1, 0, 0]],   // R: its left column borders F
  (r, c) => [[c - 1, 1 - r, 1], [0, 0, 1]],   // F
  (r, c) => [[c - 1, -1, 1 - r], [0, -1, 0]], // D: its top row borders F
  (r, c) => [[-1, 1 - r, c - 1], [-1, 0, 0]], // L: its right column borders F
  (r, c) => [[1 - c, 1 - r, -1], [0, 0, -1]], // B: its left column borders R
];
const FACELET_GEO = [];
for (let f = 0; f < 6; f++) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) FACELET_GEO.push(FACE_FRAMES[f](r, c));
const GEO_INDEX = new Map(FACELET_GEO.map((g, i) => [g[0].join(',') + '|' + g[1].join(','), i]));

function buildView(rot) {
  const srcOf = new Array(54);
  for (let j = 0; j < 54; j++) {
    const [p, n] = FACELET_GEO[j];
    srcOf[GEO_INDEX.get(rot(p).join(',') + '|' + rot(n).join(','))] = j;
  }
  return (s) => {
    const t = srcOf.map((j) => s[j]).join('');
    const relabel = {};
    const faceBack = new Array(6);
    for (let X = 0; X < 6; X++) {
      const centre = t[9 * X + 4];
      relabel[centre] = FACES[X];
      faceBack[X] = FACES.indexOf(centre);
    }
    return { str: t.split('').map((ch) => relabel[ch]).join(''), faceBack };
  };
}
const ROT_VIEWS = [
  null, // identity
  buildView(([x, y, z]) => [-y, x, z]), // about the F axis: the UD slice becomes the RL slice
  buildView(([x, y, z]) => [x, -z, y]), // about the R axis: the UD slice becomes the FB slice
];

// ---------------------------------------------------------------------------
// Coordinates and their move tables. A coordinate's move table is built by taking a representative
// cubie for every coordinate value, applying each of the 18 moves and reading the coordinate back.
// ---------------------------------------------------------------------------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function permEncode(p, n) {
  let code = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    code += c * FACT[n - 1 - i];
  }
  return code;
}
function permDecode(code, n) {
  const avail = Array.from({ length: n }, (_, i) => i);
  const p = new Array(n);
  for (let i = 0; i < n; i++) {
    const d = Math.floor(code / FACT[n - 1 - i]);
    code -= d * FACT[n - 1 - i];
    p[i] = avail.splice(d, 1)[0];
  }
  return p;
}

const twistOf = (co) => { let t = 0; for (let i = 0; i < 7; i++) t = t * 3 + co[i]; return t; };
const flipOf = (eo) => { let x = 0; for (let i = 0; i < 11; i++) x = x * 2 + eo[i]; return x; };

// Slice position: which 4 of the 12 edge slots hold the slice edges (FR, FL, BL, BR = edges 8..11).
const SLICE_MASKS = [];
const MASK_INDEX = new Int16Array(4096).fill(-1);
for (let mask = 0; mask < 4096; mask++) {
  let bits = 0;
  for (let m = mask; m; m >>= 1) bits += m & 1;
  if (bits === 4) { MASK_INDEX[mask] = SLICE_MASKS.length; SLICE_MASKS.push(mask); }
}
const SLICE_HOME = MASK_INDEX[0b111100000000]; // slice edges in slots 8, 9, 10, 11
const sliceOf = (ep) => {
  let mask = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) mask |= 1 << i;
  return MASK_INDEX[mask];
};

function repCube(over) {
  const c = { cp: IDENTITY.cp.slice(), co: IDENTITY.co.slice(), ep: IDENTITY.ep.slice(), eo: IDENTITY.eo.slice() };
  return Object.assign(c, over);
}
function twistRep(t) {
  const co = new Array(8).fill(0);
  let sum = 0;
  for (let i = 6; i >= 0; i--) { co[i] = t % 3; t = (t / 3) | 0; sum += co[i]; }
  co[7] = (3 - (sum % 3)) % 3;
  return repCube({ co });
}
function flipRep(x) {
  const eo = new Array(12).fill(0);
  let sum = 0;
  for (let i = 10; i >= 0; i--) { eo[i] = x % 2; x = (x / 2) | 0; sum += eo[i]; }
  eo[11] = sum % 2;
  return repCube({ eo });
}
function sliceRep(idx) {
  const mask = SLICE_MASKS[idx];
  const ep = new Array(12);
  let sliceEdge = 8, other = 0;
  for (let i = 0; i < 12; i++) ep[i] = (mask >> i) & 1 ? sliceEdge++ : other++;
  return repCube({ ep });
}

let twistMove, flipMove, sliceMove, cornerMove, udEdgeMove, slicePermMove;
let pruneTS, pruneFS, pruneCSP, pruneESP, pruneTF;
const N_SLICE = 495, N_SP = 24;
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16]; // U U2 U' D D2 D' R2 F2 L2 B2
const P2_SET = new Set(P2_MOVES);

function buildMoveTable(size, rep, extract) {
  const table = new Int32Array(size * 18);
  for (let c = 0; c < size; c++) {
    const cube = rep(c);
    for (let m = 0; m < 18; m++) table[c * 18 + m] = extract(multiply(cube, MOVE_CUBES[m]));
  }
  return table;
}

/** BFS distances from the start index over (coordA x coordB) under the given moves. */
function buildPrune(sizeA, sizeB, tableA, tableB, moves, start) {
  const size = sizeA * sizeB;
  const dist = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  dist[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const cur = queue[head++];
    const a = (cur / sizeB) | 0, b = cur % sizeB;
    const d = dist[cur] + 1;
    const aBase = a * 18, bBase = b * 18;
    for (const m of moves) {
      const nxt = tableA[aBase + m] * sizeB + tableB[bBase + m];
      if (dist[nxt] === 255) { dist[nxt] = d; queue[tail++] = nxt; }
    }
  }
  return dist;
}

function initTables() {
  twistMove = buildMoveTable(2187, twistRep, (c) => twistOf(c.co));
  flipMove = buildMoveTable(2048, flipRep, (c) => flipOf(c.eo));
  sliceMove = buildMoveTable(N_SLICE, sliceRep, (c) => sliceOf(c.ep));
  cornerMove = buildMoveTable(40320, (code) => repCube({ cp: permDecode(code, 8) }), (c) => permEncode(c.cp, 8));
  udEdgeMove = buildMoveTable(40320, (code) => repCube({ ep: [...permDecode(code, 8), 8, 9, 10, 11] }),
    (c) => permEncode(c.ep.slice(0, 8), 8));
  slicePermMove = buildMoveTable(N_SP, (code) => repCube({ ep: [0, 1, 2, 3, 4, 5, 6, 7, ...permDecode(code, 4).map((v) => v + 8)] }),
    (c) => permEncode(c.ep.slice(8).map((v) => v - 8), 4));
  const ALL = Array.from({ length: 18 }, (_, i) => i);
  pruneTS = buildPrune(2187, N_SLICE, twistMove, sliceMove, ALL, SLICE_HOME);
  pruneFS = buildPrune(2048, N_SLICE, flipMove, sliceMove, ALL, SLICE_HOME);
  pruneTF = buildPrune(2187, 2048, twistMove, flipMove, ALL, 0);
  pruneCSP = buildPrune(40320, N_SP, cornerMove, slicePermMove, P2_MOVES, 0);
  pruneESP = buildPrune(40320, N_SP, udEdgeMove, slicePermMove, P2_MOVES, 0);
}

// ---------------------------------------------------------------------------
// Search. A shared node counter enforces the budget: search stops deterministically when it is
// spent, never by the clock.
// ---------------------------------------------------------------------------
let nodes = 0;
let nodeLimit = 0;
let aborted = false;

const OPP = [3, 4, 5, 0, 1, 2]; // opposite face of U, R, F, D, L, B
// Moves worth trying after a move of each face (index lastFace + 1; 0 = no previous move):
// never the same face again, and an opposite-face move only in the canonical axis order.
const ALLOWED = [];
for (let lf = -1; lf < 6; lf++) {
  const list = [];
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (face === lf) continue;
    if (lf >= 0 && face === OPP[lf] && face > lf) continue;
    list.push(m);
  }
  ALLOWED.push(list);
}

function phase2Coords(cube) {
  return [
    permEncode(cube.cp, 8),
    permEncode(cube.ep.slice(0, 8), 8),
    permEncode(cube.ep.slice(8).map((v) => v - 8), 4),
  ];
}

const path2Buf = new Int8Array(32);
/** IDA* over phase-2 moves: fills path2Buf[0..depth) with a solving sequence, or returns false. */
function dfsPhase2(cp, ep, sp, depthLeft, depth, lastFace) {
  if (aborted) return false;
  nodes++;
  if (nodes >= nodeLimit) { aborted = true; return false; }
  const h = Math.max(pruneCSP[cp * N_SP + sp], pruneESP[ep * N_SP + sp]);
  if (h > depthLeft) return false;
  if (depthLeft === 0) return cp === 0 && ep === 0 && sp === 0;
  for (let i = 0; i < P2_MOVES.length; i++) {
    const m = P2_MOVES[i];
    const face = (m / 3) | 0;
    if (face === lastFace) continue;
    if (lastFace >= 0 && face === OPP[lastFace] && face > lastFace) continue;
    path2Buf[depth] = m;
    if (dfsPhase2(cornerMove[cp * 18 + m], udEdgeMove[ep * 18 + m], slicePermMove[sp * 18 + m], depthLeft - 1, depth + 1, face)) return true;
    if (aborted) return false;
  }
  return false;
}

function solvePhase2(cube, maxDepth, path1) {
  const [cp, ep, sp] = phase2Coords(cube);
  const h = Math.max(pruneCSP[cp * N_SP + sp], pruneESP[ep * N_SP + sp]);
  if (h > maxDepth) return null;
  for (let d = h; d <= maxDepth; d++) {
    if (dfsPhase2(cp, ep, sp, d, 0, -1)) return [...path1, ...Array.from(path2Buf.slice(0, d))];
    if (aborted) return null;
  }
  return null;
}

/**
 * Enumerates phase-1 sequences of exactly depthLeft moves ending in the phase-1 subgroup; for each,
 * tries to finish within totalLimit. The last phase-1 move is never a phase-2 move (a solution whose
 * phase 1 ended with one is the same solution found with that move counted in phase 2).
 */
const path1Buf = new Int8Array(24);
let d1Cap = 12; // phase-1 depth cap of the current search; the deep pass raises it to 13
function dfsPhase1(cube, twist, flip, slice, depthLeft, totalLimit, depth, lastFace, out) {
  if (aborted) return false;
  nodes++;
  if (nodes >= nodeLimit) { aborted = true; return false; }
  let h = pruneTS[twist * N_SLICE + slice];
  if (h <= depthLeft) { const h2 = pruneFS[flip * N_SLICE + slice]; if (h2 > h) h = h2; }
  if (h <= depthLeft) { const h3 = pruneTF[twist * 2048 + flip]; if (h3 > h) h = h3; }
  if (h > depthLeft) return false;
  if (depthLeft === 0) {
    if (h !== 0) return false;
    // Replay the phase-1 path on the cubie cube to get the phase-2 state.
    let state = cube;
    for (let i = 0; i < depth; i++) state = multiply(state, MOVE_CUBES[path1Buf[i]]);
    const sol = solvePhase2(state, totalLimit - depth, Array.from(path1Buf.slice(0, depth)));
    if (sol) { out.moves = sol; return true; }
    return false;
  }
  const allowed = ALLOWED[lastFace + 1];
  for (let i = 0; i < allowed.length; i++) {
    const m = allowed[i];
    if (depthLeft === 1 && P2_SET.has(m)) continue; // last phase-1 move is not a phase-2 move
    path1Buf[depth] = m;
    if (dfsPhase1(cube, twistMove[twist * 18 + m], flipMove[flip * 18 + m], sliceMove[slice * 18 + m], depthLeft - 1, totalLimit, depth + 1, (m / 3) | 0, out)) return true;
    if (aborted) return false;
  }
  return false;
}

/** A solution of at most `limit` moves, or null when none exists in the two-phase decomposition or the budget ran out.
 * d1Min skips phase-1 depths a previous capped search already proved empty at this limit. */
let totalNodes = 0; // every node searched by any pass, for the global ceiling below
function solveWithLimit(cube, limit, budget, d1Min = 0) {
  const r = solveWithLimitInner(cube, limit, budget, d1Min);
  totalNodes += nodes;
  return r;
}
function solveWithLimitInner(cube, limit, budget, d1Min = 0) {
  nodes = 0;
  nodeLimit = budget;
  aborted = false;
  const twist = twistOf(cube.co), flip = flipOf(cube.eo), slice = sliceOf(cube.ep);
  const p1dist = Math.max(pruneTS[twist * N_SLICE + slice], pruneFS[flip * N_SLICE + slice], pruneTF[twist * 2048 + flip]);
  const out = { moves: null };
  for (let d1 = Math.max(p1dist, d1Min); d1 <= Math.min(limit, d1Cap); d1++) {
    if (dfsPhase1(cube, twist, flip, slice, d1, limit, 0, -1, out)) return out.moves;
    if (aborted) return null;
  }
  return null;
}

/** The inverse cubie cube: solving it and inverting the solution solves the original. */
function inverseCube(c) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[c.cp[i]] = i; co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[c.ep[i]] = i; eo[c.ep[i]] = c.eo[i]; }
  return { cp, co, ep, eo };
}
const invertMove = (m) => (m - (m % 3)) + [2, 1, 0][m % 3];
const invertSolution = (sol) => sol.slice().reverse().map(invertMove);

/** First solution for one view of the cube (22 moves, else a deeper fallback). */
function firstSolution(cube, budget) {
  let sol = solveWithLimit(cube, 22, budget);
  if (!sol) sol = solveWithLimit(cube, 24, budget * 4);
  return sol;
}

/** Deepening loop on one view: shorter and shorter solutions while budget remains. */
function improveView(cube, sol, budget) {
  let best = sol.length;
  let spent = 0;
  let abortedEnd = false;
  let provenAt = -1; // a limit this view provably has no solution at (cap-12 search exhausted)
  while (best > 1 && spent < budget) {
    const attempt = solveWithLimit(cube, best - 1, budget - spent);
    spent += nodes;
    if (!attempt) {
      abortedEnd = aborted;
      if (!aborted) provenAt = best - 1;
      break;
    }
    sol = attempt;
    best = attempt.length;
  }
  return { sol, spent, abortedEnd, provenAt };
}

/**
 * Builds the solver lanes for one cube: for each rotation view (identity, about F, about R) the
 * rotated cube and its inverse — six states whose two-phase decompositions have different length
 * floors. Each lane knows how to map a solution of its state back to a solution of the cube.
 */
function buildLanes(raw, cube) {
  const lanes = [];
  for (const view of ROT_VIEWS) {
    let state = cube;
    let faceBack = [0, 1, 2, 3, 4, 5];
    if (view) {
      const r = view(raw);
      state = fromFacelets(r.str);
      if (!state) continue;
      faceBack = r.faceBack;
    }
    const unrotate = (sol) => sol.map((m) => faceBack[(m / 3) | 0] * 3 + (m % 3));
    lanes.push({ state, toOriginal: unrotate, sol: null, provenAt: -1, deepDoneAt: -1 });
    lanes.push({ state: inverseCube(state), toOriginal: (sol) => unrotate(invertSolution(sol)), sol: null, provenAt: -1, deepDoneAt: -1 });
  }
  return lanes;
}

const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ---------------------------------------------------------------------------
// Entry point. Node budgets are split by counts alone: a first pass that answers every instance,
// then the remaining budget shared out to shorten solutions, cube by cube.
// ---------------------------------------------------------------------------
const FIRST_BUDGET = 2_000_000;     // nodes per lane to find a first solution
const IMPROVE_BUDGET = 1_000_000_000; // nodes shared across the whole set for shortening
const DEEP_BUDGET = 100_000_000;    // nodes for the deep phase-1 pass (phase-1 depth cap 13)
const TOTAL_NODE_CEILING = 900_000_000; // the deep pass only spends nodes the earlier passes left unused

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

initTables();
const ids = readdirSync(I).sort();
const raws = ids.map((id) => readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
const cubes = raws.map((raw) => fromFacelets(raw));
// First pass: a first solution in every lane of every cube, so every instance is answered before
// any budget goes to shortening.
const laneSets = cubes.map((cube, k) => {
  if (!cube) return null;
  const lanes = buildLanes(raws[k], cube);
  for (const lane of lanes) lane.sol = firstSolution(lane.state, FIRST_BUDGET);
  return lanes;
});
// Second pass: share the improvement pool out cube by cube and lane by lane, debiting only the
// nodes actually spent (counts only, so the run stays deterministic).
let improveLeft = IMPROVE_BUDGET;
const solutions = laneSets.map((lanes, k) => {
  if (!lanes) return [];
  let best = null;
  for (const lane of lanes) {
    if (lane.sol && (!best || lane.sol.length < best.length)) best = lane.toOriginal(lane.sol);
  }
  let share = Math.floor(improveLeft / (ids.length - k));
  const startShare = share;
  const live = lanes.filter((lane) => lane.sol).sort((a, b) => a.sol.length - b.sol.length);
  // Rounds: a lane whose last attempt exhausted has proved its floor and drops out; a lane
  // that aborted gets another round with whatever share the finished lanes released, so the
  // cube's whole allotment can concentrate on the decompositions still in play.
  let active = live;
  while (share > 0 && active.length > 0) {
    const next = [];
    active.forEach((lane, i) => {
      if (share <= 0) return;
      const offer = Math.ceil(share / (active.length - i));
      const r = improveView(lane.state, lane.sol, offer);
      lane.sol = r.sol;
      if (r.provenAt > lane.provenAt) lane.provenAt = r.provenAt;
      share -= r.spent;
      const mapped = lane.toOriginal(lane.sol);
      if (!best || mapped.length < best.length) best = mapped;
      if (r.abortedEnd && r.spent > 0) next.push(lane);
    });
    active = next; // every round spends nodes or drops a lane, so this terminates
  }
  improveLeft -= startShare - share;
  return best ?? [];
});
// Third pass: deep phase-1. The capped search provably misses solutions whose phase 1 runs
// 13 deep — a longer phase 1 can land within a couple of phase-2 moves of solved (one 20-move
// cube fell to 15 this way, several 19s to 17). Worst cubes first; per cube, scout rounds with
// a small node cap, then a committed round, lanes in build order. Lanes already proven empty
// at this limit under the cap-12 search skip straight to depth 13, and a lane that exhausts
// under cap 13 is done at that limit. A find restarts the cube's rounds at the new limit.
let deepLeft = DEEP_BUDGET;
const deepOrder = laneSets
  .map((lanes, k) => ({ lanes, k }))
  .filter((e) => e.lanes && solutions[e.k].length >= 19)
  .sort((a, b) => solutions[b.k].length - solutions[a.k].length || a.k - b.k);
for (const { lanes, k } of deepOrder) {
  if (deepLeft <= 0) break;
  let cubeBest = solutions[k].length;
  let share = Math.min(deepLeft, TOTAL_NODE_CEILING - totalNodes); // sequential, ceiling-bounded
  const startShare = share;
  d1Cap = 13;
  const sweep = (capPerLane) => {
    for (const lane of lanes) {
      if (share <= 0 || !lane.sol) continue;
      const limit = cubeBest - 1;
      if (lane.deepDoneAt >= limit) continue;
      const attempt = solveWithLimit(lane.state, limit, Math.min(capPerLane, share), lane.provenAt >= limit ? 13 : 0);
      share -= nodes;
      if (attempt) {
        lane.sol = attempt;
        const mapped = lane.toOriginal(attempt);
        if (mapped.length < cubeBest) {
          cubeBest = mapped.length;
          solutions[k] = mapped;
          return true; // restart at the new limit
        }
      } else if (!aborted) {
        lane.deepDoneAt = limit;
      }
    }
    return false;
  };
  if (sweep(18_000_000) || sweep(110_000_000)) {
    if (share > 0) sweep(12_000_000); // one cheaper round at the new limit, then done
  }
  d1Cap = 12;
  deepLeft -= startShare - share;
}
for (let k = 0; k < ids.length; k++) {
  mkdirSync(join(O, ids[k]), { recursive: true });
  writeFileSync(join(O, ids[k], 'solution.txt'), solutions[k].map(moveName).join(' ') + '\n');
}
