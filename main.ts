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
let pruneTS, pruneFS, pruneCSP, pruneESP, pruneTF, pruneCE4, pruneEC4, permMask;
const N_SLICE = 495, N_SP = 24;
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16]; // U U2 U' D D2 D' R2 F2 L2 B2
const P2_SET = Uint8Array.from({ length: 18 }, (_, m) => +P2_MOVES.includes(m));
const MOVE_FACE = Array.from({ length: 18 }, (_, m) => (m / 3) | 0);

function buildMoveTable(size, rep, extract) {
  const table = new Uint16Array(size * 18);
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


// Cross-cubie bounds combine one whole permutation with the slots of four cubies
// from the other permutation. Projection preserves moves, so every distance is a lower bound.
function buildPhase2CrossBounds() {
  const masks = [];
  const id = new Int8Array(256).fill(-1);
  for (let a = 0; a < 5; a++) for (let b = a + 1; b < 6; b++)
    for (let c = b + 1; c < 7; c++) for (let d = c + 1; d < 8; d++) {
      const mask = (1 << a) | (1 << b) | (1 << c) | (1 << d);
      id[mask] = masks.length;
      masks.push(mask);
    }
  const pattern = (position) => {
    const moves = new Uint8Array(masks.length * 18);
    for (let i = 0; i < masks.length; i++) for (const m of P2_MOVES) {
      const p = MOVE_CUBES[m][position];
      let newMask = 0;
      for (let j = 0; j < 8; j++) newMask |= ((masks[i] >> p[j]) & 1) << j;
      moves[i * 18 + m] = id[newMask];
    }
    return moves;
  };
  permMask = new Uint8Array(40320);
  for (let i = 0; i < permMask.length; i++) {
    const permutation = permDecode(i, 8);
    let mask = 0;
    for (let j = 0; j < 8; j++) if (permutation[j] < 4) mask |= 1 << j;
    permMask[i] = id[mask];
  }
  pruneCE4 = buildPrune(40320, 70, cornerMove, pattern('ep'), P2_MOVES, id[15]);
  pruneEC4 = buildPrune(40320, 70, udEdgeMove, pattern('cp'), P2_MOVES, id[15]);
}

// Keep the largest phase-one table in cache without losing a bound.
let tfPacked=false;
function compactTF(src){
  for(let i=0;i<src.length;i++)if(src[i]>14&&src[i]!==255)return src;
  const packed=new Uint8Array((src.length+1)>>1);
  for(let i=0;i<src.length;i++){
    const distance=src[i]===255?15:src[i];
    packed[i>>1] |= distance<<((i&1)*4);
  }
  tfPacked=true;return packed;
}
function tf(index){
  if(!tfPacked)return pruneTF[index];
  const d=(pruneTF[index>>1]>>((index&1)*4))&15;
  return d===15?255:d;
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
  pruneTF = compactTF(buildPrune(2187, 2048, twistMove, flipMove, ALL, 0));
  pruneCSP = buildPrune(40320, N_SP, cornerMove, slicePermMove, P2_MOVES, 0);
  pruneESP = buildPrune(40320, N_SP, udEdgeMove, slicePermMove, P2_MOVES, 0);
  buildPhase2CrossBounds();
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

const ALLOWED_PHASE1_LAST = ALLOWED.map((moves) => moves.filter((m) => !P2_SET[m]));
const ALLOWED2 = Array.from({ length: 7 }, (_, i) => P2_MOVES.filter((m) => ALLOWED[i].includes(m)));

// Only permutations matter after entering phase two. Replay into reusable
// buffers instead of allocating full cubie objects for every phase-one leaf.
const rankBits=new Uint8Array(256);
for(let i=1;i<256;i++)rankBits[i]=rankBits[i>>1]+(i&1);
function rank8(p) {
  let free=255, result=0;
  for(let i=0;i<7;i++){
    const bit=1<<p[i];result+=FACT[7-i]*rankBits[free&(bit-1)];free^=bit;
  }
  return result;
}
const replayCorners = [new Uint8Array(8), new Uint8Array(8)];
const replayEdges = [new Uint8Array(12), new Uint8Array(12)];
function solvePhase1Leaf(cube, depth, maxDepth) {
  let c = cube.cp, e = cube.ep;
  for (let i = 0; i < depth; i++) {
    const m = MOVE_CUBES[path1Buf[i]], nextC = replayCorners[i & 1], nextE = replayEdges[i & 1];
    for (let j = 0; j < 8; j++) nextC[j] = c[m.cp[j]];
    for (let j = 0; j < 12; j++) nextE[j] = e[m.ep[j]];
    c = nextC; e = nextE;
  }
  let sp = 0;
  for (let i = 8; i < 12; i++) {
    let before = 0;
    for (let j = i + 1; j < 12; j++) if (e[j] < e[i]) before++;
    sp += before * FACT[11 - i];
  }
  return solvePhase2(rank8(c), rank8(e), sp, maxDepth, depth);
}

const path2Buf = new Int8Array(32);
/** IDA* over phase-2 moves: fills path2Buf[0..depth) with a solving sequence, or returns false. */
function dfsPhase2(cp, ep, sp, depthLeft, depth, lastFace) {
  nodes++;
  if (nodes >= nodeLimit) { aborted = true; return false; }
  if (pruneCSP[cp * N_SP + sp] > depthLeft || pruneESP[ep * N_SP + sp] > depthLeft ||
      pruneCE4[cp * 70 + permMask[ep]] > depthLeft || pruneEC4[ep * 70 + permMask[cp]] > depthLeft) return false;
  if (depthLeft === 0) return cp === 0 && ep === 0 && sp === 0;
  const moves = ALLOWED2[lastFace + 1];
  const c = cp * 18, e = ep * 18, s = sp * 18;
  for (let i = 0; i < moves.length; i++) {
    const m = moves[i];
    path2Buf[depth] = m;
    if (dfsPhase2(cornerMove[c + m], udEdgeMove[e + m], slicePermMove[s + m], depthLeft - 1, depth + 1, MOVE_FACE[m])) return true;
    if (aborted) return false;
  }
  return false;
}

function solvePhase2(cp, ep, sp, maxDepth, depth) {
  const h = Math.max(pruneCSP[cp * N_SP + sp], pruneESP[ep * N_SP + sp],
    pruneCE4[cp * 70 + permMask[ep]], pruneEC4[ep * 70 + permMask[cp]]);
  if (h > maxDepth) return null;
  for (let d = h; d <= maxDepth; d++) {
    if (dfsPhase2(cp, ep, sp, d, 0, -1)) return [...path1Buf.subarray(0, depth), ...path2Buf.subarray(0, d)];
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
  // The root is counted and checked by its caller; surviving children are
  // counted and checked below, before a recursive call is incurred.
  if (depthLeft === 0) {
    const sol = solvePhase1Leaf(cube, depth, totalLimit - depth);
    if (sol) { out.moves = sol; return true; }
    return false;
  }
  const allowed = (depthLeft === 1 ? ALLOWED_PHASE1_LAST : ALLOWED)[lastFace + 1];
  const t = twist * 18, f = flip * 18, s = slice * 18, next = depthLeft - 1;
  for (let i = 0; i < allowed.length; i++) {
    const m = allowed[i];
    if (++nodes >= nodeLimit) { aborted = true; return false; }
    const nt = twistMove[t + m], ns = sliceMove[s + m];
    if (pruneTS[nt * N_SLICE + ns] > next) continue;
    const nf = flipMove[f + m];
    if (pruneFS[nf * N_SLICE + ns] > next || tf(nt * 2048 + nf) > next) continue;
    path1Buf[depth] = m;
    if (dfsPhase1(cube, nt, nf, ns, next, totalLimit, depth + 1, MOVE_FACE[m], out)) return true;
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
  const p1dist = Math.max(pruneTS[twist * N_SLICE + slice], pruneFS[flip * N_SLICE + slice], tf(twist * 2048 + flip));
  const out = { moves: null };
  for (let d1 = Math.max(p1dist, d1Min); d1 <= Math.min(limit, d1Cap); d1++) {
    if (++nodes >= nodeLimit) { aborted = true; return null; }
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
const GLOBAL_NODE_CEILING = 1_330_000_000; // across every pass after finding initial solutions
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
// Find initial solutions first. Only the optional improvement pool is shortened
// when a pathological first pass already consumed the spare search budget.
const POST_BUDGET = 85_000_000 + 72_000_000 + 95_000_000;
let improveLeft = Math.min(IMPROVE_BUDGET, Math.max(0, GLOBAL_NODE_CEILING - totalNodes - POST_BUDGET));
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

// Coalesce adjacent moves on each axis, including the phase boundary. Opposite
// faces commute; removing an empty axis block can expose another merge.
function simplifySolution(sol) {
  const blocks = [];
  for (const m of sol) {
    const face = MOVE_FACE[m], axis = face % 3, side = +(face >= 3);
    let block = blocks[blocks.length - 1];
    if (block?.axis !== axis) {
      block = { axis, powers: [0, 0] };
      blocks.push(block);
    }
    block.powers[side] = (block.powers[side] + m % 3 + 1) % 4;
    if (block.powers[0] === 0 && block.powers[1] === 0) blocks.pop();
  }
  const out = [];
  for (const { axis, powers } of blocks) {
    if (powers[0]) out.push(3 * axis + powers[0] - 1);
    if (powers[1]) out.push(3 * (axis + 3) + powers[1] - 1);
  }
  return out;
}


// A left premove changes the subgroup path without changing the task:
// if (M * C) * S is solved, C * S * M is also solved. Always retain the incumbent.
const premoves = [3, 6, 12, 15, 5, 8, 14, 17];
const order = solutions.map((sol, k) => ({k, len: sol.length}))
  .filter(({ k, len }) => len >= 16 && laneSets[k])
  .sort((a, b) => b.len - a.len || a.k - b.k);
let premoveLeft = 85_000_000;
for (const { k } of order) {
  let best = simplifySolution(solutions[k]);
  let cubeLeft = Math.min(premoveLeft, 11_000_000);
  const start = cubeLeft;
  for (const m of premoves) {
    if (cubeLeft <= 0 || best.length <= 14) break;
    for (const lane of laneSets[k]) {
      if (cubeLeft <= 0 || best.length <= 14) break;
      const transformed = multiply(MOVE_CUBES[m], lane.state);
      const newView = solveWithLimit(transformed, best.length - 2, Math.min(440_000, cubeLeft));
      cubeLeft -= nodes;
      if (!newView) continue;
      const mapped = simplifySolution(lane.toOriginal([...newView, m]));
      if (mapped.length < best.length) best = mapped;
    }
  }
  solutions[k] = best;
  premoveLeft -= start - cubeLeft;
}

const originalBest = solutions.slice();
// Search a small portfolio of two-ended decompositions for only the hardest
// remaining cubes. For (A*C*B)*S = I, B then S then A solves C.
const moveVariants = [3, 5, 6, 8, 12, 14, 15, 17];
const hard = solutions.map((sol, k) => ({k, len: sol.length}))
  .filter(({k, len}) => len >= 19 && laneSets[k])
  .sort((a, b) => b.len - a.len || a.k - b.k);
let extraWork = 72_000_000;
for (const {k} of hard) {
  if (extraWork <= 0) break;
  let best = solutions[k];
  let budget = Math.min(18_000_000, extraWork);
  const start = budget;
  const candidates = [];
  for (const lane of laneSets[k]) {
    for (const a of moveVariants) {
      const left = multiply(MOVE_CUBES[a], lane.state);
      for (const b of moveVariants) {
        const state = multiply(left, MOVE_CUBES[b]);
        const t = twistOf(state.co), f = flipOf(state.eo), s = sliceOf(state.ep);
        const phaseOne = Math.max(pruneTS[t * N_SLICE + s], pruneFS[f * N_SLICE + s], tf(t * 2048 + f));
        candidates.push({state, a, b, lane, phaseOne});
      }
    }
  }
  candidates.sort((a, b) => a.phaseOne - b.phaseOne);
  for (const {state, a, b, lane} of candidates) {
    if (budget <= 0 || best.length <= 16) break;
    const trial = solveWithLimit(state, best.length - 3, Math.min(145_000, budget));
    budget -= nodes;
    if (!trial) continue;
    const mapped = simplifySolution(lane.toOriginal([b, ...trial, a]));
    if (mapped.length < best.length) best = mapped;
  }
  solutions[k] = best;
  extraWork -= start - budget;
}

// Evaluate complementary extensions from the same incumbents, then take
// the shortest result. Neither extension can take a solution away.
const twoEndedBest = solutions.slice();
for (let k = 0; k < solutions.length; k++) solutions[k] = originalBest[k];

// A final bounded pass focuses spare work on longer incumbents and allows a
// deeper phase-one ending after a premove. The earlier solutions are retained.
let reserve = 95_000_000;
for (const {k} of order) {
  let best = solutions[k];
  if (best.length < 18 || reserve <= 0) continue;
  let left = Math.min(16_000_000, reserve), start = left;
  for (const m of premoves) {
    for (const lane of laneSets[k]) {
      if (left <= 0 || best.length < 18) break;
      const state = multiply(MOVE_CUBES[m], lane.state);
      const limit = best.length - 2;
      d1Cap = 13;
      const path = solveWithLimit(state, limit, Math.min(800_000, left));
      d1Cap = 12;
      left -= nodes;
      if (!path) continue;
      const candidate = simplifySolution(lane.toOriginal([...path, m]));
      if (candidate.length < best.length) best = candidate;
    }
    if (left <= 0 || best.length < 18) break;
  }
  solutions[k] = best;
  reserve -= start - left;
}
for (let k = 0; k < solutions.length; k++) {
  if (twoEndedBest[k].length < solutions[k].length) solutions[k] = twoEndedBest[k];
}

// Use only genuine spare nodes from earlier passes. Extra decompositions
// do not alter any prior candidate or raise the whole-batch ceiling.
let spare = Math.min(72_000_000, Math.max(0, GLOBAL_NODE_CEILING - totalNodes));
const spareIncumbents = solutions.map(simplifySolution);
const spareOrder = spareIncumbents.map((sol, k) => ({k, len: sol.length}))
  .filter(({k, len}) => len >= 18 && laneSets[k])
  .sort((a, b) => b.len - a.len || a.k - b.k);
const doubleMoves = [];
for (const a of moveVariants) for (const b of moveVariants) {
  if (MOVE_FACE[a] % 3 === MOVE_FACE[b] % 3) continue;
  doubleMoves.push({a, b, prefix: multiply(MOVE_CUBES[a], MOVE_CUBES[b])});
}
for (const {k} of spareOrder) {
  if (spare <= 0) break;
  let best = spareIncumbents[k], left = Math.min(16_000_000, spare);
  const initial = left, candidates = [];
  for (const lane of laneSets[k]) for (const {a,b,prefix} of doubleMoves) {
    const state = multiply(prefix, lane.state);
    const t = twistOf(state.co), f = flipOf(state.eo), s = sliceOf(state.ep);
    const h = Math.max(pruneTS[t * N_SLICE + s], pruneFS[f * N_SLICE + s], tf(t * 2048 + f));
    candidates.push({lane, a, b, state, h});
  }
  candidates.sort((a,b) => a.h - b.h);
  for (const {lane, a, b, state, h} of candidates) {
    if (left <= 0 || best.length <= 16) break;
    const limit = best.length - 3;
    if (h > limit) break;
    const path = solveWithLimit(state, limit, Math.min(175_000, left));
    left -= nodes;
    if (!path) continue;
    const mapped = simplifySolution(lane.toOriginal([...path, a, b]));
    if (mapped.length < best.length) best = mapped;
  }
  solutions[k] = best;
  spare -= initial - left;
}

const closeIncumbents=solutions.slice();
// Complementary three-premove witnesses to the same input cube.
const tripleMoves=[];
for(const a of moveVariants)for(const b of moveVariants){
 if(MOVE_FACE[a]%3===MOVE_FACE[b]%3)continue;
 const pre=multiply(MOVE_CUBES[a],MOVE_CUBES[b]);
 for(const c of moveVariants){
  if(MOVE_FACE[b]%3===MOVE_FACE[c]%3)continue;
  tripleMoves.push({a,b,c,pre:multiply(pre,MOVE_CUBES[c])});
 }
}
let tripleLeft=Math.min(96_000_000,Math.max(0,1_426_000_000-totalNodes));
const tripleOrder=solutions.map((sol,k)=>({k,len:simplifySolution(sol).length})).filter(x=>x.len>=17&&laneSets[x.k]).sort((a,b)=>b.len-a.len||a.k-b.k);
for(const {k} of tripleOrder){
 if(tripleLeft<=0)break;
 let best=simplifySolution(solutions[k]), left=Math.min(tripleLeft,22_000_000), initial=left, interesting=[];
 for(const lane of laneSets[k]) for(const {a,b,c,pre} of tripleMoves){
   const state=multiply(pre,lane.state);
   const t=twistOf(state.co),f=flipOf(state.eo),s=sliceOf(state.ep);
   const x=pruneTS[t*N_SLICE+s],y=pruneFS[f*N_SLICE+s],z=tf(t*2048+f);
   interesting.push({state,a,b,c,lane,rank:32*Math.max(x,y,z)+x+y+z});
 }
 interesting.sort((a,b)=>a.rank-b.rank);
 for(const {state,a,b,c,lane} of interesting){
  if(left<=0||best.length<=16)break;
  const trial=solveWithLimit(state,best.length-4,Math.min(220_000,left));
  left-=nodes;
  if(trial){
   const candidate=simplifySolution(lane.toOriginal([...trial,a,b,c]));
   if(candidate.length<best.length)best=candidate;
  }
 }
 tripleLeft-=initial-left;solutions[k]=best;
}
// Cover a separate premove family: at least one half-turn, which
// was absent from the original three-quarter-turn exploration.
const halfIncumbents=solutions.slice(), halfVariants=[1,3,4,5,6,7,8,10,12,13,14,15,16,17], halfWords=[];
for(const a of halfVariants)for(const b of halfVariants){
 if(MOVE_FACE[a]%3===MOVE_FACE[b]%3)continue;
 const pair=multiply(MOVE_CUBES[a],MOVE_CUBES[b]);
 for(const c of halfVariants){
  if(MOVE_FACE[b]%3===MOVE_FACE[c]%3||(a%3!==1&&b%3!==1&&c%3!==1))continue;
  halfWords.push({a,b,c,pre:multiply(pair,MOVE_CUBES[c])});
 }
}
let halfLeft=Math.min(88_000_000,Math.max(0,1_514_000_000-totalNodes));
for(const {k} of tripleOrder){
 if(halfLeft<=0)break;
 let best=simplifySolution(solutions[k]);if(best.length<17)continue;
 let left=Math.min(halfLeft,22_000_000),initial=left;
 const shortlist=[];
 for(const lane of laneSets[k])for(const {a,b,c,pre} of halfWords){
  const state=multiply(pre,lane.state);
  const t=twistOf(state.co),f=flipOf(state.eo),q=sliceOf(state.ep);
  const x=pruneTS[t*N_SLICE+q],y=pruneFS[f*N_SLICE+q],z=tf(t*2048+f),h=Math.max(x,y,z);
  if(h<=8)shortlist.push({state,lane,a,b,c,rank:32*h+x+y+z});
 }
 shortlist.sort((a,b)=>a.rank-b.rank);
 for(const {state,lane,a,b,c} of shortlist){
  if(left<=0||best.length<=16)break;
  const trial=solveWithLimit(state,best.length-4,Math.min(170_000,left));
  left-=nodes;
  if(trial){
   const candidate=simplifySolution(lane.toOriginal([...trial,a,b,c]));
   if(candidate.length<best.length)best=candidate;
  }
 }
 halfLeft-=initial-left;solutions[k]=best;
}
// Bounded exact local rewrite: a sequence window can be replaced only by
// an equal full cubie transformation with fewer moves.
// Each character identifies the cubie AND orientation at one position.
const cubieKey = (v) => String.fromCharCode(...v.cp.map((x,i)=>3*x+v.co[i]), ...v.ep.map((x,i)=>2*x+v.eo[i]));
const oriented = (v) => ({
  c:Uint8Array.from({length:24},(_,j)=>3*v.cp[j%8]+(v.co[j%8]+(j>>3))%3),
  e:Uint8Array.from({length:24},(_,j)=>2*v.ep[j%12]+((v.eo[j%12]+(j>=12))&1)),
});
function multiplyKey(c,e,ci,ei) {
  return String.fromCharCode(c[ci[0]],c[ci[1]],c[ci[2]],c[ci[3]],c[ci[4]],c[ci[5]],c[ci[6]],c[ci[7]],e[ei[0]],e[ei[1]],e[ei[2]],e[ei[3]],e[ei[4]],e[ei[5]],e[ei[6]],e[ei[7]],e[ei[8]],e[ei[9]],e[ei[10]],e[ei[11]]);
}
const suffix = new Map();
const prefix = [];
function buildRewriteIndex(c, path, last) {
  const key = cubieKey(c);
  const old = suffix.get(key);
  if (!old || old.length > path.length) suffix.set(key, path);
  if (path.length <= 3) prefix.push({path, ...oriented(inverseCube(c))});
  if (path.length === 4) return;
  for (const m of ALLOWED[last+1]) buildRewriteIndex(multiply(c, MOVE_CUBES[m]), [...path,m], MOVE_FACE[m]);
}
buildRewriteIndex(IDENTITY, [], -1);
function rewrite(sol) {
  sol = simplifySolution(sol);
  for (let pass = 0; pass < 3; pass++) {
    let changed = false;
    outer: for (let size = 8; size >= 6; size--) for (let i = 0; i + size <= sol.length; i++) {
      let target = IDENTITY;
      for (let j = i; j < i + size; j++) target = multiply(target, MOVE_CUBES[sol[j]]);
      const ci=target.cp.map((x,j)=>x+8*target.co[j]),ei=target.ep.map((x,j)=>x+12*target.eo[j]);
      let shortest = size, patch = null;
      for (const {path,c,e} of prefix) {
        if (path.length >= shortest) continue;
        const rest = suffix.get(multiplyKey(c,e,ci,ei));
        if (rest && path.length + rest.length < shortest) {
          shortest = path.length + rest.length;
          patch = [...path,...rest];
        }
      }
      if (patch) {
        sol = simplifySolution([...sol.slice(0,i),...patch,...sol.slice(i+size)]);
        changed = true;
        break outer;
      }
    }
    if (!changed) break;
  }
  return sol;
}

for (let k = 0; k < ids.length; k++) {
  mkdirSync(join(O, ids[k]), { recursive: true });
  const old=rewrite(closeIncumbents[k]);
  const third=halfIncumbents[k]===closeIncumbents[k]?old:rewrite(halfIncumbents[k]);
  const kept=third.length<old.length?third:old;
  const next=solutions[k]===halfIncumbents[k]?kept:rewrite(solutions[k]);
  writeFileSync(join(O, ids[k], 'solution.txt'), (next.length<kept.length?next:kept).map(moveName).join(' ') + '\n');
}
