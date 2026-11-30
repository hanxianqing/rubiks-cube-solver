// Two-phase Rubik's cube solver, written from scratch (Kociemba's algorithm).
// Phase 1 reaches the subgroup G1 (oriented corners/edges, slice edges in the
// UD slice) using combined pruning tables; phase 2 solves inside G1. All tables
// are computed at startup from the face-turn definitions below, so the repo
// ships no lookup data. Search is budgeted by fixed node counts only, never
// by the clock, so two runs on the same set are byte-identical.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';
// Move m = face * 3 + power (0 = quarter turn, 1 = half turn, 2 = counter-quarter).
const moveName = (m: number): string => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
const OPP = [3, 4, 5, 0, 1, 2]; // opposite face of each face

// The six clockwise face turns as cubie permutations / orientation deltas.
// Corners URF UFL ULB UBR DFR DLF DBL DRB; edges UR UF UL UB DR DF DL DB FR FL BL BR.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

// Facelet indices of each cubie in Kociemba's 54-letter string (faces U,R,F,D,L,B).
const CORNER_FACELET = [[8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11], [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51]];
const EDGE_FACELET = [[5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25], [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14]];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// Parse a 54-letter facelet string into cubie form {cp, co, ep, eo}.
function parseCube(s: string): { cp: number[]; co: number[]; ep: number[]; eo: number[] } | null {
  if (!/^[URFDLB]{54}$/.test(s)) return null;
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const c0 = s[CORNER_FACELET[i][ori]];
    const c1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const c2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === c0 && cc[1] === c1 && cc[2] === c2);
    if (j < 0) return null;
    cp[i] = j;
    co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
      o = 1;
    }
    if (j < 0) return null;
    ep[i] = j;
    eo[i] = o;
  }
  return { cp, co, ep, eo };
}

// ---- small combinatorics ----
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const BINOM: number[][] = [];
for (let n = 0; n <= 12; n++) {
  BINOM[n] = [];
  for (let k = 0; k <= 4; k++) BINOM[n][k] = k === 0 ? 1 : n < k ? 0 : k === n ? 1 : BINOM[n - 1][k - 1] + BINOM[n - 1][k];
}
const Cnk = (n: number, k: number): number => (n < 0 || k < 0 || k > 4 ? 0 : BINOM[n][k]);

// ---- coordinates ----
// twist: corner orientation, base 3 over the first 7 corners (0..2186).
function twistOf(co: number[]): number {
  let t = 0;
  for (let i = 0; i < 7; i++) t = t * 3 + co[i];
  return t;
}
function coFromTwist(t: number, out: number[]): void {
  let sum = 0;
  for (let i = 6; i >= 0; i--) {
    out[i] = t % 3;
    sum += out[i];
    t = (t / 3) | 0;
  }
  out[7] = (3 - (sum % 3)) % 3;
}
// flip: edge orientation, base 2 over the first 11 edges (0..2047).
function flipOf(eo: number[]): number {
  let f = 0;
  for (let i = 0; i < 11; i++) f = f * 2 + eo[i];
  return f;
}
function eoFromFlip(f: number, out: number[]): void {
  let sum = 0;
  for (let i = 10; i >= 0; i--) {
    out[i] = f % 2;
    sum += out[i];
    f = (f / 2) | 0;
  }
  out[11] = sum % 2;
}
// slice: combination index of the 4 UD-slice edges' positions (0..494),
// numbered so the solved positions (8, 9, 10, 11) are index 0.
function sliceOf(ep: number[]): number {
  let idx = 0;
  let k = 0;
  for (let i = 0; i < 12; i++) {
    if (ep[i] >= 8) {
      idx += Cnk(i, k + 1);
      k++;
    }
  }
  return 494 - idx;
}
function slicePosFromIndex(idx: number, out: number[]): void {
  idx = 494 - idx;
  for (let k = 4; k >= 1; k--) {
    let n = k - 1;
    while (Cnk(n + 1, k) <= idx) n++;
    out[k - 1] = n;
    idx -= Cnk(n, k);
  }
}
// corner permutation, Lehmer code (0..40319).
function permIndex(p: number[], n: number): number {
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    idx += c * FACT[n - 1 - i];
  }
  return idx;
}
function permFromIndex(idx: number, n: number, out: number[]): void {
  const pool = [];
  for (let i = 0; i < n; i++) pool.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (idx / f) | 0;
    idx -= q * f;
    out[i] = pool[q];
    pool.splice(q, 1);
  }
}
// epUD: permutation of the 8 U/D edges over positions 0..7 (0..40319).
function epOf(ep: number[]): number {
  return permIndex(ep.slice(0, 8), 8);
}
// slicePerm: permutation of the 4 slice edges over positions 8..11 (0..23).
function slicePermOf(ep: number[]): number {
  const p = [ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8];
  return permIndex(p, 4);
}

// ---- move tables (flat: table[coord * 18 + move]) ----
let twistMove: Uint16Array;
let flipMove: Uint16Array;
let sliceMove: Uint16Array;
let cpMove: Uint16Array;
let epMove: Uint16Array;
let spMove: Uint16Array;
// ---- pruning tables (Int8, -1 = unvisited during build, then a depth) ----
let pTwSlice: Int8Array; // [twist * 495 + slice]
let pFlSlice: Int8Array; // [flip * 495 + slice]
let pCpSlice: Int8Array; // [cp * 24 + slicePerm]
let pEpSlice: Int8Array; // [ep * 24 + slicePerm]

function buildMoveTables(): void {
  twistMove = new Uint16Array(2187 * 18);
  flipMove = new Uint16Array(2048 * 18);
  sliceMove = new Uint16Array(495 * 18);
  cpMove = new Uint16Array(40320 * 18);
  epMove = new Uint16Array(40320 * 18);
  spMove = new Uint16Array(24 * 18);
  const co = new Array<number>(8);
  const nco = new Array<number>(8);
  const eo = new Array<number>(12);
  const neo = new Array<number>(12);
  const ep = new Array<number>(12);
  const nep = new Array<number>(12);
  const pos = new Array<number>(4);
  const perm = new Array<number>(8);
  for (let m = 0; m < 18; m++) {
    const mv = BASIC[(m / 3) | 0];
    // twist (a move of power p applies its face turn p + 1 times)
    for (let t = 0; t < 2187; t++) {
      coFromTwist(t, co);
      for (let r = 0; r <= m % 3; r++) {
        for (let i = 0; i < 8; i++) nco[i] = (co[mv.cp[i]] + mv.co[i]) % 3;
        for (let i = 0; i < 8; i++) co[i] = nco[i];
      }
      twistMove[t * 18 + m] = twistOf(co);
    }
    // flip
    for (let f = 0; f < 2048; f++) {
      eoFromFlip(f, eo);
      for (let r = 0; r <= m % 3; r++) {
        for (let i = 0; i < 12; i++) neo[i] = (eo[mv.ep[i]] + mv.eo[i]) % 2;
        for (let i = 0; i < 12; i++) eo[i] = neo[i];
      }
      flipMove[f * 18 + m] = flipOf(eo);
    }
    // slice (positions of slice edges)
    for (let s = 0; s < 495; s++) {
      slicePosFromIndex(s, pos);
      let u = 0;
      for (let i = 0; i < 12; i++) {
        ep[i] = pos.indexOf(i) >= 0 ? 8 + pos.indexOf(i) : u++;
      }
      for (let r = 0; r <= m % 3; r++) {
        for (let i = 0; i < 12; i++) nep[i] = ep[mv.ep[i]];
        for (let i = 0; i < 12; i++) ep[i] = nep[i];
      }
      sliceMove[s * 18 + m] = sliceOf(ep);
    }
  }
  // Corner/edge permutation tables are only ever used by phase 2, whose moves
  // are the G1 moves, so only those entries are built.
  for (let mi = 0; mi < G1MOVES.length; mi++) {
    const m = G1MOVES[mi];
    const mv = BASIC[(m / 3) | 0];
    // corner permutation
    for (let c = 0; c < 40320; c++) {
      permFromIndex(c, 8, perm);
      const np = new Array<number>(8);
      for (let r = 0; r <= m % 3; r++) {
        for (let i = 0; i < 8; i++) np[i] = perm[mv.cp[i]];
        for (let i = 0; i < 8; i++) perm[i] = np[i];
      }
      cpMove[c * 18 + m] = permIndex(perm, 8);
    }
    // edge permutation of U/D edges + slice permutation (G1 moves keep the
    // UD/slice split, so both stay well defined here)
    for (let e = 0; e < 40320; e++) {
      permFromIndex(e, 8, perm);
      for (let i = 0; i < 8; i++) ep[i] = perm[i];
      for (let i = 0; i < 4; i++) ep[8 + i] = 8 + i;
      for (let r = 0; r <= m % 3; r++) {
        for (let i = 0; i < 12; i++) nep[i] = ep[mv.ep[i]];
        for (let i = 0; i < 12; i++) ep[i] = nep[i];
      }
      let ok = true;
      for (let i = 0; i < 8; i++) if (ep[i] >= 8) ok = false;
      epMove[e * 18 + m] = ok ? permIndex(ep.slice(0, 8), 8) : 0;
    }
    for (let s = 0; s < 24; s++) {
      permFromIndex(s, 4, perm);
      for (let i = 0; i < 8; i++) ep[i] = i;
      for (let i = 0; i < 4; i++) ep[8 + i] = 8 + perm[i];
      for (let r = 0; r <= m % 3; r++) {
        for (let i = 0; i < 12; i++) nep[i] = ep[mv.ep[i]];
        for (let i = 0; i < 12; i++) ep[i] = nep[i];
      }
      let ok = true;
      for (let i = 0; i < 4; i++) if (ep[8 + i] < 8) ok = false;
      const sp = [ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8];
      spMove[s * 18 + m] = ok ? permIndex(sp, 4) : 0;
    }
  }
}

// Breadth-first pruning table over pairs (a, b) with the given moves.
function buildPrune(nA: number, nB: number, moveA: Uint16Array, moveB: Uint16Array, moves: number[]): Int8Array {
  const N = nA * nB;
  const t = new Int8Array(N);
  t.fill(-1);
  t[0] = 0;
  const q = new Int32Array(N);
  let head = 0;
  let tail = 0;
  q[tail++] = 0;
  while (head < tail) {
    const s = q[head++];
    const a = (s / nB) | 0;
    const b = s - a * nB;
    const d = t[s] + 1;
    for (let k = 0; k < moves.length; k++) {
      const mm = moves[k];
      const ns = moveA[a * 18 + mm] * nB + moveB[b * 18 + mm];
      if (t[ns] < 0) {
        t[ns] = d;
        q[tail++] = ns;
      }
    }
  }
  return t;
}

const ALL18: number[] = [];
for (let m = 0; m < 18; m++) ALL18.push(m);
// Phase-2 moves: U/D any power, R/L/F/B half turns only.
const G1MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

function buildPruning(): void {
  pTwSlice = buildPrune(2187, 495, twistMove, sliceMove, ALL18);
  pFlSlice = buildPrune(2048, 495, flipMove, sliceMove, ALL18);
  pCpSlice = buildPrune(40320, 24, cpMove, spMove, G1MOVES);
  pEpSlice = buildPrune(40320, 24, epMove, spMove, G1MOVES);
}

// ---- search ----
// Fixed work budgets (node counts, never the clock) so runs are deterministic.
const NODES_PER_CUBE = 60000000;
const P2_CALL_CAP = 200000;
const MAX_P1_SOLS = 10000;
const P1_MAX_DEPTH = 13;
const P2_MAX_DEPTH = 18;

let nodes = 0;
let aborted = false; // global per-cube budget exhausted: stop everything
let p2nodes = 0;
let p2abort = false; // this phase-2 call's budget exhausted: stop only this call
let bestLen = 99;
const bestPath = new Int8Array(32);
const path1 = new Int8Array(16);
const path2 = new Int8Array(20);

// Apply one move to a cubie (scratch arrays, in place). A move of power p
// applies its face turn p + 1 times.
function applyMove(cp: number[], co: number[], ep: number[], eo: number[], m: number): void {
  const mv = BASIC[(m / 3) | 0];
  for (let r = 0; r <= m % 3; r++) {
    const ncp = new Array<number>(8);
    const nco = new Array<number>(8);
    const nep = new Array<number>(12);
    const neo = new Array<number>(12);
    for (let i = 0; i < 8; i++) {
      ncp[i] = cp[mv.cp[i]];
      nco[i] = (co[mv.cp[i]] + mv.co[i]) % 3;
    }
    for (let i = 0; i < 12; i++) {
      nep[i] = ep[mv.ep[i]];
      neo[i] = (eo[mv.ep[i]] + mv.eo[i]) % 2;
    }
    for (let i = 0; i < 8; i++) {
      cp[i] = ncp[i];
      co[i] = nco[i];
    }
    for (let i = 0; i < 12; i++) {
      ep[i] = nep[i];
      eo[i] = neo[i];
    }
  }
}

// Phase 2: IDA* inside G1. Returns the solution depth (>= 0) or -1.
function dfs2(cp: number, ep: number, sp: number, depth: number, maxDepth: number, prevFace: number): number {
  if (p2abort || aborted) return -1;
  if (++nodes > NODES_PER_CUBE) {
    aborted = true;
    return -1;
  }
  if (++p2nodes > P2_CALL_CAP) {
    p2abort = true;
    return -1;
  }
  if (cp === 0 && ep === 0 && sp === 0) return depth;
  const h = Math.max(pCpSlice[cp * 24 + sp], pEpSlice[ep * 24 + sp]);
  if (depth + h > maxDepth) return -1;
  if (depth === maxDepth) return -1;
  for (let k = 0; k < G1MOVES.length; k++) {
    const m = G1MOVES[k];
    const f = (m / 3) | 0;
    if (f === prevFace) continue;
    if (prevFace >= 0 && OPP[f] === prevFace && f < prevFace) continue;
    path2[depth] = m;
    const r = dfs2(cpMove[cp * 18 + m], epMove[ep * 18 + m], spMove[sp * 18 + m], depth + 1, maxDepth, f);
    if (r >= 0) return r;
    if (p2abort || aborted) return -1;
  }
  return -1;
}

// Phase 1: enumerate subgroup states at exactly maxDepth; each one is tried
// in phase 2. Returns false when enumeration should stop (budget / solution cap).
let solsAtDepth = 0;
let startCp: number[];
let startCo: number[];
let startEp: number[];
let startEo: number[];
const seenSub = new Set<number>();

function tryPhase2(d1: number): void {
  // Replay the phase-1 path on the start cube to get phase-2 coordinates.
  const cp = startCp.slice();
  const co = startCo.slice();
  const ep = startEp.slice();
  const eo = startEo.slice();
  for (let i = 0; i < d1; i++) applyMove(cp, co, ep, eo, path1[i]);
  const c = permIndex(cp, 8);
  const e = epOf(ep);
  const s = slicePermOf(ep);
  const key = (c * 40320 + e) * 24 + s;
  if (seenSub.has(key)) return;
  seenSub.add(key);
  solsAtDepth++;
  // Phase 2 by iterative deepening, so the first solution found for this
  // phase-1 state is its shortest (within the remaining budget).
  const h2 = Math.max(pCpSlice[c * 24 + s], pEpSlice[e * 24 + s]);
  const limMax = Math.min(bestLen - d1 - 1, P2_MAX_DEPTH);
  for (let lim = h2; lim <= limMax; lim++) {
    p2nodes = 0;
    p2abort = false;
    const r = dfs2(c, e, s, 0, lim, -1);
    if (r >= 0) {
      if (d1 + r < bestLen) {
        bestLen = d1 + r;
        for (let i = 0; i < d1; i++) bestPath[i] = path1[i];
        for (let i = 0; i < r; i++) bestPath[d1 + i] = path2[i];
      }
      break;
    }
    if (aborted || p2abort) return;
  }
}

function dfs1(tw: number, fl: number, sl: number, depth: number, maxDepth: number, prevFace: number): boolean {
  if (aborted) return false;
  if (++nodes > NODES_PER_CUBE) {
    aborted = true;
    return false;
  }
  if (depth === maxDepth) {
    if (tw === 0 && fl === 0 && sl === 0) {
      tryPhase2(maxDepth);
      if (aborted) return false;
      return solsAtDepth < MAX_P1_SOLS;
    }
    return true;
  }
  const h = Math.max(pTwSlice[tw * 495 + sl], pFlSlice[fl * 495 + sl]);
  if (depth + h > maxDepth) return true;
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (f === prevFace) continue;
    if (prevFace >= 0 && OPP[f] === prevFace && f < prevFace) continue;
    path1[depth] = m;
    if (!dfs1(twistMove[tw * 18 + m], flipMove[fl * 18 + m], sliceMove[sl * 18 + m], depth + 1, maxDepth, f)) return false;
    if (solsAtDepth >= MAX_P1_SOLS) return false;
  }
  return true;
}

function solveCube(cube: { cp: number[]; co: number[]; ep: number[]; eo: number[] }): number[] {
  startCp = cube.cp;
  startCo = cube.co;
  startEp = cube.ep;
  startEo = cube.eo;
  const tw = twistOf(cube.co);
  const fl = flipOf(cube.eo);
  const sl = sliceOf(cube.ep);
  nodes = 0;
  aborted = false;
  bestLen = 99;
  const lb1 = Math.max(pTwSlice[tw * 495 + sl], pFlSlice[fl * 495 + sl]);
  for (let d1 = lb1; d1 <= P1_MAX_DEPTH && d1 < bestLen && !aborted; d1++) {
    solsAtDepth = 0;
    seenSub.clear();
    dfs1(tw, fl, sl, 0, d1, -1);
  }
  if (bestLen >= 99) {
    // Safety net: deeper phase 1 with a fresh budget. (Not expected to run.)
    nodes = 0;
    aborted = false;
    for (let d1 = P1_MAX_DEPTH + 1; d1 <= 14 && d1 < bestLen && !aborted; d1++) {
      solsAtDepth = 0;
      seenSub.clear();
      dfs1(tw, fl, sl, 0, d1, -1);
    }
  }
  const out: number[] = [];
  for (let i = 0; i < bestLen && i < 32; i++) out.push(bestPath[i]);
  return out;
}

// ---- main ----
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

buildMoveTables();
buildPruning();
for (const id of readdirSync(I).sort()) {
  const cube = parseCube(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
  const moves = solveCube(cube);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
