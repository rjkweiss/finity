import { describe, expect, it } from 'vitest';
import { applyMove, createGame, generatePathPattern, legalMoves } from '@finity/engine';
import type { FinityGameState, MoveAction, PlayerColor } from '@finity/engine';
import { createBuiltinAgent, type PlayerAgent } from '@finity/agents';
import { describeObservation, encodeMove, encodeObservation, legalActions, makeLayout } from './rl-encoding';
import { mulberry32 } from './finity-env';

const L2 = makeLayout(2);
const OPTS = { maxMoves: 300 };

/** Positions from real games: Easy vs Easy gives mid-game states, random play adds odd ones. */
async function collectStates(seed: number, plies: number): Promise<FinityGameState[]> {
    const rng = mulberry32(seed);
    let s = createGame({ playerColors: ['cyan', 'yellow'], boardSize: 2 }, generatePathPattern(rng));
    const agents: Record<PlayerColor, PlayerAgent | undefined> = {
        cyan: createBuiltinAgent('easy', 2, seed),
        yellow: createBuiltinAgent('easy', 2, seed + 1),
        red: undefined,
        purple: undefined,
    };
    const ac = new AbortController();
    const out: FinityGameState[] = [s];
    while (s.playStatus === 'playing' && s.moveHistory.length < plies) {
        const c = s.config.playerColors[s.turnIndex];
        const m = await agents[c]!.move(c, structuredClone(s), { signal: ac.signal, moveIndex: s.moveHistory.length });
        s = applyMove(s, m);
        out.push(s);
    }
    return out;
}

/** Exchange the two players' pieces but keep the geometry and seat order. */
function swapColors(s: FinityGameState): FinityGameState {
    const other = (c: PlayerColor): PlayerColor => (c === 'cyan' ? 'yellow' : 'cyan');
    const copy = structuredClone(s);
    for (const st of Object.values(copy.board.stations)) {
        st.rings = st.rings.map((r) => (r ? { ...r, color: other(r.color) } : r)) as typeof st.rings;
        if (st.basePost) st.basePost = other(st.basePost);
    }
    for (const sl of copy.board.slots) {
        if (sl.contains?.type === 'blocker') sl.contains = { ...sl.contains, color: other(sl.contains.color) };
    }
    return copy;
}

const block = (m: MoveAction): string => {
    if (m.type === 'remove') return m.pieceToRemove?.type === 'arrow' ? 'arrowRemove' : 'blockerRemove';
    const t = m.pieceToAdd!.type;
    if (t === 'arrow') return m.type === 'replace' ? 'reverse' : 'arrow';
    return t === 'blocker' ? 'blockerMove' : t;
};

describe('layout', () => {
    it('pins the 2-player sizes the measurements were taken at', () => {
        expect(L2.stations).toHaveLength(9);
        expect(L2.slots).toHaveLength(48);
        expect(L2.obsDim).toBe(431);
        expect(L2.actionCount).toBe(448);
    });

    it('describes blocks that tile the observation exactly', () => {
        const d = describeObservation(L2);
        expect(d.stations.offset + d.stations.count * d.stations.features).toBe(d.slots.offset);
        expect(d.slots.offset + d.slots.count * d.slots.features).toBe(d.globals.offset);
        expect(d.globals.offset + d.globals.features).toBe(d.obsDim);
        expect(d.globalFeatureNames).toHaveLength(d.globals.features);
    });

    it('builds for 3 and 4 players too (4 players use all 72 slots)', () => {
        expect(makeLayout(4).slots).toHaveLength(72);
        expect(makeLayout(3).slots).toHaveLength(54);
        expect(makeLayout(4).actionCount).toBe(2 * 12 + 7 * 72 + 2 * 72);
    });
});

describe('observation', () => {
    it('has the right length, stays in [0, 1] and is finite on real positions', async () => {
        for (const s of await collectStates(3, 60)) {
            for (const me of ['cyan', 'yellow'] as const) {
                const o = encodeObservation(s, me, L2, OPTS);
                expect(o).toHaveLength(L2.obsDim);
                for (const v of o) {
                    expect(Number.isFinite(v)).toBe(true);
                    expect(v >= 0 && v <= 1).toBe(true);
                }
            }
        }
    }, 30_000);

    it('encodes the opening position as expected', () => {
        const pattern = ['b', 'w', 'b', 'b', 'w', 'w', 'b', 'w'] as const;
        const s = createGame({ playerColors: ['cyan', 'yellow'], boardSize: 2 }, [...pattern]);
        const d = describeObservation(L2);
        const g = (o: Float32Array, name: string) => o[d.globals.offset + d.globalFeatureNames.indexOf(name)];

        const cyan = encodeObservation(s, 'cyan', L2, OPTS);
        const yellow = encodeObservation(s, 'yellow', L2, OPTS);
        pattern.forEach((c, i) => expect(g(cyan, `pattern_${i}_black`)).toBe(c === 'b' ? 1 : 0));
        expect(g(cyan, 'first_seat')).toBe(1);
        expect(g(yellow, 'first_seat')).toBe(0);
        expect(g(cyan, 'draw_clock')).toBe(0);
        expect(g(cyan, 'arrows_black')).toBe(0);
        // Each player starts with one large ring on the centre: 7 of 8 large rings left, no ring is "theirs" to count twice.
        expect(g(cyan, 'rings_mine')).toBeCloseTo(1 / 24, 6);
        expect(g(cyan, 'supply_mine_large')).toBeCloseTo(7 / 8, 6);
        expect(g(cyan, 'supply_mine_small')).toBe(1);
        expect(g(cyan, 'supply_theirs_large')).toBeCloseTo(7 / 8, 6);
    });

    it('depends only on who owns what, not on colour names (perspective swap)', async () => {
        const d = describeObservation(L2);
        const seat = d.globals.offset + d.globalFeatureNames.indexOf('first_seat');
        for (const s of await collectStates(5, 50)) {
            const a = encodeObservation(s, 'cyan', L2, OPTS);
            const b = encodeObservation(swapColors(s), 'yellow', L2, OPTS);
            for (let i = 0; i < a.length; i++) {
                if (i === seat) continue; // the one feature that is about the seat, not the pieces
                expect(b[i]).toBe(a[i]);
            }
        }
    }, 30_000);

    it('uses no heuristic: the encoder module imports no evaluation or race code', async () => {
        const { readFileSync } = await import('node:fs');
                const src = readFileSync(new URL('../../packages/agents/src/rl-encoding.ts', import.meta.url), 'utf8');
        const imports = [...src.matchAll(/^import[^;]*from '([^']+)'/gms)].map((m) => m[0]).join('\n');
        for (const banned of ['evaluate', 'raceDistance', 'routeSummary', 'layeredPlan', 'movesToWin', 'longestSupportedPath']) {
            expect(imports.includes(banned)).toBe(false);
        }
    });
});

describe('actions', () => {
    it('never collides or leaves the index range, and covers every common move category', async () => {
        const seen = new Set<string>();
        let states = 0;
        for (const seed of [1, 2, 3]) {
            for (const s of await collectStates(seed, 70)) {
                if (s.playStatus !== 'playing') continue;
                const color = s.config.playerColors[s.turnIndex];
                const { indices, byIndex } = legalActions(L2, s, color); // throws on collision / out of range
                expect(indices.length).toBe(legalMoves(s, color).length);
                expect(new Set(indices).size).toBe(indices.length);
                for (const [idx, m] of byIndex) {
                    const b = block(m);
                    seen.add(b);
                    const start = L2.offsets[b as keyof typeof L2.offsets];
                    expect(idx).toBeGreaterThanOrEqual(start);
                    states++;
                }
            }
        }
        for (const c of ['ring', 'basePost', 'arrow', 'reverse', 'arrowRemove', 'blockerMove']) expect(seen.has(c)).toBe(true);
        expect(states).toBeGreaterThan(1000);
    }, 60_000);

    it('keeps a different index for each of my two blockers at the opening', () => {
        const s = createGame({ playerColors: ['cyan', 'yellow'], boardSize: 2 }, ['b', 'w', 'b', 'w', 'b', 'w', 'b', 'w']);
        const n = L2.slots.length;
        const ranks = new Set<number>();
        for (const idx of legalActions(L2, s, 'cyan').indices) {
            if (idx >= L2.offsets.blockerMove) ranks.add(Math.floor((idx - L2.offsets.blockerMove) / n));
        }
        expect([...ranks].sort()).toEqual([0, 1]);
    });

    it('places each block where the layout says (including blocker removal, which needs 20 bridges)', () => {
        const s = createGame({ playerColors: ['cyan', 'yellow'], boardSize: 2 }, ['b', 'w', 'b', 'w', 'b', 'w', 'b', 'w']);
        const slot = L2.slots[5];
        const removeBlocker: MoveAction = { type: 'remove', pieceToRemove: { type: 'blocker', color: 'yellow', slotId: slot } };
        expect(encodeMove(L2, s, 'cyan', removeBlocker)).toBe(L2.offsets.blockerRemove + 5);
        const removeArrow: MoveAction = {
            type: 'remove',
            pieceToRemove: { type: 'arrow', color: 'b', fromStation: 'C', toStation: 'N', slotId: slot },
        };
        expect(encodeMove(L2, s, 'cyan', removeArrow)).toBe(L2.offsets.arrowRemove + 5);
    });

    it('rejects a move on a slot that is not on the board instead of guessing', () => {
        const s = createGame({ playerColors: ['cyan', 'yellow'], boardSize: 2 }, ['b', 'w', 'b', 'w', 'b', 'w', 'b', 'w']);
        const inactive = [...Array(72).keys()].find((i) => !L2.slotIndex.has(i))!;
        const m: MoveAction = { type: 'remove', pieceToRemove: { type: 'arrow', color: 'b', fromStation: 'C', toStation: 'N', slotId: inactive } };
        expect(() => encodeMove(L2, s, 'cyan', m)).toThrow();
    });
});
