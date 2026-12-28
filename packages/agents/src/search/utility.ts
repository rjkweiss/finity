import type { FinityGameState } from '@finity/engine';
import type { Evaluation, Assessment } from './evaluate';
import { index, popcount } from './routes';
import { destination } from './position';
import { settled, type SearchGuide } from './common';
/**
 * The multiplayer game rewards a protected cluster. Score useful links only
 * once per pair and prefer stations whose high points we can defend.
 */
export function raceStrength(e: Evaluation, a: Assessment) {
    if (a.player.finished) return -Infinity;
    const { player: p } = a;
    const { present } = e.position;
    let secured = 0;
    for (let k = 0; k < 96; k += 2) {
        if (!present[k] || !present[k + 1]) continue;
        const pair = (1 << index[destination(k)]) | (1 << index[destination(k + 1)]);
        if ((p.control & pair) === pair && (a.reachable & pair) === pair) secured++;
    }
    const best = a.plans[0]?.cost ?? 20;
    const second = a.plans[2]?.cost ?? best + 3;
    const backup = Math.max(0, 2.5 - (second - best));
    const pressure = a.finishBases ? 2.5 : a.finishRings || a.finishArrows.includes(1) ? Math.max(0, 3 - best) : 0;
    return a.value + 0.34 * p.rings[index[p.base]] + 0.14 * popcount(p.r1 & p.control)
        + 0.43 * secured + 0.19 * a.safeRings + 0.34 * backup + 1.15 * pressure;
}
/**
 * Utilities stay in absolute seat order throughout the tree. Winning the next
 * available rank gets 80% of the value. Beating other active players accounts
 * for the rest, so play remains meaningful after the first finisher.
 */
export function utilities(root: FinityGameState, s: FinityGameState, evaluate: () => Evaluation, guide?: SearchGuide): number[] {
    const colors = root.config.playerColors;
    const field = colors.filter(c => !root.winners.includes(c) && !root.defaulted.includes(c));
    const n = field.length;
    const out = colors.map(() => 0);
    if (s.endReason === 'repetition') return out;
    let rank = 0;
    const first = 0.8;
    const place = (r: number) => (r === 0 ? first : 0) + (1 - first) * (n - 1 - r) / (n - 1);
    const groups = settled(s) && s.ranking ? s.ranking : s.winners.map(c => [c]);
    const remaining = new Set(field);
    for (const group of groups) {
        const inField = group.filter(c => remaining.has(c));
        if (!inField.length) continue;
        let reward = 0;
        for (let i = 0; i < inField.length; i++) reward += place(rank++);
        for (const c of inField) {
            out[colors.indexOf(c)] = reward / inField.length;
            remaining.delete(c);
        }
    }
    if (!remaining.size) return out;
    const active = [...remaining].filter(c => !s.defaulted.includes(c)).map(c => colors.indexOf(c));
    if (!active.length) return out;
    if (settled(s)) {
        // A forced draw with no supplied standings shares the unclaimed places.
        const reward = active.reduce((sum, _, i) => sum + place(rank + i), 0) / active.length;
        for (const i of active) out[i] = reward;
        return out;
    }
    const e = evaluate();
    const values = active.map(i => {
        const base = raceStrength(e, e.seats[i]) + (s.turnIndex === i ? 0.46 : 0);
        return guide ? guide.strength(e, i, base) : base;
    });
    const best = Math.max(...values);
    const chances = values.map(v => Math.exp((v - best) / 2.45));
    const total = chances.reduce((a, b) => a + b, 0);
    for (let a = 0; a < active.length; a++) {
        let beaten = n - rank - active.length;
        for (let b = 0; b < active.length; b++) {
            if (a !== b) beaten += 1 / (1 + Math.exp((values[b] - values[a]) / 2.45));
        }
        out[active[a]] = (rank === 0 ? first * chances[a] / total : 0)
            + (1 - first) * beaten / (n - 1);
    }
    return out;
}
