/**
 * @file Replay saved training-runner matches to measure repeat actions, threats, captures and
 * development by player profile and phase.
 */

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { applyMove, legalMoves } from '@finity/engine';
import { moveCategory } from '@finity/agents';
import { evaluatePosition } from '../../../packages/agents/src/search/evaluate';
import { canFinish } from '../../../packages/agents/src/search/policy';
import { start, outcome, type Episode } from '../src/records';

interface RecordedGame extends Episode {
    players: string[];
}

/**
 * Initialize a group of play-style counters.
 *
 * @returns Fresh zero-valued counters.
 */
function empty() {
    return {
        turns: 0, ring: 0, arrow: 0, reverse: 0, remove: 0, basePost: 0, blocker: 0,
        repeat: 0, multipleRepeats: 0, repeatedReversal: 0, repeatedRing: 0, quietRepeat: 0, quietThird: 0, defensiveThird: 0,
        revisit: 0, rings: 0, safe: 0, captures: 0, createsThreat: 0, breaksThreat: 0,
        netGain: 0, netLoss: 0, fiveTurnLow: 0,
    };
}
const buckets = new Map<string, ReturnType<typeof empty>>();
const files = process.argv.slice(2);
assert(files.length, 'Pass one or more .jsonl or .jsonl.gz game files from matches.py');
let games = 0;

/**
 * Resolve saved legal indices and update the aggregate audit counters.
 *
 * @param g - Recorded episode with player labels and ending information.
 * @returns No value.
 * @throws If the game metadata, action indices or reconstructed outcome are inconsistent.
 */
function replay(g: RecordedGame) {
    const n = g.size;
    assert(g.players?.length === n);
    let s = start(n, g.pattern);
    let e = evaluatePosition(s);
    const seen = new Set([s.zobristHash]);
    const history = Array.from({ length: n }, () => [] as string[]);
    const counts = Array.from({ length: n }, () => [] as number[]);
    for (const j of g.indices) {
        const i = s.turnIndex;
        assert(s.playStatus === 'playing' && !s.winners.length);
        const move = legalMoves(s)[j];
        assert(move);
        const after = applyMove(s, move);
        const next = evaluatePosition(after);
        const beforeMe = e.seats[i], me = next.seats[i];
        const action = JSON.stringify(move);
        const recent = history[i].slice(-5).filter(x => x === action).length;
        const type = moveCategory(move);
        const gain = me.player.count - beforeMe.player.count;
        let captures = 0, defense = false;
        for (let k = 0; k < n; k++) {
            if (k === i) continue;
            captures += Math.max(0, e.seats[k].player.count - next.seats[k].player.count);
            if (canFinish(e.seats[k]) && !canFinish(next.seats[k]) && !next.seats[k].player.finished) defense = true;
        }
        const quiet = !captures && !e.seats.some(canFinish) && !next.seats.some(canFinish) && !gain;
        const round = history[i].length + 1;
        const phases = ['all', ...(round <= 6 ? ['opening'] : []), ...(round === 10 ? ['tenth'] : [])];
        const roles = ['profile/' + g.players[i], 'ending/' + g.reason, ...(i === g.winner ? ['winner'] : [])];
        for (const phase of phases) for (const role of roles) {
            const key = `${n}/${phase}/${role}`;
            const b = buckets.get(key) ?? empty();
            buckets.set(key, b);
            b.turns++;
            b[type]++;
            b.repeat += +(recent >= 1);
            b.multipleRepeats += +(recent >= 2);
            b.repeatedReversal += +(recent >= 1 && type === 'reverse');
            b.repeatedRing += +(recent >= 1 && type === 'ring');
            b.quietRepeat += +(recent >= 1 && quiet);
            b.quietThird += +(recent >= 2 && quiet);
            b.defensiveThird += +(recent >= 2 && defense);
            b.revisit += +seen.has(after.zobristHash);
            b.rings += me.player.count;
            b.safe += me.safeRings;
            b.captures += captures;
            b.createsThreat += +(!canFinish(beforeMe) && canFinish(me));
            b.breaksThreat += +defense;
            b.netGain += +(gain > 0);
            b.netLoss += +(gain < 0);
            // Compare with our own last five post-move counts. A repair may simply regain lost rings.
            b.fiveTurnLow += +(round > 5 && me.player.count <= Math.min(...counts[i].slice(-5)));
        }
        seen.add(after.zobristHash);
        history[i].push(action);
        counts[i].push(me.player.count);
        e = next;
        s = after;
    }
    assert.deepEqual(outcome(s), { hash: g.hash, reason: g.reason, winner: g.winner });
    games++;
}

for (const file of files) {
    const input = readFileSync(file);
    const text = (file.endsWith('.gz') ? gunzipSync(input) : input).toString('utf8');
    for (const line of text.split('\n')) if (line.trim()) replay(JSON.parse(line));
}
const results = Object.fromEntries([...buckets].sort(([x], [y]) => x.localeCompare(y)).map(([key, b]) =>
    [key, Object.fromEntries(Object.entries(b).map(([k, v]) => [k, k === 'turns' ? v : v / b.turns]))]));
console.log(JSON.stringify({ games, results }, null, 2));
