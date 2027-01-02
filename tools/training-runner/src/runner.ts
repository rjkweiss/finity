/**
 * @file Process one scheduled match per input line, recording legal move indices, recommendations
 * and search statistics.
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { isDeepStrictEqual } from 'node:util';
import { applyMove, legalMoves, type MoveAction } from '@finity/engine';
import { GraphModel, hardSearch, minimax, mcts, seededRng, type HardOptions, type SearchResult } from '@finity/agents';
import { start, outcome, type Episode, type Size } from './records';

type Profile = 'medium' | 'hard' | 'variant';

/**
 * Load model and search options from worker environment variables.
 *
 * @param name - Environment prefix for the player being configured.
 * @returns Hard search options including any explicit model.
 * @throws If overrides attempt to change a schedule-controlled option.
 */
function profile(name: 'HARD' | 'VARIANT'): HardOptions {
    const path = process.env[name + '_MODEL'];
    const settings = JSON.parse(process.env[name + '_CONFIG'] || '{}');
    // A match's budget and seat seeds are always set by the schedule.
    for (const key of ['timeMs', 'iterations', 'maxNodes', 'seed', 'model', 'signal']) {
        assert(!(key in settings), 'Invalid agent override: ' + key);
    }
    return { ...settings, model: path ? new GraphModel(JSON.parse(readFileSync(path, 'utf8'))) : undefined };
}
const profiles = { hard: profile('HARD'), variant: profile('VARIANT') };
interface Job {
    id: string;
    size: Size;
    pattern: string;
    players: Profile[];
    seed: number;
    cap: number;
    jitter: number;
    /** Fixed-work runs use nodes at 2P and iterations otherwise. */
    work?: number;
    timeMs?: number;
    source: string;
}

type Result = SearchResult<'minimax' | 'mcts'>;

/**
 * Occasionally sample an early alternative while preserving tactical decisions.
 *
 * @param r - Completed search result.
 * @param ply - Zero-based move number.
 * @param jitter - Opening exploration probability.
 * @param rng - Seeded random fraction generator.
 * @returns Recommended action or a sampled opening alternative.
 */
function choose(r: Result, ply: number, jitter: number, rng: () => number) {
    // Vary openings without overriding wins, proven results or emergency replies.
    if (ply >= 16 || !jitter || r.stats.stop === 'win' || r.proof || r.cover || rng() >= jitter) return r.move;
    const pool = r.alternatives.slice(0, 4).filter(x =>
        r.algorithm === 'minimax' ? Math.abs(r.score) < 9000 && x.score >= r.score - 1.25
            : (x.visits ?? 0) >= Math.max(1, (r.alternatives[0].visits ?? 0) * .12));
    return pool.length > 1 ? pool[1 + Math.floor(rng() * (pool.length - 1))].move : r.move;
}

/**
 * Run a scheduled game up to the first finish, terminal result or move cap.
 *
 * @param job - One schedule entry with players, pattern, budget, seed and limits.
 * @returns Job metadata, episode trajectory, per-turn counters and elapsed seconds.
 * @throws For an invalid schedule or recommendation missing from the legal list.
 */
function play(job: Job) {
    const { size, pattern, cap, players, seed, jitter } = job;
    assert(players.length === size && players.every(p => ['hard', 'variant', 'medium'].includes(p)));
    assert(Number.isInteger(cap) && cap > 0);
    assert((job.work != null) !== (job.timeMs != null));
    assert(jitter >= 0 && jitter <= 1);
    const rng = seededRng(seed);
    let state = start(size, pattern);
    const rec: Episode = {
        size, pattern, indices: [], hash: '', winner: -1, reason: 'cap',
        source: job.source, policy: players.map(() => true), recommendations: [],
    };
    const stats: number[][] = [];
    const began = performance.now();
    for (let ply = 0; ply < cap && state.playStatus === 'playing' && !state.winners.length; ply++) {
        const seat = state.turnIndex;
        const ms = performance.now();
        const player = players[seat];
        const limit = { timeMs: job.timeMs, ...(size === 2 ? { maxNodes: job.work } : { iterations: job.work, seed }) };
        const result: Result = player !== 'medium' ? hardSearch(state, { ...profiles[player], ...limit })
            : size === 2 ? minimax(state, limit) : mcts(state, limit);
        const elapsed = performance.now() - ms;
        const legal = legalMoves(state);

        /**
         * Resolve a search action against the current engine list.
         *
         * @param m - Action to match structurally.
         * @returns Zero-based legal index, or −1 if the move is absent.
         */
        const index = (m: MoveAction) => legal.findIndex(v => isDeepStrictEqual(v, m));
        const recommended = index(result.move);
        assert(recommended >= 0);
        const played = choose(result, ply, jitter, rng);
        const selected = played === result.move ? recommended : index(played);
        assert(selected >= 0);
        rec.indices.push(selected);
        rec.recommendations!.push(recommended);
        const z = result.stats;
        stats.push([seat, Math.round(elapsed * 10) / 10, z.nodes, z.depth, z.rootMovesVisited ?? 0, +(z.stop === 'time'),
            z.graph?.evaluations ?? 0, z.graph?.policies ?? 0, +(!!result.cover)]);
        state = applyMove(state, legal[selected]);
    }
    Object.assign(rec, outcome(state));
    if (rec.indices.every((j, i) => j === rec.recommendations![i])) delete rec.recommendations;
    return { ...job, ...rec, stats, seconds: (performance.now() - began) / 1000 };
}

/**
 * Read scheduled jobs from standard input and print each result as a JSON line.
 *
 * @returns Promise resolving when input closes, rejected on a failed game or malformed request.
 */
async function run() {
    const stream = createInterface({ input: process.stdin, crlfDelay: Infinity });
    for await (const line of stream) {
        if (line.trim()) console.log(JSON.stringify(play(JSON.parse(line))));
    }
}
run().catch(e => { console.error(e); process.exitCode = 1; });
