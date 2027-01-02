/**
 * @file Blend per-turn graph predictions with static search values and legal move priorities.
 **/

import { DRAW_ROUND_LIMIT } from '@finity/engine';
import { checkRange, type SearchGuide } from '../search/common';
import type { Assessment, Evaluation } from '../search/evaluate';
import { canFinish, type Choice } from '../search/policy';
import type { GraphModel } from './model';

export interface GuideOptions {
    /** How much to trust the learned odds relative to the handcrafted evaluation. */
    valueMix?: number;
    /** Mix in the move head before applying the selective search width. */
    policyMix?: number;
    /** Last ply at which to spend time on move proposals, starting at zero. */
    policyDepth?: number;
    /** Conversion from predicted log odds to planner units. */
    scale?: number;
    /** Encourage stable progress toward the minimum of seven intermediate rings. */
    development?: number;
    /** Penalize a live next-but-one threat when scoring multiplayer root actions. */
    threatCost?: number;
    /** Revisit the policy when the first minimax recommendation is provably losing. */
    rescueLoss?: boolean;
    /** Prior discount on a third quiet reversal within six of our own turns. */
    retryCost?: number;
}

/** One per turn. Only predictions for identical observations may be reused within a search. */
export class GraphGuide implements SearchGuide {
    readonly stats;
    private readonly valueMix: number;
    private readonly policyMix: number;
    private readonly policyDepth: number;
    private readonly scale: number;
    private readonly development: number;
    readonly threatCost: number;
    readonly rescueLoss: boolean;
    private readonly retryCost: number;
    private readonly cache = new Map<string, ReturnType<GraphModel['forward']>>();

    /**
     * Validate mixture weights and start a fresh prediction cache.
     *
     * @param model - Loaded graph network shared across turns.
     * @param options - Value, policy, depth and tactical adjustments.
     * @throws RangeError for an invalid guide option.
     */
    constructor(private readonly model: GraphModel, options: GuideOptions) {
        this.valueMix = checkRange('valueMix', options.valueMix ?? .75, 0, 1, false);
        this.policyMix = checkRange('policyMix', options.policyMix ?? .55, 0, 1, false);
        this.policyDepth = checkRange('policyDepth', options.policyDepth ?? 1, 0, 12);
        this.scale = checkRange('scale', options.scale ?? 2.45, .1, 12, false);
        this.development = checkRange('development', options.development ?? 0, 0, 2, false);
        this.rescueLoss = options.rescueLoss ?? false;
        this.threatCost = checkRange('threatCost', options.threatCost ?? 0, 0, 10, false);
        this.retryCost = checkRange('retryCost', options.retryCost ?? 0, 0, 10, false);
        this.stats = { model: model.name, evaluations: 0, policies: 0, candidates: 0 };
    }

    /**
     * Detect a third matching quiet four-player reversal in six personal turns.
     *
     * @param before - Evaluation before the move.
     * @param after - Evaluation after the move.
     * @param choice - Legal choice being assessed.
     * @returns Configured priority penalty, or zero if the exchange is tactical or new.
     */
    retry(before: Evaluation, after: Evaluation, choice: Choice) {
        const m = choice.move;
        const x = m.pieceToAdd;
        const seats = before.seats;
        if (!this.retryCost || seats.length !== 4 || m.type !== 'replace' || x?.type !== 'arrow' ||
            seats.some((a, i) => a.player.finished || canFinish(a) || after.seats[i].player.finished ||
                canFinish(after.seats[i]) || a.player.count !== after.seats[i].player.count)) return 0;
        // Prefer a different plan only in a quiet exchange. A repeated defense can be forced.
        const s = before.position.state, actor = seats[s.turnIndex].player.color;
        let count = 0, seen = 0;
        for (let i = s.moveHistory.length - 1; i >= 0 && seen < 5; i--) {
            const h = s.moveHistory[i];
            if (h.color !== actor) continue;
            seen++;
            const a = h.move.pieceToAdd;
            if (h.move.type === 'replace' && a?.type === 'arrow' && a.slotId === x.slotId &&
                a.fromStation === x.fromStation && a.color === x.color && ++count >= 2) return this.retryCost;
        }
        return 0;
    }

    /**
     * Reuse an embedding for a matching board, turn, draw clock and winners within this search.
     *
     * @param e - Evaluation of the current position.
     * @returns Network values and station and seat embeddings.
     */
    private predict(e: Evaluation) {
        const s = e.position.state;
        const key = s.zobristHash + '/' + s.turnIndex + '/' + s.turnsSinceRingChange + '/' + s.winners.join(',');
        const hit = this.cache.get(key);
        if (hit) return hit;
        const result = this.model.forward(e);
        if (this.cache.size >= 2048) this.cache.clear();
        this.cache.set(key, result);
        this.stats.evaluations++;
        return result;
    }

    /**
     * Reward protected development up to seven rings.
     *
     * @param a - Player's support assessment.
     * @returns Scaled bonus favoring stable rings.
     */
    private building(a: Assessment) {
        const stable = Math.min(7, a.safeRings);
        // Full credit for a supported, protected ring. A loose ring can disappear on a cut.
        return this.development * (.75 * stable + .25 * Math.min(7, a.player.count));
    }

    /**
     * Blend duel logit differences with a heuristic lead and development bonus.
     *
     * @param e - Evaluation of the current position.
     * @param hero - Root player's seat index.
     * @param base - Heuristic duel score difference.
     * @returns Estimated advantage including the draw-clock discount.
     */
    advantage(e: Evaluation, hero: number, base: number) {
        const bonus = this.building(e.seats[hero]) - this.building(e.seats[1 - hero]);
        if (!this.valueMix) return base + bonus;
        const v = this.predict(e).values;
        const left = 2 * DRAW_ROUND_LIMIT - e.position.state.turnsSinceRingChange;
        const odds = (v[hero] - v[1 - hero]) * this.scale * (left < 5 ? 0.38 + 0.124 * left : 1);
        return base + this.valueMix * (odds - base) + bonus;
    }

    /**
     * Blend multiplayer strength with a smaller learned weight after a seat retires.
     *
     * @param e - Evaluation of the current position.
     * @param seat - Absolute seat index.
     * @param base - Heuristic strength including any turn bonus.
     * @returns Adjusted race strength for one player.
     */
    strength(e: Evaluation, seat: number, base: number) {
        if (!this.valueMix) return base + this.building(e.seats[seat]);
        // The dataset stops at first place. Give the planner more weight for subsequent ranks.
        const mix = e.seats.some(a => a.player.finished) ? this.valueMix * .35 : this.valueMix;
        return base + mix * (this.predict(e).values[seat] * this.scale - base) + this.building(e.seats[seat]);
    }

    /**
     * Rerank early candidates while retaining tactical priorities and channel diversity.
     *
     * @param e - Evaluation of the current position.
     * @param choices - Legal choices in static order.
     * @param ply - Distance from the search root in half-moves.
     * @returns Complete choice list in exploration order.
     */
    order(e: Evaluation, choices: Choice[], ply: number) {
        if (!this.policyMix || ply > this.policyDepth || choices.length <= 1) return choices;
        const proposals = ply === 0 ? choices : choices.slice(0, 24);
        const scores = this.model.score(e, proposals, this.predict(e));
        this.stats.policies++;
        this.stats.candidates += scores.length;
        const peak = Math.max(...scores);
        const head = proposals.map((c, i) => {
            const policy = this.policyMix * Math.max(-8, scores[i] - peak);
            // Preserve tactical warnings, winning actions and a static component for novel ideas.
            const priority = (c.finish || Math.abs(c.priority) >= 12 ? c.priority : c.priority * (1 - this.policyMix)) + policy;
            return { ...c, priority, policy };
        }).sort((a, b) => b.priority - a.priority);
        // Re-establish channel diversity after reranking. No move disappears from the list.
        const groups = new Set<number>();
        const first: Choice[] = [], rest: Choice[] = [];
        for (const c of head) {
            (groups.has(c.group) ? rest : first).push(c);
            groups.add(c.group);
        }
        return first.concat(rest, choices.slice(head.length));
    }
}
