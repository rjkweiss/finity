/**
 * @file Offer a four-player opening or recovery candidate to graph-guided search and report whether
 * it was played.
 */

import { applyMove, stationControlledBy, START_STATIONS, type FinityGameState, type MoveAction, type StationName } from '@finity/engine';
import type { Evaluation } from '../search/evaluate';
import { canFinish, type Choice } from '../search/policy';
import { returningBridge } from './bridge';
import { GraphGuide, type GuideOptions } from './guide';
import { GraphModel } from './model';
import parent from './checkpoint.json';
import opening from './opening.json';


let head: GraphModel | undefined;

/**
 * Check turn alignment, seat, opening colors and retirements.
 *
 * @param s - Current table state in original seat order.
 * @returns True when the specialized response guide is eligible.
 */
export function shouldRespond(s: FinityGameState) {
    return s.playStatus === 'playing' && s.config.boardSize === 4 && s.config.playerColors.length === 4 &&
        (s.turnIndex === 1 || s.turnIndex === 3) && s.moveHistory.length % 4 === s.turnIndex &&
        !s.winners.length && !s.defaulted.length && s.pathPattern[0] !== s.pathPattern[1];
}

type Opening = { idea: 'open' | 'pair' | 'grow'; round: number; home: StationName; hub: StationName; side: StationName };
type Plan = Opening | { idea: 'bridge'; pivot: boolean };
type Idea = Opening['idea'] | 'pivot-out' | 'pivot-home' | NonNullable<ReturnType<typeof returningBridge>>['idea'];
export interface ResponseAdvice {
    move: MoveAction;
    idea: Idea;
    /** Graph policy head or tactical rule that offered the extra candidate. */
    source: string;
    /** Where present, a separate policy supported the same action group. */
    endorsedBy?: string;
    /** Rank after mixing graph and static policy, just before this proposal. */
    rank: number;
    /** Increase to root priority before normalizing priors. */
    boost: number;
    taken: boolean;
}

/**
 * Match an arrow against the first pattern color and a directed pair.
 *
 * @param s - Position providing the pattern.
 * @param x - Piece to inspect, possibly absent.
 * @param from - Required origin.
 * @param to - Required destination.
 * @returns True for a matching arrow.
 */
function arrow(s: FinityGameState, x: MoveAction['pieceToAdd'] | null, from: StationName, to: StationName) {
    return x?.type === 'arrow' && x.color === s.pathPattern[0] && x.fromStation === from && x.toStation === to;
}

/**
 * Recognize opening and recovery opportunities from current control and move history.
 *
 * @param s - Eligible four-player position.
 * @returns Applicable plan and stage, or undefined.
 */
function plan(s: FinityGameState): Plan | undefined {
    const p = s.turnIndex, round = 1 + Math.floor(s.moveHistory.length / 4);
    if (round > 28) return;
    const start = START_STATIONS[4], home = start[p], hub = p === 1 ? 'N' : 'S', side = p === 1 ? 'FNE' : 'FSW';
    const board = s.board.stations, me = s.config.playerColors[p];

    /**
     * Look for an existing first-color crossing.
     *
     * @param a - Origin station.
     * @param b - Destination station.
     * @returns True if any board slot carries it.
     */
    const entry = (a: StationName, b: StationName) => s.board.slots.some(z => arrow(s, z.contains, a, b));
    const outside = arrow(s, s.moveHistory[p]?.move.pieceToAdd, home, side);
    const transfer = s.moveHistory[p + 12]?.move.pieceToAdd;
    const landed = outside && transfer?.type === 'basePost' && transfer.toStation === hub;
    if (round <= 5 && (round === 1 || outside)) {
        const available = board[home].basePost === me && !board[hub].basePost;
        const ring = board[side].rings.some(r => r?.color === me);

        /**
         * Check the preceding seat's route into the hub.
         *
         * @returns True when its starting station has a first-color arrow toward the hub.
         */
        const approach = () => entry(start[p - 1], hub);
        if ((round === 1 && approach()) ||
            (round === 2 && available && entry(home, side)) ||
            (round === 3 && available && ring) ||
            (round === 4 && available && ring && entry(hub, side)) ||
            (round === 5 && board[hub].basePost === me && approach() &&
                board[hub].rings.some(r => r?.color === s.config.playerColors[p - 1]))) {
            return { idea: 'open', round, home, hub, side };
        }
    }
    if (landed && round >= 6 && round <= 9 && board[hub].basePost === me) {
        const back = entry(side, hub), out = entry(hub, side);
        if (round <= 8 && back !== out) return { idea: 'pair', round, home, hub, side };
        if (back && out && board[side].rings.filter(r => r?.color === me).length < 2) {
            return { idea: 'grow', round, home, hub, side };
        }
    }
    if (!landed && round >= 7) return { idea: 'bridge', pivot: outside && round <= 9 };
}

/**
 * Compare the opening head's first choice with the current stage.
 *
 * @param s - Current four-player state.
 * @param opening - Opening idea, round and relevant stations.
 * @param m - Highest-scoring action to check.
 * @returns True when the move implements this stage.
 */
function fits(s: FinityGameState, { idea, round, home, hub, side }: Opening, m: MoveAction) {
    const x = m.pieceToAdd;
    if (idea === 'pair') return m.type === 'place' && (arrow(s, x, side, hub) || arrow(s, x, hub, side));
    if (idea === 'grow' || round === 2) return x?.type === 'ring' && m.station === side;
    if (round === 1 || round === 3) return m.type === 'place' && arrow(s, x, round === 1 ? home : hub, side);
    if (round === 4) return x?.type === 'basePost' && x.toStation === hub;
    return round === 5 && m.type === 'remove' && arrow(s, m.pieceToRemove, START_STATIONS[4][s.turnIndex - 1], hub);
}

/**
 * Try to pivot via an outside stack or propose a return bridge.
 *
 * @param e - Evaluation of the current position.
 * @param choices - Legal actions in static order.
 * @param pivot - Whether to try a pivot after an interrupted transfer.
 * @returns Suggested recovery with its purpose, or undefined if unavailable.
 */
function recover(e: Evaluation, choices: Choice[], pivot: boolean): { move: MoveAction; idea: Idea } | undefined {
    const s = e.position.state;
    if (pivot) {
        const p = s.turnIndex, me = s.config.playerColors[p];
        if (s.moveHistory[p + 12].move.pieceToAdd?.type === 'basePost') return;
        const home = START_STATIONS[4][p], hub = p === 1 ? 'N' : 'S', side = p === 1 ? 'FNE' : 'FSW';
        const b = s.board.stations;

        /**
         * Detect a first-color arrow needed for an outside pivot.
         *
         * @param from - Origin station.
         * @param to - Destination station.
         * @returns True if the directed crossing exists.
         */
        const entry = (from: StationName, to: StationName) => s.board.slots.some(z => arrow(s, z.contains, from, to));
        if (stationControlledBy(b[hub]) !== me && stationControlledBy(b[side]) === me &&
            b[side].rings.some(r => r?.color === me) && entry(home, side) && entry(side, home)) {
            if (b[home].basePost === me && s.moveHistory.length < 32) {
                const move = choices.find(({ move: m }) => m.pieceToAdd?.type === 'basePost' && m.pieceToAdd.toStation === side)?.move;
                if (move && applyMove(s, move).board.stations[side].rings.some(r => r?.color === me)) {
                    return { move, idea: 'pivot-out' };
                }
            }
            if (b[side].basePost === me && !stationControlledBy(b[home])) {
                const move = choices.find(({ move: m }) => m.pieceToAdd?.type === 'ring' && m.station === home)?.move;
                if (move) return { move, idea: 'pivot-home' };
            }
        }
    }
    return returningBridge(e, choices);
}
export class ResponseGuide extends GraphGuide {
    private readonly plan?: Plan;
    private advice?: Omit<ResponseAdvice, 'taken'>;
    skipStationPrior = false;

    /**
     * Initialize graph guidance and identify an opening plan when policy scoring is active.
     *
     * @param s - Root state for this turn.
     * @param model - General graph model.
     * @param options - Policy mix and search guidance settings.
     */
    constructor(s: FinityGameState, model: GraphModel, options: GuideOptions) {
        super(model, options);
        if (options.policyMix !== 0) this.plan = plan(s);
    }

    /**
     * Choose an exploration override for a recognized opening.
     *
     * @returns Coefficient 2.4 for an opening, otherwise undefined.
     */
    get openingExploration() {
        return this.plan && this.plan.idea !== 'bridge' ? 2.4 : undefined;
    }

    /**
     * Score all choices using the fitted action head and frozen parent encoder.
     *
     * @param e - Evaluation of the current position.
     * @param choices - Nonempty legal list in static order.
     * @returns First action with the highest opening logit.
     */
    private recommend(e: Evaluation, choices: Choice[]) {
        // Only the action layers were fitted. Use the same frozen parent encoder.
        const model = head ??= new GraphModel({
            ...parent, name: opening.name, weights: { ...parent.weights, ...opening.weights },
        });
        const logits = model.score(e, choices, model.forward(e));
        this.stats.evaluations++;
        this.stats.policies++;
        this.stats.candidates += choices.length;
        let best = 0;
        for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
        return choices[best];
    }

    /**
     * Promote one corroborated opening or recovery while preserving all legal choices.
     *
     * @param e - Evaluation of the current position.
     * @param choices - Candidate actions in static order.
     * @param ply - Half-moves from the root. Only the root can receive a boost.
     * @returns Ordered choices with any accepted suggestion first.
     * @throws If a proposed action is missing from the ranked list.
     */
    override order(e: Evaluation, choices: Choice[], ply: number) {
        const ranked = super.order(e, choices, ply);
        if (ply !== 0 || !this.plan || choices.length <= 1 || e.seats.some(canFinish)) return ranked;
        let move: MoveAction, idea: Idea, source: string, boost: number, endorsedBy: string | undefined;
        if (this.plan.idea === 'bridge') {
            const suggestion = recover(e, choices, this.plan.pivot);
            if (!suggestion) return ranked;
            // The head has to agree about the move group. Let the tactical check
            // choose a specific legal channel within that group.
            const proposal = choices.find(c => c.move === suggestion.move);
            if (this.recommend(e, choices).group !== proposal?.group) return ranked;
            endorsedBy = opening.name;
            move = suggestion.move;
            idea = suggestion.idea;
            source = idea === 'pivot-out' || idea === 'pivot-home' ? 'pivot' : 'bridge';
            boost = 5.5;
        } else {
            move = this.recommend(e, choices).move;
            if (!fits(e.position.state, this.plan, move)) return ranked;
            idea = this.plan.idea;
            source = opening.name;
            boost = 8;
            this.skipStationPrior = true;
        }
        const index = ranked.findIndex(q => q.move === move);
        if (index < 0) throw new Error('Response outside the legal list');
        this.advice = { move, idea, source, rank: index + 1, boost, endorsedBy };
        // prepareRoot adds 0.2 * policy. Spend one of its 20 evaluations on
        // this suggestion and preserve every other move for progressive widening.
        const selected = ranked[index];
        return [{ ...selected, policy: (selected.policy ?? 0) + 5 * boost }, ...ranked.filter(q => q !== selected)];
    }

    /**
     * Compare the selected action with this search's advice by object identity.
     *
     * @param chosen - Action chosen by the search.
     * @returns Proposal, priority adjustment and selection flag, or undefined without advice.
     */
    report(chosen: MoveAction): ResponseAdvice | undefined {
        if (this.advice) return { ...this.advice, taken: this.advice.move === chosen };
    }
}
