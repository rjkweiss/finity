/**
 * @file Measure reach, support, control and threats for the engine's configurable single-player
 * heuristic.
 */

import type { FinityGameState, PlayerColor, StationName } from "./types";
import { getAllArrows, occupiesHighPoint, stationControlledBy, ringCount } from "./engine";
import { analyzePaths, orphanExposure, reachableStationCount, reachableStations } from "./path-analyzer";
import { STATION_SLOTS } from "./topology";
import { layeredPlan, UNREACHABLE } from "./layered";

// =============================================================
// 1. Longest bridge path (offense)
// =============================================================

/**
 * Measure raw reach along the pattern without checking rings.
 *
 * @param state - Current game position.
 * @param color - Player whose position to score.
 * @returns Maximum station count including the starting station, or zero for no path.
 */
export const longestBridgePath = (
    state: FinityGameState,
    color: PlayerColor
): number => {
    const all = analyzePaths(state, color).all;
    let best = 0;
    for (const p of all) if (p.stations.length > best) best = p.stations.length;
    return best;
}

// =============================================================
// 2. Longest supported path (offense)
// =============================================================

/**
 * Measure progress along a ring-supported path.
 *
 * @param state - Current game position.
 * @param color - Player whose position to score.
 * @returns Maximum legal path length in stations, including the origin.
 */
export const longestSupportedPath = (
    state: FinityGameState,
    color: PlayerColor
): number => {
    return analyzePaths(state, color).longest;
}

// =============================================================
// 3. Reachable station count (offense)
// =============================================================

/** Re-exported from path-analyzer, which is its single home. */
export { reachableStationCount } from "./path-analyzer";

// =============================================================
// 4. Controlled station count (offense)
// =============================================================

/**
 * Count the high points owned by the player.
 *
 * @param state - Current game position.
 * @param color - Player whose position to score.
 * @returns Number of stations controlled by a base or innermost ring.
 */
export const controlledStationCount = (
    state: FinityGameState,
    color: PlayerColor
): number => {
    let count = 0;
    for (const station of Object.values(state.board.stations)) {
        if (stationControlledBy(station) === color) count++;
    }

    return count;
}

// =============================================================
// 5. Station-pair strength (offense)
// =============================================================

/**
 * Reward bridges between two controlled stations.
 *
 * @param state - Current game position.
 * @param color - Player whose position to score.
 * @returns Number of arrows whose two endpoints the player controls.
 */
export const stationPairStrength = (
    state: FinityGameState,
    color: PlayerColor
): number => {
    let score = 0;
    for (const arrow of getAllArrows(state)) {
        if (occupiesHighPoint(state, color, arrow.fromStation) &&
            occupiesHighPoint(state, color, arrow.toStation)) score++;
    }

    return score;
}

// =============================================================
// 6. Orphan vulnerability (defense) — the sixth metric
// =============================================================

/**
 * Measure fragile support in the player's arrow network.
 *
 * @param state - Current game position.
 * @param color - Player whose position to score.
 * @returns Number of distinct ring stations exposed to a single cut.
 */
export const orphanVulnerability = (state: FinityGameState, color: PlayerColor): number => {
    return orphanExposure(state, color);
}

// =============================================================
// Combined evaluation
// =============================================================

/**
 * Count available slots on each directed connection from reachable stations.
 *
 * @param state - Current game position.
 * @param color - Player whose position to score.
 * @returns Counts of connections with no open slots and with at least two open slots.
 */
const channelCounts = (
    state: FinityGameState,
    color: PlayerColor
): {closed: number; doubled: number} => {
    const frontier = reachableStations(state, color);
    let closed = 0;
    let doubled = 0;

    for (const from of frontier) {
        const neighbors = STATION_SLOTS[from];
        if (!neighbors) continue;

        for (const to of Object.keys(neighbors) as StationName[]) {
            if (!state.board.stations[to]) continue;
            const triplet = neighbors[to];
            if (!triplet) continue;

            let open = 0;
            for (const slotId of [triplet.L, triplet.C, triplet.R]) {
                const slot = state.board.slots[slotId];
                if (slot && !slot.contains && !slot.blocked) open++;
            }

            if (open === 0) closed++;
            else if (open >= 2) doubled++;
        }
    }

    return { closed, doubled };
};

/**
 * Count connections with no space to build from reachable stations.
 *
 * @param state - Current game position.
 * @param color - Player whose position to score.
 * @returns Number of directed connections whose slots are all occupied or blocked.
 */
export const closedChannels = (state: FinityGameState, color: PlayerColor): number => channelCounts(state, color).closed;

/**
 * Measure spare capacity around the reachable network.
 *
 * @param state - Current game position.
 * @param color - Player whose position to score.
 * @returns Number of directed connections with at least two free slots.
 */
export const channelRedundancy = (
    state: FinityGameState,
    color: PlayerColor
): number => channelCounts(state, color).doubled;

// =============================================================
// 9-10. Distance to completion (rings)
// =============================================================

/**
 * How close a player is to completing a path, in [0, 1]. Built on the layered
 * planner's `movesToWin`, which counts missing arrows AND missing rings, so a
 * ring on the route scores directly — the legacy terms only reward a ring when
 * it happens to extend a supported path or take a high point.
 *
 * Bounded rather than linear: going from 3 moves to 2 matters far more than
 * from 12 to 11, and "no route at all" is not merely "very far".
 */
const PROGRESS_SCALE = 6;

/**
 * Map the layered planner's remaining cost to a bounded score.
 *
 * @param state - Current game position.
 * @param color - Player whose position to score.
 * @returns Zero for an unreachable goal, otherwise six divided by the sum of six and the estimated
 *   cost.
 */
export const progress = (state: FinityGameState, color: PlayerColor): number => {
    const m = layeredPlan(state, color).movesToWin;
    return m === UNREACHABLE ? 0 : PROGRESS_SCALE / (PROGRESS_SCALE + m);
};

/**
 * Read the missing ring cost of the cheapest layered plan.
 *
 * @param state - Current game position.
 * @param color - Player whose position to score.
 * @returns Estimated number of rings still needed on that route.
 */
export const ringDeficit = (state: FinityGameState, color: PlayerColor): number =>
    layeredPlan(state, color).ringDeficit;


// =============================================================
// Rings on the board
// =============================================================

/**
 * Count the player's total ring inventory in play.
 *
 * @param state - Current game position.
 * @param color - Player whose position to score.
 * @returns Number of placed rings, including any at the center.
 */
export const ringsOnBoard = (state: FinityGameState, color: PlayerColor): number =>
    ringCount(state, color);

/**
 * Measure how widely a player's rings are distributed.
 *
 * @param state - Current game position.
 * @param color - Player whose position to score.
 * @returns Number of distinct non-center stations with at least one owned ring.
 */
export const ringSpread = (state: FinityGameState, color: PlayerColor): number => {
    let n = 0;
    for (const [name, st] of Object.entries(state.board.stations)) {
        if (name === 'C') continue;
        if (st.rings.some((r) => r !== null && r.color === color)) n++;
    }

    return n;
};

// =============================================================
// Base post threats
// =============================================================

/**
 * Check ordinary relocation by inspecting the destination and matching first arrows.
 *
 * @param state - Current game position.
 * @param color - Owner of the moving base.
 * @param station - Proposed non-center destination.
 * @param outArrows - Optional outgoing-arrow index for this position.
 * @returns True if the unoccupied base location can reach an owned ring.
 */
export const canRelocateBasePost = (
    state: FinityGameState,
    color: PlayerColor,
    station: StationName,
    outArrows?: ReadonlyMap<StationName, ReadonlyArray<{ to: StationName; color: string }>>,
): boolean => {
    const st = state.board.stations[station];
    if (!st || st.basePost || station === 'C') return false;

    // The destination is itself on the new path.
    if (st.rings.some((r) => r !== null && r.color === color)) return true;

    const first = state.pathPattern[0];
    const arrows = outArrows?.get(station)
        ?? getAllArrows(state)
            .filter((a) => a.fromStation === station)
            .map((a) => ({ to: a.toStation, color: a.color }));

    for (const a of arrows) {
        if (a.color !== first || a.to === 'C') continue;
        const target = state.board.stations[a.to];
        if (target?.rings.some((r) => r !== null && r.color === color)) return true;
    }

    return false;
};

/**
 * Group placed arrows by their origin.
 *
 * @param state - Current game position.
 * @returns Destination and color lists keyed by station.
 */
const outArrowIndex = (state: FinityGameState) => {
    const index = new Map<StationName, Array<{ to: StationName; color: string }>>();
    for (const a of getAllArrows(state)) {
        const list = index.get(a.fromStation) ?? [];
        list.push({ to: a.toStation, color: a.color });
        index.set(a.fromStation, list);
    }

    return index;
};

/**
 * Find controlled high points vulnerable to an opponent's relocation.
 *
 * @param state - Current game position.
 * @param color - Player whose position to score.
 * @returns Number of controlled stations at least one non-winning opponent could
 */
export const baseThreatsAgainst = (state: FinityGameState, color: PlayerColor): number => {
    const arrows = outArrowIndex(state);
    const opponents = state.config.playerColors.filter((c) => c !== color && !state.winners.includes(c));
    let n = 0;
    for (const [name, st] of Object.entries(state.board.stations) as [StationName, typeof state.board.stations[StationName]][]) {
        if (stationControlledBy(st) !== color) continue;
        if (opponents.some((o) => canRelocateBasePost(state, o, name, arrows))) n++;
    }

    return n;
};

/**
 * Find high points the player could take by relocating.
 *
 * @param state - Current game position.
 * @param color - Player whose position to score.
 * @returns Number of opposing stations that admit the player's base.
 */
export const baseThreatsBy = (state: FinityGameState, color: PlayerColor): number => {
    const arrows = outArrowIndex(state);
    let n = 0;
    for (const [name, st] of Object.entries(state.board.stations) as [StationName, typeof state.board.stations[StationName]][]) {
        const owner = stationControlledBy(st);
        if (!owner || owner === color) continue;
        if (canRelocateBasePost(state, color, name, arrows)) n++;
    }

    return n;
};
export interface EvalWeights {
    longestBridgePath: number;
    longestSupportedPath: number;
    reachableStationCount: number;
    controlledStationCount: number;
    stationPairStrength: number;
    orphanVulnerability: number; // if negative, vulnerability is bad
    closedChannels: number;
    channelRedundancy: number;
    progress: number; // closeness to a complete path; rewards rings directly
    ringDeficit: number; // negative: rings still to place on the route
    ringsOnBoard: number; // rings on the board show who is winning
    ringSpread: number;  // rings across many stations are a threat
    baseThreatsAgainst: number; // stations the opponent's base post could capture
    baseThreatsBy: number; // stations your base post could capture
}

/** Starting weights — tune against self-play(later -> ML tuned on headless self-play) */
export const DEFAULT_WEIGHTS: EvalWeights = {
    longestBridgePath: 2.0,         // previous val: 1.0
    longestSupportedPath: 6.0,      // previous val: 3.0,
    reachableStationCount: 1.5,
    controlledStationCount: 2.0,
    stationPairStrength: 2.0,       // previous val: 1.0
    orphanVulnerability: -2.5,
    closedChannels: -2.0,           // previous val: -4.0
    channelRedundancy: 1.5,
    progress: 40.0,                // previous val: 20.0
    ringDeficit: -1.0,
    ringsOnBoard: 1.5,
    ringSpread: 1.0,
    baseThreatsAgainst: -6.0, // prejudice this highly
    baseThreatsBy: 1.5,
};

/**
 * Combine the enabled positional features from one player's perspective.
 *
 * @param state - Current game position.
 * @param color - Player whose position to score.
 * @param weights - Coefficients for the heuristic features. Defaults to DEFAULT_WEIGHTS.
 * @returns Weighted score, with larger values favoring the player.
 */
export const evaluate = (
    state: FinityGameState,
    color: PlayerColor,
    weights: EvalWeights = DEFAULT_WEIGHTS,
): number => {
    return (
        weights.longestBridgePath * longestBridgePath(state, color) +
        weights.longestSupportedPath * longestSupportedPath(state, color) +
        weights.reachableStationCount * reachableStationCount(state, color) +
        weights.controlledStationCount * controlledStationCount(state, color) +
        weights.stationPairStrength * stationPairStrength(state, color) +
        weights.orphanVulnerability * orphanVulnerability(state, color) +
        weights.closedChannels * closedChannels(state, color) +
        weights.channelRedundancy * channelRedundancy(state, color) +
        weights.progress * progress(state, color) +
        weights.ringDeficit * ringDeficit(state, color) +
        weights.ringsOnBoard * ringsOnBoard(state, color) +
        weights.ringSpread * ringSpread(state, color) +
        weights.baseThreatsAgainst * baseThreatsAgainst(state, color) +
        weights.baseThreatsBy * baseThreatsBy(state, color)
    );
}
