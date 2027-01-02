/**
 * @file Enumerate pattern-matching paths, test ring support and cache reachability, lengths and
 * vulnerable stations.
 */

import type {
    FinityGameState,
    PlayerColor,
    ArrowState,
    StationName,
} from './types';


// =============================================================
// Public API
// =============================================================

const FULL_PATH_LENGTH = 9; // base post + 8 steps
const WORDS = 3; // 72 slots -> 3 x 32-bit words

// =============================================================
// Slot bitsets - used to track which bridges a path traverses
// =============================================================
type SlotSet = Uint32Array;
const EMPTY_SET: SlotSet = new Uint32Array(WORDS);

/**
 * Add a bridge to a path's slot bitset.
 *
 * @param base - Slot bits accumulated so far.
 * @param slotId - Traversed bridge slot.
 * @returns A copy with the requested bit set.
 */
const setWith = (base: SlotSet, slotId: number): SlotSet => {
    const out = new Uint32Array(base);
    out[slotId >>> 5] |= 1 << (slotId & 31);

    return out;
};

/**
 * Keep only slots shared by two paths.
 *
 * @param a - Bitset modified in place.
 * @param b - Read-only mask for the other path.
 * @returns No value.
 */
const intersectInto = (a: SlotSet, b: SlotSet): void => {
    for (let i = 0; i < WORDS; i++) a[i] &= b[i];
};

/**
 * Check all words of a slot bitset.
 *
 * @param a - Path or intersection mask.
 * @returns True if no slot remains set.
 */
const isEmptySet = (a: SlotSet): boolean => {
    for (let i = 0; i < WORDS; i++) if (a[i] !== 0) return false;

    return true;
};

// =============================================================
// Public analysis types
// =============================================================

/** One path, plus the set of bridges it traverses */
export interface PathRecord {
    readonly stations: StationName[];
    readonly arrows: SlotSet;
}

export interface PathBundle {
    readonly all: PathRecord[]; // every path of every length, including length-1 path [start]
    readonly legal: PathRecord[]; // those from all that satisfy ring support on intermediate stations
    readonly reachable: Set<StationName>; // union of stations over legal
    readonly longest: number; // longest legal path, measured in stations (not crossings)
    readonly hasFull: boolean; // A legal 9-station path terminating at center exists
    readonly fullDistinct: number; // distinct stations on the best legal full path, 0 if none
    readonly bestDistinct: number; // distinct stations on the best legal path of any length
}

// =============================================================
// Cache
// =============================================================
interface CacheEntry {
    bundle: PathBundle;
    stamp: string; // position hash the bundle was computed under
    exposure?: number; // lazily filled by orphanExposure
}

const CACHE = new WeakMap<FinityGameState, Map<string, CacheEntry>>();

/**
 * Look up a color and origin, rebuilding when the stored position hash differs.
 *
 * @param state - Current game position.
 * @param color - Player whose support paths to inspect.
 * @param from - Resolved starting station, or null for a missing base.
 * @returns Cached bundle with its stamp and optional exposure count.
 */
const cacheEntry = (
    state: FinityGameState,
    color: PlayerColor,
    from: StationName | null
): CacheEntry => {
    let byKey = CACHE.get(state);
    if (!byKey) {
        byKey = new Map();
        CACHE.set(state, byKey);
    }

    const key = `${color}|${from ?? ''}`;
    const existing = byKey.get(key);
    if (existing && existing.stamp === state.zobristHash) return existing;

    const entry: CacheEntry = {
        bundle: buildBundle(state, color, from),
        stamp: state.zobristHash,
    };
    byKey.set(key, entry);

    return entry;
};

/**
 * Discard all path summaries for one state object.
 *
 * @param state - State whose board or hash has changed.
 * @returns No value.
 */
export const invalidatePathCache = (state: FinityGameState): void => {
    CACHE.delete(state);
};

// =============================================================
// Core enumeration
// =============================================================
/**
 * Collect pattern-matching prefixes and their supported subset.
 *
 * @param state - Current game position.
 * @param color - Player whose support paths to inspect.
 * @param fromStation - Optional origin. Defaults to the player's base.
 * @returns Cached path bundle with reachable stations, lengths and finish flags.
 */
export const analyzePaths = (
    state: FinityGameState,
    color: PlayerColor,
    fromStation?: StationName
): PathBundle => {
    const start = fromStation ?? basePostStation(state, color);
    return cacheEntry(state, color, start).bundle;
};

/**
 * Represent a missing or inactive starting station.
 *
 * @returns Fresh empty path lists and zeroed summaries.
 */
const emptyBundle = (): PathBundle => {
    return {
        all: [],
        legal: [],
        reachable: new Set(),
        longest: 0,
        hasFull: false,
        fullDistinct: 0,
        bestDistinct: 0,
    };
};

/**
 * Expand prefixes one pattern step at a time and check intermediate visit counts.
 *
 * @param state - Current game position.
 * @param color - Player whose support paths to inspect.
 * @param start - Resolved origin, or null if the base is absent.
 * @returns All raw and supported paths with their reach and finish statistics.
 */
const buildBundle = (
    state: FinityGameState,
    color: PlayerColor,
    start: StationName | null
): PathBundle => {
    if (!start) return emptyBundle();

    const active = new Set(Object.keys(state.board.stations) as StationName[]);
    if (!active.has(start)) return emptyBundle();

    // index outgoing arrows per station per color once rather than rescanning STATION_SLOTS on every path extension
    const outIndex = buildOutIndex(state);

    const root: PathRecord = { stations: [start], arrows: EMPTY_SET };
    const all: PathRecord[] = [root];
    let frontier: PathRecord[] = [root];

    const pattern = state.pathPattern;
    for (let step = 0; step < pattern.length && frontier.length > 0; step++) {
        const want = pattern[step];
        const isLastStep = step === pattern.length - 1;
        const next: PathRecord[] = [];

        for (const path of frontier) {
            const tail = path.stations[path.stations.length - 1];
            const outgoing = outIndex.get(`${tail}|${want}`);
            if (!outgoing) continue;

            for (const arrow of outgoing) {
                const dest = arrow.toStation;

                // center may only ever be a path's final destination
                if (dest === 'C' && !isLastStep) continue;
                if (!active.has(dest)) continue;

                const rec: PathRecord = {
                    stations: [...path.stations, dest],
                    arrows: setWith(path.arrows, arrow.slotId),
                };
                next.push(rec);
                all.push(rec);
            }
        }

        frontier = next;
    }

    // Ring-supported filter, plus the derived summaries
    const legal: PathRecord[] = [];
    const reachable = new Set<StationName>();
    let longest = 0;
    let hasFull = false;
    let fullDistinct = 0;
    let bestDistinct = 0;

    for (const path of all) {
        if (!hasEnoughRings(state, color, path.stations)) continue;
        legal.push(path);
        for (const s of path.stations) reachable.add(s);
        if (path.stations.length > longest) longest = path.stations.length;
        const pathDistinct = new Set(path.stations).size;
        if (pathDistinct > bestDistinct) bestDistinct = pathDistinct;

        if (path.stations.length === FULL_PATH_LENGTH && path.stations[path.stations.length - 1] === 'C') {
            hasFull = true;

            // Count distinct stations on each path for ties between simultaneous finishes.
            if (pathDistinct > fullDistinct) fullDistinct = pathDistinct;
        }
    }

    return { all, legal, reachable, longest, hasFull, fullDistinct, bestDistinct };
};

/**
 * Index placed arrows for path expansion.
 *
 * @param state - Current game position.
 * @returns Lists keyed by origin station and required arrow color.
 */
const buildOutIndex = (state: FinityGameState): Map<string, ArrowState[]> => {
    const index = new Map<string, ArrowState[]>();
    for (const slot of state.board.slots) {
        const piece = slot.contains;
        if (!piece || piece.type !== 'arrow') continue;
        const key = `${piece.fromStation}|${piece.color}`;
        const list = index.get(key);
        if (list) list.push(piece);
        else index.set(key, [piece]);
    }

    return index;
};

/**
 * Test support for each intermediate visit, including repeated stations.
 *
 * @param state - Current game position.
 * @param color - Player whose support paths to inspect.
 * @param path - Station sequence including the exempt start and end.
 * @returns True if each intermediate station has enough of the player's rings.
 */
const hasEnoughRings = (state: FinityGameState, color: PlayerColor, path: StationName[]): boolean => {
    if (path.length < 3) return true;

    const visits: Record<string, number> = {};
    for (let i = 1; i < path.length - 1; i++) {
        visits[path[i]] = (visits[path[i]] ?? 0) + 1;
    }

    for (const stationName of Object.keys(visits)) {
        const station = state.board.stations[stationName as StationName];
        if (!station) return false;
        let owned = 0;
        for (const ring of station.rings) if (ring && ring.color === color) owned++;
        if (owned < visits[stationName]) return false;
    }

    return true;
};

// =============================================================
// Public API
// =============================================================

/**
 * Find the station holding a player's base post.
 *
 * @param state - Current game position.
 * @param color - Player whose support paths to inspect.
 * @returns Station name, or null if the player has no base.
 */
export const basePostStation = (
    state: FinityGameState,
    color: PlayerColor
): StationName | null => {
    for (const [name, station] of Object.entries(state.board.stations)) {
        if (station.basePost === color) {
            return name as StationName;
        }
    }

    return null;
};

/**
 * Collect stations appearing on supported prefixes.
 *
 * @param state - Current game position.
 * @param color - Player whose support paths to inspect.
 * @param fromStation - Optional origin. Defaults to the player's base.
 * @returns Cached set including the active origin. Treat the set as read-only.
 */
export const reachableStations = (
    state: FinityGameState,
    color: PlayerColor,
    fromStation?: StationName,
): Set<StationName> => {
    return analyzePaths(state, color, fromStation).reachable;
}

/**
 * Check for a supported eight-crossing route to the center.
 *
 * @param state - Current game position.
 * @param color - Player whose support paths to inspect.
 * @returns True if at least one such path exists.
 */
export const hasFullPath = (
    state: FinityGameState,
    color: PlayerColor
): boolean => {
    return analyzePaths(state, color).hasFull;
}

/**
 * Score complete paths for the simultaneous-finish tiebreak.
 *
 * @param state - Current game position.
 * @param color - Player whose support paths to inspect.
 * @returns Maximum distinct stations on one winning path, or zero.
 */
export const fullPathStationCount = (
    state: FinityGameState,
    color: PlayerColor
): number => {
    return analyzePaths(state, color).fullDistinct;
};

/**
 * Compare station coverage across all supported path lengths.
 *
 * @param state - Current game position.
 * @param color - Player whose support paths to inspect.
 * @returns Maximum distinct stations on a single supported path, or zero.
 */
export const bestPathStationCount = (
    state: FinityGameState,
    color: PlayerColor
): number => {
    return analyzePaths(state, color).bestDistinct;
}

/**
 * List pattern-matching prefixes with enough rings for intermediate visits.
 *
 * @param state - Current game position.
 * @param color - Player whose support paths to inspect.
 * @param fromStation - Optional origin. Defaults to the player's base.
 * @returns Station sequences from the shared cache, including the trivial start when active.
 */
export const legalPaths = (
    state: FinityGameState,
    color: PlayerColor,
    fromStation?: StationName,
): StationName[][] => {
    return analyzePaths(state, color, fromStation).legal.map((p) => p.stations);
}

/**
 * List pattern-matching prefixes before the ring check.
 *
 * @param state - Current game position.
 * @param color - Player whose support paths to inspect.
 * @param fromStation - Optional origin. Defaults to the player's base.
 * @returns Station sequences, including unsupported paths.
 */
export const rawPaths = (
    state: FinityGameState,
    color: PlayerColor,
    fromStation?: StationName
): StationName[][] => {
    return analyzePaths(state, color, fromStation).all.map((p) => p.stations);
};

/**
 * Measure the longest supported prefix in stations.
 *
 * @param state - Current game position.
 * @param color - Player whose support paths to inspect.
 * @returns Station count including the start, or zero when no start is available.
 */
export const longestLegalPathLength = (
    state: FinityGameState,
    color: PlayerColor
): number => {
    return analyzePaths(state, color).longest;
}

/**
 * Count the distinct stations reached by supported paths.
 *
 * @param state - Current game position.
 * @param color - Player whose support paths to inspect.
 * @returns Size of the reachable set, including an active origin.
 */
export const reachableStationCount = (
    state: FinityGameState,
    color: PlayerColor
): number => {
    return analyzePaths(state, color).reachable.size;
}

/**
 * Measure progress for the multiplayer restriction.
 *
 * @param state - Current game position.
 * @param color - Player whose support paths to inspect.
 * @returns Maximum supported arrow crossings, with a floor of zero.
 */
export const longestPathCrossings = (
    state: FinityGameState,
    color: PlayerColor
): number => {
    const longest = analyzePaths(state, color).longest;
    return longest > 0 ? longest - 1: 0;
};

// =============================================================
// Orphan exposure — replaces the clone-per-arrow probe loop
// =============================================================

/**
 * Intersect the bridge sets of all supported routes to each eligible ring station.
 *
 * @param state - Current game position.
 * @param color - Player whose support paths to inspect.
 * @returns Count of reachable non-base, non-center ring stations with a common cut arrow.
 */
export const orphanExposure = (
    state: FinityGameState,
    color: PlayerColor
): number => {
    const base = basePostStation(state, color);
    if (!base) return 0;

    const entry = cacheEntry(state, color, base);
    if (entry.exposure !== undefined) return entry.exposure;

    const { legal, reachable } = entry.bundle;

    // stations holding this color's rings. The base-post station and the center are never orphaned, matching clearOrphans
    const ringStations: StationName[] = [];
    for (const [name, station] of Object.entries(state.board.stations)) {
        if (name === base || name === 'C') continue;
        if (!reachable.has(name as StationName)) continue;
        if(station.rings.some((r) => r !== null && r.color === color)) {
            ringStations.push(name as StationName);
        }
    }

    if (ringStations.length === 0) {
        entry.exposure = 0;
        return 0;
    }

    // running intersection of traversed bridge sets per candidate station
    const cut = new Map<StationName, SlotSet | null>();
    const watch = new Set(ringStations);

    for (const path of legal) {
        // A station appearing twice in one path still intersects once
        let seen: Set<StationName> | null = null;
        for (const s of path.stations) {
            if (!watch.has(s)) continue;
            if (seen === null) seen = new Set();
            if (seen.has(s)) continue;
            seen.add(s);

            const current = cut.get(s);
            if (current === undefined) {
                cut.set(s, new Uint32Array(path.arrows));
            } else if (current !== null) {
                intersectInto(current, path.arrows);
                if (isEmptySet(current)) cut.set(s, null);
            }
        }
    }

    let exposed = 0;
    for (const s of ringStations) {
        const c = cut.get(s);
        if (c && !isEmptySet(c)) exposed++;
    }

    entry.exposure = exposed;
    return exposed;
};
