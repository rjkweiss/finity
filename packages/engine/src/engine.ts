/**
 * @file Build game states, inspect pieces and resolve validated moves, including finishes, draws and
 * repetition.
 */

import type {
    FinityGameState,
    GameConfig,
    BoardState,
    StationState,
    SlotState,
    ArrowState,
    RingState,
    BlockerState,
    BasePostMove,
    MoveAction,
    RecordedMove,
    PlayerColor,
    ArrowColor,
    StationName,
    Channel,
} from './types';

import {
    isArrow, isRing, isBlocker, isBasePost,
} from './types';

import {
    buildTopology,
    STATION_SLOTS,
    getSlotInterferences,
    getSlotNeighbors,
} from './topology';

import {
    reachableStations,
    hasFullPath,
    fullPathStationCount,
    invalidatePathCache
} from './path-analyzer';

import { computeZobristHash } from './zobrist';
import { boardHash } from './no-undo';

// =============================================================
// Tunables
// =============================================================

/**
 * Number of full rounds without any change to the total ring count after which
 * the game is declared a draw (deadlock). Scaled by player count into a turn limit inside checkVictory
 */
export const DRAW_ROUND_LIMIT = 10;

export const DEFAULT_REPETITION_LIMIT = 3;


// =============================================================
// Game Creation
// =============================================================

/**
 * Initialize the board, turn order and first repetition count.
 *
 * @param config - Board size, ordered seats and optional repetition limit.
 * @param pathPattern - Eight arrow colors in traversal order, supplied by the caller.
 * @returns A version 1 state with the first seat to move.
 */
export const createGame = (
    config: GameConfig,
    pathPattern: ArrowColor[],
): FinityGameState => {
    const { playerColors, boardSize } = config;
    const topology = buildTopology(boardSize);
    const board = createInitialBoard(topology.stations, playerColors, topology.startStations);

    const game: FinityGameState = {
        version: 1,
        gsId: '',  // assigned externally (by orchestrator or DB)
        config,
        board,
        turnIndex: 0,
        defaulted: [],
        playStatus: 'playing',
        moveHistory: [],
        winners: [],
        pathPattern,
        turnsSinceRingChange: 0,
        zobristHash: '0',
    };

    game.zobristHash = computeZobristHash(game);
    game.positionCounts = { [boardHash(game)]: 1 };
    return game;
}

/**
 * Set up active stations, starting pieces and all 72 slot records.
 *
 * @param stations - Station names for this topology.
 * @param playerColors - Seat colors in turn order.
 * @param startStations - Base locations indexed by seat.
 * @returns A board with base posts, blockers and the initial center stack.
 */
const createInitialBoard = (
    stations: StationName[],
    playerColors: PlayerColor[],
    startStations: StationName[],
): BoardState => {
    // Initialize all stations
    const stationMap: Record<string, StationState> = {};
    for (const name of stations) {
        stationMap[name] = {
            id: name,
            coord: '',
            rings: [null, null, null],
            basePost: null,
        };
    }

    // Always include center
    if (!stationMap['C']) {
        stationMap['C'] = { id: 'C', coord: '0,0', rings: [null, null, null], basePost: null };
    }

    // Place base posts at start stations
    playerColors.forEach((color, i) => {
        const station = startStations[i];
        if (stationMap[station]) {
            stationMap[station].basePost = color;
        }
    });

    // Place initial rings on the center station: one large ring per player, bottom to top in reverse seating order

    const reversedColors = [...playerColors].reverse();
    stationMap['C'].rings = [
        reversedColors[0] ? { type: 'ring', color: reversedColors[0], size: 'l' } as RingState : null,
        reversedColors[1] ? { type: 'ring', color: reversedColors[1], size: 'l' } as RingState : null,
        reversedColors[2] ? { type: 'ring', color: reversedColors[2], size: 'l' } as RingState : null,
    ];

    // Initialize all 72 slots as empty
    const slots: SlotState[] = Array.from({ length: 72 }, (_, i) => ({
        id: i,
        contains: null,
        blocked: false,
    }));

    // Place initial blockers: each player gets 2 blockers on L and R channels
    // from their start station toward center
    playerColors.forEach((color, i) => {
        const startStation = startStations[i];
        const stationSlots = STATION_SLOTS[startStation];
        if (stationSlots && stationSlots['C' as StationName]) {
            const channels = stationSlots['C' as StationName] as Record<Channel, number>;
            if (channels.L !== undefined) {
                slots[channels.L].contains = { type: 'blocker', color, slotId: channels.L };
            }
            if (channels.R !== undefined) {
                slots[channels.R].contains = { type: 'blocker', color, slotId: channels.R };
            }
        }
    });

    return {
        stations: stationMap as Record<StationName, StationState>,
        slots,
    };
}

// =============================================================
// State Queries
// =============================================================

/** Available indicators before drawing eight colors without replacement. */
export const PATH_INDICATOR_SUPPLY: Readonly<Record<ArrowColor, number>> = { b: 6, w: 6 };

/** Length of the path pattern drawn at setup */
export const PATH_PATTERN_LENGTH = 8;

/**
 * Draw eight colors by decrementing the available counts after each draw.
 *
 * @param rng - Independent samples in [0, 1). Defaults to Math.random.
 * @returns An ordered pattern sampled without replacement from six of each color.
 */
export const drawPathPattern = (rng: () => number = Math.random): ArrowColor[] => {
    const pool: Record<ArrowColor, number> = { ...PATH_INDICATOR_SUPPLY };
    const pattern: ArrowColor[] = [];

    for (let i = 0; i < PATH_PATTERN_LENGTH; i++) {
        const remaining = pool.b + pool.w;
        // Exhausting the pool would mean the supply constants disagree with the
        // pattern length; fail loudly rather than emit a short pattern.
        if (remaining <= 0) {
            throw new Error('[finity] path indicator supply exhausted before the pattern was complete');
        }
        const color: ArrowColor = rng() * remaining < pool.b ? 'b' : 'w';
        pool[color]--;
        pattern.push(color);
    }

    return pattern;
};

/**
 * Read the active seat from the turn index.
 *
 * @param state - A playing position with a valid turn index.
 * @returns The color due to act.
 */
export const currentPlayer = (state: FinityGameState): PlayerColor => {
    return state.config.playerColors[state.turnIndex];
}

/**
 * Read the terminal status flag.
 *
 * @param state - Current game position.
 * @returns True when playStatus is over, regardless of the ending reason.
 */
export const isGameOver = (state: FinityGameState): boolean => {
    return state.playStatus === 'over';
}

/**
 * Count the occupied ring openings.
 *
 * @param station - Station whose three openings to inspect.
 * @returns The number of rings from zero to three.
 */
export const stationRingCount = (station: StationState): number => {
    return station.rings.filter(r => r !== null).length;
}

/**
 * Scan openings from small to large.
 *
 * @param station - Station receiving a possible ring.
 * @returns The first free size, or null for a full stack.
 */
export const topmostOpening = (
    station: StationState
): 's' | 'm' | 'l' | null => {
    if (!station.rings[0]) return 's';
    if (!station.rings[1]) return 'm';
    if (!station.rings[2]) return 'l';

    return null; // station is full
}

/**
 * Resolve control in base-post, small, medium, large order.
 *
 * @param station - Station whose high point to inspect.
 * @returns The controlling color, or null for an empty station.
 */
export const stationControlledBy = (
    station: StationState
): PlayerColor | null => {
    if (station.basePost) return station.basePost;
    if (station.rings[0]) return station.rings[0].color;
    if (station.rings[1]) return station.rings[1].color;
    if (station.rings[2]) return station.rings[2].color;

    return null;
}

/**
 * Check station control, giving a base post precedence over rings.
 *
 * @param state - Current game position.
 * @param color - Player claiming the high point.
 * @param stationName - Station to inspect.
 * @returns True if the specified color controls the station, false for an absent station.
 */
export const occupiesHighPoint = (
    state: FinityGameState,
    color: PlayerColor,
    stationName: StationName
): boolean => {
    const station = state.board.stations[stationName];
    if (!station) return false;

    if (station.basePost && station.basePost === color) return true;
    if (!station.basePost && station.rings[0]?.color === color) return true;
    if (!station.basePost && !station.rings[0] && station.rings[1]?.color === color) return true;
    if (!station.basePost && !station.rings[0] && !station.rings[1] && station.rings[2]?.color === color) return true;
    return false;
}

/**
 * Collect placed arrows in slot order.
 *
 * @param state - Current game position.
 * @returns References to the arrows in the position.
 */
export const getAllArrows = (state: FinityGameState): ArrowState[] => {
    return state.board.slots
        .filter(s => s.contains?.type === 'arrow')
        .map(s => s.contains as ArrowState);
}

/**
 * Collect placed blockers in slot order.
 *
 * @param state - Current game position.
 * @returns References to the blockers in the position.
 */
export const getAllBlockers = (state: FinityGameState): BlockerState[] => {
    return state.board.slots
        .filter(s => s.contains?.type === 'blocker')
        .map(s => s.contains as BlockerState);
}

/**
 * Collect rings, including any at the center.
 *
 * @param state - Current game position.
 * @returns Copies of ring records annotated with their station names.
 */
export const getAllRings = (
    state: FinityGameState
): (RingState & { station: StationName })[] => {
    const rings: (RingState & { station: StationName })[] = [];
    for (const [name, station] of Object.entries(state.board.stations)) {
        for (const ring of station.rings) {
            if (ring) {
                rings.push({ ...ring, station: name as StationName });
            }
        }
    }
    return rings;
}

/**
 * Count slots containing arrows.
 *
 * @param state - Current game position.
 * @returns Total number of black and white arrows on the board.
 */
export const arrowCount = (state: FinityGameState): number => {
    return state.board.slots.filter(s => s.contains?.type === 'arrow').length;
}

/**
 * Count one player's rings across all stations.
 *
 * @param state - Current game position.
 * @param color - Player whose pieces or turn status to check.
 * @returns Total rings of the requested color, including the center.
 */
export const ringCount = (state: FinityGameState, color: PlayerColor): number => {
    let count = 0;
    for (const station of Object.values(state.board.stations)) {
        for (const ring of station.rings) {
            if (ring?.color === color) count++;
        }
    }
    return count;
}

/**
 * Find placed arrows leaving a station with the required color.
 *
 * @param state - Current game position.
 * @param stationName - Origin station.
 * @param arrowColor - Required black or white step.
 * @returns Matching arrows, or an empty list for an unknown origin.
 */
export const outArrows = (
    state: FinityGameState,
    stationName: StationName,
    arrowColor: ArrowColor
): ArrowState[] => {
    const arrows: ArrowState[] = [];
    const stationSlots = STATION_SLOTS[stationName];
    if (!stationSlots) return arrows;

    for (const channels of Object.values(stationSlots)) {
        for (const slotId of Object.values(channels as Record<string, number>)) {
            const slot = state.board.slots[slotId];
            if (
                slot.contains?.type === 'arrow' &&
                slot.contains.fromStation === stationName &&
                slot.contains.color === arrowColor
            ) {
                arrows.push(slot.contains);
            }
        }
    }

    return arrows;
}

// =============================================================
// Move Validation Helpers
// =============================================================

/**
 * Enforce the first-turn restriction around opposing bases.
 *
 * @param state - Current game position.
 * @param slotId - Proposed destination slot.
 * @param playerColor - Player about to place the piece.
 * @param moveType - Arrows also test interference with slots incident to an opposing base.
 * @returns True on later turns or when this placement passes the opening restriction.
 */
export const canBlockSlot = (
    state: FinityGameState,
    slotId: number,
    playerColor: PlayerColor,
    moveType: 'arrow' | 'blocker',
): boolean => {
    // First move restriction only applies on the very first move
    if (state.moveHistory.length > 0) return true;

    const activeStations = Object.keys(state.board.stations) as StationName[];

    for (const stationName of activeStations) {
        const station = state.board.stations[stationName];

        // Check stations with opponent base posts
        if (station.basePost && station.basePost !== playerColor) {
            const stationSlots = STATION_SLOTS[stationName];
            if (!stationSlots) continue;

            for (const channels of Object.values(stationSlots)) {
                for (const sId of Object.values(channels as Record<string, number>)) {
                    if (sId === slotId) return false;
                    if (moveType === 'arrow') {
                        const interferences = getSlotInterferences(sId);
                        if (interferences.includes(slotId)) return false;
                    }
                }
            }
        }
    }

    return true;
}

/**
 * Check parallel slots on the same station pair.
 *
 * @param state - Current game position.
 * @param slotId - Proposed arrow slot.
 * @param toStation - Arrow destination.
 * @param arrowColor - Proposed black or white color.
 * @returns True if a neighboring arrow already has this color and destination.
 */
export const isRedundant = (
    state: FinityGameState,
    slotId: number,
    toStation: StationName,
    arrowColor: ArrowColor,
): boolean => {
    const neighbors = getSlotNeighbors(slotId);
    for (const neighborId of neighbors) {
        const neighbor = state.board.slots[neighborId];
        if (
            neighbor.contains?.type === 'arrow' &&
            neighbor.contains.toStation === toStation &&
            neighbor.contains.color === arrowColor
        ) {
            return true;
        }
    }
    return false;
}


// =============================================================
// Move Application (returns NEW state, never mutates)
// =============================================================

/**
 * Copy the board containers and player lists a turn may modify.
 *
 * @param state - Pre-move state to preserve.
 * @returns A working state that shares unchanged piece and history records.
 */
const cloneForMove = (
    state: FinityGameState
): FinityGameState => {
    const stations = {} as FinityGameState['board']['stations'];
    for (const [name, st] of Object.entries(state.board.stations)) {
        stations[name as keyof typeof stations] = {
            ...st,
            rings: [...st.rings] as typeof st.rings,
        };
    }

    return {
        ...state,
        board: {
            ...state.board,
            slots: state.board.slots.map((slot) => ({ ...slot })),
            stations,
        },
        winners: [...state.winners],
        ...(state.ranking ? { ranking: state.ranking.map((group) =>[...group]) } : {}),
        ...(state.defaulted ? { defaulted: [...state.defaulted] } : {}),
    };
};

/**
 * Resolve an already legal move, timestamp it and update the turn and outcome.
 *
 * @param state - Position before the action, left unchanged.
 * @param move - An action selected from legalMoves for the active seat. This function does not check
 *   legality.
 * @returns A new state with updated history, hash and draw bookkeeping.
 */
export const applyMove = (
    state: FinityGameState,
    move: MoveAction
): FinityGameState => {
    // Deep clone everything except the repetition counts
    const next = cloneForMove(state);
    next.prevBoardHash = boardHash(state);
    next.turnsSinceRingChange = state.turnsSinceRingChange + 1;

    const { type, pieceToAdd, pieceToRemove } = move;

    if (type === 'place') {
        if (pieceToAdd && isArrow(pieceToAdd)) {
            placeArrow(next, pieceToAdd);
        } else if (pieceToAdd && isRing(pieceToAdd)) {
            placeRing(next, pieceToAdd, move);
        }
    } else if (type === 'remove') {
        if (pieceToRemove && pieceToRemove.type === 'arrow') {
            removeArrow(next, pieceToRemove as ArrowState);
        } else if (pieceToRemove && pieceToRemove.type === 'blocker') {
            removeBlocker(next, pieceToRemove as BlockerState);
        }
    } else if (type === 'replace') {
        if (pieceToAdd && isArrow(pieceToAdd)) {
            // Arrow reversal: remove old, place new, Then sweep orphans once against the finished board
            if (pieceToRemove) removeArrow(next, pieceToRemove as ArrowState, false);
            placeArrow(next, pieceToAdd);
            reevaluateRingSupport(next);
        } else if (pieceToAdd && isBlocker(pieceToAdd)) {
            // Blocker move: remove from old slot, place in new
            if (pieceToRemove) removeBlocker(next, pieceToRemove as BlockerState);
            placeBlockerInSlot(next, pieceToAdd);
        } else if (pieceToAdd && isBasePost(pieceToAdd)) {
            moveBasePost(next, pieceToAdd);
        }
    }

    // Record the move
    const recorded: RecordedMove = {
        move,
        color: currentPlayer(next),
        timestamp: Date.now(),
        moveIndex: next.moveHistory.length,
    };

    next.moveHistory = [...next.moveHistory, recorded];

    // Deadlock / draw bookkeeping
    if (move.type === 'place' && move.pieceToAdd?.type === 'ring') {
        next.turnsSinceRingChange = 0;
    }


    // Advance turn
    if (next.playStatus !== 'over') {
        advanceTurn(next);
    }

    // Refresh the position hash last, so side-to-move (turnIndex) is final
    next.zobristHash = computeZobristHash(next);
    invalidatePathCache(next); // bundles cached mid-mutation are now unreachable
    if (next.playStatus !== 'over') recordPosition(next);
    return next;
}

// =============================================================
// Internal Mutation Helpers (operate on the cloned state)
// =============================================================

/**
 * Fill the slot and mark interfering slots blocked.
 *
 * @param state - Mutable working state for this move.
 * @param arrow - Directed arrow including its slot.
 * @returns No value.
 */
const placeArrow = (state: FinityGameState, arrow: ArrowState): void => {
    const slot = state.board.slots[arrow.slotId];
    slot.contains = { ...arrow };

    // Apply interference: block adjacent slots
    const interferences = getSlotInterferences(arrow.slotId);
    for (const interferingId of interferences) {
        state.board.slots[interferingId].blocked = true;
    }
}

/**
 * Free the slot and clear its interference flags.
 *
 * @param state - Mutable working state for this move.
 * @param arrow - Placed arrow identifying the slot.
 * @param sweepOrphans - Whether to clear unsupported rings now. Pass false during a reversal.
 * @returns No value.
 */
const removeArrow = (
    state: FinityGameState,
    arrow: ArrowState,
    sweepOrphans = true
): void => {
    const slot = state.board.slots[arrow.slotId];
    slot.contains = null;

    // Remove interference: unblock adjacent slots
    const interferences = getSlotInterferences(arrow.slotId);
    for (const interferingId of interferences) {
        state.board.slots[interferingId].blocked = false;
    }

    // Reevaluate ring support — orphan check for all players
    if (sweepOrphans) reevaluateRingSupport(state);
}

/**
 * Fill the size-specific opening when available and reset the draw clock.
 *
 * @param state - Mutable working state for this move.
 * @param ring - Owner and size of the ring.
 * @param move - Placement carrying the destination station.
 * @returns No value.
 */
const placeRing = (
    state: FinityGameState,
    ring: RingState,
    move: MoveAction
): void => {
    // target station is carried on the move (rings don't store their own station; once placed
    // position in board.stations[name].rings is the truth)
    const stationName = move.station;
    if (!stationName) return;

    const station = state.board.stations[stationName];
    if (!station) return;

    // ring's size determine its slot: [small, medium, large] => [0, 1, 2]
    // applyMove assumes the move was already validated by possibleMoves
    const sizeIndex = ring.size === 's' ? 0 : ring.size === 'm' ? 1 : 2;
    if (station.rings[sizeIndex]) return;  // slot already occupied
    station.rings[sizeIndex] = { type: 'ring', color: ring.color, size: ring.size };

    state.turnsSinceRingChange = 0;
}

/**
 * Empty a blocker's source slot.
 *
 * @param state - Mutable working state for this move.
 * @param blocker - Blocker identifying the occupied slot.
 * @returns No value.
 */
const removeBlocker = (state: FinityGameState, blocker: BlockerState): void => {
    state.board.slots[blocker.slotId].contains = null;
}

/**
 * Copy a blocker into its destination slot.
 *
 * @param state - Mutable working state for this move.
 * @param blocker - Blocker with the new slot ID.
 * @returns No value.
 */
const placeBlockerInSlot = (state: FinityGameState, blocker: BlockerState): void => {
    state.board.slots[blocker.slotId].contains = { ...blocker };
}

/**
 * Move the player's base and recheck ring support for every seat.
 *
 * @param state - Mutable working state for this move.
 * @param move - Base owner and destination station.
 * @returns No value.
 */
const moveBasePost = (state: FinityGameState, move: BasePostMove): void => {
    // Remove base post from current station
    for (const station of Object.values(state.board.stations)) {
        if (station.basePost === move.color) {
            station.basePost = null;
            break;
        }
    }

    // Place on new station
    state.board.stations[move.toStation].basePost = move.color;

    // Reevaluate ring support after base post move
    reevaluateRingSupport(state);
}

/**
 * Sweep every player's disconnected rings after a structural change.
 *
 * @param state - Mutable working state for this move.
 * @returns No value.
 */
const reevaluateRingSupport = (state: FinityGameState): void => {
    // Check all players for orphaned rings
    for (const color of state.config.playerColors) {
        clearOrphans(state, color);
    }
}

/**
 * Remove a player's unreachable non-center rings and reset the clock on removal.
 *
 * @param state - Mutable working state for this move.
 * @param color - Owner whose support paths to traverse.
 * @returns No value.
 */
const clearOrphans = (state: FinityGameState, color: PlayerColor): void => {
    // A ring is "orphaned" when its station can no longer be reached by any legal
    // path from the player's base post. Removing an arrow, reversing one, or
    // moving a base post can sever support, so this runs after every structural change
    const supported = reachableStations(state, color);
    for (const [name, station] of Object.entries(state.board.stations)) {
        if (name === 'C') continue;
        if (supported.has(name as StationName)) continue;

        for (let i = 0; i < station.rings.length; i++) {
            const ring = station.rings[i];
            if (ring && ring.color === color) {
                station.rings[i] = null;
                state.turnsSinceRingChange = 0;
            }
        }
    }
}

// =============================================================
// Turn Management
// =============================================================

/**
 * Resolve finishes and deadlock, then find the next eligible seat or set the terminal index.
 *
 * @param state - Mutable working state for this move.
 * @returns No value.
 */
const advanceTurn = (state: FinityGameState): void => {
    checkVictory(state);

    if (state.playStatus === 'over') {
        state.turnIndex = -1;
        return;
    }

    const playerCount = state.config.playerColors.length;
    state.turnIndex = (state.turnIndex + 1) % playerCount;

    // Skip winners in multiplayer games - also any defaulters
    while (isFinished(state, state.config.playerColors[state.turnIndex])) {
        state.turnIndex = (state.turnIndex + 1) % playerCount;
    }
}

/**
 * Check whether a seat has left the turn rotation.
 *
 * @param state - Current game position.
 * @param color - Player whose pieces or turn status to check.
 * @returns True for a winner or a defaulted player.
 */
export const isFinished = (state: FinityGameState, color: PlayerColor): boolean =>
    state.winners.includes(color) || state.defaulted.includes(color);

/**
 * Filter the original turn order to seats still eligible to play.
 *
 * @param state - Current game position.
 * @returns Active colors in seating order.
 */
export const continuingPlayers = (state: FinityGameState): PlayerColor[] =>
    state.config.playerColors.filter((c) => !isFinished(state, c));

/**
 * Count the board without its side to move and end play at the configured repetition threshold.
 *
 * @param state - Mutable working state for this move.
 * @returns No value.
 */
const recordPosition = (state: FinityGameState): void => {
    const key = boardHash(state);
    const n = (state.positionCounts?.[key] ?? 0) + 1;
    state.positionCounts = { ...state.positionCounts, [key]: n };

    const limit = state.config.repetitionLimit ?? DEFAULT_REPETITION_LIMIT;
    if (limit > 0 && n >= limit) {
        state.playStatus = 'over';
        state.endReason = 'repetition';
    }
};

/**
 * Rank new finishers by distinct stations and ring count, then check the ring-change clock.
 *
 * @param state - Mutable working state for this move.
 * @returns No value.
 */
const checkVictory = (state: FinityGameState): void => {
    // A single move can complete paths for more than one player at once, because bridges are shared resources
    // simultaneous completions must be ranked rather than pushed in player order
    const newWinners: PlayerColor[] = [];

    for (const color of state.config.playerColors) {
        // skip if current color is in the winner's list
        if (state.winners.includes(color)) continue;

        //  victory requires both the ring threshold and a complete supported path
        // (9 stations ending at center)
        if (ringCount(state, color) >= 7 && hasFullPath(state, color)) {
            newWinners.push(color);
        }
    }

    if (newWinners.length === 1) {
        state.winners.push(newWinners[0]);
    } else if (newWinners.length > 1) {
        // player with more distinct stations wins on a tie break
        const ranked = newWinners.map((color) => ({
            color,
            distinct: fullPathStationCount(state, color),
            rings: ringCount(state, color),
        })).sort((x, y) => (y.distinct - x.distinct) || (y.rings - x.rings));

        for (const entry of ranked) state.winners.push(entry.color);
    }

    // Game is over when all but one player has won
    if (state.winners.length >= state.config.playerColors.length - 1) {
        state.playStatus = 'over';
        state.endReason = state.winners.length > 0 ? 'path_complete' : 'forced_draw';
        return;
    }

    // deadlock / draw - if the board has gone too long with no change in
    // the total ring count, no one can make progress
    const drawTurnLimit = DRAW_ROUND_LIMIT * state.config.playerColors.length;
    if (state.turnsSinceRingChange >= drawTurnLimit) {
        state.playStatus = 'over';
        state.endReason = 'forced_draw';
    }
}
