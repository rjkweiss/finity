/**
 * @file Define Finity's board, action, state, result and record types and narrow piece variants by
 * their type tag.
*/

// =============================================================
// Game Configuration
// =============================================================

export interface GameConfig {
    playerColors: PlayerColor[];
    boardSize: 2 | 3 | 4;
    randomSeed?: string;
    repetitionLimit?: number;
}

export type PlayerColor = 'cyan' | 'yellow' | 'red' | 'purple';

// =============================================================
// Station Naming — Three Systems
// =============================================================

/** Compass-based station names (human-facing primary) */
export type StationName =
    | 'C'                                    // Center
    | 'N' | 'NE' | 'SE' | 'S' | 'SW' | 'NW'  // Inner ring
    | 'W' | 'E'                              // 2-player outer
    | 'FNW' | 'FNE' | 'FSE' | 'FSW';         // 4-player outer

/** Numeric ring-ordered station IDs (0 = center, 1-6 inner CW, 7-12 outer CW) */
export type StationNumber = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12;

/** Internal axial coordinate keys (used for topology math) */
export type StationCoord = string; // e.g. "0,0", "-1,1", "1,0"

/** Slot channel position within a station pair */
export type Channel = 'L' | 'C' | 'R';

// =============================================================
// Board State
// =============================================================

export interface FinityGameState {
    version: 1;
    gsId: string;
    config: GameConfig;
    board: BoardState;
    turnIndex: number;
    playStatus: 'setup' | 'playing' | 'over';
    moveHistory: RecordedMove[];
    winners: PlayerColor[];
    pathPattern: ArrowColor[];           // The 8-cone sequence
    turnsSinceRingChange: number;
    zobristHash: string;
    prevBoardHash?: string;
    endReason?: EndReason;
    /** Players who defaulted (timeout or illegal move) are skipped in the turn order, excluded from
     * the anti-kingmaker comparison, and placed last in the final ranking
    */
    defaulted: PlayerColor[];
    /**
     * Final standings as ordered groups; members of a group are tied. Set once
     *  when the game ends. Ties are genuine draws, not arbitrary orderings.
     */
    ranking?: PlayerColor[][];
    positionCounts?: Record<string, number>;
}

export interface BoardState {
    stations: Record<StationName, StationState>;
    slots: SlotState[];                  // Indexed 0-71
}

export interface StationState {
    id: StationName;
    coord: StationCoord;
    rings: [RingState | null, RingState | null, RingState | null];  // [small, medium, large]
    basePost: PlayerColor | null;
}

export interface SlotState {
    id: number;                          // 0-71
    contains: ArrowState | BlockerState | null;
    blocked: boolean;
}

// =============================================================
// Game Pieces — Discriminated Unions
// =============================================================

export type ArrowColor = 'b' | 'w';

export interface ArrowState {
    type: 'arrow';
    color: ArrowColor;
    fromStation: StationName;
    toStation: StationName;
    slotId: number;
}

export interface RingState {
    type: 'ring';
    color: PlayerColor;
    size: 's' | 'm' | 'l';
}

export interface BlockerState {
    type: 'blocker';
    color: PlayerColor;
    slotId: number;
}

export interface BasePostMove {
    type: 'basePost';
    color: PlayerColor;
    toStation: StationName;
}

/** Union of all piece types for type dispatch */
export type GamePiece = ArrowState | RingState | BlockerState | BasePostMove;

// =============================================================
// Type Guards
// =============================================================

/**
 * Identify a directed bridge.
 *
 * @param piece - Game piece to inspect.
 * @returns True for an arrow, narrowing the piece to ArrowState.
 */
export function isArrow(piece: GamePiece): piece is ArrowState {
    return piece.type === 'arrow';
}

/**
 * Identify a sized ring.
 *
 * @param piece - Game piece to inspect.
 * @returns True for a ring, narrowing the piece to RingState.
 */
export function isRing(piece: GamePiece): piece is RingState {
    return piece.type === 'ring';
}

/**
 * Identify a piece occupying a blocked channel.
 *
 * @param piece - Game piece to inspect.
 * @returns True for a blocker, narrowing the piece to BlockerState.
 */
export function isBlocker(piece: GamePiece): piece is BlockerState {
    return piece.type === 'blocker';
}

/**
 * Identify a base relocation.
 *
 * @param piece - Game piece to inspect.
 * @returns True for a base post move, narrowing the piece to BasePostMove.
 */
export function isBasePost(piece: GamePiece): piece is BasePostMove {
    return piece.type === 'basePost';
}

// =============================================================
// Moves
// =============================================================

export interface MoveAction {
    type: 'place' | 'remove' | 'replace';
    pieceToAdd?: ArrowState | RingState | BlockerState | BasePostMove;
    pieceToRemove?: ArrowState | BlockerState;
    station?: StationName;  // target station for ring placement
}

export interface RecordedMove {
    move: MoveAction;
    color: PlayerColor;
    timestamp: number;
    moveIndex: number;
}

// =============================================================
// Validation
// =============================================================

export interface ValidationResult {
    valid: boolean;
    reason?: string;
}

// =============================================================
// Game Recording
// =============================================================

export interface GameRecord {
    version: 1;
    gameId: string;
    timestamp: number;
    config: GameConfig;
    pathPattern: ArrowColor[];
    initialState: FinityGameState;
    agents: Record<PlayerColor, AgentInfo>;
    moves: RecordedMove[];
    result: GameResult | null;
    metadata?: Record<string, unknown>;
}

export type EndReason =
    |'path_complete'
    | 'forced_draw'
    | 'simultaneous_completion'
    | 'repetition';

export interface GameResult {
    winners: PlayerColor[];
    reason:
    | 'path_complete'
    | 'forced_draw'
    | 'repetition'
    | 'move_cap'
    | 'concession'
    | 'deadlock'
    | 'timeout'
    | 'forfeit';
    forfeitedBy?: PlayerColor;
    finalState: FinityGameState;
    totalMoves: number;
    durationMs: number;
}

export interface AgentInfo {
    id: string;
    type: 'human-local' | 'human-remote' | 'ai-builtin' | 'ai-custom' | 'ai-ml' | 'scripted';
    label: string;
    author: string;
    version?: string;
}

// =============================================================
// Custom Agent Profiles
// =============================================================

export interface UserAgent {
    id: string;
    userId: string;
    name: string;
    description: string;
    language: 'javascript' | 'python';
    code: string;
    version: number;
    isPublic: boolean;
    forkedFrom?: string;
    stats: AgentStats;
    tags: string[];
    createdAt: number;
    updatedAt: number;
}

export interface AgentStats {
    gamesPlayed: number;
    wins: number;
    losses: number;
    draws: number;
    winRate: number;
    avgMoveTimeMs: number;
    eloRating?: number;
    matchHistory: MatchRecord[];
}

export interface MatchRecord {
    gameId: string;
    opponentAgentId: string;
    opponentType: string;
    result: 'win' | 'loss' | 'draw';
    totalMoves: number;
    date: number;
}

// =============================================================
// Board Topology (static, precomputed per board size)
// =============================================================

export interface BoardTopology {
    /** All station names active for this board size */
    stations: StationName[];

    /** Starting stations per player count */
    startStations: StationName[];

    /** fromStation → toStation → channel → slot index */
    stationSlotMapping: Record<StationName, Record<StationName, Partial<Record<Channel, number>>>>;

    /** slot index → list of interfering slot indices */
    slotInterferences: number[][];

    /** slot index → list of neighbor slot indices (same station pair) */
    slotNeighbors: number[][];

    /** slot index → [stationA, stationB] */
    slotStations: [StationName, StationName][];
}
