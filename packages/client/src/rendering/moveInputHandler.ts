/**
 * @file Translate human clicks into legal engine moves through targeting, blocker carrying, arrow
 * aiming and option selection.
 */

import {
    legalMoves,
    slotName,
    type ArrowColor,
    type FinityGameState,
    type GamePiece,
    type MoveAction,
    type PlayerColor,
    type StationName,
} from '@finity/engine';

export type BoardTarget =
    | { kind: 'station'; station: StationName }
    | { kind: 'slot'; slotId: number };

export type MoveCategory = 'ring' | 'arrow' | 'basePost' | 'blocker' | 'remove' | 'reverse' | 'other';

/** A choice presented when one target maps to several legal moves (e.g. place a black
 *  vs white arrow on the same slot, or place-vs-remove). */
export interface DisambigOption {
    id: string;
    label: string;
    move: MoveAction;
}

export type InputPhase =
    | { phase: 'selecting' }
    | { phase: 'disambiguating'; target: BoardTarget; options: DisambigOption[] }
    /** A blocker has been picked up - a ghost follows the pointer and a click drops it */
    | { phase: 'carrying'; from: number; destinations: number[]; hover: number | null }
    /** An empty slot with arrow placements was clicked. Ghost arrow points toward whichever of the slot's stations
     * the pointer is nearer
     */
    | {
        phase: 'aiming';
        slotId: number;
        stations: [StationName, StationName];
        arrows: MoveAction[];
        others: DisambigOption[];
        color: ArrowColor;
        toward: StationName | null;
    }

export interface MoveInputHandlerOptions {
    /**
     * Offer the completed action to the waiting player.
     *
     * @param move - Fully specified engine move.
     * @returns True if the player accepted it.
     */
    submit: (move: MoveAction) => boolean;

    /**
     * Generate the available moves for a seat.
     *
     * @param state - Current game position.
     * @param color - Player requesting input.
     * @returns Legal actions used to build click targets.
     */
    getLegalMoves?: (state: FinityGameState, color: PlayerColor) => MoveAction[];

    /**
     * Notify the UI when the selection or targets change.
     *
     * @returns No value.
     */
    onChange?: () => void;
}

export class MoveInputHandler {
    private state: FinityGameState | null = null;
    private legal: MoveAction[] = [];
    private categoryFilter: MoveCategory | null = null;
    private arrowColorFilter: ArrowColor | null = null;
    private phase: InputPhase = { phase: 'selecting' };

    /**
     * Deliver a completed selection to the configured recipient.
     *
     * @param move - Legal action matching the chosen target.
     * @returns True if the recipient accepted the move.
     */
    private readonly submit: (move: MoveAction) => boolean;

    /**
     * Resolve the actions offered for this turn.
     *
     * @param state - Current game position.
     * @param color - Seat whose choices to enumerate.
     * @returns Legal list from the engine or the injected provider.
     */
    private readonly getLegalMoves: (state: FinityGameState, color: PlayerColor) => MoveAction[];

    /**
     * Ask the UI to refresh input highlights and hints.
     *
     * @returns No value.
     */
    private readonly onChange?: () => void;

    /**
     * Configure action submission, move generation and change notifications.
     *
     * @param opts - Submit callback, optional legal move provider and redraw callback.
     */
    constructor(opts: MoveInputHandlerOptions) {
        this.submit = opts.submit;
        this.getLegalMoves = opts.getLegalMoves ?? legalMoves;
        this.onChange = opts.onChange;
    }

    /**
     * Reload legal actions and clear any prior selection and filters.
     *
     * @param state - Current human turn's state.
     * @param color - Active human player.
     * @returns No value.
     */
    refresh(state: FinityGameState, color: PlayerColor): void {
        this.state = state;
        this.legal = this.getLegalMoves(state, color);
        this.categoryFilter = null;
        this.arrowColorFilter = null;
        this.phase = { phase: 'selecting' };
        this.onChange?.();
    }

    /**
     * Discard the current turn, its legal actions and all filters.
     *
     * @returns No value.
     */
    clear(): void {
        this.state = null;
        this.legal = [];
        this.categoryFilter = null;
        this.arrowColorFilter = null;
        this.phase = { phase: 'selecting' };
        this.onChange?.();
    }

    /**
     * Read the current selection step.
     *
     * @returns Phase with any pending aim, carried blocker or options.
     */
    getPhase(): InputPhase {
        return this.phase;
    }

    /**
     * Narrow the available actions and return to target selection.
     *
     * @param cat - Move family, or null for all actions.
     * @param opts - Optional color restriction for new arrows.
     * @returns No value.
     */
    setCategoryFilter(cat: MoveCategory | null, opts?: { arrowColor?: ArrowColor | null }): void {
        this.categoryFilter = cat;
        this.arrowColorFilter = opts?.arrowColor ?? null;
        this.phase = { phase: 'selecting' };
        this.onChange?.();
    }

    /**
     * Read the active move family.
     *
     * @returns Selected category or null.
     */
    getCategoryFilter(): MoveCategory | null {
        return this.categoryFilter;
    }

    /**
     * Read the placement color restriction.
     *
     * @returns Selected arrow color or null.
     */
    getArrowColorFilter(): ArrowColor | null {
        return this.arrowColorFilter;
    }

    /**
     * Filter this turn's actions by category and any arrow color.
     *
     * @returns Matching actions in engine order.
     */
    private filteredLegal(): MoveAction[] {
        if (!this.categoryFilter) return this.legal;
        return this.legal.filter((m) => {
            if (moveCategory(m) !== this.categoryFilter) return false;
            if (this.categoryFilter === 'arrow' && this.arrowColorFilter) {
                return m.pieceToAdd?.type === 'arrow' &&
                    m.pieceToAdd.color === this.arrowColorFilter;
            }
            return true;
        });
    }

    /**
     * Resolve targets for selection, carrying or aiming.
     *
     * @returns Distinct selectable targets, including the origin when a blocker can be put back.
     */
    selectableTargets(): BoardTarget[] {
        const phase = this.phase;
        if (phase.phase === 'carrying') {
            return [...phase.destinations, phase.from].map((slotId) => ({ kind: 'slot', slotId }));
        }
        if (phase.phase === 'aiming') {
            return [{ kind: 'slot', slotId: phase.slotId }];
        }

        const seen = new Set<string>();
        const out: BoardTarget[] = [];

        /**
         * Append a target only on its first appearance.
         *
         * @param t - Station or slot to include.
         * @returns No value.
         */
        const add = (t: BoardTarget) => {
            const k = targetKey(t);
            if (!seen.has(k)) {
                seen.add(k);
                out.push(t);
            }
        };

        for (const m of this.filteredLegal()) {
            const t = primaryTarget(m);
            if (t) add(t);
        }

        // Your own blockers that can move are clickable too
        for (const slotId of this.pickUpSlots()) add({ kind: 'slot', slotId });
        return out;
    }

    /**
     * Process a click by submitting an action or entering a multi-step selection.
     *
     * @param target - Resolved station or slot under the pointer.
     * @returns True on an accepted action or handled selection, false for an invalid or rejected
     *   click.
     */
    selectTarget(target: BoardTarget): boolean {
        if (!this.state) return false;
        const phase = this.phase;

        if (phase.phase === 'carrying') {
            if (target.kind !== 'slot') return false;
            if (target.slotId === phase.from) {
                this.cancelSelection();
                return true;
            }
            const move = this.blockerMove(phase.from, target.slotId);
            return move ? this.commit(move) : false;
        }

        // while aiming, a click places the aimed arrow; a click on some other
        // target is ignored rather than guessed at
        if (phase.phase === 'aiming') return false;

        // clicking one of your own movable blockers picks it up
        if (target.kind === 'slot' && this.pickUpSlots().includes(target.slotId)) {
            const destinations = this.filteredLegal()
                .filter((m) => isBlockerMove(m) && m.pieceToRemove!.slotId === target.slotId)
                .map((m) => (m.pieceToAdd as { slotId: number }).slotId);
            this.phase = { phase: 'carrying', from: target.slotId, destinations, hover: null };
            this.onChange?.();
            return true;
        }

        const k = targetKey(target);
        const candidates = this.filteredLegal().filter((m) => {
            const t = primaryTarget(m);
            return t != null && targetKey(t) === k;
        });

        if (candidates.length === 0) return false;

        // Use the pointer to resolve ambiguous arrow directions.
        const arrows = candidates.filter(isArrowPlacement);
        if (arrows.length > 0 && target.kind === 'slot' && (arrows.length > 1 || candidates.length > 1)) {
            const first = arrows[0].pieceToAdd as { fromStation: StationName; toStation: StationName };
            const colors = [...new Set(arrows.map((m) => (m.pieceToAdd as { color: ArrowColor }).color))];
            const color = this.arrowColorFilter && colors.includes(this.arrowColorFilter)
                ? this.arrowColorFilter
                : colors[0];
            const others = candidates.filter((m) => !isArrowPlacement(m));
            this.phase = {
                phase: 'aiming',
                slotId: target.slotId,
                stations: [first.fromStation, first.toStation],
                arrows,
                others: others.map((move, i) => ({ id: `opt-${i}`, label: disambigLabel(move), move })),
                color,
                toward: null,
            };
            this.onChange?.();

            return true;
        }

        if (candidates.length === 1) return this.commit(candidates[0]);

        this.phase = {
            phase: 'disambiguating',
            target,
            options: candidates.map((move, i) => ({
                id: `opt-${i}`,
                label: disambigLabel(move),
                move
            })),
        };
        this.onChange?.();
        return true;
    }

    // --------------------- Carrying a blocker -----------------------------------------

    /**
     * Find blockers with at least one allowed destination.
     *
     * @returns Distinct origin slot IDs under the current filters.
     */
    private pickUpSlots(): number[] {
        const out = new Set<number>();
        for (const m of this.filteredLegal()) {
            if (isBlockerMove(m)) out.add(m.pieceToRemove!.slotId);
        }

        return [...out];
    }

    /**
     * Look up a permitted blocker relocation.
     *
     * @param from - Occupied origin slot ID.
     * @param to - Proposed destination slot ID.
     * @returns First matching move, or undefined.
     */
    private blockerMove(from: number, to: number): MoveAction | undefined {
        return this.filteredLegal().find(
            (m) => isBlockerMove(m) && m.pieceToRemove!.slotId === from
                && (m.pieceToAdd as { slotId: number }).slotId === to,
        );
    }

    /**
     * Move the carried preview only onto permitted destinations.
     *
     * @param target - Hovered target, or null when leaving the board.
     * @returns No value.
     */
    hoverTarget(target: BoardTarget | null): void {
        const phase = this.phase;
        if (phase.phase !== 'carrying') return;
        const hover = target?.kind === 'slot' && phase.destinations.includes(target.slotId)
            ? target.slotId
            : null;
        if (hover === phase.hover) return;
        this.phase = { ...phase, hover };
        this.onChange?.();
    }

    // ---- aiming an arrow ------------------------------------------------------

    /**
     * Set the pending arrow's endpoint when it belongs to this slot.
     *
     * @param station - Station closer to the pointer.
     * @returns No value.
     */
    aimToward(station: StationName): void {
        const phase = this.phase;
        if (phase.phase !== 'aiming' || phase.toward === station) return;
        if (!phase.stations.includes(station)) return;
        this.phase = { ...phase, toward: station };
        this.onChange?.();
    }

    /**
     * Collect allowed placement colors at the selected slot.
     *
     * @returns Available colors, or an empty list outside aiming.
     */
    aimColors(): ArrowColor[] {
        const phase = this.phase;
        if (phase.phase !== 'aiming') return [];
        return [...new Set(phase.arrows.map((m) => (m.pieceToAdd as { color: ArrowColor }).color))];
    }

    /**
     * Switch to a permitted arrow color without changing slots.
     *
     * @param color - Desired placement color.
     * @returns No value.
     */
    setAimColor(color: ArrowColor): void {
        const phase = this.phase;
        if (phase.phase !== 'aiming' || phase.color === color) return;
        if (!this.aimColors().includes(color)) return;
        this.phase = { ...phase, color };
        this.onChange?.();
    }

    /**
     * Match color and direction, accepting a sole direction without pointer input.
     *
     * @returns Resolved arrow action or null for an incomplete or unavailable aim.
     */
    aimedMove(): MoveAction | null {
        const phase = this.phase;
        if (phase.phase !== 'aiming') return null;
        const ofColor = phase.arrows.filter((m) => (m.pieceToAdd as { color: ArrowColor }).color === phase.color);
        if (phase.toward) {
            return ofColor.find((m) => (m.pieceToAdd as { toStation: StationName }).toStation === phase.toward) ?? null;
        }
        // Only one direction is legal in this colour: no need to aim.
        return ofColor.length === 1 ? ofColor[0] : null;
    }

    /**
     * Attempt to submit the currently aimed arrow.
     *
     * @returns True when the completed arrow is accepted.
     */
    confirmAim(): boolean {
        const move = this.aimedMove();
        return move ? this.commit(move) : false;
    }

    /**
     * Submit a non-placement alternative offered while aiming.
     *
     * @param optionId - Option ID from the current aiming phase.
     * @returns True if the named alternative is accepted.
     */
    selectAimOption(optionId: string): boolean {
        const phase = this.phase;
        if (phase.phase !== 'aiming') return false;
        const opt = phase.others.find((o) => o.id === optionId);
        return opt ? this.commit(opt.move) : false;
    }

    // ---- ghost preview --------------------------------------------------------

    /**
     * Resolve the provisional piece for the drawing layer.
     *
     * @returns Carried blocker or aimed arrow, or null without a preview.
     */
    preview(): GamePiece | null {
        const phase = this.phase;
        if (phase.phase === 'carrying' && phase.hover !== null) {
            const move = this.blockerMove(phase.from, phase.hover);
            return (move?.pieceToAdd as GamePiece | undefined) ?? null;
        }
        if (phase.phase === 'aiming') {
            return (this.aimedMove()?.pieceToAdd as GamePiece | undefined) ?? null;
        }
        return null;
    }

    /**
     * Choose a move from an ambiguous target's menu.
     *
     * @param optionId - Option ID from the current disambiguation phase.
     * @returns True when the identified move is accepted.
     */
    selectOption(optionId: string): boolean {
        if (this.phase.phase !== 'disambiguating') return false;
        const opt = this.phase.options.find((o) => o.id === optionId);
        if (!opt) return false;
        return this.commit(opt.move);
    }

    /**
     * Abandon the current multi-step interaction and restore target selection.
     *
     * @returns No value.
     */
    cancelSelection(): void {
        this.phase = { phase: 'selecting' };
        this.onChange?.();
    }

    /**
     * Submit an action and reset selection even if submission is declined.
     *
     * @param move - Resolved legal action.
     * @returns Whether submission succeeded.
     */
    private commit(move: MoveAction): boolean {
        const accepted = this.submit(move);
        // Whether or not the orchestrator accepted it, this selection is done.
        this.phase = { phase: 'selecting' };
        this.onChange?.();
        return accepted;
    }
}

// ============================================================================
// MoveAction -> target / category / label extractors.
// VERIFIED against the real possible-moves.ts shapes:
//   ring           place,  pieceToAdd ring,  move.station
//   base-post      replace, pieceToAdd basePost{toStation}        (NOTE: 'replace')
//   blocker move   replace, pieceToRemove blocker + pieceToAdd blocker{slotId}
//   arrow place    place,  pieceToAdd arrow{slotId}
//   arrow reverse  replace, pieceToRemove arrow + pieceToAdd arrow{slotId} (same slot)
//   arrow remove   remove, pieceToRemove arrow
//   blocker remove remove, pieceToRemove blocker
// Use the piece type to distinguish relocation, movement and reversal.
// ============================================================================

/**
 * Identify the station or slot most useful for displaying an action.
 *
 * @param move - Engine move to label or mark.
 * @returns Placement destination, removal source or null for an unlocated move.
 */
export function primaryTarget(move: MoveAction): BoardTarget | null {
    const add = move.pieceToAdd;
    const remove = move.pieceToRemove;

    if (add) {
        if (add.type === 'ring') return move.station ? { kind: 'station', station: move.station } : null;
        if (add.type === 'basePost') return { kind: 'station', station: add.toStation };
        // arrow place or reverse, or blocker relocate — target the destination slot.
        if (add.type === 'arrow' || add.type === 'blocker') return { kind: 'slot', slotId: add.slotId };
    }
    if (remove) return { kind: 'slot', slotId: remove.slotId };
    if (move.station) return { kind: 'station', station: move.station };
    return null;
}

/**
 * Classify actions for the player menu and turn log.
 *
 * @param move - Engine action to classify.
 * @returns UI category with separate arrow placement and reversal values.
 */
export function moveCategory(move: MoveAction): MoveCategory {
    const add = move.pieceToAdd;
    const remove = move.pieceToRemove;

    if (add?.type === 'ring') return 'ring';
    if (add?.type === 'basePost') return 'basePost';
    if (add?.type === 'arrow') return remove?.type === 'arrow' ? 'reverse' : 'arrow';
    if (add?.type === 'blocker') return 'blocker';
    if (move.type === 'remove' && remove) return 'remove';
    return 'other';
}

/**
 * Distinguish actions sharing one target by direction, color or origin.
 *
 * @param move - Candidate action to describe.
 * @returns Text for a single option.
 */
function disambigLabel(move: MoveAction): string {
    const add = move.pieceToAdd;
    if (add?.type === 'arrow') {
        const verb = move.pieceToRemove?.type === 'arrow' ? 'Reverse to' : 'Place';
        return `${verb} ${add.color === 'b' ? 'black' : 'white'} arrow ${add.fromStation}→${add.toStation}`;
    }
    if (add?.type === 'blocker') {
        // each player has two blockers, and often both can reach the same slot
        const from = move.pieceToRemove?.type === 'blocker' ? move.pieceToRemove.slotId : undefined;
        return from !== undefined ? `Move blocker from ${slotName(from)} here` : 'Move blocker here';
    }

    if (move.type === 'remove' && move.pieceToRemove) return `Remove ${move.pieceToRemove.type}`;
    return moveCategory(move);
}

/**
 * Combine target kind and identity for deduplication.
 *
 * @param t - Board target to index.
 * @returns Station or slot key.
 */
function targetKey(t: BoardTarget): string {
    return t.kind === 'station' ? `station:${t.station}` : `slot:${t.slotId}`;
}

/**
 * Check for a blocker at both ends of an action.
 *
 * @param m - Candidate action.
 * @returns True for a blocker relocation.
 */
function isBlockerMove(m: MoveAction): boolean {
    return m.pieceToAdd?.type === 'blocker' && m.pieceToRemove?.type === 'blocker';
}

/**
 * Distinguish a new arrow from a reversal.
 *
 * @param m - Candidate action.
 * @returns True for a placement adding an arrow.
 */
function isArrowPlacement(m: MoveAction): boolean {
    return m.type === 'place' && m.pieceToAdd?.type === 'arrow';
}
