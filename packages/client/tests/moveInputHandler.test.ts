// The state machine is tested with an INJECTED legal-move list, so it doesn't depend
// on the real possibleMoves() output. (The extractor functions are exercised
// indirectly; reconcile them separately against the real engine — MISS #7.)

import { describe, it, expect, vi } from 'vitest';
import type { FinityGameState, MoveAction, PlayerColor, StationName } from '@finity/engine';
import { MoveInputHandler, primaryTarget, moveCategory } from '../src/rendering/moveInputHandler';

const state = {} as FinityGameState;
const color: PlayerColor = 'cyan';

const ringAt = (s: StationName): MoveAction => ({ type: 'place', station: s, pieceToAdd: { type: 'ring', color, size: 's' } });
const arrowOn = (slotId: number, c: 'b' | 'w'): MoveAction => ({
    type: 'place',
    pieceToAdd: { type: 'arrow', color: c, fromStation: 'NW', toStation: 'N', slotId },
});

const arrowDir = (slotId: number, c: 'b' | 'w', from: StationName, to: StationName): MoveAction => ({
    type: 'place',
    pieceToAdd: { type: 'arrow', color: c, fromStation: from, toStation: to, slotId },
});
const arrowPiece = (slotId: number) => ({ type: 'arrow' as const, color: 'b' as const, fromStation: 'NW' as StationName, toStation: 'N' as StationName, slotId });
const removeArrowAt = (slotId: number): MoveAction => ({ type: 'remove', pieceToRemove: arrowPiece(slotId) });
const reverseArrowAt = (slotId: number): MoveAction => ({
    type: 'replace',
    pieceToRemove: arrowPiece(slotId),
    pieceToAdd: { ...arrowPiece(slotId), fromStation: 'N', toStation: 'NW' },
});

function makeHandler(legal: MoveAction[], submit = vi.fn(() => true)) {
    const handler = new MoveInputHandler({ submit, getLegalMoves: () => legal });
    handler.refresh(state, color);
    return { handler, submit };
}

describe('MoveInputHandler', () => {
    it('exposes one selectable target per distinct target', () => {
        const { handler } = makeHandler([ringAt('N'), ringAt('NE'), arrowOn(5, 'b')]);
        const targets = handler.selectableTargets();
        expect(targets).toContainEqual({ kind: 'station', station: 'N' });
        expect(targets).toContainEqual({ kind: 'station', station: 'NE' });
        expect(targets).toContainEqual({ kind: 'slot', slotId: 5 });
        expect(targets.length).toBe(3);
    });

    it('submits immediately when a target maps to exactly one legal move', () => {
        const { handler, submit } = makeHandler([ringAt('N'), ringAt('NE')]);
        expect(handler.selectTarget({ kind: 'station', station: 'N' })).toBe(true);
        expect(submit).toHaveBeenCalledWith(ringAt('N'));
        expect(handler.getPhase().phase).toBe('selecting');
    });

    it('ignores a target with no legal move', () => {
        const { handler, submit } = makeHandler([ringAt('N')]);
        expect(handler.selectTarget({ kind: 'slot', slotId: 99 })).toBe(false);
        expect(submit).not.toHaveBeenCalled();
    });

    it('enters disambiguation when a target maps to several non-arrow-placement moves, then submits the chosen one', () => {
        // Arrow PLACEMENTS on a slot are aimed, not listed (see 'aiming an arrow' below);
        // disambiguation is what is left for e.g. remove-vs-reverse on an existing bridge.
        const { handler, submit } = makeHandler([removeArrowAt(5), reverseArrowAt(5)]);
        const entered = handler.selectTarget({ kind: 'slot', slotId: 5 });
        expect(entered).toBe(true);
        const phase = handler.getPhase();
        expect(phase.phase).toBe('disambiguating');
        if (phase.phase !== 'disambiguating') throw new Error('unreachable');
        expect(phase.options.length).toBe(2);
        expect(handler.selectOption(phase.options[1].id)).toBe(true);
        expect(submit).toHaveBeenCalledWith(reverseArrowAt(5));
        expect(handler.getPhase().phase).toBe('selecting');
    });

    it('category filter narrows selectable targets', () => {
        const { handler } = makeHandler([ringAt('N'), arrowOn(5, 'b')]);
        handler.setCategoryFilter('ring');
        expect(handler.selectableTargets()).toEqual([{ kind: 'station', station: 'N' }]);
        handler.setCategoryFilter(null);
        expect(handler.selectableTargets().length).toBe(2);
    });

    it('arrow filter narrows further by color ("Place Black Arrow" vs white)', () => {
        const { handler } = makeHandler([arrowOn(5, 'b'), arrowOn(6, 'w'), ringAt('N')]);
        handler.setCategoryFilter('arrow', { arrowColor: 'b' });
        expect(handler.selectableTargets()).toEqual([{ kind: 'slot', slotId: 5 }]);
        expect(handler.getCategoryFilter()).toBe('arrow');
        expect(handler.getArrowColorFilter()).toBe('b');
        handler.setCategoryFilter('arrow', { arrowColor: 'w' });
        expect(handler.selectableTargets()).toEqual([{ kind: 'slot', slotId: 6 }]);
        handler.setCategoryFilter('arrow'); // no color -> both
        expect(handler.selectableTargets().length).toBe(2);
    });

    it('refresh resets both category and arrow-color filters', () => {
        const { handler } = makeHandler([arrowOn(5, 'b'), arrowOn(6, 'w')]);
        handler.setCategoryFilter('arrow', { arrowColor: 'b' });
        handler.refresh(state, color);
        expect(handler.getCategoryFilter()).toBeNull();
        expect(handler.getArrowColorFilter()).toBeNull();
        expect(handler.selectableTargets().length).toBe(2);
    });

    it('cancelSelection backs out of disambiguation', () => {
        const { handler } = makeHandler([removeArrowAt(5), reverseArrowAt(5)]);
        handler.selectTarget({ kind: 'slot', slotId: 5 });
        handler.cancelSelection();
        expect(handler.getPhase().phase).toBe('selecting');
    });

    it('fires onChange on refresh and selection transitions', () => {
        const onChange = vi.fn();
        const handler = new MoveInputHandler({ submit: () => true, getLegalMoves: () => [arrowOn(5, 'b'), arrowOn(5, 'w')], onChange });
        handler.refresh(state, color);
        handler.selectTarget({ kind: 'slot', slotId: 5 });
        expect(onChange.mock.calls.length).toBeGreaterThanOrEqual(2);
    });
});

describe('aiming an arrow', () => {
    it('enters aiming when a slot offers several arrow placements, starting on the first colour', () => {
        const { handler } = makeHandler([arrowOn(5, 'b'), arrowOn(5, 'w')]);
        expect(handler.selectTarget({ kind: 'slot', slotId: 5 })).toBe(true);
        expect(handler.getPhase().phase).toBe('aiming');
        expect(handler.aimColors()).toEqual(['b', 'w']);
        expect(handler.aimedMove()).toEqual(arrowOn(5, 'b'));
    });

    it('setAimColor switches the colour and confirmAim submits what is aimed', () => {
        const { handler, submit } = makeHandler([arrowOn(5, 'b'), arrowOn(5, 'w')]);
        handler.selectTarget({ kind: 'slot', slotId: 5 });
        handler.setAimColor('w');
        expect(handler.aimedMove()).toEqual(arrowOn(5, 'w'));
        expect(handler.confirmAim()).toBe(true);
        expect(submit).toHaveBeenCalledWith(arrowOn(5, 'w'));
        expect(handler.getPhase().phase).toBe('selecting');
    });

    it('points toward the station the pointer is nearer, and ignores stations not on the slot', () => {
        const toN = arrowDir(5, 'b', 'NW', 'N');
        const toNW = arrowDir(5, 'b', 'N', 'NW');
        const { handler } = makeHandler([toN, toNW]);
        handler.selectTarget({ kind: 'slot', slotId: 5 });
        expect(handler.aimedMove()).toBeNull(); // two directions, none chosen yet
        handler.aimToward('N');
        expect(handler.aimedMove()).toEqual(toN);
        handler.aimToward('NW');
        expect(handler.aimedMove()).toEqual(toNW);
        handler.aimToward('NE');
        expect(handler.aimedMove()).toEqual(toNW);
    });

    it('ignores a click on another target while aiming', () => {
        const { handler, submit } = makeHandler([arrowOn(5, 'b'), arrowOn(5, 'w'), arrowOn(9, 'b')]);
        handler.selectTarget({ kind: 'slot', slotId: 5 });
        expect(handler.selectTarget({ kind: 'slot', slotId: 9 })).toBe(false);
        expect(handler.getPhase().phase).toBe('aiming');
        expect(submit).not.toHaveBeenCalled();
    });

    it('lists the non-arrow moves on the same slot as options while aiming', () => {
        const { handler, submit } = makeHandler([arrowOn(5, 'b'), removeArrowAt(5)]);
        handler.selectTarget({ kind: 'slot', slotId: 5 });
        const phase = handler.getPhase();
        if (phase.phase !== 'aiming') throw new Error('expected aiming');
        expect(phase.others.length).toBe(1);
        expect(handler.selectAimOption(phase.others[0].id)).toBe(true);
        expect(submit).toHaveBeenCalledWith(removeArrowAt(5));
    });

    it('cancelSelection backs out of aiming', () => {
        const { handler } = makeHandler([arrowOn(5, 'b'), arrowOn(5, 'w')]);
        handler.selectTarget({ kind: 'slot', slotId: 5 });
        handler.cancelSelection();
        expect(handler.getPhase().phase).toBe('selecting');
    });
});

describe('extractors (reconcile with real engine — MISS #7)', () => {
    it('maps a ring placement to its station', () => {
        expect(primaryTarget(ringAt('NE'))).toEqual({ kind: 'station', station: 'NE' });
        expect(moveCategory(ringAt('NE'))).toBe('ring');
    });
    it('maps an arrow placement to its slot', () => {
        expect(primaryTarget(arrowOn(7, 'b'))).toEqual({ kind: 'slot', slotId: 7 });
        expect(moveCategory(arrowOn(7, 'b'))).toBe('arrow');
    });
    it('maps a removal to the removed piece slot', () => {
        const remove: MoveAction = { type: 'remove', pieceToRemove: { type: 'arrow', color: 'b', fromStation: 'N', toStation: 'C', slotId: 3 } };
        expect(primaryTarget(remove)).toEqual({ kind: 'slot', slotId: 3 });
        expect(moveCategory(remove)).toBe('remove');
    });
});
