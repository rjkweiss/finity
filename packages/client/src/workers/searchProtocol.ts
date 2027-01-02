/**
 * @file Define structured messages and request identifiers shared by search workers and their
 * browser callers.
 */

import type { FinityGameState, MoveAction, PlayerColor } from '@finity/engine';
import type { Difficulty, Inspection } from '@finity/agents';

export type WorkerRequest =
    | { kind: 'init'; difficulty: Difficulty; playerCount: number, seed?: number }
    | { kind: 'inspect'; requestId: number; state: FinityGameState; compare: boolean }
    | { kind: 'move'; requestId: number; color: PlayerColor; state: FinityGameState; moveIndex: number };

export type WorkerResponse =
    | { kind: 'ready' }
    | { kind: 'inspection'; requestId: number; report: Inspection }
    | { kind: 'result'; requestId: number; move: MoveAction }
    | { kind: 'error'; requestId: number; message: string };
