// Message contract between WorkerSearchAgent (main thread) and search.worker.ts.
// Everything crossing the boundary is plain JSON — FinityGameState and MoveAction
// are structured-clone safe by construction (they round-trip through GameRecords).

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
