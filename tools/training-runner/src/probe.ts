/**
 * @file Emit graph inputs and TypeScript logits for numerical comparison with PyTorch across all
 * legal actions.
 */

import { readFileSync } from 'node:fs';
import { applyMove, legalMoves } from '@finity/engine';
import { GraphModel } from '@finity/agents';
import { ACTION, encode, encodeAction } from '../../../packages/agents/src/graph/features';
import { evaluatePosition } from '../../../packages/agents/src/search/evaluate';
import { order } from '../../../packages/agents/src/search/policy';
import { start, type Episode } from './records';

const model = new GraphModel(JSON.parse(readFileSync(process.argv[2], 'utf8')));
const games: Episode[] = JSON.parse(readFileSync(new URL('../probes.json', import.meta.url), 'utf8'));
for (const { size, indices, pattern } of games) {
    let s = start(size, pattern);
    for (const [ply, i] of indices.entries()) {
        const moves = legalMoves(s);
        if (ply % 8 === 0 || ply === indices.length - 1) {
            const e = evaluatePosition(s);
            const choices = order(e, moves);
            const { edges, nodes, context } = encode(e);
            const z = model.forward(e);
            const policy = model.score(e, choices, z);
            const proposals = choices.map((c, rank) => {
                const row = new Float32Array(ACTION + 2);
                encodeAction(e, c, rank, row, 0);
                return [...row];
            });
            console.log(JSON.stringify({
                size, ply, actor: s.turnIndex, edges: [...edges], nodes: [...nodes], context: [...context],
                proposals, values: z.values, policy,
            }));
        }
        s = applyMove(s, moves[i]);
    }
}
