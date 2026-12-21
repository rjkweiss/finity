// packages/agents/src/index.ts
export * from './interface';
export { ScriptedAgent, type ScriptedAgentOptions } from './scripted-agent';
export { LocalHumanAgent } from './human-local';
export { RandomAgent, WeightedRandomAgent, type RandomAgentOptions } from './ai-random';

// search-based opponents
export { MinimaxAgent, type MinimaxOptions } from './ai-minimax';
export { MCTSAgent, type MctsOptions } from './ai-mcts';
export { CompetitiveMctsAgent } from './competitive/mcts-agent';
export {
    mcts as competitiveMcts,
    type CompetitiveMctsOptions,
    type CompetitiveMctsResult,
} from './competitive/mcts';
export { CompetitiveMinimaxAgent } from './competitive/agent';
export { minimax as competitiveMinimax } from './competitive/minimax';
export { explainPosition as explainCompetitivePosition } from './competitive/evaluate';
export { checkForcedFinish as checkCompetitiveFinish } from './competitive/proof';
export type {
    SearchOptions as CompetitiveSearchOptions,
    SearchResult as CompetitiveSearchResult,
} from './competitive/common';
export { createBuiltinAgent, type Difficulty } from './ai-builtin';

// Shared AI helpers (exported for tests / custom-agent authors)
export {
    moveCategory,
    type MoveCategory,
    type CategoryWeights,
    DEFAULT_CATEGORY_WEIGHTS,
    seededRng,
    type Rng,
} from './ai-common';

export * from './ai-minimax';
export * from './ai-judgement';

export * from './rl-encoding';
export * from './learned-policy';
export * from './ai-learned';
