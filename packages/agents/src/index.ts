// packages/agents/src/index.ts
export * from './interface';
export { ScriptedAgent, type ScriptedAgentOptions } from './scripted-agent';
export { LocalHumanAgent } from './human-local';
export { RandomAgent, WeightedRandomAgent, type RandomAgentOptions } from './ai-random';

// search-based opponents
export { MinimaxAgent, minimax, type MinimaxOptions } from './ai-minimax';
export { MCTSAgent, mcts, type MctsOptions, type MctsResult } from './ai-mcts';
export { HardAgent, hardSearch, defaultModel, type HardOptions, type HardResult } from './ai-hard';
export { inspectPosition, type Inspection } from './inspect';
export { GraphModel, type Checkpoint } from './graph/model';
export { createBuiltinAgent, type Difficulty } from './ai-builtin';

export { explainPosition, DEFAULT_WEIGHTS as SEARCH_WEIGHTS, type Weights as SearchWeights } from './search/evaluate';
export { checkForcedFinish } from './search/proof';
export { DEFAULT_SEARCH_MS, type SearchResult } from './search/common';

// Shared AI helpers (exported for tests / custom-agent authors)
export {
    moveCategory,
    type MoveCategory,
    type CategoryWeights,
    DEFAULT_CATEGORY_WEIGHTS,
    seededRng,
    type Rng,
} from './ai-common';
