// The encoder now lives in packages/agents, so the browser agent and training share one definition.
export { ENCODING_VERSION, describeObservation, encodeMove, encodeObservation, legalActions, makeLayout } from '@finity/agents';
export type { BoardLayout, LegalActions, ObservationOptions } from '@finity/agents';
