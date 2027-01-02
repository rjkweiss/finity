/** @file Re-export the shared agent encoder and layout types for the reinforcement learning tools. */
export { ENCODING_VERSION, describeObservation, encodeMove, encodeObservation, legalActions, makeLayout } from '@finity/agents';
export type { BoardLayout, LegalActions, ObservationOptions } from '@finity/agents';
