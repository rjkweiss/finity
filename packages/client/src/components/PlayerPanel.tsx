/**
 * @file Render one seat's player selector, human input menu or AI status and finishing medal.
 */

import { useState } from 'react';
import type { PlayerColor } from '@finity/engine';

interface PlayerPanelProps {
  color: PlayerColor;
  isTurn: boolean;
  playerCount?: number;
  selectedAgent?: string;
  winners: PlayerColor[];
  /** Controlled move-type value (PlayView owns per-seat selections so the choice
   *  survives turn changes and can be re-applied to the input filter). Falls back
   * to internal state when omitted */
  moveType?: string;

  /**
   * Report the new player selection.
   *
   * @param color - Seat being changed.
   * @param agent - Selected agent menu value.
   * @returns No value.
   */
  onAgentChange?: (color: PlayerColor, agent: string) => void;

  /**
   * Report a requested action category or concession.
   *
   * @param color - Seat making the selection.
   * @param moveType - Move menu value.
   * @returns No value.
   */
  onMoveSelect?: (color: PlayerColor, moveType: string) => void;
}

type AgentType = 'human-loc' | 'ai-random' | 'ai-easy' | 'ai-medium' | 'ai-hard' | 'ai-competitive' | 'ai-competitive-mcts';

/**
 * Combine controlled selections with local defaults for one player.
 *
 * @param props - Seat, turn and winner state, optional selections and change handlers.
 * @returns Seat panel including any earned medal.
 */
export default function PlayerPanel({
  color,
  isTurn,
  playerCount,
  selectedAgent,
  winners,
  moveType: moveTypeProp,
  onAgentChange,
  onMoveSelect,
}: PlayerPanelProps) {
  const [localAgent, setAgent] = useState<AgentType>('human-loc');
  const agent = selectedAgent ?? localAgent;
  const [internalMoveType, setInternalMoveType] = useState<string>('select');
  // const [moveType, setMoveType] = useState<string>('select');
  const moveType = moveTypeProp ?? internalMoveType;

  const winIndex = winners.indexOf(color);

  /**
   * Update the local player choice and notify the parent.
   *
   * @param value - New controller menu value.
   * @returns No value.
   */
  const handleAgentChange = (value: string) => {
    setAgent(value as AgentType);
    onAgentChange?.(color, value);
  };

  /**
   * Store the current action selection and notify the parent.
   *
   * @param value - Move type chosen from the menu.
   * @returns No value.
   */
  const handleMoveSelect = (value: string) => {
    setInternalMoveType(value);
    onMoveSelect?.(color, value);
  };

  return (
    <div
      id={`player_${color}`}
      className={`player-panel ${isTurn ? 'to-play' : ''}`}
    >
      {/* Agent selector */}
      <select
        className="form-select"
        value={agent}
        onChange={(e) => handleAgentChange(e.target.value)}
      >
        <option value="human-loc">Local Human</option>
        <option value="human-rem" disabled>Remote Human</option>
        <option value="ai-random">Random Moves AI</option>
        <option value="ai-easy">Easy AI</option>
        <option value="ai-medium">Medium AI</option>
        <option value="ai-competitive-mcts" disabled={playerCount !== 3 && playerCount !== 4}>
          Competitive MCTS (3–4P)
        </option>
        <option value="ai-competitive" disabled={playerCount !== 2}>
          Competitive minimax (2P)
        </option>
        <option value="ai-hard">Hard AI (RL, 2 player)</option>
        <option value="ai-custom" disabled>Custom AI</option>
      </select>

      {/* Control panel or AI info */}
      {agent === 'human-loc' ? (
        <HumanControlPanel
          color={color}
          isTurn={isTurn}
          moveType={moveType}
          onMoveSelect={handleMoveSelect}
        />
      ) : (
        <AiInfoPanel color={color} isTurn={isTurn} />
      )}

      {/* Overlay: not-your-turn dimmer or medal */}
      {!isTurn && (
        <div className="no-play-panel">
          {winIndex === 0 && <MedalDisplay type="gold" />}
          {winIndex === 1 && <MedalDisplay type="silver" />}
          {winIndex === 2 && <MedalDisplay type="bronze" />}
        </div>
      )}
    </div>
  );
}

// ===============================
// Sub-components
// ===============================

/**
 * Render the human action picker and turn instructions.
 *
 * @param props - Color, turn flag, selected category and change handler.
 * @returns Human controls for one seat.
 */
function HumanControlPanel({
  color,
  isTurn,
  moveType,
  onMoveSelect,
}: {
  color: PlayerColor;
  isTurn: boolean;
  moveType: string;
  /**
   * Forward the chosen move category or concession.
   *
   * @param value - Current menu value.
   * @returns No value.
   */
  onMoveSelect: (value: string) => void;
}) {
  return (
    <div className="player-controls">
      <select
        className="form-select"
        value={moveType}
        onChange={(e) => onMoveSelect(e.target.value)}
      >
        <option value="select">Select Move</option>
        <option value="b-arrow">Place Black Arrow</option>
        <option value="w-arrow">Place White Arrow</option>
        <option value="ring">Place Ring</option>
        <option value="base-post">Move Base Post</option>
        <option value="blocker">Move Blocker</option>
        <option value="rev-arrow">Reverse Arrow</option>
        <option value="rem-arrow">Remove Arrow</option>
        <option value="opp-blocker">Remove Opponent's Blocker</option>
        <option value="concede">Concede the Game</option>
      </select>

      {isTurn && moveType === 'ring' && (
        <div className="moveInstruction">Click on a station to place a ring</div>
      )}
      {isTurn && moveType === 'base-post' && (
        <div className="moveInstruction">Click on a station to move the base post to</div>
      )}
      {isTurn && moveType === 'blocker' && (
        <div className="moveInstruction">Choose one of your blockers to move</div>
      )}
      {isTurn && (moveType === 'b-arrow' || moveType === 'w-arrow') && (
        <div className="moveInstruction">Click on a slot to place an arrow</div>
      )}
      {isTurn && moveType === 'rev-arrow' && (
        <div className="moveInstruction">Click on an arrow to reverse it</div>
      )}
      {isTurn && moveType === 'rem-arrow' && (
        <div className="moveInstruction">Click on an arrow to remove it</div>
      )}
    </div>
  );
}

/**
 * Indicate when an AI seat is on the clock.
 *
 * @param props - AI color and active-turn flag.
 * @returns Status area with a thinking message during this seat's turn.
 */
function AiInfoPanel({ color, isTurn }: { color: PlayerColor; isTurn: boolean }) {
  return (
    <div className="ai-info">
      {isTurn && (
        <div className="moveInstruction">
          {color} AI is thinking about its move...
        </div>
      )}
    </div>
  );
}

/**
 * Render the medal for a finishing place.
 *
 * @param props - Gold, silver or bronze medal type.
 * @returns Medal image with text alternative.
 */
function MedalDisplay({ type }: { type: 'gold' | 'silver' | 'bronze' }) {
  return (
    <img
      src={`img/medal-${type}.png`}
      alt={`${type} medal`}
      className="medal"
    />
  );
}
