/**
 * @file Own seat selections, the live game and its recorder, replacing the game when the table or an
 * agent changes.
 */

import { useEffect, useMemo, useRef, useState } from 'react';
import { GameConfig, GameRecord, PlayerColor, generatePathPattern } from '@finity/engine';
import {
  LocalHumanAgent,
  WeightedRandomAgent,
  createBuiltinAgent,
  type Difficulty,
  type PlayerAgent,
} from '@finity/agents';
import Header from './components/Header';
import { PlayView } from './components/PlayView';
import AgentsView from './components/AgentsView';
import ReplayView from './components/ReplayView';
import { GameOrchestrator, type AgentMap } from './orchestrator';
import { GameRecorder, agentInfoMap } from '@finity/recorder';
import { WorkerSearchAgent } from './agents/workerSearchAgent';
import { navigateHistory, type HistoryAction, type ViewIndex } from './historyNav';

type View = 'play' | 'agents' | 'history' | 'lobby';

/** Pause between auto-played turns so AI-vs-AI games are watchable step by step. */
const TURN_DELAY_MS = 600;

const DIFFICULTY_BY_SEL: Record<string, Difficulty> = {
  'ai-easy': 'easy',
  'ai-medium': 'medium',
  'ai-hard': 'hard',
};

const ALL_COLORS: PlayerColor[] = ['cyan', 'yellow', 'red', 'purple'];

/**
 * Resolve a menu selection, preferring a dedicated worker for built-in searches.
 *
 * @param color - Seat color used for identity.
 * @param sel - Player menu value, falling back to a human for an unknown choice.
 * @param playerCount - Original table size.
 * @returns A configured search, weighted random or local human player.
 */
function makeAgent(color: PlayerColor, sel: string, playerCount: number): PlayerAgent {
  const difficulty = DIFFICULTY_BY_SEL[sel];
  if (difficulty) {
    return typeof Worker !== 'undefined'
      ? new WorkerSearchAgent({ difficulty, playerCount, seed: 42, id: `ai-${difficulty}-${color}` })
      : createBuiltinAgent(difficulty, playerCount);
  }
  if (sel === 'ai-random') {
    return new WeightedRandomAgent({ id: `ai-random-${color}` });
  }
  return new LocalHumanAgent({ id: `human-${color}`, label: `${color} (human)` });
}

/**
 * Coordinate game lifetime, history navigation and the last completed record.
 *
 * @returns Playground header and selected view.
 */
export default function App() {
  const [activeView, setActiveView] = useState<View>('play');
  const [playerCount, setPlayerCount] = useState<2 | 3 | 4>(2);

  /**
   * Derive a table from the selected number of players.
   *
   * @returns Board size and initial seats in play order.
   */
  const config = useMemo<GameConfig>(
    () => ({ playerColors: ALL_COLORS.slice(0, playerCount), boardSize: playerCount }),
    [playerCount],
  );

  // A new table starts with local humans in every seat.
  const [agentSel, setAgentSel] = useState<Record<string, string>>({
    cyan: 'human-loc',
    yellow: 'human-loc',
    red: 'human-loc',
    purple: 'human-loc',
  });

  /**
   * Instantiate the current player selection for each occupied seat.
   *
   * @returns Color-to-agent map for the next game.
   */
  const agents = useMemo(() => {
    const map: AgentMap = {};
    for (const c of config.playerColors) {
      map[c] = makeAgent(c, agentSel[c] ?? 'human-loc', config.playerColors.length);
    }
    return map;
  }, [config, agentSel]);

  /**
    * Create a paused game with a new pattern and matching recorder.
    *
    * @returns Orchestrator and recorder sharing the same player configuration.
    */
  const { orch, recorder } = useMemo(() => {
    const recorder = new GameRecorder({ agents: agentInfoMap(agents) });
    const orch = new GameOrchestrator({
      config, agents, pathPattern: generatePathPattern(), turnDelayMs: TURN_DELAY_MS, recorder,
    });
    return { orch, recorder };
  }, [config, agents]);

  // The last FINISHED game's record — feeds the History tab. `on` returns the
  // unsubscribe, so the effect cleanup is the return value itself.
  const [lastRecord, setLastRecord] = useState<GameRecord | null>(null);
  useEffect(
    () => orch.on('game:over', () => setLastRecord(recorder.toRecord())),
    [orch, recorder],
  );

  // Dispose the PREVIOUS orchestrator when a seat change replaces it: stops its play
  // loop, aborts a parked turn, terminates its worker agents. Deliberately NOT an
  // effect-cleanup on `orch` itself — StrictMode's double-invoked cleanup would
  // dispose the live orchestrator.
  const prevOrch = useRef<GameOrchestrator | null>(null);
  useEffect(() => {
    if (prevOrch.current && prevOrch.current !== orch) prevOrch.current.dispose();
    prevOrch.current = orch;
  }, [orch]);

  // What the board shows: null = the live game, k = the position after k moves
  const [viewIndex, setViewIndex] = useState<ViewIndex>(null);
  useEffect(() => setViewIndex(null), [orch]); // new game starts live

  /**
   * Change the displayed move without applying or undoing a turn.
   *
   * @param action - Back, forward or return to live play.
   * @returns No value.
   */
  const nav = (action: HistoryAction) =>
    setViewIndex((v) =>
      navigateHistory(
        v,
        orch.getState().moveHistory.length,
        action,
        orch.getInitialState().moveHistory.length,
      ),
    );

  return (
    <div className="App">
      <Header
        activeView={activeView}
        onNavigate={setActiveView}
        onPlay={() => { setViewIndex(null); orch.play().catch(() => undefined); }}
        onPause={() => orch.pause()}
        onStep={() => {
          if (viewIndex !== null) nav('forward');
          else orch.step().catch(() => undefined);
        }}
        onStepBack={() => { orch.pause(); nav('back'); }}
        onFastForward={() => nav('live')}
        onReset={() => { setViewIndex(null); orch.reset(); }}
        playerCount={playerCount}
        onPlayerCountChange={setPlayerCount}
      />
      <main>
        {activeView === 'play' && (
          <PlayView
            orchestrator={orch}
            agentSelections={agentSel}
            onAgentChange={(color, sel) =>
              setAgentSel((prev) => ({ ...prev, [color]: sel }))
            }
            viewIndex={viewIndex}
            onViewIndexChange={(v) => {
              if (v !== null) orch.pause();
              setViewIndex(v);
            }}
          />
        )}
        {activeView === 'agents' && (
          <AgentsView orchestrator={orch} viewIndex={viewIndex} />
        )}
        {activeView === 'history' && (
          <ReplayView latestRecord={lastRecord} getLiveRecord={() => recorder.toRecord()} />
        )}
        {activeView === 'lobby' && (
          <div className="placeholder-view"><h2>Game Lobby</h2><p>Coming in Phase 5</p></div>
        )}
      </main>
    </div>
  );
}
