/**
 * App — root component (orchestrator model).
 * App owns the orchestrator so the Header's play/pause/step/reset can drive it, and
 * PlayView subscribes to it via useOrchestrator. Each player seat's agent is chosen
 * in its PlayerPanel dropdown; changing a seat rebuilds the orchestrator (a new game)
 * with the new agent map — the replaced orchestrator is disposed so its loop stops
 * and its worker agents terminate. Human and AI moves flow through the identical
 * turn loop; search AIs run in Web Workers so the UI never freezes mid-search.
 */

import { useEffect, useMemo, useRef, useState } from 'react';
import { GameConfig, GameRecord, PlayerColor, generatePathPattern } from '@finity/engine';
import {
  LocalHumanAgent,
  WeightedRandomAgent,
  createBuiltinAgent,
  LearnedAgent,
  type Difficulty,
  type PlayerAgent,
} from '@finity/agents';
import Header from './components/Header';
import { PlayView } from './components/PlayView';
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
  'ai-competitive-mcts': 'competitive-mcts',
  'ai-competitive': 'competitive',
  'ai-hard': 'hard',
};

const ALL_COLORS: PlayerColor[] = ['cyan', 'yellow', 'red', 'purple'];

/**
 * Map a PlayerPanel dropdown value to a concrete agent.
 * Search AIs run in a Web Worker. Competitive MCTS needs three or four seats.
 * For other levels the factory selects two-player minimax or 3–4 player MCTS.
 * fallback covers environments without Worker (jsdom / headless tests).
 */
function makeAgent(color: PlayerColor, sel: string, playerCount: number): PlayerAgent {
  // Hard is the learned policy in 2-player games: no search, no worker (a move takes well under a ms)
  if (sel === 'ai-hard' && playerCount === 2) {
    return LearnedAgent.fromUrl(`${(import.meta as ImportMeta & { env: { BASE_URL: string } }).env.BASE_URL}models/hard-v1.json`, { id: `ai-hard-${color}` });
  }

  const difficulty = DIFFICULTY_BY_SEL[sel];
  if (difficulty) {
    return typeof Worker !== 'undefined'
      ? new WorkerSearchAgent({
        difficulty, playerCount, id: `ai-${difficulty}-${color}`,
        seed: difficulty === 'competitive-mcts' ? 42 : undefined,
      })

      : createBuiltinAgent(difficulty, playerCount);
  }
  if (sel === 'ai-random') {
    return new WeightedRandomAgent({ id: `ai-random-${color}` });
  }
  return new LocalHumanAgent({ id: `human-${color}`, label: `${color} (human)` });
}

export default function App() {
  const [activeView, setActiveView] = useState<View>('play');
  const [playerCount, setPlayerCount] = useState<2 | 3 | 4>(2);

  const config = useMemo<GameConfig>(
    () => ({ playerColors: ALL_COLORS.slice(0, playerCount), boardSize: playerCount }),
    [playerCount],
  );

  // Which agent plays each seat. Defaults to two local humans.
  const [agentSel, setAgentSel] = useState<Record<string, string>>({
    cyan: 'human-loc',
    yellow: 'human-loc',
    red: 'human-loc',
    purple: 'human-loc',
  });

  // Keep saved choices and show the same active seat the orchestrator uses.
  const activeSelections = useMemo(() => {
    const active: Record<string, string> = {};
    for (const color of config.playerColors) {
      const requested = agentSel[color] ?? 'human-loc';
      active[color] = (requested === 'ai-competitive' && config.playerColors.length !== 2) ||
        (requested === 'ai-competitive-mcts' && ![3, 4].includes(config.playerColors.length))
        ? 'human-loc' : requested;
    }
    return active;
  }, [config, agentSel]);

  const agents = useMemo(() => {
    const map: AgentMap = {};
    for (const c of config.playerColors) {
      map[c] = makeAgent(c, activeSelections[c], config.playerColors.length);
    }
    return map;
  }, [config, activeSelections]);

  // const pattern = generatePathPattern();

  // Rebuilds when the agent map changes -> selecting an agent for a seat starts a new game.
  // The recorder shares the orchestrator's lifetime; the orchestrator drives it through
  // the GameRecorderLike seam (begin on construction/reset, recordMove, finalize).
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
            agentSelections={activeSelections}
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
          <div className="placeholder-view"><h2>Agent Editor</h2><p>Coming in Phase 6</p></div>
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
