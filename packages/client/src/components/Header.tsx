/**
 * @file Provide playground navigation, player-count selection and game and history controls.
 */

type View = 'play' | 'agents' | 'history' | 'lobby';

interface HeaderProps {
  activeView: View;

  /**
   * Switch to a playground view.
   *
   * @param view - Destination tab.
   * @returns No value.
   */
  onNavigate: (view: View) => void;

  /**
   * Request a return to the starting game state.
   *
   * @returns No value.
   */
  onReset?: () => void;

  /**
   * Return to live play and resume the turn loop.
   *
   * @returns No value.
   */
  onPlay?: () => void;

  /**
   * Request a pause between turns.
   *
   * @returns No value.
   */
  onPause?: () => void;

  /**
   * Advance one history position or request one live turn.
   *
   * @returns No value.
   */
  onStep?: () => void;
  playerCount?: number;

  /**
   * Choose the size of the next table.
   *
   * @param n - New player count from two to four.
   * @returns No value.
   */
  onPlayerCountChange?: (n: 2 | 3 | 4) => void;

  /**
   * Pause and request the preceding history position.
   *
   * @returns No value.
   */
  onStepBack?: () => void;

  /**
   * Return the board to the live position.
   *
   * @returns No value.
   */
  onFastForward?: () => void;
}

const NAV_ITEMS: { view: View; label: string }[] = [
  { view: 'play', label: 'Play' },
  { view: 'agents', label: 'Agents' },
  { view: 'history', label: 'History' },
  { view: 'lobby', label: 'Lobby' },
];

/**
 * Render navigation and any enabled table and playback controls.
 *
 * @param props - Current view, optional player count and navigation and play callbacks.
 * @returns Header with logo, tabs, seat selector and transport buttons.
 */
export default function Header({
  activeView, onNavigate,
  onReset, onPlay, onPause, onStep,
  playerCount, onPlayerCountChange,
  onStepBack, onFastForward
}: HeaderProps) {
  return (
    <div id="header">
      <div id="header-container">
        <a href="https://www.finitygame.com/" target="_blank" rel="noreferrer">
          <img src="img/FinityLogo50trans-01.png" alt="Finity Logo" id="finity-logo" />
        </a>
        <span id="title">Finity AI Playground</span>

        {/* Navigation tabs */}
        <nav className="header-nav">
          {NAV_ITEMS.map(({ view, label }) => (
            <button
              key={view}
              className={`nav-btn ${activeView === view ? 'nav-active' : ''}`}
              onClick={() => onNavigate(view)}
            >
              {label}
            </button>
          ))}
        </nav>
        {onPlayerCountChange && (
          <select
            className="player-count-select"
            value={playerCount}
            onChange={(e) => onPlayerCountChange(Number(e.target.value) as 2 | 3 | 4)}
          >
            <option value={2}>2 Players</option>
            <option value={3}>3 Players</option>
            <option value={4}>4 Players</option>
          </select>
        )}

        {/* Play controls */}
        <div id="controls">
          <ControlButton
            outlineImg="img/noun-reset-outline.png"
            solidImg="img/noun-reset-solid.png"
            alt="reset"
            onClick={onReset}
          />
          <ControlButton
            outlineImg="img/noun-play-outline.png"
            solidImg="img/noun-play-solid.png"
            alt="play"
            onClick={onPlay}
          />
          <ControlButton
            outlineImg="img/noun-pause-outline.png"
            solidImg="img/noun-pause-solid.png"
            alt="pause"
            onClick={onPause}
          />
          <ControlButton
            outlineImg="img/noun-step-fwd-outline.png"
            solidImg="img/noun-step-fwd-solid.png"
            alt="step forward"
            onClick={onStep}
          />
          <ControlButton
            outlineImg="img/noun-step-bwd-outline.png"
            solidImg="img/noun-step-bwd-solid.png"
            alt="step back"
            onClick={onStepBack}
          />
          <ControlButton
            outlineImg="img/noun-ff-outline.png"
            solidImg="img/noun-ff-solid.png"
            alt="fast forward"
            onClick={onFastForward}
          />
        </div>
      </div>
    </div>
  );
}

/**
 * Swap the control image while the mouse is down.
 *
 * @param props - Idle and pressed image URLs, accessible label and optional click callback.
 * @returns Clickable image with a text alternative.
 */
function ControlButton({
  outlineImg, solidImg, alt, onClick,
}: {
  outlineImg: string; solidImg: string; alt: string;

  /**
   * Dispatch the associated playback action.
   *
   * @returns No value.
   */
  onClick?: () => void;
}) {
  return (
    <div className="c-btns">
      <img
        src={outlineImg}
        height="35"
        alt={alt}
        onClick={onClick}
        onMouseDown={(e) => { (e.target as HTMLImageElement).src = solidImg; }}
        onMouseUp={(e) => { (e.target as HTMLImageElement).src = outlineImg; }}
      />
    </div>
  );
}
