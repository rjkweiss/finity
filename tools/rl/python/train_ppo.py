"""
Train a masked actor-critic with clipped PPO, optional initialization weights
and paired evaluation. Each run stores its configuration, metrics, paired
evaluations and checkpoints under the output directory.
Keep generated files separate from the checked-in browser model.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from evaluation import evaluate_paired
from finity_env import DEFAULT_CMD
from policy import MaskedActorCritic, pick_device
from ppo_core import EpisodeLog, RolloutBuffer, compute_gae, explained_variance
from rollout import collect_rollout
from torch import nn
from vec_env import FinityVecEnv

OPPONENTS = ("random", "weighted", "easy", "medium")
SHAPING = ("none", "full", "race-urgency", "own")


@dataclass
class PPOConfig:
    """
    Collect environment, rollout, optimization and evaluation
    settings for a PPO run.
    """
    name: str = "baseline"
    seed: int = 1
    device: str = "mps"                 # mps | cpu | auto
    env_cmd: str = DEFAULT_CMD
    # training pool, sampled once per episode
    opponents: list = field(default_factory=lambda: ["easy"])
    max_moves: int = 300
    init_from: str = ""                 # continue from a checkpoint's network
    shaping: str = "none"               # heuristic switch H1
    shaping_scale: float = 100.0        # divides Medium's race score
    draw_reward: float = 0.0            # reward for a drawn game
    n_envs: int = 8                     # Node processes
    n_steps: int = 128                  # decisions per env per iteration
    total_steps: int = 1_000_000        # learner decisions in total
    hidden: int = 256
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    minibatches: int = 4
    epochs: int = 4
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    eval_every: int = 20                # iterations; 0 = only at the end
    eval_pairs: int = 50                # 50 pairs = 100 games
    eval_opponents: list = field(default_factory=lambda: ["random", "easy"])
    eval_envs: int = 8
    eval_seed: int = 10_000
    checkpoint_every: int = 20
    log_every: int = 1
    out_dir: str = "runs"

    def validate(self) -> None:
        """
        Check supported choices and rollout and minibatch compatibility.
        Returns:
            None.
        Raises:
            ValueError: Training settings are invalid or one full
            rollout cannot fit.
        """
        if self.device not in ("mps", "cpu", "auto"):
            raise ValueError("device must be mps, cpu or auto")
        for kind in list(self.opponents) + list(self.eval_opponents):
            if kind not in OPPONENTS:
                raise ValueError(
                    f"unknown opponent {kind!r}; choose from {OPPONENTS}")
        if self.shaping not in SHAPING:
            raise ValueError(f"shaping must be one of {SHAPING}")
        if self.shaping_scale <= 0:
            raise ValueError("shaping_scale must be above 0")
        batch = self.n_envs * self.n_steps
        if batch % self.minibatches:
            raise ValueError(
                f"n_envs * n_steps = {batch} must divide evenly into "
                f"{self.minibatches} minibatches (MPS needs every minibatch "
                "the same shape)"
            )
        if self.total_steps < batch:
            raise ValueError(
                f"total_steps {self.total_steps} is smaller than one "
                f"iteration ({batch})"
            )
        if not -1.0 <= self.draw_reward <= 1.0:
            raise ValueError("draw_reward must be from -1 to 1")


METRIC_FIELDS = [
    "iteration", "env_steps", "episodes_total", "seconds", "steps_per_s",
    "rollout_s", "update_s", "lr", "episodes_window", "win_rate", "loss_rate",
    "draw_rate", "repetition_rate", "capped_rate", "mean_learner_steps",
    "mean_return", "mean_shaping_return", "policy_loss", "value_loss",
    "entropy", "approx_kl", "clipfrac", "explained_var", "device",
]
EVAL_FIELDS = [
    "iteration", "env_steps", "seconds", "opponent", "pairs", "games", "wins",
    "losses", "draws", "repetition", "capped", "score", "ci95", "score_cyan",
    "score_yellow", "mean_plies",
]


def git_stamp() -> dict:
    """
    Record the revision and working-tree status when available.
    Returns:
        Commit identifier and dirty flag, with an empty revision if
        Git is unavailable.
    """
    def run(*args: str) -> str:
        """
        Read a short Git query for experiment metadata.
        Args:
            *args: Git subcommand and its arguments.
        Returns:
            Stripped standard output or an empty string on invocation failure.
        """
        try:
            return subprocess.run(
                ["git", *args],
                capture_output=True,
                text=True,
                timeout=10,
                check=False
            ).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(run("status", "--porcelain"))
    }


def ppo_update(
    model,
    optimizer,
    buf: RolloutBuffer,
    advantages,
    returns,
    cfg: PPOConfig,
    device
) -> dict:
    """
    Optimize the clipped objective over shuffled, equal-size minibatches.
    Args:
        model: Actor and critic modified in place.
        optimizer: Optimizer for the trainable parameters.
        buf: Completed rollout with behavior-policy statistics.
        advantages: Per-decision advantage estimates.
        returns: Corresponding value targets.
        cfg: PPO coefficients and epoch and batch settings.
        device: PyTorch device for this computation.
    Returns:
        Mean policy, value, entropy and divergence metrics for the update.
    """
    obs = torch.as_tensor(buf.flat("obs"), device=device)
    masks = torch.as_tensor(buf.flat("masks"), device=device)
    actions = torch.as_tensor(buf.flat("actions"), device=device)
    old_logp = torch.as_tensor(buf.flat("logprobs"), device=device)
    adv = torch.as_tensor(advantages.reshape(-1), device=device)
    ret = torch.as_tensor(returns.reshape(-1), device=device)

    size = buf.size
    mb = size // cfg.minibatches
    collected = []
    for _ in range(cfg.epochs):
        order = np.random.permutation(size)
        for start in range(0, size, mb):
            idx = torch.as_tensor(order[start:start + mb], device=device)
            new_logp, entropy, new_value = model.evaluate(
                obs[idx], masks[idx], actions[idx])

            log_ratio = new_logp - old_logp[idx]
            ratio = log_ratio.exp()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio).mean()
                clipfrac = ((ratio - 1).abs() > cfg.clip).float().mean()

            a = adv[idx]
            a = (a - a.mean()) / (a.std() + 1e-8)
            policy_loss = torch.max(
                -a * ratio,
                -a * torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip)
            ).mean()
            value_loss = 0.5 * ((new_value - ret[idx]) ** 2).mean()
            entropy_mean = entropy.mean()
            loss = (policy_loss - cfg.ent_coef * entropy_mean
                    + cfg.vf_coef * value_loss)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            collected.append(
                torch.stack(
                    [
                        policy_loss.detach(),
                        value_loss.detach(),
                        entropy_mean.detach(),
                        approx_kl, clipfrac
                    ]
                )
            )

    means = torch.stack(collected).mean(dim=0).cpu().numpy()
    return {
        "policy_loss": float(means[0]),
        "value_loss": float(means[1]),
        "entropy": float(means[2]),
        "approx_kl": float(means[3]),
        "clipfrac": float(means[4])
    }


def load_init(
    model, path: str, obs_dim: int, action_count: int, hidden: int
) -> dict:
    """
    Load compatible network weights while leaving optimizer state and
    training counters fresh.
    Args:
        model: Network to initialize in place.
        path: Trusted checkpoint path.
        obs_dim: Number of features per observation.
        action_count: Number of action IDs before masking.
        hidden: Expected hidden layer width.
    Returns:
        Source run and checkpoint metadata.
    Raises:
        ValueError: Observation, action or hidden dimensions disagree.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt["obs_dim"] != obs_dim or ckpt["action_count"] != action_count:
        raise ValueError(
            f"{path} was trained with {ckpt['obs_dim']} inputs and "
            f"{ckpt['action_count']} actions; this environment has "
            f"{obs_dim} and {action_count}"
        )
    if ckpt["config"]["hidden"] != hidden:
        raise ValueError(
            f"{path} has hidden size {ckpt['config']['hidden']}; this "
            f"run asks for {hidden} (pass --hidden)"
        )
    model.load_state_dict(ckpt["model"])
    return {
        "path": path,
        "run": ckpt["config"]["name"],
        "iteration": ckpt["iteration"],
        "env_steps": ckpt["env_steps"]
    }


def make_act_fn(model, device):
    """
    Bind a model and device for greedy NumPy evaluation.
    Args:
        model: Masked actor-critic network.
        device: PyTorch device for this computation.
    Returns:
        Policy callable returning NumPy action IDs.
    """
    def act_fn(obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """
        Choose the highest-scoring allowed action in each row.
        Args:
            obs: NumPy observation matrix with one row per environment.
            masks: Boolean mask of legal action IDs per environment.
        Returns:
            One NumPy action ID per observation.
        """
        with torch.no_grad():
            action, _, _ = model.act(
                torch.as_tensor(obs, device=device),
                torch.as_tensor(masks, device=device),
                greedy=True
            )
        return action.cpu().numpy()
    return act_fn


def train(cfg: PPOConfig) -> Path:
    """
    Collect rollouts, optimize the network and write run metadata and periodic
    evaluations.
    Args:
        cfg: PPO training configuration.
    Returns:
        Run directory with metrics and checkpoints.
    """
    cfg.validate()
    run_dir = Path(cfg.out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({
        **dataclasses.asdict(cfg),
        "git": git_stamp(),
        "torch": torch.__version__,
        "python": sys.version.split()[0],
    }, indent=2))

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    print(
        f"[train] {cfg.name}: device={device}, {cfg.n_envs} envs "
        f"x {cfg.n_steps} steps, opponents={cfg.opponents}, "
        f"shaping={cfg.shaping}"
    )

    env_config = {
        "opponents": [{"kind": k} for k in cfg.opponents],
        "maxMoves": cfg.max_moves
    }
    if cfg.draw_reward != 0.0:
        env_config["drawReward"] = cfg.draw_reward
    if cfg.shaping != "none":
        # gamma is the learner's own, so the bonus gamma * phi (next) -
        # phi(prev) matches the  discount it learns with
        env_config["shaping"] = {
            "kind": "race",
            "variant": cfg.shaping,
            "scale": cfg.shaping_scale,
            "gamma": cfg.gamma
        }
    env = FinityVecEnv(
        cfg.n_envs,
        cfg.env_cmd,
        env_config,
        base_seed=cfg.seed * 10_000
    )
    eval_env = None
    metrics_file = open(  # noqa: SIM115
        run_dir / "metrics.csv", "w", newline=""
    )
    eval_file = open(run_dir / "eval.csv", "w", newline="")  # noqa: SIM115
    metrics_csv = csv.DictWriter(metrics_file, METRIC_FIELDS)
    eval_csv = csv.DictWriter(eval_file, EVAL_FIELDS)
    metrics_csv.writeheader()
    eval_csv.writeheader()

    try:
        model = MaskedActorCritic(
            env.obs_dim, env.action_count, cfg.hidden
        ).to(device)
        if cfg.init_from:
            init = load_init(
                model,
                cfg.init_from,
                env.obs_dim,
                env.action_count,
                cfg.hidden
            )
            record = json.loads((run_dir / "config.json").read_text())
            record["init"] = init
            (run_dir / "config.json").write_text(json.dumps(record, indent=2))
            print(
                f"[train] continuing from {init['run']} iteration  "
                f"{init['iteration']} ({init['env_steps']:,} steps): "
                f"{init['path']}"
            )
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
        buf = RolloutBuffer(
            cfg.n_steps, cfg.n_envs, env.obs_dim, env.action_count)
        episodes = EpisodeLog(cfg.n_envs)
        iterations = cfg.total_steps // (cfg.n_envs * cfg.n_steps)
        started = time.perf_counter()
        env_steps = 0

        def checkpoint(name: str, iteration: int) -> None:
            """
            Save network state and progress under a run-relative name.
            Args:
                name: Checkpoint file name.
                iteration: Completed PPO iteration.
            Returns:
                None.
            """
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "iteration": iteration,
                "env_steps": env_steps,
                "config": dataclasses.asdict(cfg),
                "obs_dim": env.obs_dim,
                "action_count": env.action_count
            }, run_dir / name)

        def evaluate(iteration: int) -> None:
            """
            Log paired-seat results for the current policy.
            Args:
                iteration: Iteration associated with the evaluation.
            Returns:
                None.
            """
            nonlocal eval_env
            if eval_env is None:
                eval_env = FinityVecEnv(
                    cfg.eval_envs,
                    cfg.env_cmd,
                    {
                        "opponents": [{"kind": "easy"}],
                        "maxMoves": cfg.max_moves
                    },
                    base_seed=900_000 + cfg.seed * 100
                )
            act_fn = make_act_fn(model, device)
            for opponent in cfg.eval_opponents:
                t0 = time.perf_counter()
                r = evaluate_paired(
                    eval_env,
                    act_fn,
                    opponent,
                    cfg.eval_pairs,
                    seed0=cfg.eval_seed
                )
                row = {
                    "iteration": iteration,
                    "env_steps": env_steps,
                    "seconds": round(time.perf_counter() - started, 1),
                    **{k: r[k] for k in EVAL_FIELDS if k in r}
                }
                eval_csv.writerow(row)
                eval_file.flush()
                print(
                    f"[eval] it {iteration} vs {opponent}: score "
                    f"{r['score']:.3f} +-{(r['ci95'] or 0):.3f} (W{r['wins']} "
                    f"L{r['losses']} D{r['draws']} rep{r['repetition']}  "
                    f"cap{r['capped']}) in {time.perf_counter() - t0:.0f}s")

        def act_fn(o, m):
            """
            Sample actions and pack rollout statistics for the CPU buffer.
            Args:
                o: NumPy observation matrix with one row per environment.
                m: Boolean mask of legal action IDs per environment.
            Returns:
                NumPy action IDs, log probabilities and value estimates.
            """
            with torch.no_grad():
                action, logp, value = model.act(
                    torch.as_tensor(o, device=device),
                    torch.as_tensor(m, device=device)
                )
                packed = torch.stack(
                    [action.float(), logp, value]
                ).cpu().numpy()      # one device sync per step
            return packed[0].astype(np.int64), packed[1], packed[2]

        def value_fn(o):
            """
            Run the critic without sampling a move.
            Args:
                o: NumPy observation matrix with one row per environment.
            Returns:
                One NumPy value estimate per observation.
            """
            with torch.no_grad():
                return model.value(
                    torch.as_tensor(o, device=device)).cpu().numpy()

        obs, masks = env.reset()
        for iteration in range(1, iterations + 1):
            lr = (
                cfg.lr * (1.0 - (iteration - 1) / iterations)
                if cfg.anneal_lr else cfg.lr
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            t_roll = time.perf_counter()
            obs, masks = collect_rollout(
                env, buf, episodes, act_fn, value_fn, obs, masks, cfg.gamma)
            rollout_s = time.perf_counter() - t_roll
            env_steps += cfg.n_envs * cfg.n_steps

            last_values = value_fn(obs)
            advantages, returns = compute_gae(
                buf.rewards,
                buf.values,
                buf.dones,
                last_values,
                cfg.gamma,
                cfg.gae_lambda
            )
            t_upd = time.perf_counter()
            stats = ppo_update(
                model,
                optimizer,
                buf,
                advantages,
                returns,
                cfg, device
            )
            update_s = time.perf_counter() - t_upd

            elapsed = time.perf_counter() - started
            row = {
                "iteration": iteration,
                "env_steps": env_steps,
                "episodes_total": episodes.total,
                "seconds": round(elapsed, 1),
                "steps_per_s": round(env_steps / elapsed, 1),
                "rollout_s": round(rollout_s, 2),
                "update_s": round(update_s, 2),
                "lr": lr,
                **episodes.summary(), **stats,
                "explained_var": explained_variance(
                    buf.values.reshape(-1), returns.reshape(-1)
                ),
                "device": str(device)
            }
            metrics_csv.writerow({k: row.get(k, "") for k in METRIC_FIELDS})
            metrics_file.flush()
            if iteration % cfg.log_every == 0:
                print(
                    f"[it {iteration}/{iterations}] steps {env_steps} "
                    f"({row['steps_per_s']}/s, rollout {rollout_s:.1f}s, "
                    f"update {update_s:.1f}s) win {row.get('win_rate', 0):.2f}"
                    f" loss {row.get('loss_rate', 0):.2f} draw "
                    f"{row.get('draw_rate', 0):.2f} shape "
                    f" {row.get('mean_shaping_return', 0):+.2f} "
                    f"ent {stats['entropy']:.2f} kl {stats['approx_kl']:.4f}"
                )

            if cfg.checkpoint_every and iteration % cfg.checkpoint_every == 0:
                checkpoint(f"ckpt_{iteration}.pt", iteration)
            if (
                cfg.eval_every
                and iteration % cfg.eval_every == 0
                and iteration != iterations
            ):
                evaluate(iteration)

        checkpoint("final.pt", iterations)
        evaluate(iterations)
        elapsed = time.perf_counter() - started
        print(
            f"[train] done: {env_steps} steps in {elapsed:.0f}s -> {run_dir}"
        )
    finally:
        env.close()
        if eval_env is not None:
            eval_env.close()
        metrics_file.close()
        eval_file.close()
    return run_dir


def parse_args(argv=None) -> PPOConfig:
    """
    Read command-line options for the PPO trainer.
    Args:
        argv: Optional argument list, defaulting to the process arguments.
    Returns:
        PPOConfig populated from arguments and defaults.
    """
    parser = argparse.ArgumentParser(
        description="Masked PPO for Finity (one learner for every condition)."
    )
    defaults = PPOConfig()
    for f in dataclasses.fields(PPOConfig):
        flag = "--" + f.name.replace("_", "-")
        default = getattr(defaults, f.name)
        if isinstance(default, bool):
            parser.add_argument(
                flag,
                action=argparse.BooleanOptionalAction,
                default=default
            )
        elif isinstance(default, list):
            parser.add_argument(flag, nargs="+", default=default)
        else:
            parser.add_argument(flag, type=type(default), default=default)
    return PPOConfig(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    train(parse_args())
