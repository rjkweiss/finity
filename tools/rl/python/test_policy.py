"""
Tests for policy.py and the PPO update (PyTorch)

    python tools/rl/python/test_policy.py        (or pytest)

FINITY_TEST_DEVICE=cpu runs them on the CPU instead of MPS.
"""
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from policy import MaskedActorCritic, pick_device
from ppo_core import RolloutBuffer, compute_gae
from train_ppo import PPOConfig, load_init, make_act_fn, ppo_update

DEVICE = pick_device(os.environ.get("FINITY_TEST_DEVICE", "mps"))
OBS, ACT = 431, 448


def make_batch(n=64, seed=0):
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(n, OBS)).astype(np.float32)
    mask = rng.random((n, ACT)) < 0.3
    mask[:, 0] = True
    return obs, mask


def make_model():
    torch.manual_seed(0)
    return MaskedActorCritic(OBS, ACT, hidden=64).to(DEVICE)


def tensors(obs, mask):
    return (
        torch.as_tensor(obs, device=DEVICE),
        torch.as_tensor(mask, device=DEVICE)
    )


def test_device_choice():
    assert pick_device("cpu").type == "cpu"
    assert pick_device("mps").type in ("mps", "cpu")


def test_sampled_actions_are_always_legal():
    model = make_model()
    obs, mask = tensors(*make_batch())
    for _ in range(50):
        action, _, _ = model.act(obs, mask)
        assert mask.gather(1, action.unsqueeze(1)).all()


def test_greedy_is_the_best_legal_logit():
    model = make_model()
    obs, mask = tensors(*make_batch())
    action, _, _ = model.act(obs, mask, greedy=True)
    assert torch.equal(action, model.masked_logits(obs, mask).argmax(dim=-1))
    assert mask.gather(1, action.unsqueeze(1)).all()


def test_all_probability_is_on_legal_actions():
    model = make_model()
    obs_np, mask_np = make_batch()
    obs, mask = tensors(obs_np, mask_np)
    probs = torch.softmax(
        model.masked_logits(obs, mask), dim=-1).detach().cpu().numpy()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert probs[~mask_np].max() == 0.0


def test_evaluate_agrees_with_act_and_entropy_is_bounded():
    model = make_model()
    obs_np, mask_np = make_batch()
    obs, mask = tensors(obs_np, mask_np)
    action, logp, value = model.act(obs, mask)
    logp2, entropy, value2 = model.evaluate(obs, mask, action)
    assert (
        torch.allclose(logp, logp2, atol=1e-5)
        and torch.allclose(value, value2, atol=1e-5)
    )
    bound = np.log(mask_np.sum(axis=1))
    entropy_np = entropy.detach().cpu().numpy()
    assert (entropy_np >= 0).all() and (entropy_np <= bound + 1e-4).all()


def test_sampling_follows_the_probabilities():
    model = make_model()
    obs_np, mask_np = make_batch(n=1)
    obs, mask = tensors(
        np.repeat(obs_np, 20000, axis=0),
        np.repeat(mask_np, 20000, axis=0)
    )
    with torch.no_grad():
        action, _, _ = model.act(obs, mask)
        probs = torch.softmax(
            model.masked_logits(obs[:1], mask[:1]), dim=-1
        )[0].cpu().numpy()
    freq = np.bincount(action.cpu().numpy(), minlength=ACT) / 20000
    assert 0.5 * np.abs(freq - probs).sum() < 0.05


def test_act_fn_returns_legal_numpy_actions():
    model = make_model()
    obs, mask = make_batch(n=8)
    actions = make_act_fn(model, DEVICE)(obs, mask)
    assert isinstance(actions, np.ndarray) and actions.shape == (8,)
    assert mask[np.arange(8), actions].all()


def test_ppo_update_moves_the_weights_and_stays_finite():
    cfg = PPOConfig(n_envs=4, n_steps=8, minibatches=4, epochs=2)
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-5)
    buf = RolloutBuffer(cfg.n_steps, cfg.n_envs, OBS, ACT)
    rng = np.random.default_rng(1)
    for t in range(cfg.n_steps):
        obs, mask = make_batch(n=cfg.n_envs, seed=t)
        with torch.no_grad():
            action, logp, value = model.act(*tensors(obs, mask))
        buf.add(
            t,
            obs,
            mask,
            action.cpu().numpy(),
            logp.cpu().numpy(),
            rng.normal(size=cfg.n_envs).astype(np.float32),
            np.zeros(cfg.n_envs),
            value.cpu().numpy()
        )
    adv, ret = compute_gae(
        buf.rewards,
        buf.values,
        buf.dones,
        np.zeros(cfg.n_envs, np.float32),
        cfg.gamma,
        cfg.gae_lambda
    )
    before = [p.detach().clone() for p in model.parameters()]
    stats = ppo_update(model, optimizer, buf, adv, ret, cfg, DEVICE)
    assert all(np.isfinite(v) for v in stats.values())
    assert any(
        not torch.equal(b, p.detach())
        for b, p in zip(before, model.parameters())
    )
    assert stats["approx_kl"] < 0.5 and 0.0 <= stats["clipfrac"] <= 1.0


def save_checkpoint(
    path, net, hidden, name="src-run", obs_dim=OBS, action_count=ACT
):
    checkpoint = {
        "model": net.state_dict(),
        "obs_dim": obs_dim,
        "action_count": action_count,
        "iteration": 7,
        "env_steps": 7168,
        "config": {"hidden": hidden, "name": name},
    }
    torch.save(checkpoint, path)


def test_load_init_copies_the_weights_and_reports_where_they_came_from():
    torch.manual_seed(1)
    source = MaskedActorCritic(OBS, ACT, hidden=32)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.pt"
        save_checkpoint(path, source, 32)
        torch.manual_seed(2)
        target = MaskedActorCritic(OBS, ACT, hidden=32)
        assert not torch.equal(source.actor[0].weight, target.actor[0].weight)
        meta = load_init(target, str(path), OBS, ACT, 32)
        assert all(
            torch.equal(a, b)
            for a, b in zip(source.parameters(), target.parameters())
        )
        assert (
            meta["run"], meta["iteration"], meta["env_steps"]
        ) == ("src-run", 7, 7168)


def test_load_init_refuses_a_checkpoint_for_a_different_layout_or_size():
    source = MaskedActorCritic(OBS, ACT, hidden=32)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.pt"
        save_checkpoint(path, source, 32)
        for args in ((OBS + 1, ACT, 32), (OBS, ACT - 1, 32), (OBS, ACT, 64)):
            try:
                model = MaskedActorCritic(args[0], args[1], hidden=args[2])
                load_init(model, str(path), *args)
            except ValueError:
                continue
            raise AssertionError(f"accepted {args}")


if __name__ == "__main__":
    tests = [
        (k, v)
        for k, v in sorted(globals().items()) if k.startswith("test_")
    ]
    print(f"device: {DEVICE}")
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} passed")
