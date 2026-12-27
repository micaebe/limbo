"""CPU smoke tests with tiny models: every training path runs, and the model's guarantees hold."""

import pytest
import torch

from limbo import checkpoint
from limbo.engine import Engine, rollout
from limbo.idm import IDM, STATE_HEADS, state_targets
from limbo.tokenizer import MAETokenizer, PixelTokenizer, build_tokenizer
from limbo.world_model import (ACTION_COLUMNS, ActionSpace, WorldModel, build_world_model, noise_blocks, signal_levels,
                                  stream_levels)

H = W = 32
T = 4
MAE_ARGS = dict(dim=32, heads=2, depth=3, height=H, width=W, patch_size=8, num_slots=4, latent_dim=8,
                lpips_weight=0.0, normalize_losses=False)


def tiny_wm(tokenizer, **kwargs):
    patch = 4 if tokenizer.latent_layout == "grid" else 1
    return WorldModel(tokenizer, **(dict(dim=32, depth=3, heads=2, height=H, width=W, max_length=16, patch_size=patch) | kwargs))


def batch(b=2):
    frames = torch.rand(b, T, 3, H, W)
    actions = torch.randint(0, 2, (b, T, len(ACTION_COLUMNS))).float()
    actions[..., :2] = torch.randn(b, T, 2) * 10
    actions[..., 11] = torch.randint(0, 10, (b, T))
    return frames, actions


def test_mouse_bins():
    space = ActionSpace(mouse_max=15)
    actions = torch.zeros(9, len(ACTION_COLUMNS))
    actions[:, 0] = torch.tensor([-100.0, -15.0, -1.0, 0.0, 1.0, 7.0, 8.0, 15.0, 100.0])
    bins = space.classes(actions)["mouse_dx"]
    assert bins.tolist() == [0, 0, 14, 15, 16, 22, 23, 30, 30], "one class per whole unit, beyond mouse_max the outer one"
    assert space.sizes["mouse_dx"] == 31


@pytest.fixture(params=["set", "seq"])
def mae_ckpt(tmp_path, request):
    torch.manual_seed(0)
    args = MAE_ARGS | dict(latent_layout=request.param)
    mae = MAETokenizer(**args)
    return str(checkpoint.save(str(tmp_path), 0, mae, model_args=args, config={"run": "test"}))


@pytest.mark.parametrize("adv", [0.0, 0.1])
@pytest.mark.parametrize("attn_mask", [False, True])
def test_tokenizer_step(adv, attn_mask):
    torch.manual_seed(0)
    mae = MAETokenizer(**(MAE_ARGS | dict(adv_weight=adv, normalize_losses=True, r1_gamma=1.0, r1_every=1, attn_mask=attn_mask,
                                          latent_noise=0.0 if adv else 0.5)))
    isolated = {mae.encoder.blocks[0].space_attn.num_isolated, mae.decoder.blocks[0].space_attn.num_isolated}
    assert isolated == ({4 + 4, 16} if attn_mask else {0}), "encoder isolates slots + registers, decoder the patches"
    frames, _ = batch()
    loss, metrics, (real, fake) = mae.loss_gen(frames, step=10_000)
    loss.backward()
    assert torch.isfinite(loss) and ("adv_g" in metrics) == bool(adv)
    if adv:
        d_loss, _ = mae.loss_disc(real, fake, step=0)
        d_loss.backward()
        assert "r1" in _ and torch.isfinite(d_loss)
    assert fake.shape == frames.shape


def test_latent_noise_excludes_gan():
    with pytest.raises(AssertionError, match="--adv 0"):
        MAETokenizer(**(MAE_ARGS | dict(latent_noise=0.3, adv_weight=0.1)))


def test_noise_weight_power():
    """A steep (1 - tau) ** power leaves noisy clips almost no MSE weight; same seed, so the same noise either way."""
    frames, _ = batch()
    mse = {}
    for power in (0.0, 50.0):
        torch.manual_seed(0)
        mae = MAETokenizer(**(MAE_ARGS | dict(latent_noise=0.99, latent_noise_clean=0.0, latent_noise_weight_power=power)))
        mse[power] = float(mae.loss_gen(frames, 0)[1]["mse"])
    assert mse[50.0] < 0.2 * mse[0.0]


def test_rms_latent():
    mae = MAETokenizer(**(MAE_ARGS | dict(latent_norm="rms"))).eval()
    with torch.no_grad():
        mae.encoder.bottleneck.weight.mul_(100)  # outliers for the clamp to catch
        z = mae.encode(batch()[0])
    rms = z.pow(2).mean(-1).sqrt()
    assert z.abs().max() < 3 and ((rms > 0.8) & (rms <= 1)).all()


def test_encode_per_frame_matches_single_frames():
    torch.manual_seed(0)
    mae = MAETokenizer(**MAE_ARGS).eval()
    frames, _ = batch()
    z = mae.encode_per_frame(frames)
    looped = torch.cat([mae.encode(frames[:, i : i + 1]) for i in range(T)], dim=1)
    torch.testing.assert_close(z, looped)
    assert mae.decode_per_frame(z).shape == frames.shape


def test_coarser_encoder_patches():
    mae = MAETokenizer(**MAE_ARGS | dict(enc_patch_size=16))
    assert (mae.encoder.num_patches, mae.decoder.num_patches) == (4, 16)
    frames, _ = batch()
    loss, _, _ = mae.loss_gen(frames, 0)
    loss.backward()
    assert mae.decode(mae.encode(frames)).shape == frames.shape


@pytest.mark.parametrize("layout", ["set", "seq"])
def test_slot_order(layout):
    """A set decodes the same under any slot permutation, a sequence does not."""
    torch.manual_seed(0)
    mae = MAETokenizer(**(MAE_ARGS | dict(latent_layout=layout))).eval()
    for p in mae.decoder.parameters():  # zero-initialised outputs would hide the difference
        torch.nn.init.normal_(p, std=0.2)
    z = torch.randn(1, 1, 4, 8)
    with torch.no_grad():
        same = torch.allclose(mae.decode(z), mae.decode(z[:, :, [2, 0, 3, 1]]), atol=1e-5)
    assert same == (layout == "set")


@pytest.mark.parametrize("ffn", [True, False])
def test_feature_target(ffn):
    from limbo.losses import FeatureHead, FeatureTarget, cosine_loss

    torch.manual_seed(0)
    target = FeatureTarget("vit_tiny_patch16_224", pretrained=False)
    head = FeatureHead(latent_dim=8, dim=32, heads=2, num_slots=4, ordered=True, grid=target.grid, out_dim=target.embed_dim,
                       ffn=ffn)
    frames, _ = batch()
    feats = target(frames)
    assert target.grid == (14, 14) and feats.shape == (2, T, 196, target.embed_dim) and len(head.blocks) == 1
    loss = cosine_loss(head(torch.randn(2, T, 4, 8)), feats)
    loss.backward()
    assert torch.isfinite(loss) and head.queries.grad is not None and head.blocks[0].ffn == ffn


def test_mae_reload_is_exact(mae_ckpt):
    frames, _ = batch()
    original = MAETokenizer(**checkpoint.load(mae_ckpt)["model_args"]).freeze()  # requires_grad picks a different CPU attention kernel
    checkpoint.load_weights(original, checkpoint.load(mae_ckpt))
    reloaded = build_tokenizer("mae", mae_ckpt)
    with torch.no_grad():
        assert torch.equal(original.encode(frames), reloaded.encode(frames))


@pytest.mark.parametrize("name", ["pixel", "mae"])
def test_world_model_step(name, mae_ckpt):
    torch.manual_seed(0)
    wm = tiny_wm(build_tokenizer(name, mae_ckpt))
    frames, actions = batch()
    for t_dist, t_shift in (("uniform", 1.0), ("logit_normal", 1.0), ("uniform", 2.0)):
        loss, _, _ = wm.loss(frames, actions, t_dist=t_dist, t_shift=t_shift)
        loss.backward()
        assert torch.isfinite(loss)
    assert all(p.grad is None for p in wm.tokenizer.parameters())


def test_latent_stats_and_input_norm():
    """Latent stats z-score the grid latent and decode inverts them; the input norm holds every token at RMS 1."""
    torch.manual_seed(0)
    wm = tiny_wm(PixelTokenizer(), latent_mean=[0.5, 0.4, 0.3], latent_std=[0.2, 0.3, 0.25], input_norm=True)
    frames, actions = batch()
    z = wm.encode(frames)
    assert torch.allclose(z[:, :, 0], (frames[:, :, 0] * 2 - 1 - 0.5) / 0.2, atol=1e-5)
    assert torch.allclose(wm.decode(z), frames, atol=1e-5)
    for t in (0.0, 0.5, 1.0):
        rms = wm.patch_embed((1 - t) * torch.randn_like(z) + t * z).pow(2).mean(-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)
    loss, _, _ = wm.loss(frames, actions)
    loss.backward()
    assert torch.isfinite(loss)


# two robots in one batch: the first sample has only franka's columns, the second only so100's (NaN elsewhere)
ROBOT_ACTIONS = {"franka/dx": [-10, 10], "franka/grip": [0, 1], "so100/d_pitch": [-10, 10]}
ROBOT_STATE = {"franka/qpos.0": [0.1, 0.5, 0.0], "franka/ft.2": [7.0, 3.0, 5.0], "so100/qpos.0": [-0.2, 0.4, 0.0]}


def robot_batch():
    frames, nan = torch.rand(2, T, 3, H, W), float("nan")
    actions = torch.tensor([[3.0, 1.0, nan], [nan, nan, -4.0]])[:, None].expand(2, T, 3).clone()
    state = torch.tensor([[0.3, 12.0, nan], [nan, nan, 0.1]])[:, None].expand(2, T, 3) + 0.01 * torch.randn(2, T, 3)
    return frames, actions, state


def test_continuous_actions():
    """A continuous column steers the prediction through its value; a missing one (NaN) adds nothing."""
    torch.manual_seed(0)
    ranges = {"franka/d_joint1": {"mean": 0.0, "std": 2.0}, "franka/grip": [0, 1], "so100/d_pitch": {"mean": 0.5, "std": 1.0}}
    wm = tiny_wm(PixelTokenizer(), action_ranges=ranges)
    frames, actions, _ = robot_batch()
    loss, _, _ = wm.loss(frames, actions)
    loss.backward()
    assert torch.isfinite(loss) and wm.action_embed.cont_in.grad is not None
    a, b = actions.clone(), actions.clone()
    b[0, :, 0] += 1.5
    assert not torch.allclose(wm.action_embed(a)[0], wm.action_embed(b)[0])
    a[1, :, 0] = b[1, :, 0] = float("nan")
    torch.testing.assert_close(wm.action_embed(a)[1], wm.action_embed(b)[1])


def test_action_free():
    """An all-NaN action is unknown: the mask token, as at frame 0; a partly known one is embedded."""
    torch.manual_seed(0)
    wm = tiny_wm(PixelTokenizer())
    frames, actions = batch()
    actions[0] = float("nan")
    actions[1, 2:, :2] = float("nan")
    tokens = wm.action_embed(actions)
    mask = wm.action_embed.mask[0, 0]
    assert (tokens[0] == mask).all() and (tokens[1, 0] == mask).all() and not (tokens[1, 1:] == mask).any()
    loss, _, _ = wm.loss(frames, actions)
    loss.backward()
    assert torch.isfinite(loss) and wm.action_embed.mask.grad is not None


def test_robot_actions_and_state():
    """Named robot columns train, absent columns (NaN) change nothing, and the symlog normalisation inverts."""
    torch.manual_seed(0)
    wm = tiny_wm(PixelTokenizer(), action_ranges=ROBOT_ACTIONS, state_columns=ROBOT_STATE)
    frames, actions, state = robot_batch()
    loss, _, stats = wm.loss(frames, actions, state)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(stats["state"]) and wm.state_in.grad is not None
    assert wm.action_space.classes(actions)["so100/d_pitch"][0, 0] == -100
    embed = wm.action_embed
    only_pitch = embed.norm(embed.fuse(embed.embeds["so100/d_pitch"](torch.tensor([[6]]))))[:, :, None]
    torch.testing.assert_close(embed.embed(actions[1:, :1]), only_pitch)
    s, valid = wm.normalize_state(state), ~state.isnan()
    t = torch.rand(2, T)
    noisy = torch.where(valid, s, torch.randn_like(s)).nan_to_num()
    assert torch.equal(wm.state_token(noisy, valid, t), wm.state_token(torch.where(valid, noisy, 0.0), valid, t))
    torch.testing.assert_close(wm.denormalize_state(s)[valid], state[valid])


def test_stream_levels():
    """Each state mode alone takes its streams from the right source, and the loss stays finite under a mix."""
    torch.manual_seed(0)
    pattern, own, wrist = torch.rand(8, T) * 0.8, torch.rand(8, T) * 0.8, torch.rand(8, T) * 0.8
    t, ts = stream_levels(pattern, own, {"tied": 1.0})
    assert t.shape == (8, T, 1) and torch.equal(t[..., 0], pattern) and torch.equal(ts, pattern)
    t, ts = stream_levels(pattern, own, {"given": 1.0})
    assert torch.equal(t[..., 0], pattern) and (ts >= 0.9).all()
    t, ts = stream_levels(pattern, own, {"estimate": 1.0})
    assert (t >= 0.9).all() and torch.equal(ts, own)
    t, ts = stream_levels(pattern, own, {}, clean_min=1.0)
    assert torch.equal(t[..., 0], pattern) and torch.equal(ts, own)
    t, _ = stream_levels(pattern, own, {}, wrist=wrist)
    assert torch.equal(t, torch.stack([pattern, wrist], -1))
    t, _ = stream_levels(pattern, own, {}, wrist=wrist, view_schedule={"tied": 1.0})
    assert torch.equal(t, torch.stack([pattern, pattern], -1))
    t, _ = stream_levels(pattern, own, {}, wrist=wrist, view_schedule={"cross": 1.0})
    clean = t >= 0.9
    assert (clean.all(1).sum(-1) == 1).all() and torch.equal(t[~clean], pattern[:, :, None].expand_as(t)[~clean])
    wm = tiny_wm(PixelTokenizer(), action_ranges=ROBOT_ACTIONS, state_columns=ROBOT_STATE)
    loss, _, stats = wm.loss(*robot_batch(), state_schedule={"tied": 0.3, "given": 0.2, "estimate": 0.2}, noise_blocks=1.0)
    assert torch.isfinite(loss) and torch.isfinite(stats["state"])


def test_state_modes_without_state():
    """A model without a state samples its frames' levels exactly as one with a state, so the two compare."""
    with_state = tiny_wm(PixelTokenizer(), action_ranges=ROBOT_ACTIONS, state_columns=ROBOT_STATE)
    without = tiny_wm(PixelTokenizer(), action_ranges=ROBOT_ACTIONS)
    frames, actions, state = robot_batch()
    args = dict(state_schedule={"estimate": 0.5, "given": 0.2}, noise_blocks=0.5, clean_prefix=0.5)
    torch.manual_seed(0)
    a = with_state.loss(frames, actions, state, **args)[2]["t"]
    torch.manual_seed(0)
    b = without.loss(frames, actions, **args)[2]["t"]
    assert torch.equal(a, b)


def test_two_views():
    """Side-by-side views encode apart and train at their own levels; a rollout keeps the layout."""
    torch.manual_seed(0)
    wm = tiny_wm(PixelTokenizer(), action_ranges=ROBOT_ACTIONS, state_columns=ROBOT_STATE, views=2)
    frames, actions, state = robot_batch()
    frames = torch.cat([frames, torch.rand_like(frames)], -1)
    torch.testing.assert_close(wm.decode(wm.encode(frames)), frames)
    loss, _, stats = wm.loss(frames, actions, state, view_schedule={"tied": 0.3, "cross": 0.3}, clean_prefix=0.5)
    loss.backward()
    assert torch.isfinite(loss) and stats["t"].shape == stats["frame_loss"].shape == (2, T, 2)
    assert wm.view_embed.grad is not None
    assert rollout(wm, frames[:, :2], actions, nfe=2, state=state[:, :2]).shape == frames.shape


def test_rollout_without_context():
    torch.manual_seed(0)
    wm = tiny_wm(PixelTokenizer(), action_ranges=ROBOT_ACTIONS, state_columns=ROBOT_STATE, views=2).eval()
    frames, actions, _ = robot_batch()
    frames = torch.cat([frames, frames], -1)
    assert rollout(wm, frames[:, :0], actions[:, :3], nfe=2).shape == frames[:, :3].shape


def test_robot_rollout_and_reload(tmp_path):
    torch.manual_seed(0)
    args = dict(tokenizer="pixel", dim=32, depth=3, heads=2, height=H, width=W, max_length=16, patch_size=4,
                action_ranges=ROBOT_ACTIONS, state_columns=ROBOT_STATE)
    wm = build_world_model(args).eval()
    frames, actions, state = robot_batch()
    assert rollout(wm, frames[:, :2], actions, nfe=2, state=state[:, :2]).shape == frames.shape
    engine = Engine(wm)
    engine.prime(wm.encode(frames[:, :2]), wm.action_embed(actions)[:, :2], state[:, :2])
    engine.step(wm.action_embed.embed(actions[:, 2:3]), nfe=2)
    assert engine.state.shape == (2, 1, 3) and torch.equal(engine.state.isnan(), state[:, :1].isnan())
    ckpt = checkpoint.load(checkpoint.save(str(tmp_path), 1, wm, model_args=args, config={}))
    reloaded = build_world_model(ckpt["model_args"]).eval()
    checkpoint.load_weights(reloaded, ckpt)
    x, t, a = wm.encode(frames), torch.rand(2, T), wm.action_embed(actions)
    tokens = wm.state_input(state, t)[0]
    with torch.no_grad():
        out, ref = wm(x, action_tokens=a, t=t, state_tokens=tokens), reloaded(x, action_tokens=a, t=t, state_tokens=tokens)
    assert torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1])


def test_robot_columns():
    from limbo.dataloader import robot_columns

    n = 5
    meta = {"robot": "so100", "action_columns": ["d_rotation", "grip"], "joints": ["a", "b", "c"], "surface_z": 0.75}
    state = {"qpos": torch.rand(n, 7).numpy(), "gripper": torch.rand(n).numpy(), "tcp": torch.rand(n, 3).numpy() + 1,
             "tcp_yaw": torch.rand(n).numpy(), "ft": torch.rand(n, 6).numpy()}
    actions, cols = robot_columns(meta, torch.rand(n, 2).numpy(), state)
    assert list(actions) == ["so100/d_rotation", "so100/grip"]
    assert [c for c in cols if c.startswith("so100/qpos")] == ["so100/qpos.0", "so100/qpos.1", "so100/qpos.2"], "padding dropped"
    assert len(cols) == 3 + 1 + 3 + 2 + 3 and (cols["so100/tcp.2"] == state["tcp"][:, 2] - 0.75).all()


def test_signal_level_shift():
    """SD3's shift: 1 is the identity, 2 puts P(t < 0.1) at 2 * 0.1 / (1 + 0.1) = 0.18 instead of 0.1."""
    torch.manual_seed(0)
    plain = signal_levels(4, 4, "cpu")
    torch.manual_seed(0)
    assert torch.equal(signal_levels(4, 4, "cpu", shift=1.0), plain)
    t = signal_levels(200, 200, "cpu", shift=2.0)
    assert t.min() >= 0 and t.max() <= 1 and abs(float((t < 0.1).float().mean()) - 2 * 0.1 / 1.1) < 0.01


def test_noise_blocks():
    """Off by default; at prob 1 every clip gets a run of near-blank frames, at most 3 x 5 of them."""
    torch.manual_seed(0)
    plain = signal_levels(64, 16, "cpu")
    torch.manual_seed(0)
    assert torch.equal(signal_levels(64, 16, "cpu", blocks=0.0), plain)
    t = noise_blocks(torch.ones(64, 16), prob=1.0, level=0.2)
    low = t < 0.2
    assert low.any(1).all() and low.sum(1).max() <= 15
    assert torch.equal(noise_blocks(torch.ones(64, 16), prob=0.0), torch.ones(64, 16))


def test_uniform_clips():
    """At share 1 every clip has one signal level for all frames; at 0 nothing changes."""
    torch.manual_seed(0)
    plain = signal_levels(64, 16, "cpu")
    torch.manual_seed(0)
    assert torch.equal(signal_levels(64, 16, "cpu", uniform=0.0), plain)
    t = signal_levels(64, 16, "cpu", shift=2.0, blocks=1.0, uniform=1.0)
    assert (t == t[:, :1]).all() and t[:, 0].std() > 0.1


def test_clean_prefix():
    """At share 1 every clip starts with 1 to length // 2 frames clean in every stream, overriding blocks."""
    torch.manual_seed(0)
    pattern = signal_levels(256, 16, "cpu", shift=1.5, blocks=1.0)
    t, ts = stream_levels(pattern, torch.zeros_like(pattern), {}, clean_min=1.0, clean_prefix=1.0)
    t = t[..., 0]
    clean = (t == 1.0).int().cumprod(1).sum(1)  # length of the clean run at the start
    assert clean.min() >= 1 and clean.max() <= 8 and torch.equal(ts == 1.0, t == 1.0)


def test_slot_group(mae_ckpt):
    """Merging slots into wider tokens is a pure reshape: the same frames decode back, and a step trains."""
    torch.manual_seed(0)
    tokenizer = build_tokenizer("mae", mae_ckpt)
    flat, grouped = tiny_wm(tokenizer), tiny_wm(tokenizer, slot_group=2)
    frames, actions = batch()
    z = grouped.encode(frames)
    assert z.shape[2:] == (2 * tokenizer.latent_channels, tokenizer.latent_tokens // 2, 1)
    assert torch.equal(grouped.decode(z), flat.decode(flat.encode(frames)))
    loss, _, _ = grouped.loss(frames, actions)
    loss.backward()
    assert torch.isfinite(loss)


def test_agent_step():
    torch.manual_seed(0)
    wm = tiny_wm(PixelTokenizer(), num_agent_tokens=2)
    frames, actions = batch()
    tokens = wm.agent.tokens(torch.zeros(2, dtype=torch.long), T)
    wm_loss, agent, _ = wm.loss(frames, actions, agent_tokens=tokens)
    loss = wm_loss + wm.agent.policy_loss(agent, actions) + wm.agent.reward_loss(agent, torch.rand(2, T))
    loss.backward()
    assert torch.isfinite(loss) and wm.agent.token_embed.grad is not None


def test_agent_tokens_cannot_change_predictions():
    torch.manual_seed(0)
    plain = tiny_wm(PixelTokenizer())
    with_agent = tiny_wm(PixelTokenizer(), num_agent_tokens=2)
    with_agent.load_state_dict(plain.state_dict(), strict=False)
    frames, actions = batch()
    x, t = plain.encode(frames), torch.rand(2, T)
    a = plain.action_embed(actions)
    with torch.no_grad():
        ref, _, _, _ = plain(x, action_tokens=a, t=t)
        out, _, _, _ = with_agent(x, action_tokens=a, t=t, agent_tokens=torch.randn(2, T, 2, 32))
    assert torch.equal(ref, out)


@pytest.mark.parametrize("kv_heads", [None, 1])
def test_kv_cache_matches_full_forward(kv_heads):
    """Feeding frames one at a time through the cache gives what one causal pass over all of them gives, with GQA too."""
    torch.manual_seed(0)
    wm = tiny_wm(PixelTokenizer(), kv_heads=kv_heads).eval()
    frames, actions = batch(b=1)
    x, t, a = wm.encode(frames), torch.rand(1, T), wm.action_embed(actions)
    with torch.no_grad():
        full, _, _, _ = wm(x, action_tokens=a, t=t)
        cache, steps = None, []
        for i in range(T):
            pred, _, _, cache = wm(x[:, i : i + 1], action_tokens=a[:, i : i + 1], t=t[:, i : i + 1], kv_cache=cache)
            steps.append(pred)
    torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-5, rtol=1e-5)


def test_rollout_and_engine(mae_ckpt):
    torch.manual_seed(0)
    wm = tiny_wm(build_tokenizer("mae", mae_ckpt), num_agent_tokens=1).eval()
    frames, actions = batch(b=1)
    assert rollout(wm, frames[:, :2], actions, nfe=2).shape == frames.shape
    engine = Engine(wm)
    engine.prime(wm.encode(frames[:, :2]), wm.action_embed(actions)[:, :2])
    assert engine.step(wm.action_embed.embed(actions[:, 2:3]), nfe=2).shape[1] == 1


def test_world_model_checkpoint_roundtrip(tmp_path, mae_ckpt):
    torch.manual_seed(0)
    args = dict(tokenizer="mae", tokenizer_ckpt=mae_ckpt, dim=32, depth=3, heads=2, height=H, width=W)
    wm = build_world_model(args).eval()
    path = checkpoint.save(str(tmp_path / "wm"), 7, wm, model_args=args, config={"lr": 1e-3})
    ckpt = checkpoint.load(tmp_path / "wm")  # a run dir resolves to its latest checkpoint
    assert ckpt["step"] == 7 and not any(k.startswith("tokenizer.") for k in ckpt["model"])
    reloaded = build_world_model(ckpt["model_args"]).eval()
    checkpoint.load_weights(reloaded, ckpt)
    frames, actions = batch()
    x, t, a = wm.encode(frames), torch.rand(2, T), wm.action_embed(actions)
    with torch.no_grad():
        assert torch.equal(wm(x, action_tokens=a, t=t)[0], reloaded(x, action_tokens=a, t=t)[0])


def test_idm_step():
    torch.manual_seed(0)
    idm = IDM(dim=32, depth=2, heads=2, height=H, width=W, max_length=8)
    frames, actions = batch()
    b = frames.shape[0]
    state = state_targets({
        "state_pos": torch.randn(b, T, 3), "state_look": torch.randn(b, T, 2) * 10,
        "state_on_ground": torch.rand(b, T) > 0.5, "state_in_water": torch.rand(b, T) > 0.5,
        "state_blocked": torch.rand(b, T) > 0.5, "state_target_block": torch.randint(-1, 5, (b, T, 5)),
        "state_selected": torch.randint(0, 9, (b, T)),
    })
    assert set(state) == set(STATE_HEADS)
    loss, metrics = idm.loss(frames, actions, state)
    loss.backward()
    assert torch.isfinite(loss) and "state_loss" in metrics
    assert all(p.grad is not None for p in idm.parameters())
    assert idm.log_prob(frames, actions).shape == (b, T - 1, len(ACTION_COLUMNS))


def test_idm_sees_future_frames():
    torch.manual_seed(0)
    idm = IDM(dim=32, depth=2, heads=2, height=H, width=W, max_length=8).eval()
    for p in idm.parameters():  # zero-initialised output projections would hide the attention
        torch.nn.init.normal_(p, std=0.1)
    frames, _ = batch(b=1)
    later = frames.clone()
    later[:, -1] = torch.rand_like(later[:, -1])
    with torch.no_grad():
        first, changed = idm(frames)[0]["key_w"][:, 0], idm(later)[0]["key_w"][:, 0]
    assert not torch.allclose(first, changed), "the first transition's prediction depends on the last frame"


def test_idm_score_uses_the_middle_of_windows():
    torch.manual_seed(0)
    idm = IDM(dim=32, depth=2, heads=2, height=H, width=W, max_length=8).eval()
    for p in idm.parameters():
        torch.nn.init.normal_(p, std=0.1)
    frames, actions = torch.rand(1, 18, 3, H, W), torch.rand(1, 18, len(ACTION_COLUMNS))
    out = idm.score(frames, actions)
    assert out.shape == (1, 17, len(ACTION_COLUMNS))
    assert torch.allclose(out[:, 6:10], idm.log_prob(frames[:, 4:12], actions[:, 4:12])[:, 2:6])
    assert torch.allclose(out[:, :2], idm.log_prob(frames[:, :8], actions[:, :8])[:, :2]), "the clip's start"
    assert torch.allclose(out[:, -1], idm.log_prob(frames[:, -8:], actions[:, -8:])[:, -1]), "the clip's end"


def test_kid_is_unbiased():
    """Two samples of one distribution score about 0 at any size; a shifted one scores clearly above."""
    from limbo.metrics import kid

    torch.manual_seed(0)
    x, y = torch.randn(400, 16), torch.randn(300, 16)
    assert abs(kid(x, y)) < 0.05
    assert kid(x, y + 1) > 0.5


def test_encode_windowed(mae_ckpt):
    """Each latent equals a causal pass over its own window; early frames see the clip start."""
    mae = build_tokenizer("mae", mae_ckpt)
    frames = torch.rand(2, 6, 3, H, W)
    z = mae.encode_windowed(frames, 3)
    assert torch.allclose(z[:, :2], mae.encode(frames[:, :2]), atol=1e-5)
    for t in range(2, 6):
        assert torch.allclose(z[:, t], mae.encode(frames[:, t - 2 : t + 1])[:, -1], atol=1e-5)
    assert torch.allclose(mae.encode_windowed(frames, 1), mae.encode_per_frame(frames), atol=1e-5)
    assert torch.allclose(mae.encode_windowed(frames, 6), mae.encode(frames), atol=1e-5)


def test_world_model_encode_window(mae_ckpt):
    """Windowed encoding feeds training and rollouts; the latents are the tokenizer's windowed ones."""
    mae = build_tokenizer("mae", mae_ckpt)
    wm = tiny_wm(mae, encode_window=2)
    frames, actions = batch()
    assert torch.equal(wm.encode(frames), mae.encode_windowed(frames, 2).transpose(2, 3)[..., None])
    loss, _, _ = wm.loss(frames, actions)
    loss.backward()
    assert rollout(wm, frames[:, :2], actions, nfe=2).shape == frames.shape


def test_repa(mae_ckpt):
    """The REPA head trains on the hidden state; without a target the model is unchanged."""
    from limbo.losses import spatial_norm

    torch.manual_seed(0)
    wm = tiny_wm(build_tokenizer("mae", mae_ckpt), repa_layer=2, repa_grid=(2, 2), repa_dim=8)
    frames, actions = batch()
    target = spatial_norm(torch.randn(2, T, 4, 8))
    loss, _, stats = wm.loss(frames, actions, repa_target=target)
    loss.backward()
    assert torch.isfinite(stats["repa"]) and wm.repa_head.z_in.weight.grad is not None
    _, _, stats = wm.loss(frames, actions)
    assert "repa" not in stats


def test_repa_grid(tmp_path):
    """iREPA's convolution reads each view of a grid latent, and a run without REPA starts from its checkpoint."""
    from limbo.losses import spatial_norm

    torch.manual_seed(0)
    args = dict(tokenizer="pixel", dim=32, depth=3, heads=2, height=H, width=W, max_length=16, patch_size=4,
                views=2, repa_layer=2, repa_grid=(3, 3), repa_dim=8)
    wm = build_world_model(args)
    frames, actions = batch()
    frames = torch.cat([frames, torch.rand_like(frames)], -1)
    loss, _, stats = wm.loss(frames, actions, repa_target=spatial_norm(torch.randn(2, T, 2 * 9, 8)))
    loss.backward()
    assert torch.isfinite(stats["repa"]) and wm.repa_head.conv.weight.grad is not None
    ckpt = checkpoint.load(checkpoint.save(str(tmp_path), 1, wm, model_args=args, config={}))
    plain = {k: v for k, v in args.items() if not k.startswith("repa")}
    checkpoint.load_weights(build_world_model(plain), ckpt)


def test_reg(mae_ckpt, monkeypatch):
    """REG's class token rides in extra slots: encoded, denoised, rolled out, and dropped by decode."""
    import timm

    real = timm.create_model
    monkeypatch.setattr(timm, "create_model", lambda name, **kw: real("vit_tiny_patch16_224", **(kw | dict(pretrained=False))))
    torch.manual_seed(0)
    mae = build_tokenizer("mae", mae_ckpt)
    wm = tiny_wm(mae, reg_model="tiny")
    frames, actions = batch()
    z = wm.encode(frames)
    assert z.shape[3] == mae.latent_tokens + 192 // mae.latent_channels
    assert torch.equal(wm.decode(z), tiny_wm(mae).decode(tiny_wm(mae).encode(frames)))
    loss, _, stats = wm.loss(frames, actions)
    loss.backward()
    assert torch.isfinite(stats["reg"]) and wm.reg_in.weight.grad is not None
    assert rollout(wm, frames[:, :2], actions, nfe=2).shape == frames.shape


def test_head_world_model(mae_ckpt):
    """The head model trains, predicts each frame from the ones before, and reloads from its model_args."""
    from limbo.head_world_model import HeadWorldModel

    torch.manual_seed(0)
    wm = build_world_model(dict(tokenizer="mae", tokenizer_ckpt=mae_ckpt, dim=32, depth=3, heads=2, height=H, width=W,
                                max_length=16, head_depth=2))
    assert isinstance(wm, HeadWorldModel)
    frames, actions = batch()
    loss, _, stats = wm.loss(frames, actions, head_samples=3)
    loss.backward()
    assert torch.isfinite(loss) and stats["t"].shape == (6, T - 1)
    assert wm.head_blocks[0].gate.weight.grad is not None and wm.blocks[0].gate.weight.grad is not None
    pred, target = wm.eval().one_pass(wm.encode(frames), actions, torch.rand(2, T))
    assert pred.shape == target.shape and target.shape[1] == T - 1
    assert rollout(wm, frames[:, :2], actions, nfe=2).shape == frames.shape


def test_head_engine_matches_full_context(mae_ckpt):
    """Frame by frame, the engine conditions frame k + 1 on frames up to k and action k + 1, as training does."""
    from limbo.engine import make_engine

    torch.manual_seed(0)
    wm = build_world_model(dict(tokenizer="mae", tokenizer_ckpt=mae_ckpt, dim=32, depth=3, heads=2, height=H, width=W,
                                max_length=16, head_depth=2)).eval()
    frames, actions = batch(b=1)
    latents = wm.encode(frames)
    with torch.no_grad():
        full, _ = wm.context(latents[:, :3], wm.action_embed.embed(actions[:, 1:4]), torch.ones(1, 3))
        engine = make_engine(wm)
        engine.prime(latents[:, :3], wm.action_embed(actions)[:, :3])
        step = engine._context(engine.pending, wm.action_embed.embed(actions[:, 3:4]))
    torch.testing.assert_close(step[:, 0], full[:, 2], atol=1e-5, rtol=1e-5)


def test_head_player_single_frame_context(mae_ckpt):
    from scripts.play import Player

    torch.manual_seed(0)
    wm = build_world_model(dict(tokenizer="mae", tokenizer_ckpt=mae_ckpt, dim=32, depth=3, heads=2, height=H, width=W,
                                max_length=16, head_depth=2)).eval()
    player = Player(wm, "cpu", nfe=2)
    frames, _ = batch(b=1)
    assert player.prime(frames[:, :1])["index"] == 0
    out = player.step({"key_w": 1})
    assert "error" not in out and out["generated"] == 1


def test_shard_paths_rejects_missing():
    from limbo.dataloader import Clips, shard_paths

    assert shard_paths("/nonexistent/does_not_exist.tar") == []
    with pytest.raises(AssertionError, match="no shards"):
        Clips("/nonexistent/does_not_exist.tar", seq_len=4, batch_size=2)
