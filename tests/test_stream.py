"""Context composition (eqmem.stream): positions follow the model's own rule, and a composed context generates exactly
what the native prefill generates."""

import torch

from eqmem.stream import ClipTokens, clip_from_batch, compose, groups_before, split_prompt_ids, uniform_groups


def _clip(h, inputs, name="u"):
    """ClipTokens of the tiny model's synthetic video (groups 2 s apart, as 1 fps sampling gives)."""
    feats = h.video_features(inputs["pixel_values_videos"], inputs["video_grid_thw"])
    t = int(inputs["video_grid_thw"][0, 0])
    meta = {"indices": list(range(0, 2 * t)), "video_fps": 1.0}          # frame k at second k
    return clip_from_batch(feats, inputs["video_grid_thw"], meta, h.spatial_merge_size, h.temporal_patch_size, name=name)


def test_single_block_equals_the_native_prefill_and_generation():
    from tests.tiny_model import VE, VS, build_model, synthetic_inputs
    from eqmem.hf import Runner, build_prefill
    model, h = build_model()
    inputs, n_tok = synthetic_inputs(T=6, Hp=8, Wp=12)
    pre = build_prefill(h, inputs)
    clip = _clip(h, inputs)
    assert clip.T == 6 and clip.H == 4 and clip.W == 6 and clip.per_group * clip.T == n_tok
    assert torch.allclose(clip.times, torch.arange(6, dtype=torch.float64) * 2)
    prefix, tail = split_prompt_ids(inputs["input_ids"], VS, VE)
    ctx = compose(h, prefix, tail, [[(clip, list(range(6)))]])
    assert torch.equal(ctx.input_ids, pre.input_ids)
    assert torch.equal(ctx.position_ids, pre.position_ids)               # the model's own get_rope_index (+ exact temporal rule)
    assert torch.allclose(ctx.embeds.float(), pre.embeds.float(), atol=1e-6)
    assert ctx.max_pos == pre.max_pos and ctx.text_start == 2 + n_tok
    runner = Runner(model, None, h)
    ref = runner.generate(inputs, max_new_tokens=5, use_memory=False)
    out = runner.generate_state(runner.state_from_context(ctx), max_new_tokens=5)
    assert out.tokens == ref.tokens and torch.allclose(out.first_logits, ref.first_logits, atol=1e-5)
    assert out.n_kept == ref.n_kept


def test_two_blocks_are_positioned_as_two_videos():
    """compose([memory], [window]) must give the positions `get_rope_index` gives two videos in one message."""
    from tests.tiny_model import VE, VIDEO_TOKEN, VS, build_model, synthetic_inputs
    model, h = build_model()
    a, n_a = synthetic_inputs(T=4, Hp=4, Wp=8, seed=1)                    # low-resolution memory: 2 x 4 tokens per group
    b, n_b = synthetic_inputs(T=2, Hp=8, Wp=12, seed=2)                   # high-resolution window: 4 x 6 tokens per group
    ca, cb = _clip(h, a, "mem"), _clip(h, b, "win")
    question = [7, 8, 9]
    ids = torch.tensor([[1, VS] + [VIDEO_TOKEN] * n_a + [VE, VS] + [VIDEO_TOKEN] * n_b + [VE] + question])
    grid = torch.cat([a["video_grid_thw"], b["video_grid_thw"]])
    native, _ = h.get_rope_index(ids, None, grid, torch.tensor([2.0, 2.0]), torch.ones_like(ids))
    ctx = compose(h, torch.tensor([1, VS]), torch.tensor([VE] + question), [[(ca, [0, 1, 2, 3])], [(cb, [0, 1])]])
    assert torch.equal(ctx.input_ids, ids[0])
    assert torch.equal(ctx.position_ids, native[:, 0])
    assert ctx.token_block.tolist() == [0] * n_a + [1] * n_b
    assert ctx.info["n_blocks"] == 2 and ctx.n_visual == n_a + n_b


def test_selected_groups_keep_their_stream_times():
    from tests.tiny_model import VE, VS, build_model, synthetic_inputs
    model, h = build_model()
    a, _ = synthetic_inputs(T=6, Hp=4, Wp=4, seed=3)
    clip = _clip(h, a)
    ctx = compose(h, torch.tensor([1, VS]), torch.tensor([VE, 7]), [[(clip, [1, 4])], []])   # an empty block is skipped
    pg = clip.per_group
    t = ctx.position_ids[0, ctx.vis]
    assert ctx.info["n_blocks"] == 1
    assert t[:pg].unique().tolist() == [2] and t[pg:].unique().tolist() == [2 + 6 * 2]     # groups 1 and 4 are 6 s apart = 12 ids
    assert ctx.token_group.tolist() == [1] * pg + [4] * pg
    assert int(ctx.position_ids[0, -1]) == ctx.max_pos == 2 + 12 + 2                          # <|vision_end|> at max + 1, then the question
    empty = compose(h, torch.tensor([1, VS]), torch.tensor([VE, 7]), [[]])
    assert empty.n_visual == 0 and empty.input_ids.tolist() == [1, VS, VE, 7] and empty.position_ids[0].tolist() == [0, 1, 2, 3]


def test_group_helpers():
    clip = ClipTokens(feats=torch.zeros(5 * 2, 3), T=5, H=1, W=2, times=torch.tensor([0., 2., 4., 6., 8.], dtype=torch.float64),
                      last_times=torch.tensor([1., 3., 5., 7., 9.], dtype=torch.float64))
    assert groups_before(clip, 5.0) == [0, 1] and groups_before(clip, 5.01) == [0, 1, 2] and groups_before(clip, 0.5) == []
    assert uniform_groups(list(range(10)), 4) == [0, 3, 6, 9] and uniform_groups([3, 5], 4) == [3, 5] and uniform_groups([1, 2], 0) == []
    sub = clip.slice_groups([4, 1])
    assert sub.T == 2 and sub.times.tolist() == [8.0, 2.0] and sub.feats.shape[0] == 4


def test_cues_name_the_two_blocks_and_keep_the_geometry():
    """with_cues inserts text before each <|vision_start|>; visual tokens keep their rows / columns, text stays sequential."""
    from eqmem.stream import with_cues
    from tests.tiny_model import VE, VS, build_model, synthetic_inputs
    model, h = build_model()
    lo, _ = synthetic_inputs(T=8, Hp=4, Wp=8, seed=1)
    hi, _ = synthetic_inputs(T=4, Hp=8, Wp=12, seed=2)
    U, R = _clip(h, lo, "U_lr"), _clip(h, hi, "R_hr")
    prefix, tail = torch.tensor([1, VS]), torch.tensor([VE, 7, 8, 9])
    c_mem, c_win = torch.tensor([11, 12, 13]), torch.tensor([14, 15])
    p2, between = with_cues(h, prefix, c_mem, c_win)
    assert p2.tolist() == [1, 11, 12, 13, VS] and between.tolist() == [VE, 14, 15, VS]
    blocks = [[(U, [0, 2])], [(R, [2, 3])]]
    plain = compose(h, prefix, tail, blocks)
    cued = compose(h, p2, tail, blocks, between_ids=between)
    assert cued.n_visual == plain.n_visual and cued.input_ids.numel() == plain.input_ids.numel() + 5
    ids = cued.input_ids.reshape(-1).tolist()
    n_mem = 2 * U.H * U.W
    assert ids[:5] == [1, 11, 12, 13, VS] and ids[5 + n_mem: 5 + n_mem + 4] == [VE, 14, 15, VS] and ids[-4:] == [VE, 7, 8, 9]
    vis_c = cued.input_ids.reshape(-1) == h.video_token_id
    vis_p = plain.input_ids.reshape(-1) == h.video_token_id
    pc, pp = cued.position_ids.reshape(3, -1), plain.position_ids.reshape(3, -1)
    # the first block is shifted by the 3 cue tokens, the second by 3 + 2; rows and columns move with the block start
    assert torch.equal(pc[:, vis_c][:, :n_mem], pp[:, vis_p][:, :n_mem] + 3)
    assert torch.equal(pc[:, vis_c][:, n_mem:], pp[:, vis_p][:, n_mem:] + 5)
    txt = pc[:, ~vis_c]
    assert torch.equal(txt[0], txt[1]) and torch.equal(txt[1], txt[2]) and bool((txt[0][1:] > txt[0][:-1]).all())
    out = model_generate(model, h, cued)
    assert len(out) > 0


def model_generate(model, h, ctx):
    from eqmem.hf import Runner
    r = Runner(model, None, h)
    return r.generate_state(r.state_from_context(ctx), max_new_tokens=3).tokens

