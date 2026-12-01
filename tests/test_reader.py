"""The reader: group store and write policies, the even read, and the deferral rule on the tiny stock model."""

import pytest
import torch

from eqmem.reader import EQReader, GroupStore, ReaderConfig, fill_store, select_groups
from eqmem.stream import ClipTokens, compose


def _group(i, H=2, W=3, D=8):
    return torch.full((H * W, D), float(i))


def test_uniform_thinning_keeps_a_time_grid_within_budget():
    store = GroupStore(2, 3, budget_groups=8, policy="uni")
    for i in range(50):
        store.write(_group(i), 2.0 * i, 2.0 * i + 1)
        assert len(store) <= 8
    assert store.stride == 8 and store.index == [0, 8, 16, 24, 32, 40, 48]          # every 8th group of the 50 seen
    assert store.seen == 50 and store.evicted == 50 - len(store)
    clip = store.clip()
    assert clip.T == 7 and clip.times.tolist() == [0.0, 16.0, 32.0, 48.0, 64.0, 80.0, 96.0]
    assert torch.equal(clip.group_tokens(2), _group(16))                              # tokens stay with their group
    assert store.before(64.0) == [0, 1, 2, 3] and store.before(65.5) == [0, 1, 2, 3, 4]


def test_store_holds_between_half_and_all_of_its_budget():
    for budget in (4, 8, 16):
        store = GroupStore(2, 3, budget_groups=budget, policy="uni")
        for i in range(200):
            store.write(_group(i), float(i))
            if i + 1 >= budget:
                assert budget / 2 <= len(store) <= budget, (budget, i, len(store))
        gaps = {b - a for a, b in zip(store.index, store.index[1:])}
        assert gaps == {store.stride}                                                 # an even cover of the past


def test_unbounded_and_fifo_stores():
    full = GroupStore(2, 3)
    fifo = GroupStore(2, 3, budget_groups=5, policy="fifo")
    for i in range(12):
        full.write(_group(i), i); fifo.write(_group(i), i)
    assert len(full) == 12 and full.evicted == 0
    assert fifo.index == [7, 8, 9, 10, 11]
    with pytest.raises(ValueError):
        full.write(torch.zeros(5, 8), 0.0)                                            # wrong group size


def test_fill_store_writes_only_what_left_the_window():
    clip = ClipTokens(feats=torch.arange(6 * 6 * 8, dtype=torch.float32).view(36, 8), T=6, H=2, W=3,
                      times=torch.tensor([0., 2., 4., 6., 8., 10.], dtype=torch.float64),
                      last_times=torch.tensor([1., 3., 5., 7., 9., 11.], dtype=torch.float64))
    store = fill_store(GroupStore(2, 3), clip, t_cut=8.0)
    assert len(store) == 4 and store.t_last == [1.0, 3.0, 5.0, 7.0]
    assert torch.equal(store.clip().feats, clip.feats[:24])


def test_select_groups_spreads_the_read_evenly():
    cand = list(range(10, 30))
    assert select_groups(cand, 4) == [10, 16, 23, 29]
    assert select_groups(cand, 100) == cand                                           # a read larger than the store: everything
    assert select_groups([], 4) == [] and select_groups(cand, 0) == []


def test_config_roundtrip(tmp_path):
    import json
    p = tmp_path / "cfg.json"
    json.dump({"_comment": "x", "memory_groups": 8, "window_res": "x", "lam": 0.31, "alpha": 0.05}, open(p, "w"))
    cfg = ReaderConfig.from_json(str(p))
    assert cfg.memory_groups == 8 and cfg.window_res == "x" and cfg.lam == pytest.approx(0.31) and cfg.to_dict()["alpha"] == 0.05
    json.dump({"nonsense": 1}, open(p, "w"))
    with pytest.raises(KeyError):
        ReaderConfig.from_json(str(p))


def test_reader_answers_with_the_expert_the_rule_selects():
    from tests.tiny_model import VE, VS, build_model, synthetic_inputs
    from tests.test_stream import _clip
    from eqmem.hf import Runner
    model, h = build_model()
    lo, _ = synthetic_inputs(T=8, Hp=4, Wp=8, seed=1)                                 # the stream at low resolution
    hi, _ = synthetic_inputs(T=4, Hp=8, Wp=12, seed=2)                                # the last 8 frames at high resolution
    U, R = _clip(h, lo, "stream"), _clip(h, hi, "recent")
    R.times = R.times + 8.0; R.last_times = R.last_times + 8.0                        # the recent clip covers seconds 8..15 of the stream
    prefix, tail = torch.tensor([1, VS]), torch.tensor([VE, 7, 8, 9])
    runner = Runner(model, None, h)
    cfg = ReaderConfig(window_frames=4, memory_groups=3, lam=float("inf"), max_new_tokens=4)
    reader = EQReader(runner, cfg)
    assert reader.window_groups(R) == [2, 3] and reader.window_start(R) == 12.0
    store = fill_store(GroupStore(U.H, U.W), U, t_cut=reader.window_start(R))
    assert len(store) == 6                                                            # groups ending before second 12

    ref_w = runner.generate_state(runner.state_from_context(compose(h, prefix, tail, [[(R, [2, 3])]])), max_new_tokens=4)
    ref_m = runner.generate_state(runner.state_from_context(compose(h, prefix, tail, [[(U, [0, 2, 5])], [(R, [2, 3])]])), max_new_tokens=4)

    never = reader.answer(prefix, tail, R, store)
    assert not never.deferred and never.memory is None and never.tokens == ref_w.tokens and never.n_prefilled == ref_w.n_kept
    assert 0.0 <= never.score <= 1.0 and never.conf.shape == (4,)

    reader.cfg.lam = float("-inf")
    always = reader.answer(prefix, tail, R, store)
    assert always.deferred and always.info["groups"] == [0, 2, 5] and always.tokens == ref_m.tokens
    assert torch.allclose(always.first_logits, ref_m.first_logits, atol=1e-5)
    assert always.n_prefilled == ref_w.n_kept + ref_m.n_kept

    reader.cfg.lam = float("inf")
    both = reader.answer(prefix, tail, R, store, run_both=True)
    assert not both.deferred and both.tokens == ref_w.tokens and both.memory.tokens == ref_m.tokens and both.n_prefilled == ref_w.n_kept
    forced = reader.answer(prefix, tail, R, store, force="memory")
    assert forced.deferred and forced.tokens == ref_m.tokens

    # an empty store: the memory expert reads the window alone and equals the perception expert
    empty = EQReader(runner, ReaderConfig(window_frames=4, lam=float("-inf"), max_new_tokens=4)).answer(prefix, tail, R, GroupStore(U.H, U.W))
    assert empty.deferred and empty.tokens == ref_w.tokens

    # one-block layout is a different context from two blocks
    one = EQReader(runner, ReaderConfig(window_frames=4, memory_groups=3, layout="1b", lam=float("-inf"), max_new_tokens=4))
    ctx1 = one.memory_context(prefix, tail, R, store.clip(), [0, 2, 5])
    ctx2 = reader.memory_context(prefix, tail, R, store.clip(), [0, 2, 5])
    assert ctx1.info["n_blocks"] == 1 and ctx2.info["n_blocks"] == 2 and ctx1.input_ids.numel() == ctx2.input_ids.numel() - 2

    # text cues: a longer two-block context; with an empty store the context stays that of the perception expert
    cued = EQReader(runner, ReaderConfig(window_frames=4, memory_groups=3, cues=True, lam=float("-inf"), max_new_tokens=4),
                    cue_ids=(torch.tensor([11, 12, 13]), torch.tensor([14, 15])))
    ctx3 = cued.memory_context(prefix, tail, R, store.clip(), [0, 2, 5])
    assert ctx3.input_ids.numel() == ctx2.input_ids.numel() + 5 and ctx3.n_visual == ctx2.n_visual
    assert cued.memory_context(prefix, tail, R, None, []).input_ids.tolist() == reader.perception_context(prefix, tail, R).input_ids.tolist()
    with pytest.raises(ValueError):
        EQReader(runner, ReaderConfig(cues=True))
