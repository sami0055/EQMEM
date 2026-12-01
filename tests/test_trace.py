"""Traces: the recorder's attention equals the model's own attention weights, and a traced answer is the untraced answer."""

import torch

from eqmem.hf import Runner
from eqmem.reader import EQReader, GroupStore, ReaderConfig, fill_store
from eqmem.stream import compose
from eqmem.trace import PassRecorder, Tracer, load, logits_summary, segments_of, trace_path
from tests.test_stream import _clip
from tests.tiny_model import VE, VS, build_model, synthetic_inputs


def _two_block_context(h):
    a, _ = synthetic_inputs(T=4, Hp=4, Wp=8, seed=1)
    b, _ = synthetic_inputs(T=2, Hp=8, Wp=12, seed=2)
    ca, cb = _clip(h, a, "mem"), _clip(h, b, "win")
    tail = torch.tensor([VE, 7, 8, 9, 10])
    return compose(h, torch.tensor([1, VS]), tail, [[(ca, [0, 1, 3])], [(cb, [0, 1])]]), ca, cb


def test_segments_cover_the_context():
    model, h = build_model()
    ctx, ca, cb = _two_block_context(h)
    seg, segs = segments_of(ctx)
    assert [s["kind"] for s in segs] == ["visual"] * 5 + ["prompt", "question"]
    assert [(s["block"], s["group"]) for s in segs[:5]] == [(0, 0), (0, 1), (0, 3), (1, 0), (1, 1)]
    assert sum(s["n_tokens"] for s in segs) == ctx.input_ids.numel() and int(seg.min()) == 0
    assert segs[0]["n_tokens"] == ca.H * ca.W and segs[3]["n_tokens"] == cb.H * cb.W
    assert segs[-1]["n_tokens"] == 5 and segs[-2]["n_tokens"] == ctx.input_ids.numel() - ctx.n_visual - 5


def test_recorder_matches_eager_attentions_and_hidden_states():
    model, h = build_model(attn_implementation="eager")
    ctx, _, _ = _two_block_context(h)
    L = int(ctx.input_ids.numel())
    runner = Runner(model, None, h)
    rec = PassRecorder(h, ctx, rows=3, hidden_layers=(0, 1))
    with rec:
        out_traced = runner.generate_state(runner.state_from_context(ctx), max_new_tokens=4)
    res = rec.result()
    plain = runner.generate_state(runner.state_from_context(ctx), max_new_tokens=4)
    assert out_traced.tokens == plain.tokens                                          # recording does not change the answer
    with torch.no_grad():
        ref = h.text_model(inputs_embeds=ctx.embeds.unsqueeze(0), position_ids=ctx.position_ids.unsqueeze(1),
                           attention_mask=torch.ones((1, L), dtype=torch.long), use_cache=False, output_attentions=True,
                           output_hidden_states=True, return_dict=True)
    seg, segs = segments_of(ctx)
    n_layers, n_heads = len(ref.attentions), ref.attentions[0].shape[1]
    assert res["attn_seg_last"].shape == (n_layers, n_heads, len(segs)) and res["n_rows"] == 3
    assert torch.allclose(res["attn_seg_last"].float().sum(-1), torch.ones(n_layers, n_heads), atol=2e-3)
    for li, att in enumerate(ref.attentions):                                          # att: [1, heads, L, L]
        last = torch.zeros(n_heads, len(segs)); last.index_add_(1, seg, att[0, :, -1].float())
        mean = torch.zeros(n_heads, 3, len(segs)); mean.index_add_(2, seg, att[0, :, -3:].float())
        assert torch.allclose(res["attn_seg_last"][li].float(), last, atol=2e-3)
        assert torch.allclose(res["attn_seg_mean"][li].float(), mean.mean(1), atol=2e-3)
        assert torch.allclose(res["attn_tok_last"][li].float(), att[0, :, -1].float().mean(0)[ctx.vis], atol=2e-3)
    # hidden_last: the state entering layers 0 and 1, then the state leaving the last layer (before the final norm)
    assert res["hidden_layers"] == [0, 1, "final"] and res["hidden_last"].shape[0] == 3
    assert torch.allclose(res["hidden_last"][0].float(), ref.hidden_states[0][0, -1].float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(res["hidden_last"][1].float(), ref.hidden_states[1][0, -1].float(), atol=2e-2, rtol=2e-2)


def test_tracer_records_both_passes_of_the_reader(tmp_path):
    model, h = build_model()
    lo, _ = synthetic_inputs(T=8, Hp=4, Wp=8, seed=1)
    hi, _ = synthetic_inputs(T=4, Hp=8, Wp=12, seed=2)
    U, R = _clip(h, lo, "stream"), _clip(h, hi, "recent")
    R.times = R.times + 8.0; R.last_times = R.last_times + 8.0
    prefix, tail = torch.tensor([1, VS]), torch.tensor([VE, 7, 8, 9])
    reader = EQReader(Runner(model, None, h), ReaderConfig(window_frames=4, memory_groups=3, lam=0.5, max_new_tokens=3))
    store = fill_store(GroupStore(U.H, U.W), U, t_cut=reader.window_start(R))
    plain = reader.answer(prefix, tail, R, store, run_both=True)
    tracer = Tracer(h)
    reader.observer = tracer.observer
    traced = reader.answer(prefix, tail, R, store, run_both=True)
    reader.observer = None
    assert traced.tokens == plain.tokens and traced.memory.tokens == plain.memory.tokens
    assert set(tracer.passes) == {"perception", "memory"}
    assert len(tracer.passes["perception"]["segments"]) == 2 + 2 and len(tracer.passes["memory"]["segments"]) == 3 + 2 + 2
    tracer.add("memory", **logits_summary(traced.memory.first_logits, {"A": [20], "B": [21, 22]}))
    assert set(tracer.passes["memory"]["label_logprobs"]) == {"A", "B"} and tracer.passes["memory"]["top_ids"].numel() == 50
    path = trace_path(str(tmp_path), "Real-Time Visual Understanding_sample_1_1")
    tracer.save(path, {"key": "x"})
    back = load(path)
    assert back["meta"]["key"] == "x" and back["passes"]["memory"]["attn_seg_last"].dtype == torch.float16
