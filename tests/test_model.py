"""The stock-model integration on a tiny random Qwen2.5-VL (CPU): our prefill and greedy decoding equal `generate`,
positions follow the model's own rule, and the FluxMem port runs through the same path."""

import torch

from tests.tiny_model import VE, VOCAB, VS, build_model, synthetic_inputs
from eqmem.baselines import FluxMemPolicy
from eqmem.hf import Runner


def test_full_prefix_matches_hf_generate_token_for_token():
    for rp in (1.0, 1.05):
        model, h = build_model(repetition_penalty=rp)
        inputs, _ = synthetic_inputs()
        with torch.no_grad():
            ref = model.generate(**inputs, max_new_tokens=8, do_sample=False)
        ref_new = ref[0, inputs["input_ids"].shape[1]:].tolist()
        out = Runner(model, None, h).generate(inputs, max_new_tokens=8, use_memory=False)
        assert out.tokens == ref_new, (rp, out.tokens, ref_new)
        assert out.n_kept == out.n_input == inputs["input_ids"].shape[1]


def test_first_logits_and_label_report():
    from eqmem.bench.logits import first_token_report, labels_from_question, mc_labels
    model, h = build_model(repetition_penalty=1.05)
    inputs, _ = synthetic_inputs()
    out = Runner(model, None, h).generate(inputs, max_new_tokens=2, use_memory=False)
    assert out.first_logits is not None and out.first_logits.shape == (VOCAB,) and out.first_logits.dtype == torch.float32
    assert int(torch.argmax(out.first_logits)) == out.tokens[0]                    # the stored distribution produced the first token
    cands = {"A": [20], "B": [21, 22], "C": [23]}
    rep = first_token_report(out.first_logits, cands, gold="B")
    lp = torch.log_softmax(out.first_logits, -1)
    assert abs(rep["label_logprobs"]["B"] - float(torch.logsumexp(lp[[21, 22]], 0))) < 1e-4
    assert rep["pred_label"] in cands and rep["gold_rank"] in (1, 2, 3) and 0 < rep["gold_prob"] < 1 and rep["first_entropy"] > 0
    assert rep["label_correct"] == int(rep["pred_label"] == "B")
    assert mc_labels(4) == ["A", "B", "C", "D"] and mc_labels(1) is None
    assert labels_from_question("Question: x?\n\nOptions:\nA. one\nB. two\nC. three\n\nThe best option is:") == ["A", "B", "C"]
    assert labels_from_question("Options:\n            A. a; B. b; C. c; D. d;\n") == ["A", "B", "C", "D"]
    assert labels_from_question("How many times did they jump?") is None


def test_video_temporal_ids_follow_the_float_rule_in_every_version():
    """second_per_grid = 2.5 (fps 0.8): group k must sit at floor(k * 2.5 * 2) = 0, 5, 10, ...; transformers >= 4.52 alone would
    give 0, 4, 8, ... (it truncates 2.5 to 2). Text after the video continues from the video block's maximum + 1."""
    from eqmem.hf.prefill import build_prefill
    model, h = build_model()
    inputs, n_tok = synthetic_inputs()
    inputs["second_per_grid_ts"] = torch.tensor([2.5])
    pre = build_prefill(h, inputs)
    vis = pre.vis
    t_ids = pre.position_ids[0, vis]
    per_group = n_tok // 6
    expect = t_ids[0] + torch.tensor([int(k * 2.5 * 2) for k in range(6)]).repeat_interleave(per_group)
    assert torch.equal(t_ids, expect)
    last = int(vis.max())
    block_max = int(pre.position_ids[:, vis].max())
    assert torch.all(pre.position_ids[:, last + 1] == block_max + 1)
    assert pre.max_pos == int(pre.position_ids.max()) and abs(pre.second_per_grid - 2.5) < 1e-9
    # with an integer second_per_grid our positions are exactly the model's own
    inputs["second_per_grid_ts"] = torch.tensor([2.0])
    pre2 = build_prefill(h, inputs)
    ref, _ = h.get_rope_index(inputs["input_ids"], None, inputs["video_grid_thw"], torch.tensor([2.0]), inputs["attention_mask"])
    assert torch.equal(pre2.position_ids, ref[:, 0])


def test_fluxmem_port_drops_and_merges():
    model, h = build_model()
    inputs, n_tok = synthetic_inputs(T=12)
    policy = FluxMemPolicy(VS, VE, short_frames=4, medium_frames=4, temporal_patch_size=2)
    runner = Runner(model, policy, h)
    st = runner.prefill(inputs, use_memory=True)
    sel = st.selection
    assert sel.stats["n_kept_visual"] < n_tok and sel.stats["n_kept_visual"] >= 2 * 16     # window kept in full
    assert sel.embeds is not None and sel.embeds.shape[0] == sel.kept.numel()
    # merged anchors have embeddings different from the original token
    orig = st.prefill.embeds[sel.kept]
    assert bool((orig - sel.embeds).abs().sum(1).gt(1e-6).any())
    out = runner.generate(inputs, max_new_tokens=2)
    assert out.n_kept == sel.kept.numel()
