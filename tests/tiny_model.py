"""A tiny random STOCK transformers Qwen2.5-VL for CPU end-to-end tests (no checkpoint, no GPU, no external code).

`require_transformers()` skips the calling test when transformers is missing. `build_model()` returns the model and its
handles; `synthetic_inputs()` builds a processor-free batch (input_ids with the vision placeholders, random pixel values).
"""

from __future__ import annotations

import pytest
import torch

HIDDEN, HEADS, KV_HEADS, LAYERS, VOCAB = 64, 4, 2, 2, 512
VS, VE, VIDEO_TOKEN, IMAGE_TOKEN = 501, 502, 505, 504
EOS = 511


def require_transformers():
    try:
        import transformers  # noqa: F401
        from transformers import Qwen2_5_VLForConditionalGeneration  # noqa: F401
    except Exception as e:
        pytest.skip(f"transformers with Qwen2.5-VL not available: {e}")


def build_model(seed: int = 0, attn_implementation: str = "sdpa", repetition_penalty: float = 1.0):
    require_transformers()
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    torch.manual_seed(seed)
    text = dict(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=128, num_hidden_layers=LAYERS, num_attention_heads=HEADS,
                num_key_value_heads=KV_HEADS, max_position_embeddings=4096, rms_norm_eps=1e-6, rope_theta=10000.0,
                use_sliding_window=False, sliding_window=None, max_window_layers=LAYERS, tie_word_embeddings=False,
                rope_scaling={"type": "mrope", "mrope_section": [4, 2, 2]})
    vision = dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, in_channels=3, patch_size=14, spatial_merge_size=2,
                  temporal_patch_size=2, window_size=28, out_hidden_size=HIDDEN, fullatt_block_indexes=[1], tokens_per_second=2,
                  hidden_act="silu", initializer_range=0.02)
    ids = dict(vision_start_token_id=VS, vision_end_token_id=VE, vision_token_id=503, image_token_id=IMAGE_TOKEN, video_token_id=VIDEO_TOKEN)
    try:
        cfg = Qwen2_5_VLConfig(text_config=text, vision_config=vision, **ids)
        if not hasattr(cfg, "text_config") or getattr(cfg.text_config, "hidden_size", None) != HIDDEN:
            raise TypeError
    except TypeError:
        cfg = Qwen2_5_VLConfig(vision_config=vision, **text, **ids)
    cfg._attn_implementation = attn_implementation
    model = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    try:
        model.config._attn_implementation = attn_implementation
        if hasattr(model.config, "text_config"):
            model.config.text_config._attn_implementation = attn_implementation
    except Exception:
        pass
    model.generation_config.eos_token_id = [EOS]
    model.generation_config.pad_token_id = 0
    model.generation_config.repetition_penalty = repetition_penalty
    model.generation_config.do_sample = False
    from eqmem.hf import QwenHandles
    return model, QwenHandles.from_model(model)


def synthetic_inputs(T: int = 6, Hp: int = 8, Wp: int = 8, question=(7, 8, 9, 10, 11), answer=(), seed: int = 1):
    """One synthetic video of T temporal groups on an (Hp/2 x Wp/2) merged grid, followed by question (and answer) ids."""
    torch.manual_seed(seed)
    merge = 2
    n_tok = T * (Hp // merge) * (Wp // merge)
    ids = [1, VS] + [VIDEO_TOKEN] * n_tok + [VE] + list(question) + list(answer)
    input_ids = torch.tensor([ids])
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "pixel_values_videos": torch.randn(T * Hp * Wp, 3 * 2 * 14 * 14),
        "video_grid_thw": torch.tensor([[T, Hp, Wp]]),
        "second_per_grid_ts": torch.tensor([2.0]),   # 1 fps sampling, temporal patch 2 -> 2 s per group
    }, n_tok
