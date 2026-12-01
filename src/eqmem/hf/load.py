"""Load the frozen video-LLM (stock `transformers` Qwen2.5-VL) and wrap it in a Runner."""

from __future__ import annotations

from typing import Tuple

import torch

from .handles import QwenHandles
from .runner import Runner

DEFAULT_CKPT = "Qwen/Qwen2.5-VL-7B-Instruct"


def load_model(ckpt: str = DEFAULT_CKPT, attn: str = "sdpa", dtype=torch.bfloat16, device_map="auto") -> Tuple[Runner, object]:
    """(runner, processor). The model is used as released: bf16, no fine-tuning, greedy decoding with its own
    generation settings."""
    from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(ckpt, torch_dtype=dtype, attn_implementation=attn, device_map=device_map).eval()
    processor = Qwen2_5_VLProcessor.from_pretrained(ckpt)
    processor.tokenizer.model_max_length = 1_000_000          # long video prompts are intended; silences the length warning
    return Runner(model, None, QwenHandles.from_model(model)), processor
