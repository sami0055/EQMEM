"""Prefill with a memory policy, then greedy decoding with the KV cache, on a stock transformers Qwen2.5-VL.

Why not `model.generate()`: the memory must act between the vision tower and the language model, keep the selected tokens'
ORIGINAL 3-D positions, and add a per-key bias to the attention logits of the question / answer rows. Doing the prefill and
the decode loop ourselves (about 60 lines) needs no patched modeling file and no version-specific hook.

Equivalence with `generate(do_sample=False)` is tested token-for-token on a tiny model (tests/test_runner_tiny.py): same
embeddings, same M-RoPE positions (generated tokens continue at max_position + 1, as `cache_position + rope_deltas` does
in transformers), same repetition penalty from the model's generation_config, same EOS handling.

Attention masks: with no bias the text model builds its own causal mask (fast path). With a bias the prefill is split at
`text_start`: the visual prefix runs on the model's own causal path, then the question rows run with an explicit 4-D float
mask [1, 1, |q|, Lk] (causal + bias), so the mask costs O(|q| * Lk) rather than O(Lk^2) (paper Sec. 3.5); decoding adds the
bias row to every generated token. transformers uses a 4-D mask as-is, which requires attn_implementation "sdpa" or
"eager" (flash attention takes no additive mask).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import torch

from ..baselines.base import MemoryPolicy, Selection, keep_all
from .handles import QwenHandles
from .prefill import Prefill, build_prefill


@dataclass
class PrefillState:
    prefill: Prefill
    selection: Selection
    embeds: torch.Tensor            # [Lk, D]
    position_ids: torch.Tensor      # [3, Lk]
    kept: torch.Tensor              # [Lk]


@dataclass
class GenerationResult:
    tokens: List[int]
    n_input: int
    n_kept: int
    stats: Dict[str, object] = field(default_factory=dict)
    first_logits: Optional[torch.Tensor] = None   # [V] float32: the distribution the first token was taken from (after the
                                                  # repetition penalty); eqmem.bench.logits turns it into answer-letter log-probs


class Runner:
    def __init__(self, model, policy: Optional[MemoryPolicy] = None, handles: Optional[QwenHandles] = None,
                 repetition_penalty: Optional[float] = None, eos_token_ids: Optional[Set[int]] = None,
                 chunked_bias_prefill: bool = True):
        self.h = handles or QwenHandles.from_model(model)
        self.model = model
        self.policy = policy
        self.repetition_penalty = float(repetition_penalty if repetition_penalty is not None else self.h.repetition_penalty())
        self.eos = set(eos_token_ids) if eos_token_ids is not None else self.h.eos_token_ids()
        self.chunked_bias_prefill = bool(chunked_bias_prefill)   # False: one pass with a full [Lk, Lk] mask (tests, debugging)

    # ------------------------------------------------------------------ selection
    def _rotary(self, embeds_1LD: torch.Tensor, position_ids_31L: torch.Tensor):
        return self.h.rotary_emb(embeds_1LD, position_ids_31L)

    @torch.no_grad()
    def prefill(self, batch: Dict[str, object], use_memory: bool = True) -> PrefillState:
        pre = build_prefill(self.h, batch)
        if use_memory and self.policy is not None:
            sel = self.policy.select(pre.embeds, pre.position_ids, pre.input_ids,
                                     rotary=lambda e, p: self._rotary(e.unsqueeze(0), p.unsqueeze(1)))
        else:
            sel = keep_all(pre.input_ids.numel(), pre.embeds.device)
        kept = sel.kept.to(pre.embeds.device)
        embeds = sel.embeds.to(pre.embeds.device, pre.embeds.dtype) if sel.embeds is not None else pre.embeds[kept]
        if sel.bias is not None and self.h.attn_implementation not in ("sdpa", "eager"):
            raise RuntimeError(f"a read-side bias needs an additive attention mask; load the model with attn_implementation='sdpa' "
                               f"(got {self.h.attn_implementation!r})")
        return PrefillState(prefill=pre, selection=sel, embeds=embeds, position_ids=pre.position_ids[:, kept], kept=kept)

    # ------------------------------------------------------------------ masks
    @staticmethod
    def causal_bias_mask(q_len: int, kv_len: int, bias: Optional[torch.Tensor], text_start: Optional[int],
                         dtype: torch.dtype, device: torch.device) -> Optional[torch.Tensor]:
        """[1, 1, q_len, kv_len] additive mask, or None when no bias is needed (the model builds its causal mask itself).
        Row i of the mask is query position kv_len - q_len + i; rows >= text_start (relative to the first row) get the bias.
        Built in place: one tensor of q_len * kv_len entries, no boolean copy."""
        if bias is None:
            return None
        min_val = torch.finfo(dtype).min
        bias_cols = torch.zeros(kv_len, dtype=dtype, device=device)
        bias_cols[: bias.numel()] = bias.to(dtype=dtype, device=device)
        if q_len > 1:                                       # prefill: causal + bias on question rows
            mask = torch.full((q_len, kv_len), min_val, dtype=dtype, device=device)
            mask.triu_(kv_len - q_len + 1)                  # 0 where key <= query position, min elsewhere
            ts = int(text_start if text_start is not None else 0)
            if ts < q_len:
                mask[ts:] += bias_cols.unsqueeze(0)
            return mask[None, None]
        return bias_cols.view(1, 1, 1, kv_len).clone()

    # ------------------------------------------------------------------ forward helpers
    def _text_forward(self, embeds_1LD, position_ids_31L, mask, cache):
        if mask is None:
            # a 2-D all-ones mask keeps every transformers version on its own causal fast path (a bare None together with
            # 3-D position ids and no cache trips the packed-sequence check in recent versions)
            past = int(cache.get_seq_length()) if cache is not None else 0
            mask = torch.ones((1, past + embeds_1LD.shape[1]), dtype=torch.long, device=embeds_1LD.device)
        return self.h.text_model(inputs_embeds=embeds_1LD, position_ids=position_ids_31L, attention_mask=mask,
                                 past_key_values=cache, use_cache=cache is not None, return_dict=True)

    def _new_cache(self):
        from transformers.cache_utils import DynamicCache
        return DynamicCache()

    def _prefill_forward(self, st: PrefillState, cache, min_tail: int = 1):
        """Decoder pass over the kept sequence. Returns the model output whose `last_hidden_state` covers at least the last
        `min_tail` positions. With a bias and chunking enabled, the visual prefix [0, text_start) runs first (no explicit
        mask) and the text rows [text_start, Lk) run with the causal + bias mask against the whole prefix."""
        sel = st.selection
        Lk = int(st.kept.numel())
        emb, pos = st.embeds.unsqueeze(0), st.position_ids.unsqueeze(1)
        dtype, device = emb.dtype, emb.device
        if sel.bias is None:
            return self._text_forward(emb, pos, None, cache)
        ts = int(sel.text_start if sel.text_start is not None else 0)
        chunk = self.chunked_bias_prefill and 0 < ts < Lk and (Lk - ts) >= int(min_tail)
        if not chunk:
            mask = self.causal_bias_mask(Lk, Lk, sel.bias, ts, dtype, device)
            return self._text_forward(emb, pos, mask, cache)
        if cache is None:
            cache = self._new_cache()
        self._text_forward(emb[:, :ts], pos[:, :, :ts], None, cache)
        mask = self.causal_bias_mask(Lk - ts, Lk, sel.bias, 0, dtype, device)
        return self._text_forward(emb[:, ts:], pos[:, :, ts:], mask, cache)

    # ------------------------------------------------------------------ generation
    @torch.no_grad()
    def generate(self, batch: Dict[str, object], max_new_tokens: int = 128, use_memory: bool = True,
                 eos_token_ids: Optional[Set[int]] = None, repetition_penalty: Optional[float] = None) -> GenerationResult:
        st = self.prefill(batch, use_memory=use_memory)
        return self.generate_state(st, max_new_tokens=max_new_tokens, eos_token_ids=eos_token_ids, repetition_penalty=repetition_penalty)

    @staticmethod
    def state_from_context(ctx, bias: Optional[torch.Tensor] = None) -> PrefillState:
        """A composed context (eqmem.stream.compose) as a prefill state: every token is kept, positions are the context's
        own. `bias` ([L] additive attention bias on the question / answer rows, zero for text keys) is optional."""
        L = int(ctx.input_ids.numel())
        pre = Prefill(input_ids=ctx.input_ids, embeds=ctx.embeds, position_ids=ctx.position_ids, vis=ctx.vis, max_pos=int(ctx.max_pos))
        sel = keep_all(L, ctx.embeds.device)
        sel.text_start = int(ctx.text_start)
        sel.bias = bias
        sel.stats = {"kept": L, "n_kept_visual": int(ctx.vis.numel())}
        return PrefillState(prefill=pre, selection=sel, embeds=ctx.embeds, position_ids=ctx.position_ids, kept=sel.kept)

    @torch.no_grad()
    def generate_state(self, st: PrefillState, max_new_tokens: int = 128, eos_token_ids: Optional[Set[int]] = None,
                       repetition_penalty: Optional[float] = None) -> GenerationResult:
        """Greedy decoding from an existing prefill state (a policy's selection or a composed context)."""
        h = self.h
        device, dtype = st.embeds.device, st.embeds.dtype
        Lk = int(st.kept.numel())
        eos = set(eos_token_ids) if eos_token_ids is not None else self.eos
        penalty = float(repetition_penalty if repetition_penalty is not None else self.repetition_penalty)
        cache = self._new_cache()
        out = self._prefill_forward(st, cache)
        logits = h.lm_head(out.last_hidden_state[:, -1]).float()[0]                 # [V]
        seen = None
        if penalty != 1.0:
            seen = torch.zeros(logits.numel(), dtype=torch.bool, device=device)
            seen[st.prefill.input_ids] = True
        tokens: List[int] = []
        first_logits: Optional[torch.Tensor] = None
        next_pos = st.prefill.max_pos + 1
        for step in range(max_new_tokens):
            if seen is not None:
                pen = torch.where(logits < 0, logits * penalty, logits / penalty)
                logits = torch.where(seen, pen, logits)
            if step == 0:
                first_logits = logits.detach().clone()
            tok = int(torch.argmax(logits))
            tokens.append(tok)
            if tok in eos or step + 1 >= max_new_tokens:
                break
            if seen is not None:
                seen[tok] = True
            emb = h.embed_tokens(torch.tensor([[tok]], device=device))
            pos = torch.full((3, 1, 1), next_pos + step, dtype=torch.long, device=device)
            kv_len = Lk + step + 1
            mask = self.causal_bias_mask(1, kv_len, st.selection.bias, st.selection.text_start, dtype, device)
            out = self._text_forward(emb, pos, mask, cache)
            logits = h.lm_head(out.last_hidden_state[:, -1]).float()[0]
        return GenerationResult(tokens=tokens, n_input=int(st.prefill.input_ids.numel()), n_kept=Lk, stats=dict(st.selection.stats),
                                first_logits=first_logits)

    # ------------------------------------------------------------------ teacher forcing
    @torch.no_grad()
    def tail_logits(self, batch: Dict[str, object], n_tail: int, use_memory: bool = True) -> torch.Tensor:
        """Logits of the last `n_tail` positions after a (memory-selected) prefill of prompt + answer, float32 [n_tail, V].
        Text tokens are never dropped, so the tail of the kept sequence is the tail of the original one."""
        st = self.prefill(batch, use_memory=use_memory)
        return self.forward_state(st, n_tail=n_tail)

    @torch.no_grad()
    def forward_state(self, st: PrefillState, n_tail: Optional[int] = None) -> Optional[torch.Tensor]:
        """Run an existing prefill state through the decoder (the vision tower is not re-run). Returns the float32 logits of
        the last `n_tail` positions when asked, else None. Attribution hooks fire here (they need the single-pass path, which
        is what runs when the selection carries no bias)."""
        out = self._prefill_forward(st, None, min_tail=int(n_tail) if n_tail else 1)
        if n_tail is None:
            return None
        return self.h.lm_head(out.last_hidden_state[0, -int(n_tail):]).float()

    @torch.no_grad()
    def forward_hidden(self, batch: Dict[str, object], use_memory: bool = True) -> PrefillState:
        """Prefill + decoder pass; used with the attribution recorder."""
        st = self.prefill(batch, use_memory=use_memory)
        self.forward_state(st)
        return st
