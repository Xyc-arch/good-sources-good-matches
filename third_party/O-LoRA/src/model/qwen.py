"""Qwen3 causal LM with the loss-mask interface used by O-LoRA."""

from typing import Optional, Union

import torch
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM


class Qwen3ForCausalLM_with_lossmask(Qwen3ForCausalLM):
    """Qwen3ForCausalLM that accepts O-LoRA's per-token ``loss_mask``."""

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        loss_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        # Training needs logits for the full sequence. Generation can retain the
        # memory-saving Qwen3 logits_to_keep behavior.
        requested_logits = 0 if labels is not None else logits_to_keep

        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=None,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            logits_to_keep=requested_logits,
            **kwargs,
        )

        loss = None
        if labels is not None:
            shift_logits = outputs.logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            batch_size, sequence_length, vocab_size = shift_logits.shape

            token_loss = F.cross_entropy(
                shift_logits.view(batch_size * sequence_length, vocab_size),
                shift_labels.view(batch_size * sequence_length),
                reduction="none",
                ignore_index=-100,
            )

            if loss_mask is not None:
                # The existing O-LoRA collator defines the mask over predictor
                # positions, so it intentionally aligns with mask[..., :-1].
                shifted_mask = loss_mask[..., :-1].contiguous().view(-1)
                shifted_mask = shifted_mask.to(
                    device=token_loss.device,
                    dtype=token_loss.dtype,
                )
                token_loss = token_loss * shifted_mask

                # Preserve the original LLaMA wrapper's normalization so Qwen
                # and existing independent-adapter runs use the same loss scale.
                denominator = loss_mask.sum().to(
                    device=token_loss.device,
                    dtype=token_loss.dtype,
                )
            else:
                denominator = shift_labels.ne(-100).sum().to(
                    device=token_loss.device,
                    dtype=token_loss.dtype,
                )

            loss = token_loss.sum() / denominator.clamp_min(1.0)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=outputs.logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
