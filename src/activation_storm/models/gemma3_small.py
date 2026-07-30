"""Gemma 3 4B with the vision part stripped out.

TransformerLens can load Gemma 3 perfectly well. This file exists because it drops
the vision tower on load, which is what makes the model small enough to run on a
single consumer GPU alongside everything else.
"""

from __future__ import annotations

import gc
from collections.abc import Callable

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from ..activations import Activations
from ..metrics import compute_metrics as run_metrics
from ..capture import (
    STAGE_SPECS,
    build_flow_steps,
    build_stage_hooks,
    top_logit_tokens,
)
from ..loaded_model import LoadedModel
from ..types import FlowStep, ModelInfo, RunMetrics, TopToken
from .base import DEFAULT_PROMPTS, ModelFile, simple_logit_lens


TL_STAGE_SEQUENCE = [stage_id for stage_id, _stage_label in STAGE_SPECS]


def _drop_batch(sink: dict) -> dict:
    """The forward hooks store [batch, seq, hidden]; Activations wants [seq, hidden]."""
    return {
        layer: {stage: tensor[0] for stage, tensor in stages.items()}
        for layer, stages in sink.items()
    }


def build_model_files() -> list[tuple[str, Callable[[LoadedModel, str], ModelFile]]]:
    return [
        (Gemma3SmallModel.model_id, lambda loaded, name: Gemma3SmallModel(loaded, name)),
    ]


class Gemma3SmallModel(ModelFile):
    model_id = "google/gemma-3-4b-it"
    label = "Gemma 3 4B IT"

    def __init__(self, loaded_model: LoadedModel, name: str) -> None:
        self._loaded_model = loaded_model
        self.name = name
        self._model = None
        self._tokenizer = None
        self._analysis_attention_enabled = False
        config = AutoConfig.from_pretrained(self.model_id)
        text_config = config.text_config
        self._max_length = getattr(text_config, "max_position_embeddings", None)
        self._model_info = ModelInfo(
            id=self.name,
            label=self.label,
            layer_count=int(text_config.num_hidden_layers),
            layer_width=int(text_config.hidden_size),
            stage_sequence=TL_STAGE_SEQUENCE,
            prompt_mode="chat",
            default_prompt=DEFAULT_PROMPTS["chat"],
        )

    def model_info(self) -> ModelInfo:
        return self._model_info

    def load(self) -> None:
        with self._loaded_model.use(self.name):
            self._ensure_loaded()

    def architecture_text(self) -> str:
        with self._loaded_model.use(self.name):
            self._ensure_loaded()
            return str(self._model)

    def run(
        self,
        prompt: str,
        *,
        include_attention: bool = True,
        include_logits: bool = True,
    ) -> Activations:
        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise ValueError("Prompt must not be empty.")

        with self._loaded_model.use(self.name):
            self._ensure_loaded()
            if include_attention:
                self._ensure_attention_outputs_enabled()

            tokenized = self._tokenize_prompt(clean_prompt)
            input_ids = tokenized["input_ids"]
            attention_mask = tokenized["attention_mask"]
            visible_positions, _token_limit_applied = self._visible_positions(
                prompt=clean_prompt,
                input_ids=input_ids[0],
                attention_mask=attention_mask[0],
                include_special_tokens=False,
            )
            if not visible_positions:
                raise ValueError("Prompt did not produce any visible tokens.")
            sequence_length = int(attention_mask[0].sum().item())
            full_positions = list(range(sequence_length))
            visible_position_set = set(visible_positions)

            token_ids = input_ids[0, :sequence_length].detach().cpu().tolist()
            tokens = [self._display_token(token_id) for token_id in token_ids]
            positions_tensor = torch.tensor(full_positions, dtype=torch.long)
            sink: dict[int, dict[str, torch.Tensor]] = {}

            handles = build_stage_hooks(self._embedding_module(), self._layers(), sink)
            try:
                with torch.inference_mode():
                    outputs = self._model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_attentions=include_attention,
                        logits_to_keep=1,
                    )
            finally:
                for handle in handles:
                    handle.remove()

            steps = build_flow_steps(
                sink=sink,
                positions=positions_tensor,
                hidden_width=self._model_info.layer_width,
                step_factory=FlowStep,
            )
            target_position = sequence_length - 1
            target_token_id = int(input_ids[0, target_position].item())
            stages = _drop_batch(sink)

            layer_logits = layer_top_tokens = None
            if include_logits:
                layer_logits = self._logits_by_layer(stages, target_position)
                layer_top_tokens = {
                    layer: self._top_tokens_from_logits(logits)
                    for layer, logits in layer_logits.items()
                    if layer >= 0
                }

            return Activations(
                model=self._model_info,
                prompt=clean_prompt,
                rendered_prompt=self._format_chat(clean_prompt),
                tokens=tokens,
                token_ids=token_ids,
                prompt_token_mask=[
                    index in visible_position_set for index in range(len(token_ids))
                ],
                positions=full_positions,
                target_position=target_position,
                target_token=self._display_token(target_token_id),
                target_token_id=target_token_id,
                stages=stages,
                attentions=self._attentions_by_layer(outputs.attentions) if include_attention else None,
                layer_logits=layer_logits,
                layer_top_tokens=layer_top_tokens,
                steps=steps,
            )

    def compute_metrics(self, activations: Activations) -> RunMetrics:
        return run_metrics(activations)

    def _logits_by_layer(
        self,
        stages: dict[int, dict[str, torch.Tensor]],
        target_position: int,
    ) -> dict[int, torch.Tensor]:
        """Read every layer's hidden state at the last token as logits."""
        logits = {-1: self._project_hidden_to_logits(stages[-1]["embeddings"][target_position, :])}
        for layer in sorted(layer for layer in stages if layer >= 0):
            hidden = stages[layer]["resid_after_mlp"][target_position, :]
            logits[layer] = self._project_hidden_to_logits(hidden)
        return logits

    def _attentions_by_layer(self, attentions) -> dict[int, torch.Tensor]:
        """Gemma hands back a tuple of [batch, heads, query, src] tensors."""
        if attentions is None:
            return {}
        return {
            layer_index: layer_attention[0]
            for layer_index, layer_attention in enumerate(attentions)
            if layer_attention is not None
        }

    def release(self) -> None:
        with self._loaded_model.busy():
            if self._model is None and self._tokenizer is None:
                return
            self._model = None
            self._tokenizer = None
            self._analysis_attention_enabled = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            device_map="auto",
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
        self._analysis_attention_enabled = False
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "right"
        self._strip_vision_modules()

    def _ensure_attention_outputs_enabled(self) -> None:
        if self._analysis_attention_enabled:
            return
        if hasattr(self._model, "set_attn_implementation"):
            self._model.set_attn_implementation("eager")
        self._analysis_attention_enabled = True

    def _layers(self):
        if hasattr(self._model, "model") and hasattr(self._model.model, "layers"):
            return self._model.model.layers
        if hasattr(self._model, "model") and hasattr(self._model.model, "language_model"):
            return self._model.model.language_model.layers
        raise RuntimeError("Could not locate model layers for activation hooks.")

    def _embedding_module(self):
        if hasattr(self._model, "model") and hasattr(self._model.model, "embed_tokens"):
            return self._model.model.embed_tokens
        if hasattr(self._model, "model") and hasattr(self._model.model, "language_model"):
            language_model = self._model.model.language_model
            if hasattr(language_model, "embed_tokens"):
                return language_model.embed_tokens
        raise RuntimeError("Could not locate token embedding module for activation hooks.")

    def _format_chat(self, prompt: str) -> str:
        return f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"

    def _tokenize_prompt(self, prompt: str) -> dict[str, torch.Tensor]:
        return self._tokenizer(
            [self._format_chat(prompt)],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self._max_length,
            add_special_tokens=True,
        )

    def _visible_positions(
        self,
        prompt: str,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        include_special_tokens: bool,
    ) -> tuple[list[int], bool]:
        if include_special_tokens:
            visible_positions = list(range(int(attention_mask.sum().item())))
        else:
            prefix_ids = self._tokenizer("<start_of_turn>user\n", add_special_tokens=False)["input_ids"]
            prompt_ids = self._tokenizer(prompt, add_special_tokens=False)["input_ids"]
            start = 1 + len(prefix_ids)
            available = max(int(input_ids.shape[0]) - start - 5, 0)
            end = start + min(len(prompt_ids), available)
            visible_positions = list(range(start, end))

        token_limit_applied = False
        return visible_positions, token_limit_applied

    def _display_token(self, token_id: int) -> str:
        text = self._tokenizer.decode([token_id], skip_special_tokens=False)
        text = text.replace("\n", "\\n")
        return text if text else " "




    def _project_hidden_to_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        lm_head = self._lm_head()
        # The move onto the head's device and dtype has to happen BEFORE the norm.
        # Doing it afterwards changes the numbers.
        return simple_logit_lens(
            hidden,
            prepare=lambda residual: residual.to(
                device=lm_head.weight.device, dtype=lm_head.weight.dtype
            ),
            apply_norm=self._final_norm_module(),
            unembed=lm_head,
        )

    def _top_tokens_from_logits(self, logits: torch.Tensor) -> list[TopToken]:
        return top_logit_tokens(logits, self._display_token, TopToken)

    def _final_norm_module(self):
        if hasattr(self._model, "model") and hasattr(self._model.model, "norm"):
            return self._model.model.norm
        if hasattr(self._model, "model") and hasattr(self._model.model, "language_model"):
            language_model = self._model.model.language_model
            if hasattr(language_model, "norm"):
                return language_model.norm
        raise RuntimeError("Could not locate final norm module for logits projection.")

    def _lm_head(self):
        if hasattr(self._model, "lm_head"):
            return self._model.lm_head
        raise RuntimeError("Could not locate lm_head for logits projection.")

    def _strip_vision_modules(self) -> None:
        model = self._model
        self._detach_component(model, "vision_model")
        for attr in ("vision", "image_processor", "visual", "vision_tower"):
            self._detach_component(model, attr)
        if hasattr(model, "model"):
            for attr in ("vision_tower", "multi_modal_projector", "mm_projector", "image_newline"):
                self._detach_component(model.model, attr)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _detach_component(self, parent, attr: str) -> None:
        if not hasattr(parent, attr):
            return

        component = getattr(parent, attr)
        if hasattr(component, "to"):
            try:
                component.to("cpu")
            except Exception:
                pass

        try:
            setattr(parent, attr, None)
        except Exception:
            pass
