from __future__ import annotations

import gc
from collections.abc import Callable
from dataclasses import dataclass

import torch
from transformer_lens import HookedTransformer
from transformer_lens.loading_from_pretrained import get_official_model_name

from ..activations import Activations
from ..metrics import compute_metrics as run_metrics
from ..capture import (
    STAGE_SPECS,
    encode_signed_field,
    signed_scale,
    top_logit_tokens,
)
from ..loaded_model import LoadedModel
from ..types import FlowStep, ModelInfo, RunMetrics, TopToken
from .base import DEFAULT_PROMPTS, ModelFile, simple_logit_lens


@dataclass(frozen=True)
class TLModelSpec:
    model_id: str
    label: str
    prompt_mode: str
    layer_count: int
    layer_width: int
    trust_remote_code: bool = False
    parallel_attn_mlp: bool = False


# Kept as a plain hand-edited list on purpose -- adding a stock model should be a
# one-line change here.
TL_MODEL_SPECS = [
    TLModelSpec("gpt2-small", "GPT-2 Small", "base", 12, 768),
    TLModelSpec("gpt2-xl", "GPT-2 XL", "base", 48, 1600),
    TLModelSpec("pythia-160m", "Pythia 160M", "base", 12, 768, parallel_attn_mlp=True),
    TLModelSpec("pythia-1b", "Pythia 1B", "base", 16, 2048, parallel_attn_mlp=True),
    TLModelSpec("pythia-2.8b", "Pythia 2.8B", "base", 32, 2560, parallel_attn_mlp=True),
    TLModelSpec("llama-7b", "LLaMA 7B", "base", 32, 4096),
    TLModelSpec("llama-2-7b", "Llama 2 7B", "base", 32, 4096),
    TLModelSpec("llama-2-7b-chat", "Llama 2 7B Chat", "chat", 32, 4096),
    TLModelSpec("meta-llama/Llama-3.2-1B", "Llama 3.2 1B", "base", 16, 2048),
    TLModelSpec("meta-llama/Llama-3.2-3B", "Llama 3.2 3B", "base", 28, 3072),
    TLModelSpec("meta-llama/Llama-3.2-1B-Instruct", "Llama 3.2 1B Instruct", "chat", 16, 2048),
    TLModelSpec("meta-llama/Llama-3.2-3B-Instruct", "Llama 3.2 3B Instruct", "chat", 28, 3072),
    TLModelSpec("mistral-7b", "Mistral 7B", "base", 32, 4096),
    TLModelSpec("qwen2.5-0.5b", "Qwen 2.5 0.5B", "base", 24, 896, trust_remote_code=True),
    TLModelSpec("qwen-1.8b", "Qwen 1.8B", "base", 24, 2048, trust_remote_code=True),
    TLModelSpec("qwen-1.8b-chat", "Qwen 1.8B Chat", "chat", 24, 2048, trust_remote_code=True),
    TLModelSpec("qwen3-1.7b", "Qwen3 1.7B", "base", 28, 2048, trust_remote_code=True),
    TLModelSpec("gemma-2-2b-it", "Gemma 2 2B IT", "chat", 26, 2304),
    TLModelSpec("gemma-3-1b-it", "Gemma 3 1B IT", "chat", 26, 1152),
]


def build_model_files() -> list[tuple[str, Callable[[LoadedModel, str], ModelFile]]]:
    """One entry per stock TransformerLens model."""
    return [
        (spec.model_id, lambda loaded, name, spec=spec: TransformerLensModel(spec, loaded, name))
        for spec in TL_MODEL_SPECS
    ]


TL_STAGE_SEQUENCE = [stage_id for stage_id, _stage_label in STAGE_SPECS]
TL_STAGE_LABELS = {
    "embeddings": "EMB",
    "attn_out": "ATTN",
    "resid_after_attn": "RESID",
    "mlp_out": "MLP",
    "resid_after_mlp": "RESID",
}
PARALLEL_TL_STAGE_SEQUENCE = ["embeddings", "attn_out", "mlp_out", "resid_after_mlp"]
SEQUENTIAL_LAYER_STAGE_HOOKS = {
    "attn_out": "hook_attn_out",
    "resid_after_attn": "hook_resid_mid",
    "mlp_out": "hook_mlp_out",
    "resid_after_mlp": "hook_resid_post",
}
PARALLEL_LAYER_STAGE_HOOKS = {
    "attn_out": "hook_attn_out",
    "mlp_out": "hook_mlp_out",
    "resid_after_mlp": "hook_resid_post",
}


class TransformerLensModel(ModelFile):
    def __init__(self, spec: TLModelSpec, loaded_model: LoadedModel, name: str) -> None:
        self._loaded_model = loaded_model
        self._spec = spec
        self.model_id = spec.model_id
        self.name = name
        self._official_model_name = get_official_model_name(spec.model_id)
        self._model: HookedTransformer | None = None
        self._model_info: ModelInfo | None = None

    def model_info(self) -> ModelInfo:
        if self._model_info is None:
            self._prime_model_info()
        return self._model_info

    def load(self) -> None:
        with self._loaded_model.use(self.name):
            self._ensure_loaded()

    def architecture_text(self) -> str:
        with self._loaded_model.use(self.name):
            self._ensure_loaded()
            return f"{self._spec.label}\n{self._official_model_name}\n\n{self._model}"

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
            rendered_prompt = self._render_prompt(clean_prompt)
            tokens = self._model.to_tokens(rendered_prompt, move_to_device=True)
            if tokens.shape[0] != 1:
                raise RuntimeError("Expected a single prompt batch.")

            token_ids = tokens[0].detach().cpu().tolist()
            visible_positions = self._visible_positions(
                rendered_prompt=rendered_prompt,
                prompt=clean_prompt,
                token_ids=token_ids,
                include_special_tokens=False,
            )
            if not visible_positions:
                raise ValueError("Prompt did not produce any visible tokens.")
            full_positions = list(range(len(token_ids)))
            visible_position_set = set(visible_positions)

            cache_names = self._cache_names(include_attention=include_attention)
            with torch.inference_mode():
                _, cache = self._model.run_with_cache(
                    tokens,
                    return_type=None,
                    names_filter=cache_names,
                    return_cache_object=False,
                )

            tokens_display = [self._display_token(token_id) for token_id in token_ids]
            steps = self._build_steps_from_cache(cache=cache, positions=full_positions)
            target_position = len(token_ids) - 1
            stages = self._stages_from_cache(cache)

            layer_logits = layer_top_tokens = None
            if include_logits:
                layer_logits = self._logits_by_layer(stages, target_position)
                layer_top_tokens = {
                    layer: self._top_tokens_from_logits(logits)
                    for layer, logits in layer_logits.items()
                    if layer >= 0
                }

            return Activations(
                model=self.model_info(),
                prompt=clean_prompt,
                rendered_prompt=rendered_prompt,
                tokens=tokens_display,
                token_ids=token_ids,
                prompt_token_mask=[
                    index in visible_position_set for index in range(len(token_ids))
                ],
                positions=full_positions,
                target_position=target_position,
                target_token=self._display_token(token_ids[target_position]),
                target_token_id=token_ids[target_position],
                stages=stages,
                attentions=self._attentions_from_cache(cache) if include_attention else None,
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

    def release(self) -> None:
        with self._loaded_model.busy():
            if self._model is None:
                return
            self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _prime_model_info(self) -> None:
        self._model_info = ModelInfo(
            id=self.name,
            label=self._spec.label,
            layer_count=self._spec.layer_count,
            layer_width=self._spec.layer_width,
            stage_sequence=self._stage_sequence(),
            prompt_mode=self._spec.prompt_mode,
            default_prompt=DEFAULT_PROMPTS[self._spec.prompt_mode],
        )

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = HookedTransformer.from_pretrained_no_processing(
            self.model_id,
            device=device,
            dtype=dtype,
            trust_remote_code=self._spec.trust_remote_code,
        )

    def _render_prompt(self, prompt: str) -> str:
        if self._spec.prompt_mode == "base":
            return prompt

        tokenizer = self._model.tokenizer
        if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
            raise RuntimeError(f"{self.model_id} requires a tokenizer chat template but none is available.")

        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def _visible_positions(
        self,
        rendered_prompt: str,
        prompt: str,
        token_ids: list[int],
        include_special_tokens: bool,
    ) -> list[int]:
        if include_special_tokens:
            return list(range(len(token_ids)))

        if prompt not in rendered_prompt:
            raise RuntimeError(f"Could not locate prompt text inside rendered prompt for {self.model_id}.")

        prefix_text, _suffix_text = rendered_prompt.split(prompt, 1)
        start = len(self._token_ids_for_text(prefix_text))
        end = len(self._token_ids_for_text(prefix_text + prompt))
        if end <= start:
            return []
        if end > len(token_ids):
            raise RuntimeError(f"Computed prompt span exceeds rendered token sequence for {self.model_id}.")
        return list(range(start, end))

    def _cache_names(self, include_attention: bool) -> list[str]:
        model_info = self.model_info()
        names = ["hook_embed"]
        layer_stage_hooks = self._layer_stage_hooks()
        for layer_index in range(model_info.layer_count):
            if include_attention:
                names.append(f"blocks.{layer_index}.attn.hook_pattern")
            names.extend(
                f"blocks.{layer_index}.{hook_name}" for hook_name in layer_stage_hooks.values()
            )
        return names

    def _stages_from_cache(self, cache: dict[str, torch.Tensor]) -> dict[int, dict[str, torch.Tensor]]:
        """Pull the captured stages out of the cache, keyed layer -> stage name."""
        model_info = self.model_info()
        embedding = cache.get("hook_embed")
        if embedding is None:
            raise RuntimeError(f"Missing hook_embed in cache for {self.model_id}")
        stages: dict[int, dict[str, torch.Tensor]] = {-1: {"embeddings": embedding[0]}}

        layer_stage_hooks = self._layer_stage_hooks()
        for layer_index in range(model_info.layer_count):
            layer_stages: dict[str, torch.Tensor] = {}
            for stage_id in model_info.stage_sequence:
                if stage_id == "embeddings":
                    continue
                hook_name = f"blocks.{layer_index}.{layer_stage_hooks[stage_id]}"
                tensor = cache.get(hook_name)
                if tensor is None:
                    raise RuntimeError(f"Missing {hook_name} in cache for {self.model_id}")
                layer_stages[stage_id] = tensor[0]
            stages[layer_index] = layer_stages

        return stages

    def _attentions_from_cache(self, cache: dict[str, torch.Tensor]) -> dict[int, torch.Tensor]:
        attentions: dict[int, torch.Tensor] = {}
        for layer_index in range(self.model_info().layer_count):
            hook_name = f"blocks.{layer_index}.attn.hook_pattern"
            tensor = cache.get(hook_name)
            if tensor is None:
                raise RuntimeError(f"Missing {hook_name} in cache for {self.model_id}")
            attentions[layer_index] = tensor[0]
        return attentions

    def _build_steps_from_cache(self, cache: dict[str, torch.Tensor], positions: list[int]) -> list[FlowStep]:
        model_info = self.model_info()
        position_tensor = torch.tensor(positions, dtype=torch.long)
        steps: list[FlowStep] = []
        step_index = 0

        embedding = cache.get("hook_embed")
        if embedding is None:
            raise RuntimeError(f"Missing hook_embed in cache for {self.model_id}")
        steps.append(
            self._build_step(
                step_index=step_index,
                layer_index=-1,
                stage_id="embeddings",
                tensor=embedding,
                positions=position_tensor,
            )
        )
        step_index += 1

        layer_stage_hooks = self._layer_stage_hooks()
        for layer_index in range(model_info.layer_count):
            for stage_id in model_info.stage_sequence:
                if stage_id == "embeddings":
                    continue
                hook_name = f"blocks.{layer_index}.{layer_stage_hooks[stage_id]}"
                tensor = cache.get(hook_name)
                if tensor is None:
                    raise RuntimeError(f"Missing {hook_name} in cache for {self.model_id}")
                steps.append(
                    self._build_step(
                        step_index=step_index,
                        layer_index=layer_index,
                        stage_id=stage_id,
                        tensor=tensor,
                        positions=position_tensor,
                    )
                )
                step_index += 1

        return steps

    def _build_step(
        self,
        step_index: int,
        layer_index: int,
        stage_id: str,
        tensor: torch.Tensor,
        positions: torch.Tensor,
    ) -> FlowStep:
        if tensor.ndim != 3:
            raise RuntimeError(f"Expected [batch, seq, hidden] tensor for {stage_id}, got {tuple(tensor.shape)}")

        field = tensor[0].detach().float().cpu().index_select(0, positions)
        scale = signed_scale(field)
        return FlowStep(
            step_index=step_index,
            layer_index=layer_index,
            stage_id=stage_id,
            stage_label=TL_STAGE_LABELS[stage_id],
            rows=int(field.shape[0]),
            cols=int(field.shape[1]),
            scale=round(scale, 6),
            encoded_field=encode_signed_field(field, scale),
        )



    def _project_hidden_to_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        config = self._model.cfg
        return simple_logit_lens(
            hidden,
            apply_norm=self._model.ln_final if config.normalization_type is not None else None,
            unembed=self._model.unembed,
            soft_cap=config.output_logits_soft_cap,
        )

    def _top_tokens_from_logits(self, logits: torch.Tensor) -> list[TopToken]:
        return top_logit_tokens(logits, self._display_token, TopToken)

    def _display_token(self, token_id: int) -> str:
        text = self._model.to_string([token_id])
        text = text.replace("\n", "\\n")
        return text if text else " "

    def _token_ids_for_text(self, text: str) -> list[int]:
        return self._model.to_tokens(text, move_to_device=False)[0].detach().cpu().tolist()

    def _stage_sequence(self) -> list[str]:
        if self._spec.parallel_attn_mlp:
            return PARALLEL_TL_STAGE_SEQUENCE.copy()
        return TL_STAGE_SEQUENCE.copy()

    def _layer_stage_hooks(self) -> dict[str, str]:
        if self._spec.parallel_attn_mlp:
            return PARALLEL_LAYER_STAGE_HOOKS
        return SEQUENTIAL_LAYER_STAGE_HOOKS

