from __future__ import annotations

import torch

from .types import FlowAnalysisResult, FlowStep, LayerAnalysis, TopToken, ModelInfo


class Activations:
    """Everything one prompt produced inside one model.

    Made fresh for every prompt and thrown away as soon as the caller is done
    with it. Nothing here is cached, and nothing is written to disk unless you
    ask for it separately.

    The tensors stay on whatever device the model used. Layer `-1` holds the
    token embeddings; layers `0` upwards are the real layers.
    """

    def __init__(
        self,
        *,
        model: ModelInfo,
        prompt: str,
        rendered_prompt: str,
        tokens: list[str],
        token_ids: list[int],
        prompt_token_mask: list[bool],
        positions: list[int],
        target_position: int,
        target_token: str,
        target_token_id: int,
        stages: dict[int, dict[str, torch.Tensor]],
        attentions: dict[int, torch.Tensor] | None = None,
        layer_logits: dict[int, torch.Tensor] | None = None,
        layer_top_tokens: dict[int, list[TopToken]] | None = None,
        steps: list[FlowStep] | None = None,
    ) -> None:
        self.model = model
        self.prompt = prompt
        self.rendered_prompt = rendered_prompt
        self.tokens = tokens
        self.token_ids = token_ids
        self.prompt_token_mask = prompt_token_mask
        self.positions = positions
        self.target_position = target_position
        self.target_token = target_token
        self.target_token_id = target_token_id
        self._stages = stages
        self._attentions = attentions
        self._layer_logits = layer_logits
        self._layer_top_tokens = layer_top_tokens or {}
        # Temporary. The small pictures the browser draws are built during the
        # run for now; they move out to the web layer in a later phase, at which
        # point this field goes away.
        self.steps = steps if steps is not None else []

    def stage(self, layer: int, name: str) -> torch.Tensor:
        """One stage of one layer, shaped [tokens, width]."""
        layer_stages = self._stages.get(layer)
        if layer_stages is None or name not in layer_stages:
            raise KeyError(f"No stage {name!r} captured for layer {layer}.")
        return layer_stages[name]

    def residual(self, layer: int) -> torch.Tensor:
        """The residual stream after this layer, shaped [tokens, width]."""
        return self.stage(layer, "resid_after_mlp")

    def embeddings(self) -> torch.Tensor:
        """The token embeddings, shaped [tokens, width]."""
        return self.stage(-1, "embeddings")

    def attention(self, layer: int) -> torch.Tensor | None:
        """Attention probabilities, shaped [heads, tokens, tokens].

        `None` when the run was not asked to capture attention.
        """
        if self._attentions is None:
            return None
        return self._attentions.get(layer)

    def stages_for(self, layer: int) -> dict[str, torch.Tensor]:
        """Every stage actually captured for this layer.

        Read this rather than the model's stage list. Pythia-style models run
        attention and the MLP side by side and so have no `resid_after_attn`;
        going by what was captured means no special case for them.
        """
        return dict(self._stages.get(layer, {}))

    def has_attention(self) -> bool:
        return self._attentions is not None

    def layer_logits(self, layer: int) -> torch.Tensor | None:
        """What this layer would predict next, read through the unembedding.

        Shaped `[vocab]`, at the last token only. `None` when the run did not
        compute it, or when the model cannot do it at all -- some models cap
        their final logits in a way that makes this meaningless.
        """
        if self._layer_logits is None:
            return None
        return self._layer_logits.get(layer)

    def layer_top_tokens(self, layer: int) -> list[TopToken]:
        """The most likely next tokens according to this layer. Empty if unknown."""
        return self._layer_top_tokens.get(layer, [])

    def has_logits(self) -> bool:
        return bool(self._layer_logits)

    def layer_numbers(self) -> list[int]:
        """The real layers, in order. Does not include the embeddings."""
        return sorted(layer for layer in self._stages if layer >= 0)

    def selected(self, values: torch.Tensor) -> torch.Tensor:
        """Cut a stage tensor down to the positions the metrics look at.

        Some models pad the prompt, so the tensors can be longer than the tokens
        actually being shown.
        """
        positions = torch.tensor(self.positions, dtype=torch.long)
        return values.detach().float().cpu().index_select(0, positions)

    def flow_result(self, layer_analysis: list[LayerAnalysis] | None = None) -> FlowAnalysisResult:
        """The shape the web layer and the log writer still expect."""
        return FlowAnalysisResult(
            model=self.model,
            tokens=self.tokens,
            hidden_width=self.model.layer_width,
            token_limit=len(self.tokens),
            token_limit_applied=False,
            steps=self.steps,
            visible_token_mask=self.prompt_token_mask,
            target_position=self.target_position,
            target_token_id=self.target_token_id,
            target_token=self.target_token,
            layer_analysis=layer_analysis or [],
        )

    def release(self) -> None:
        """Drop every tensor. Safe to call more than once."""
        self._stages = {}
        self._attentions = None
        self._layer_logits = None
        self._layer_top_tokens = {}
        self.steps = []
