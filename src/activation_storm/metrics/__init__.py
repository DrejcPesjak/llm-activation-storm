"""The metrics, and how to add one.

Every metric is a plain function: it says what it needs, it gets handed that one
tensor, and it returns one number. Importing this module registers the built-in
ones and then loads anything in `custom/`.

To add your own, write one file in `custom/`:

    from ..registry import metric

    @metric(name="my_metric", group="activation", label="My Metric", needs="residual")
    def my_metric(residual):        # [tokens, width]
        return float(residual.abs().mean())
"""

from __future__ import annotations

# Importing these registers the built-in metrics. Order matters only for the
# order they appear in, which registry.list_metrics() sorts anyway.
from . import activation, attention, contribution  # noqa: F401
from .custom import load_custom_metrics
from .registry import (  # noqa: F401
    MetricInfo,
    compute_metrics,
    grouped_metrics,
    list_metrics,
    metric,
    metric_names,
    needs_attention,
    needs_logits,
    to_layer_analysis,
)


CUSTOM_LOAD_ERRORS = load_custom_metrics()
for _module_name, _error in CUSTOM_LOAD_ERRORS:
    print(f"Skipped custom metric file {_module_name}.py: {_error}")
