# Activation Storm

![Activation Storm screenshot](img/activation-storm_screenshot_2026-07-31_13-46-02.webp)

Activation Storm is a local browser app for visualizing activations from a prompt as they move through an LLM layer by layer.

You enter a prompt, run one forward pass, and inspect the flow across the network. The top band shows the full model at once. The lower panel shows the currently selected layer-stage slice as a `tokens x hidden_dim` field. The timeline moves through layer computation steps, not generated output tokens.

The app now supports:
- custom `google/gemma-3-4b-it` handling for the low-VRAM Gemma 3 path
    - to add your own model, drop one file into `src/activation_storm/models/` named `custom_*.py`, exposing a `build_model_files()` function — nothing else needs editing
- a small TransformerLens-backed model set from the dropdown, including GPT-2, Pythia, Llama, Mistral, Qwen, Gemma 2, and Gemma 3 1B variants
    - can expand to all **237 models** in the `transformer-lens` [zoo](https://transformerlensorg.github.io/TransformerLens/generated/model_properties_table.html) (add string identifiers to `TL_MODEL_SPECS` in `src/activation_storm/models/transformer_lens.py`)
- eight per-layer metrics, drawn as panels and as layer-by-layer trends
    - to add your own metric, drop one file into `src/activation_storm/metrics/custom/` with a `@metric(name=..., group=..., label=..., needs=...)` function — nothing else needs editing

For each layer, the app captures:
- `embeddings` (once, before layer 0)
- `attn_out`
- `resid_after_attn`
- `mlp_out`
- `resid_after_mlp`

The UI supports:
- filtering by `Attn`, `Resid`, and `MLP`
- optionally including special/chat-wrapper tokens in the token axis
- stepping or playing through the captured layer-stage sequence

Setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch accelerate transformer-lens
pip install -e . --no-deps      # so `import activation_storm` works anywhere
```

Run the browser app:

```bash
activation-storm serve --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000`.

Run a prompt batch:

```bash
activation-storm batch prompts.txt \
  --model tl:qwen3-1.7b \
  --name sweep-1 \
  --log-dir logs
```

The prompt file is one prompt per line. Blank lines and lines starting with
`#` are skipped. Add `--save-activations` only when the large raw tensor files
are needed.

Notes:
- this visualizes activations only, not weights
- practical prompt length is still limited by model context and available memory

## From Python

The same thing from a script or a notebook, with finer control. The web page
cannot hand you a tensor; this can.

```python
import activation_storm as storm

storm.list_models()                        # loads nothing
storm.load_model("tl:gpt2-small")          # slow, once

acts = storm.run_prompt("The capital of France is")
acts.residual(5)                           # a real tensor, do your own maths
acts.attention(5)[3]                       # the 4th head of layer 5
acts.tokens

numbers = storm.compute_metrics(acts)
storm.save_run(numbers, log_dir="logs")               # just the metric numbers
storm.save_run(numbers, log_dir="logs",
               activations=acts)                      # metric numbers and activation tensors

acts.release()
storm.unload_model()
```

Or, when you only want the metric numbers:

```python
numbers = storm.analyze("tl:gpt2-small", "The capital of France is", log=True)
```

Saved runs read back with `storm.read_runs("logs")`, which needs no model and no
torch — the same call the compare page uses.

Comparisons use the same depth alignment as the page and are notebook-friendly:

```python
runs = storm.read_runs("logs")
comparison = storm.compare_runs(runs[:3], mode="average")
comparison.table("kurtosis")       # plain depth/mean/spread lists
comparison.to_dataframe()          # one row per metric and depth
comparison.plot("kurtosis")        # requires matplotlib
```

Raw activations are written as `.npz` in float16 and are large: roughly 13 MB
per prompt for a 3B model on a short prompt, so it is never the default.

## Notebooks

The [`notebooks`](notebooks) folder contains three ready-to-run examples:

- [`01_simple_library_usage.ipynb`](notebooks/01_simple_library_usage.ipynb) —
  the one-call API and the same analysis as five explicit library calls
- [`02_advanced_library_usage.ipynb`](notebooks/02_advanced_library_usage.ipynb) —
  tensor inspection, all custom metric input types, saving, reading, and
  comparing
- [`03_dashboard_from_notebook.ipynb`](notebooks/03_dashboard_from_notebook.ipynb) —
  run the dashboard inside a local Jupyter or Google Colab kernel

## Compare Runs

![Compare Runs screenshot](img/compare-runs_screenshot_2026-07-31_13-46-45.webp)

Activation Storm also includes a second dashboard for working from previously
logged prompt runs instead of a live forward pass.

It lets you:
- inspect another flat log folder without restarting the server
- reload logged runs without refreshing the page
- sort and filter runs by model, layer count, prompt, prompt mode, batch, and recency
- aggregate multiple runs from one model
- compare two runs or two averaged groups on a relative-depth axis, including
  the B − A difference

Open it at `http://127.0.0.1:8000/compare` while the local server is running.
