# Activation Storm — Target Design

An implementation spec. Read `design-constraints.md` first for the reasoning behind
these choices.

Nothing here is built yet. This describes what to build.

---

## 1. Overview

Activation Storm lets you run one prompt through a language model and look at what
happens inside it, layer by layer.

The system has **two halves that only meet at a file format**:

```
   MAKING RUNS  ──────►  log files (.jsonl)  ──────►  LOOKING AT RUNS
   needs a GPU and                                   needs nothing but
   the model loaded                                  the files
```

The right half never loads a model. That is what lets you run a batch job on a cluster,
copy the log files to your laptop, and compare them there.

---

## 2. The five parts and how you start them

| Part | What it is | How you start it |
|---|---|---|
| **Core** | All the inside code | You don't. Other parts import it. |
| **Python library** | 12 functions we promise to keep working | `import activation_storm as storm` |
| **Command line** | Two commands | `activation-storm serve` / `activation-storm batch` |
| **Web API** | HTTP routes for the browser. **Private.** | Started by `serve` |
| **Web pages** | Two browser pages | `localhost:8000` and `localhost:8000/compare` |

What each part promises:

| Part | Promise |
|---|---|
| Core | None. Changes freely. Do not import directly. |
| Library | The 12 functions keep working. Documented. |
| Command line | Two commands keep working. |
| Web API | Nothing. Private to our own pages. |
| Log file format | Stays readable, or gets a version number so old files still open. |

### The library is not separate code

There is no library folder and no wrapper layer. `__init__.py` is a list of imports,
about fifteen lines, naming which existing functions are public:

```python
from .running import load_model, unload_model, run_prompt, current_model, \
                     model_architecture, list_models
from .metrics.registry import compute_metrics, list_metrics
from .saving import save_run, read_runs
from .comparing import compare_runs
from .shortcut import analyze

__all__ = ["list_models", "load_model", "unload_model", "current_model",
           "model_architecture", "run_prompt", "compute_metrics", "list_metrics",
           "save_run", "read_runs", "compare_runs", "analyze"]
```

"Core" is the same files, minus what is in `__all__`. The only difference is that
`__all__` is documented and kept working, and everything else can change whenever.

### Only two commands

The test for whether something deserves a command: **it must finish its whole job in one
process.** `load-model`, `run-prompt` and `unload` fail that test — each call would
reload the model from scratch — so they stay library-only.

`list-models` was considered and rejected: not worth a command.

A `compare` command that writes comparison numbers to CSV without opening a browser is a
**possible future extension**. Not planned, not soon. **Do not build it now.**

---

## 3. System diagram

```
  WHO STARTS THINGS
  ┌──────────────────────────┐   ┌────────────────────────────────────┐
  │ activation-storm serve   │   │ your own script or notebook        │
  │ activation-storm batch   │   │   import activation_storm as storm │
  └───────────┬──────────────┘   └──────────────────┬─────────────────┘
              │                                     │
              ▼                                     │
  ┌────────────────────────────┐                    │
  │ web/                       │                    │
  │  server.py  starts server  │                    │
  │  routes.py  request → call │                    │
  │             ALSO: numbers  │                    │
  │             → tiny picture │                    │
  │  pages/     2 HTML pages   │                    │
  └───────────┬────────────────┘                    │
              │ 9 routes, private                   │
              └──────────────┬──────────────────────┘
                             ▼
  ╔═════════════════════════════════════════════════════════════════════╗
  ║  THE PUBLIC LIBRARY   activation_storm/__init__.py                  ║
  ║                                                                     ║
  ║   list_models()          what can I run                             ║
  ║   load_model(name)       put it in memory (slow, explicit)          ║
  ║   unload_model()         free the memory                            ║
  ║   current_model()        what is loaded right now                   ║
  ║   model_architecture()   the print(model) text                      ║
  ║   run_prompt(text)       run it, give me the activations            ║
  ║   compute_metrics(acts)  turn activations into numbers              ║
  ║   list_metrics()         what metrics exist                         ║
  ║   save_run(...)          write a log line (+ optional tensors)      ║
  ║   read_runs(folder)      read log files back                        ║
  ║   compare_runs(...)      average / compare saved runs               ║
  ║                                                                     ║
  ║   analyze(model, text)   shortcut: load + run + metrics + save      ║
  ╚═══════╤═════════════════════════════════════════════╤═══════════════╝
          │                                             │
   ═══════╪══════ LEFT HALF: needs a model ═════        │ ══ RIGHT HALF ══
          │                                             │   no model needed
          ▼                                             │
  ┌──────────────────────┐   ┌────────────────────────┐ │
  │ models/              │   │ loaded_model.py        │ │
  │  base.py   the rules │◄──┤ remembers which model  │ │
  │  find.py   finds all │   │ is in memory. loading  │ │
  │  transformer_lens.py │   │ a new one unloads the  │ │
  │  gemma3_small.py     │   │ old one first          │ │
  │                      │   └────────────────────────┘ │
  │  ← add a new file    │                              │
  │    here to add       │                              │
  │    your own model    │                              │
  └──────────┬───────────┘                              │
             │ run_prompt()                             │
             ▼                                          │
     ┌─────────────────────┐                            │
     │  Activations        │   Made fresh each time.    │
     │   per layer:        │   Not saved unless asked.  │
     │    residual, attn,  │   Not kept between calls.  │
     │    mlp, attn probs, │   Thrown away when the     │
     │    layer logits     │   function that made it    │
     │   tokens            │   finishes.                │
     └───┬────────┬────┬───┘                            │
         │        │    │                                │
         ▼        ▼    └──────────────┐                 │
  ┌────────────┐  ┌──────────────────┐│                 │
  │ web/       │  │ metrics/         ││                 │
  │  routes.py │  │  registry.py     ││                 │
  │  → picture │  │  activation.py   ││                 │
  │    for the │  │  attention.py    ││                 │
  │    browser │  │  contribution.py ││                 │
  └────────────┘  │  custom/  ← user ││                 │
                  │     metrics, one ││                 │
                  │     file each    ││                 │
                  └────────┬─────────┘│                 │
                           ▼          │ (only if        │
                  ┌────────────────┐  │  activations    │
                  │ metric numbers │  │  are passed in) │
                  │   small, ~KB   │  │                 │
                  └────────┬───────┘  │                 │
                           ▼          ▼                 │
                   ┌──────────────────────┐             │
                   │ saving.py            │             │
                   │  metrics → .jsonl    │             │
                   │  tensors → .npz      │             │
                   │  reads them back     │─────────────┤
                   │  owns both formats   │             │
                   └────────┬─────────────┘             ▼
                            │                 ┌────────────────────┐
                            ▼                 │ comparing.py       │
        logs/                       ═════════►│  maths only:       │
          metrics_<date>.jsonl                │  same depth scale, │
          metrics_<date>_<batch>.jsonl        │  averages, diffs   │
          activations/*.npz                   │  (JS draws lines)  │
        ONE flat folder                       └────────────────────┘
```

---

## 4. Folder layout

```
src/activation_storm/
  __init__.py            the public library — re-exports the 12 functions
  descriptions.py        small plain data objects shared everywhere
  activations.py         the Activations object
  running.py             loads models, runs prompts (uses models/)
  loaded_model.py        remembers which model is in memory
  models/
    base.py              what every model file must provide
    find.py              finds all model files, builds the name list
    transformer_lens.py  the ~19 stock models  → names start with "tl:"
    gemma3_small.py      Gemma 3 with the vision part removed → "custom:"
  metrics/
    registry.py          the list of metrics, and how to add one
    activation.py        variance, kurtosis, top energy share, participation ratio
    attention.py         mean entropy, sink mass, sink head ratio
    contribution.py      logit shift rms
    custom/              user-written metrics, one file each (see section 8)
  saving.py              writes and reads log files and tensor files
  comparing.py           averages and compares saved runs — maths only, no drawing
  cli.py                 the two commands
  web/
    server.py            starts the web server
    routes.py            turns web requests into library calls,
                         AND turns activation numbers into small pictures
                         (~45 lines; not worth its own file)
    pages/
      run.html
      compare.html
      run.js
      compare.js
      style.css
tests/
```

**Import rules, enforced by review:**
- `comparing.py` and `saving.py` must not import torch or anything in `models/`.
- `metrics/` must not import `models/`.
- `web/` may import the library. Nothing in the library may import `web/`.
- Nothing may import `cli.py`.

---

## 5. Data objects

All plain frozen dataclasses unless noted. In `descriptions.py`.

### ModelDescription

```python
@dataclass(frozen=True)
class ModelDescription:
    name: str            # "tl:gpt2-small" or "custom:gemma-3-4b-it"
    label: str           # "GPT-2 Small"
    source: str          # "tl" or "custom"
    layer_count: int
    layer_width: int
    stage_names: list[str]   # see below
    prompt_style: str        # "plain" or "chat"
    default_prompt: str
```

Must be available **without loading the model**.

### Stage names

```python
["embeddings", "attn_out", "resid_after_attn", "mlp_out", "resid_after_mlp"]
```

Pythia-style models (parallel attention and MLP) have no real `resid_after_attn`. They
use the shorter list:

```python
["embeddings", "attn_out", "mlp_out", "resid_after_mlp"]
```

Never invent a fake stage. Code that walks stages must read `stage_names`, not assume.

`"embeddings"` belongs to layer `-1`. All other stages belong to layers `0 .. n-1`.

### Activations

Not frozen. Holds tensors. Made by `run_prompt()`.

```python
class Activations:
    model: ModelDescription
    prompt: str                  # what the user typed
    rendered_prompt: str         # after the chat template, if any
    tokens: list[str]            # display strings, newlines shown as \n
    token_ids: list[int]
    prompt_token_mask: list[bool]  # True where the token is the user's own text
    target_position: int           # index of the last token
    target_token: str
    target_token_id: int

    def stage(self, layer: int, name: str) -> Tensor:   # [tokens, width]
    def residual(self, layer: int) -> Tensor:           # short for "resid_after_mlp"
    def attention(self, layer: int) -> Tensor | None:   # [heads, tokens, tokens]
    def layer_logits(self, layer: int) -> Tensor:       # [vocab], logit-lens output
    def embeddings(self) -> Tensor:                     # [tokens, width]
    def release(self) -> None:                          # drop all tensors
```

Rules:
- Tensors stay on whatever device the model used. Do not force them to CPU.
- `layer_logits` is filled in by the model file, not by the metrics code — projecting a
  hidden state to logits needs the model's final norm and unembedding matrix, which only
  the model file has. Cost is about 2.4 ms per layer, which is fine.
- `attention()` returns `None` if the run was asked for without attention.
- `release()` is called automatically by `analyze()`. A library user who calls
  `run_prompt()` directly owns the object and should call `release()` or let it go out of
  scope.

### RunMetrics

```python
@dataclass(frozen=True)
class LayerNumbers:
    layer: int
    metrics: dict[str, float]        # metric name → value, flat
    top_tokens: list[TopToken]       # 10 most likely next tokens at this layer

@dataclass(frozen=True)
class TopToken:
    token_id: int
    token: str
    logit: float

@dataclass(frozen=True)
class RunMetrics:
    model: ModelDescription
    prompt: str
    rendered_prompt: str
    tokens: list[str]
    prompt_token_mask: list[bool]
    target_position: int
    target_token: str
    target_token_id: int
    layers: list[LayerNumbers]
```

`metrics` is a **flat dictionary**, not fixed fields. This is what lets new metrics be
added later without changing this class or breaking old log files.

### SavedRun

One line read back from a log file. In `saving.py`.

```python
@dataclass(frozen=True)
class SavedRun:
    run_id: str          # "<filename>:<line number>"
    log_file: str
    timestamp: str
    source: str          # "gui" | "batch" | "library"
    batch_id: str | None
    model_name: str
    model_label: str
    layer_count: int
    prompt: str
    target_token: str
    layers: list[LayerNumbers]
    activations_file: str | None
```

`run_id` stays `"<filename>:<line number>"` because the log folder is flat — there are no
subfolders to make filenames ambiguous.

`source` and `batch_id` are what the compare page filters by. They are fields rather than
folder names on purpose: the browser cannot see the filesystem, so it can only group by
what Python puts in the JSON — and the batch identity has to survive the files being
copied off a cluster and merged into one folder.

---

## 6. The public library

In `__init__.py`. These eleven functions plus `analyze` are the whole promised surface.

```python
def list_models() -> list[ModelDescription]
def load_model(name: str) -> ModelDescription
def unload_model() -> None
def current_model() -> ModelDescription | None
def model_architecture() -> str

def run_prompt(
    prompt: str,
    *,
    include_attention: bool = True,
) -> Activations

def compute_metrics(acts: Activations) -> RunMetrics
def list_metrics() -> list[MetricInfo]

def save_run(
    metrics: RunMetrics,
    *,
    log_dir: str | Path = "logs",
    activations: Activations | None = None,
    save_attention: bool = False,
    source: str = "library",         # "gui" | "batch" | "library"
    batch_id: str | None = None,     # batch name, or None
) -> Path

def read_runs(log_dir: str | Path) -> list[SavedRun]

def compare_runs(
    runs: list[SavedRun],
    mode: str,                       # see comparing.py
    group_b: list[SavedRun] | None = None,
) -> Comparison
```

`list_models()` stays a library function. Only the *command line* version of it was
dropped.

And the shortcut:

```python
def analyze(
    model: str,
    prompt: str,
    *,
    log: bool = False,
    log_dir: str | Path = "logs",
    save_activations: bool = False,
) -> RunMetrics
```

`analyze` does: `load_model` (if needed) → `run_prompt` → `compute_metrics` →
`save_run` (if `log`) → `release`.

### What a library session looks like

```python
import activation_storm as storm

storm.list_models()
# [ModelDescription(name='tl:gpt2-small', ...), ..., name='custom:gemma-3-4b-it']

storm.load_model("tl:gpt2-small")          # slow, once, on purpose

acts = storm.run_prompt("The capital of France is")

acts.residual(layer=5)                     # real tensor, do your own maths
acts.attention(layer=5)
acts.tokens

numbers = storm.compute_metrics(acts)
mine    = my_function(acts.residual(5))

storm.save_run(numbers, log_dir="logs")            # metrics only
storm.save_run(numbers, log_dir="logs",
               activations=acts)                    # metrics + tensors

acts.release()
storm.unload_model()
```

Note the library is **more fine-grained than the web app**. The web app cannot hand a
tensor over HTTP, so it only uses the coarse path. The library is not a wrapper around
the API — it is the other way around.

---

## 7. Adding a model

Drop one file into `models/`, named `custom_*.py`. Nothing else.

```python
# models/custom_my_finetune.py
from .base import ModelFile

class MyFinetune(ModelFile):
    model_id = "my-finetune"      # becomes "custom:my-finetune"
    label = "My Fine-tune"

    def describe(self) -> ModelDescription: ...
    def load(self) -> None: ...
    def unload(self) -> None: ...
    def architecture_text(self) -> str: ...
    def run(self, prompt: str, *, include_attention: bool) -> Activations: ...


def build_model_files():
    return [(MyFinetune.model_id, lambda loaded, name: MyFinetune(loaded, name))]
```

`models/base.py` defines `ModelFile` with those five methods and nothing else.

The `custom_` prefix is the rule, not a suggestion: a file without it is never looked at.
The `build_model_files()` function is how the file hands its models over — a
`custom_*.py` without one is reported by name and skipped, rather than silently doing
nothing.

`models/find.py`:
- imports every `custom_*.py` in `models/`, each one on its own, so a broken file cannot
  stop the others
- takes what each one's `build_model_files()` returns
- adds the prefix: only `transformer_lens.py` is built in and gets `tl:`; everything
  found this way gets `custom:`, including the Gemma file that ships with the app
- raises a clear error if two files claim the same name

Rules for `describe()`:
- must not load weights
- `transformer_lens.py` reads from a hand-edited list of specs, kept easy to edit
- `custom_gemma3_novision.py` may read the model config (cheap), but not the weights

Rules for `run()`:
- one forward pass only
- fill in `layer_logits` for every layer
- return tensors on the model's device
- raise `ValueError` for an empty prompt

---

## 8. Metrics

Models use the adapter pattern because they are objects with a life: load, run, unload,
hold weights. **Metrics are not adapters.** A metric is a plain function — numbers in,
one number out. So metrics use a **registry of functions**. No classes.

### The standard input: a plain tensor, never a complex object

Each metric declares what it needs, and receives exactly that. Nobody writing a metric
has to learn an object model.

| `needs` | the function receives |
|---|---|
| `"residual"` | `[tokens, width]` — that layer's residual values |
| `"attention"` | `[heads, tokens, tokens]` — that layer's attention probabilities |
| `"logits"` | `[vocab]` — logit-lens output at the last token |
| `"logits_pair"` | two `[vocab]` tensors: this layer's and the previous layer's |

These four cover all eight metrics that exist today. If something in future needs
different input, **add a fifth kind of `needs`.** Do not start passing the whole
`Activations` object into metric functions.

### `metrics/registry.py`

```python
@metric(name="kurtosis", group="activation", label="Kurtosis", needs="residual")
def kurtosis(residual):           # [tokens, width]
    ...

@metric(name="sink_mass", group="attention", label="Sink Mass", needs="attention")
def sink_mass(attention):         # [heads, tokens, tokens]
    ...

@metric(name="logit_shift_rms", group="contribution", label="Logit Shift RMS",
        needs="logits_pair")
def logit_shift_rms(current, previous):
    ...
```

`MetricInfo` holds `name`, `group`, `label`, `needs`. Groups are `"activation"`,
`"attention"`, `"contribution"` for now.

`compute_metrics()` walks layers in order, and for each layer walks the registry, handing
each function the tensor it asked for. It keeps the previous layer's logits as it goes,
for `"logits_pair"`.

**Useful side effect:** before running, check whether any registered metric declares
`"attention"`. If none does, skip capturing attention patterns entirely.

This registry is **the single place** metric names are declared. The log file, the
compare page's metric list, and the run page's panels all read from it. That replaces
today's four separate copies.

The current eight metrics move over unchanged:

| name | group | needs |
|---|---|---|
| `layer_variance`, `kurtosis`, `top_energy_share`, `participation_ratio` | activation | `residual` |
| `mean_entropy`, `sink_mass`, `sink_head_ratio` | attention | `attention` |
| `logit_shift_rms` | contribution | `logits_pair` |

Note: `compute_attention_entropy_metrics` currently returns three values at once. Split
it into three separate registered metrics.

### `metrics/custom/` — user-written metrics

One file per metric:

```
metrics/custom/
  my_sparsity.py
  entropy_ratio.py
```

- Adding a metric = write one file. Deleting = delete the file.
- Each file is imported inside a `try`/`except`. A broken file records its error and is
  reported next to its name in the UI; **all other metrics keep working.**
- They reload by themselves next session, because the files are simply there.

This was chosen over appending user code to one shared file, where one typo would break
every custom metric and removing one would mean editing text.

### The future "write a metric in the dashboard" feature

Not built now. When it is, it does exactly one thing: save what the user typed to
`metrics/custom/<name>.py` and reload the registry.

**Security note, decided deliberately:** that feature runs code typed into a browser box,
with the full rights of the Python process. This is acceptable for a local single-user
tool, but the server **must stay bound to `127.0.0.1`**. Never bind to `0.0.0.0`.

Building the registry and the `needs` contract now is what stops this feature from
needing another rewrite later.

---

## 9. Saving

### Folder layout — one flat folder

There are **no subfolders**, with one exception: `activations/`, because hundreds of
`.npz` files next to the log files would be unpleasant.

```
logs/
  metrics_2026-07-29_10-04.jsonl        normal runs (gui, notebook), appended to
  metrics_2026-07-29_sweep-1.jsonl      strictly and only the batch called "sweep-1"
  activations/
    run_2026-07-29_10-04-11_0001.npz
    sweep-1_0001.npz
```

Naming rules:
- Normal runs append to `metrics_<YYYY-MM-DD_HH-MM>.jsonl`, one file per server session,
  as today.
- A batch writes its own file, `metrics_<YYYY-MM-DD>_<batch name>.jsonl`, containing
  nothing but that batch.
- Activation files are `run_<timestamp>_<n>.npz`, or `<batch name>_<n>.npz` if they came
  from a batch.

The batch name also goes **inside** each record as `batch_id`. That looks like
repetition and is deliberate: files get copied off clusters and merged into other
folders, and the batch identity has to survive that. See section 5.

### Metrics file — `logs/metrics_<...>.jsonl`

One JSON object per line, one line per prompt.

```json
{
  "format_version": 2,
  "timestamp": "2026-07-29T10:04:11",
  "source": "gui",              // "gui" | "batch" | "library"
  "batch_id": null,             // batch name, or null. What the compare page filters by.
  "model": {
    "name": "tl:gpt2-small",
    "label": "GPT-2 Small",
    "source": "tl",
    "layer_count": 12,
    "layer_width": 768,
    "stage_names": ["embeddings", "attn_out", "resid_after_attn", "mlp_out", "resid_after_mlp"],
    "prompt_style": "plain"
  },
  "prompt": {
    "text": "The capital of France is",
    "rendered": "The capital of France is",
    "tokens": ["The", " capital", " of", " France", " is"],
    "prompt_token_mask": [true, true, true, true, true],
    "target_position": 4,
    "target_token": " is",
    "target_token_id": 318
  },
  "layers": [
    {
      "layer": 0,
      "metrics": {"layer_variance": 1.234, "kurtosis": 3.41, "top_energy_share": 0.07,
                  "participation_ratio": 5.8, "mean_entropy": 2.11, "sink_mass": 0.31,
                  "sink_head_ratio": 0.25, "logit_shift_rms": 0.44},
      "top_tokens": [{"token_id": 262, "token": " the", "logit": 12.3}]
    }
  ],
  "activations_file": null
}
```

Key points:
- `metrics` is flat. New metrics just appear as new keys. Old files keep working.
- `activations_file` is a path relative to the log folder, or `null`.

**Reading old files.** The 15 existing files have no `format_version` and use nested
metric groups (`activation_metrics`, `attention_metrics`, `contribution_metrics`).
`saving.read_runs()` must detect this and flatten it into the same `SavedRun` shape, so
the compare page keeps working on old logs. Do not migrate the files on disk.

### Tensor file — `logs/activations/run_<YYYY-MM-DD_HH-MM-SS>_<n>.npz`

Written only when `save_run(..., activations=acts)` is passed.

- numpy `.npz`, compressed off (speed over size)
- everything cast to **float16**
- array keys:
  - `"embeddings"` → `[tokens, width]`
  - `"L00.attn_out"`, `"L00.resid_after_attn"`, ... → `[tokens, width]`
  - `"L00.attention"` → `[heads, tokens, tokens]`, **only if `save_attention=True`**
- the matching jsonl line gets `"activations_file": "activations/run_....npz"`

**Sizes, so nobody is surprised.** Roughly, for a 20-token prompt:

| model | stages only | with attention |
|---|---|---|
| gpt2-small (12 layers, 768) | ~1.5 MB | ~1.6 MB |
| Llama-3.2-3B (28 layers, 3072) | ~13 MB | ~14 MB |

At 200 tokens the 3B model is about 130 MB per prompt with stages only, and about
190 MB with attention. A 500-prompt batch with activations on is therefore tens of
gigabytes. This is why it is off by default and why the GUI checkbox should sit next to
a size warning.

### Reading

`read_runs(folder)` reads every `metrics_*.jsonl` in one flat folder. No recursion, no
subfolder rules. Grouping and filtering come from the `source` and `batch_id` fields
inside the records, never from file paths.

---

## 10. Comparing

`comparing.py`. No torch, no model code.

```python
def compare_runs(runs, mode, group_b=None) -> Comparison
```

Modes, unchanged from today's behaviour:

| mode | meaning |
|---|---|
| `"average"` | average the selected runs together |
| `"two_runs"` | exactly two runs, side by side plus the difference |
| `"two_groups"` | two sets of runs, each averaged, plus the difference |

How it works:
- each run's layers are placed on a **relative depth** scale from 0 to 1, so models with
  different layer counts can be compared: `depth = layer / (layer_count - 1)`
- every run is resampled onto a fixed 101-point grid by straight-line interpolation
- mean and standard deviation are taken across runs at each grid point
- for the difference modes: `group_b mean − group_a mean` at each point

Rules:
- all runs in one group must come from the same model — raise `ValueError` otherwise
- missing metric keys become `NaN` and are skipped in the averaging, not treated as zero
- comparisons are **never saved**. They are computed on demand each time.

### Python does the maths, JavaScript draws the lines

Fixed split, no exceptions:

- **Python** returns arrays of numbers: for each metric, 101 depth points with a mean, a
  spread, and where relevant a difference.
- **JavaScript** turns those numbers into pixel positions and draws lines. No maths
  beyond scaling.

The maths is not in JavaScript because `compare_runs()` has to work from a notebook. If
the averaging lived in the browser it would only ever work in the browser.

### Using the result from a notebook

`Comparison` gets three small built-in helpers. These are part of the library, **not an
optional extra package**:

```python
result = storm.compare_runs(runs, mode="average")

result.table("kurtosis")
# {"depth": [0.0, 0.01, ...], "mean": [...], "spread": [...]}
# plain lists. no dependencies at all.

result.to_dataframe()
# a pandas table, one row per (metric, depth)
# pandas is already installed here — it comes with `datasets`

result.plot("kurtosis")
# a very simple line chart
```

**Keep all three minimal on purpose.** They are for a quick look. Anyone who wants a
good-looking figure takes `table()` or `to_dataframe()` and draws it themselves.

One practical note: **matplotlib is not installed in `.test-env`.** So `plot()` imports
it inside the function body and, if it is missing, raises one clear line telling the user
to install it. It must never become a requirement for using the rest of the library.
`table()` and `to_dataframe()` always work.

---

## 11. Web API

Private. Only our two pages call it. Nine routes.

### Pages and files

```
GET /                    → pages/run.html
GET /compare             → pages/compare.html
GET /static/<file>       → pages/<file>, path checked to stay inside the folder
```

### Run page routes

```
GET /api/models
  → {"models": [ModelDescription...], "loaded": "tl:gpt2-small" | null}

POST /api/model/load     {"name": "tl:gpt2-small"}
  → {"status": "ready", "model": {...}}
  Blocks until the model is in memory. Can take minutes.

POST /api/model/unload
  → {"status": "empty"}

GET /api/model/architecture
  → {"model": {...}, "text": "GPT2LMHeadModel(\n  ..."}
  Uses the already-loaded model. Returns 400 if nothing is loaded.

POST /api/analyze
  {"prompt": "...", "save": false, "save_activations": false}
  → {
      "model": {...},
      "tokens": [...],
      "prompt_token_mask": [...],
      "target_position": 4,
      "target_token": " is",
      "steps": [ {"step_index":0, "layer":-1, "stage":"embeddings",
                  "stage_label":"EMB", "rows":5, "cols":768,
                  "scale":1.234, "pixels":"<base64>"} ],
      "layers": [ {"layer":0, "metrics":{...}, "top_tokens":[...]} ],
      "metric_catalog": [ {"group":"activation", "label":"Activation Metrics",
                           "metrics":[{"name":"kurtosis","label":"Kurtosis"}]} ],
      "saved_to": "logs/metrics_2026-07-29_10-04.jsonl" | null
    }
  Returns 400 if no model is loaded.
```

### Compare page routes

```
GET  /api/runs?dir=logs
  → {"runs": [SavedRun summaries...]}
  Reads one flat folder, no recursion.
  Each summary carries "source" and "batch_id", which is what the page's
  batch filter dropdown is built from — the browser cannot see the
  filesystem, so it can only group by fields Python sends it.

POST /api/compare
  {"dir": "logs", "mode": "average",
   "run_ids": [...], "group_b_run_ids": [...]}
  → {"mode": ..., "metric_catalog": [...],
     "group_a": {...}, "group_b": {...}, "difference": {...}}
```

### Errors

`ValueError` → 400 with `{"error": "..."}`. Anything else → 500 with the message, and
the traceback printed to the terminal.

### Making pictures — inside `web/routes.py`

This does **not** get its own file. The encode helper is about fifteen lines and the loop
that walks layers × stages and builds the step list is about thirty. Forty-five lines
does not earn a module. Split it out only if `routes.py` passes roughly two hundred
lines.

It is display-only. Nothing ever reads these numbers back.

```python
def to_picture(field: Tensor) -> tuple[float, str]:
    scale = quantile(abs(field), 0.995)          # 1.0 if that is ~0
    clamped = clamp(field / scale, -1, 1)
    bytes_ = round((clamped + 1) * 127.5).to(uint8)
    return scale, base64(bytes_)
```

Rows are tokens, columns are hidden dimensions, row-major. The browser turns each byte
back into a value with `value = byte / 127.5 - 1` and colours it.

**Do not assume the input is on the CPU.** This is the slowest part of an analysis
(about 4 seconds for a 3B model on a 200-token prompt, four times the cost of all the
metrics together). The likely optimisation later is to do the clamp and cast on the GPU
and move only uint8 across, so keep the function able to take a GPU tensor.

---

## 12. How the run page behaves

Buttons: a model dropdown, **Load model**, **Unload**, a prompt box, **Analyze flow**,
and a checkbox **Save this run** with a sub-checkbox **Also save raw activations**.

**Changing the dropdown does nothing at all.** It only changes the selection. This is
deliberate: if picking from the menu loaded a model, clicking around or a single misclick
would load and unload models back to back and freeze the machine.

States:

| State | Dropdown | Load | Unload | Analyze | Overlay |
|---|---|---|---|---|---|
| nothing loaded | on | on | off | on | — |
| loading | off | off | off | off | "Loading model…" |
| ready | on | on | on | on | — |
| running a prompt | off | off | off | off | "Running prompt…" |

- **Analyze** with no model loaded, or with a different model selected than the one
  loaded: it loads first, then runs. Still one deliberate click, so no thrashing.
- The overlay is a blurred layer over the page with the status text on it.

One request, one forward pass. The activation pictures and the metrics arrive together.

---

## 12b. How the compare page behaves

It never loads a model. It reads log files, asks Python to do the maths, and draws lines.

Controls: a folder box (default `logs`), a run list with filters, a mode picker
(average / two runs / two groups), and a **Run analysis** button. Nothing is computed
until that button is clicked.

Filters on the run list: model, prompt, recency — and **batch**, which is new. The batch
dropdown is filled from the distinct `batch_id` values in the `/api/runs` response, plus
an entry for runs with no batch.

Because batch is a field rather than a folder, "compare batch A against batch B" needs no
new code: filter to batch A for group A, batch B for group B, and use the existing
**two groups** mode.

Drawing is plain JavaScript over the numbers Python returns. No maths in the browser
beyond scaling values to pixel positions.

---

## 13. Flows

### Using the Python library

```
 your code                library              model file
    │                        │                      │
    ├─ load_model("tl:...")─►│  unload old one      │
    │                        ├─────────────────────►│ load weights, 10s–2min
    │◄───────────────────────┤◄─────────────────────┤
    │                        │                      │
    ├─ run_prompt("...")────►├─────────────────────►│ ONE forward pass
    │◄──── Activations ──────┤◄─────────────────────┤
    │                        │                      │
    ├─ acts.residual(5) ─────┤   real tensor, yours to use
    │                        │
    ├─ compute_metrics(acts)►│   walks the metric registry
    │◄──── RunMetrics ───────┤
    │                        │
    ├─ save_run(m, acts) ───►│   .jsonl (+ .npz if activations passed)
    │                        │
    ├─ acts.release() ───────┤   tensors gone
    └─ unload_model() ───────┤   GPU free
```

### Using the run page

```
 browser              routes.py            library           model file
   │                     │                    │                  │
   │  (user picks from the dropdown — nothing happens)            │
   │                     │                    │                  │
   │ click "Load model"  │                    │                  │
   ├────────────────────►│ load_model(name)   │                  │
   │                     ├───────────────────►│ unload old one   │
   │                     │                    ├─────────────────►│
   │                     │                    │  load weights    │
   │   [blurred overlay: "loading model…"]    │  10 sec – 2 min  │
   │   {"status":"ready"}│                    │                  │
   │◄────────────────────┤◄───────────────────┤◄─────────────────┤
   │                     │                    │                  │
   │ click "Analyze flow"│                    │                  │
   ├────────────────────►│ run_prompt(text)   │                  │
   │                     ├───────────────────►│                  │
   │                     │                    ├─────────────────►│
   │                     │                    │   ONE forward run│
   │                     │                    │◄─────────────────┤
   │                     │                    │   Activations    │
   │                     │ compute_metrics()  │                  │
   │                     │ save_run() if the box is ticked       │
   │                     │ image.to_picture() for each stage     │
   │◄────────────────────┤◄───────────────────┤                  │
   │ {steps, layers}     │      Activations released here        │
   │ [draw canvas + panels]                   │                  │
```

Nothing is kept on the server after the response is sent, except the loaded model.

### Using the compare page

```
 browser           routes.py          library         saving.py    comparing.py
   │                  │                  │                 │             │
   │ open /compare    │                  │                 │             │
   │ GET /api/runs    │                  │                 │             │
   ├─────────────────►├─────────────────►├────────────────►│ read files  │
   │◄─────────────────┤◄─────────────────┤◄────────────────┤             │
   │ [pick runs, pick a mode]            │                 │             │
   │                  │                  │                 │             │
   │ click "Run analysis"                │                 │             │
   ├─────────────────►├─────────────────►├────────────────►├────────────►│
   │                  │                  │                 │  same depth │
   │                  │                  │                 │  scale,     │
   │                  │                  │                 │  average,   │
   │◄─────────────────┤◄─────────────────┤◄────────────────┤◄─ difference┤
   │ [plots]          │                  │                 │             │
```

Never loads a model. Does not care where the log files came from.

### Running a batch

```
activation-storm batch prompts.txt \
    --model tl:gpt2-small \
    --name sweep-1 \
    [--log-dir logs] \
    [--save-activations]
```

`--name sweep-1` does two things: it writes to `logs/metrics_<date>_sweep-1.jsonl`, and
it puts `"batch_id": "sweep-1"` and `"source": "batch"` in every record.

```
load_model  ──►  for each prompt:
                   run_prompt → compute_metrics → save_run → release
            ──►  unload_model
```

Memory stays flat whether it is 5 prompts or 5000, because each set of activations is
released before the next prompt starts. `prompts.txt` is one prompt per line; blank lines
and lines starting with `#` are skipped.

---

## 14. Order to build this in

Each step should leave the app working and the tests passing.

1. **`models/` folder.** Move `gemma3_adapter.py` and `transformer_lens_adapter.py` in,
   add `base.py` and `find.py`, add the `tl:` / `custom:` prefixes. The web app keeps
   working with old route names for now.
2. **Split the run from the metrics.** Pull `Activations` out of today's
   `analyze_prompt`. `run()` on a model file returns activations and stops there.
   `compute_metrics()` becomes a separate function. Delete the `include_layer_analysis`
   flag. Delete the unused `include_special_tokens` parameter (it is already ignored
   internally in both adapters).
3. **Move picture-making into `web/routes.py`.** Model files stop importing
   `encode_signed_field`. Do not create an `image.py`.
4. **Metric registry.** Move the eight metrics behind `@metric` with a `needs`
   declaration, split the three-in-one attention function into three, switch
   `compute_metrics` to walk the registry and output the flat dict. Create an empty
   `metrics/custom/` with the try/except loader.
5. **`saving.py`.** Format version 2, flat metrics, `source` and `batch_id` fields, plus
   reading old version-1 files. Add the `.npz` writer and the naming rules from
   section 9.
6. **`__init__.py`.** Publish the 12 names. At this point notebooks work.
7. **`web/`.** Replace `api.py` with `server.py` + `routes.py` and the new routes.
   Update the pages: add the Load and Unload buttons, remove the second analysis request,
   read the metric catalogue from the response. Keep the bind address `127.0.0.1`.
8. **`comparing.py`.** Rename from `cross_inspect.py`, read the new `SavedRun` shape, add
   the batch filter, add `table()`, `to_dataframe()` and `plot()`.
9. **`cli.py`.** `serve` and `batch` only.

Steps 1–6 are the decoupling work. Step 7 is where the GUI changes. Steps 8–9 are small.

**Branching:** all of this goes straight to main, one commit per step. Only the future
TransformerLens v3 migration gets its own branch.

---

## 15. Checks before each commit

```bash
PYTHONPATH=src ./.test-env/bin/python -m unittest discover -s tests -v
PYTHONPATH=src ./.test-env/bin/python -m py_compile src/activation_storm/*.py
```

If model loading changed, also do a real run: start the server, load one
TransformerLens model, load the custom Gemma model, check Analyze Flow still draws, and
check the compare page still opens old log files.

---

## 16. Things to be careful about

- **Old log files must keep opening.** There are 15 of them in `logs/`. The version-1
  reader is not optional.
- **`logs/` has one stray `.log` file** that the current `metrics_*.jsonl` pattern does
  not pick up. Leave it alone; do not widen the pattern.
- **The custom Gemma path stays.** It exists because it strips the vision part and makes
  the model small enough to run on this machine, not because TransformerLens cannot load
  Gemma 3.
- **Pythia models have no `resid_after_attn`.** Always read `stage_names`.
- **Do not load models when a page opens.** `describe()` must be cheap.
- **No hidden warning suppression** anywhere.
- **Picture-making is the slow part**, not the metrics. If something needs speeding up,
  that is the place to look first.
- **Always bind the server to `127.0.0.1`.** Never `0.0.0.0`. The future custom-metric
  feature runs user-typed code with full process rights, so this is a security boundary,
  not a preference.
- **matplotlib is not installed** in `.test-env`. `plot()` must import it lazily and fail
  with one clear message. pandas *is* installed (it comes with `datasets`), so
  `to_dataframe()` can import normally.
- **No subfolders in `logs/`** except `activations/`. Grouping comes from fields in the
  records, never from paths.

---

## 17. Not being built

No user accounts. No database. No background job queue. No async. No caching layer. No
plugin installer. No separate packages. No remote workers. No streaming responses. No
public HTTP API.

One process, one machine, one model in memory at a time.

---

## 18. Architecture review additions

1. Serialize all model load, unload, architecture, and prompt operations so two browser requests cannot use the model concurrently.
2. Include the selected model name in `/api/analyze`, and load it there when it is not already loaded.
3. Treat the documented result objects and their fields as part of the public Python API, not only the twelve functions.
4. Use an explicit registry for built-in models and isolated, deterministic discovery for custom model files.
5. Store a generated run ID in every new log record, validate batch filenames, and keep the old filename-and-line ID only for legacy logs.
6. Release activation tensors with `try/finally` or a context manager, including when metrics, pictures, or saving fail.
7. Determine required activation data before the forward pass so attention is captured only when a metric or save option needs it.
8. Treat binding to `127.0.0.1` as one protection, not the complete security boundary for future browser-written Python code.
