# Activation Storm — Design Constraints and Preferences

This file records the decisions and opinions that shape the design. It is the "why".
The companion file `target-design.md` is the "what to build".

Written 2026-07-29. Nothing here is implemented yet — this is planning only.

---

## 1. What this app is, and is not

**It is** a local tool for looking inside language models, one prompt at a time.

**It is not** a service. Nobody deploys this. There is no server to run, no users to
manage, no uptime to keep.

Where it runs:
- a personal computer (this is the main case — optimise for it)
- Google Colab or Kaggle notebooks
- a slurm cluster, for batch jobs only

**Rule that follows:** the whole thing must work as one process on one machine.

### The one thing that is explicitly ruled out

You will **never** click "analyze" in a browser on your laptop and have the model run
on a different computer. No remote workers, no job submission from the GUI, no SSH
tunnels built into the app.

The only "remote" story is this, and it is done by hand:

```
1. run a batch job on slurm        → writes log files there
2. you copy the log files yourself → scp / rsync / download
3. open the compare page locally   → it reads the files
```

The compare page does not know or care where the files came from. It only cares that
they are in the right format.

---

## 2. The parts

There must be at least two things: a Python library, and a web app. They are separate
products, not one wrapped in the other.

### The Python library

- Users import it in scripts and notebooks.
- It is **more fine-grained than the web app**, not less.
- Separate calls for separate steps: load a model, run a prompt, compute metrics, save.
- `run_prompt()` returns **real activation tensors** the user can do their own maths on.
- There is also a one-call shortcut for people who just want the numbers.
- It is the public way to use this thing from code.

**The library is not separate code.** There is no "library folder" and no wrapper layer.
`__init__.py` is a list of imports, about fifteen lines, that says which of the existing
functions are public:

```python
from .running import load_model, unload_model, run_prompt, ...
from .metrics.registry import compute_metrics, list_metrics
from .saving import save_run, read_runs
from .comparing import compare_runs
__all__ = [...]
```

The only meaning of the split is: **what is listed in `__all__` is documented and kept
working. Everything else can change whenever.** That is the whole difference between
"the library" and "the core".

### The web app

- Two pages. They are **separate from each other**.
- **Run page**: picks a model, runs a prompt, draws the activations and metrics.
- **Compare page**: reads saved log files, averages and compares them, plots the result.
- The compare page never loads a model and never runs one.

### The core

Everything inside: the model-specific fixes, the number conversions, the efficient but
ugly code. Nobody starts it. Nothing promises it will stay the same. It is the same
files as the library — just the parts not listed in `__all__`.

### The command line

**Exactly two commands:** start the web app, and run a batch of prompts. The argument
for it is that slurm job scripts call commands, not Python snippets. It is a thin
wrapper — it must never contain logic of its own.

The test for whether something deserves a command: **it must finish its whole job in one
process.** That rules out `load-model`, `run-prompt` and `unload` — each call would
reload the model from scratch, which is useless. Those stay library-only.

A `compare` command that writes comparison numbers to a CSV without opening a browser is
a **possible future extension**. Not planned, not soon. Do not build it now.

`list-models` was considered and rejected as not worth a command.

### The web API

Needed only because a browser cannot call Python directly.

**It stays private.** It is not a documented product. It gets only the routes the two
pages need. It does not mirror the library.

Reason: every published route is a promise to keep. The library is already the public
way to script this, and it is better at it — real objects, real tensors, autocomplete,
no JSON. Two front doors to the same house means twice the maintenance and the worse
one gets used.

---

## 3. Model loading

This came from a real worry about the dropdown menu.

**Picking a model in the dropdown must do nothing.** It only changes what is selected.

If choosing from the menu triggered a load, then clicking around — or a single misclick
— would start loading and unloading models back to back, and the whole machine would
freeze.

So:

| Action | What happens |
|---|---|
| Change the dropdown | Nothing. Selection only. |
| Click "Load model" | Loads it. Slow. Shows a loading overlay. |
| Click "Analyze flow" | Runs the prompt. If the model is not loaded yet, loads it first. |
| Click "Unload" | Frees the GPU memory, keeps the page open. |

Loading is always the result of a deliberate click, never a side effect.

Only one model is in memory at a time. Loading a new one unloads the old one first.
This is a hardware limit, not a choice.

---

## 4. State and memory: keep it lean

**Do not cache everything. Do not save everything.**

- Activation tensors are made fresh for each prompt and thrown away when the call that
  made them finishes.
- Nothing is held between two web requests.
- The only thing that stays in memory between calls is **the loaded model itself**.
- The browser page keeps its own display data. The server does not keep a copy.

The flow, as described:

```
user clicks analyze
  → gui calls the api
  → api asks the library to load the model (if needed) → "model loaded"
  → api asks the library to run the forward pass
  → library returns the full activations (residual, attn_out, mlp_out, ...)
  → api turns them into small pictures (uint8) and sends them to the gui
  → api asks the library to compute metrics from those same activations
  → library returns the per-layer numbers
  → api sends the numbers to the gui
  → all tensors are deleted
  → the model stays loaded
```

The library hands back raw values. Turning them into uint8 pictures is the web layer's
job, not the library's.

### One thing that was changed after measuring

The original wish was for the browser to draw the activation pictures **before** the
metrics were finished, with status text going: loading model → executing prompt →
calculating metrics → done.

That was dropped, for a measured reason. On this machine, for Llama-3.2-3B:

| | 20 tokens | 200 tokens |
|---|---|---|
| Computing all metrics, all layers | 100 ms | 555 ms |
| Making the pictures (uint8 + base64) | 388 ms | 4055 ms |

Making the pictures costs about **four times more** than the metrics. Showing pictures
first would mean doing the slow part first and streaming the fast part second — saving
about a tenth of the wait, in exchange for having to hold tensors on the server between
two separate requests, and deal with what happens when the second request never comes.

So: **one request, one forward pass, one loading overlay.** Some status detail is given
up. That trade was accepted deliberately, in favour of speed, lower memory, and simpler
code.

Related measured fact, for later: the picture-making is the single most expensive part
of an analysis. If it ever needs optimising, do the uint8 conversion on the GPU and send
uint8 over, instead of sending float32 to the CPU first.

---

## 5. Saving

Saving is off unless asked for.

| Setting | Result |
|---|---|
| `log=False` (default) | Nothing is written. |
| `log=True` | Metrics are written to the default log folder. |
| `log_dir="somewhere"` | Metrics are written there. |
| `save_activations=True` | **Also** writes the raw activation tensors. |

Metrics files are small — a few KB per prompt. Raw activation files are not: about 13 MB
per prompt for a 3B model on a 20-token prompt when saved as float16 (27 MB while it sits
in memory as float32). So raw saving is always an explicit choice, never a default, and
it should be available both as a checkbox in the GUI and as a flag in the library.

### No subfolders. The batch name goes in the file name.

There is one flat `logs/` folder. The only subfolder anywhere is `logs/activations/`,
because hundreds of `.npz` files sitting next to the log files would be unpleasant.

```
logs/
  metrics_2026-07-29_10-04.jsonl        normal runs, appended to during the day
  metrics_2026-07-29_sweep-1.jsonl      only prompts from the batch called "sweep-1"
  activations/
    run_2026-07-29_10-04-11_0001.npz
    sweep-1_0001.npz
```

- Normal runs (GUI, notebook) keep appending to the same daily file, as now.
- A batch gets **its own file**, named after the batch, containing strictly and only
  that batch's prompts.
- Activation files are named generically, or after the batch if they came from one.

### Why the batch name is also a field inside the record

Each saved line carries `source` (`"gui"`, `"batch"`, `"library"`) and `batch_id`
(the batch name, or `null`).

This looks like it repeats the file name, and it is on purpose. The reason is the slurm
workflow: **files move.** You copy them off the cluster, you merge folders, you rename
things. If the batch identity only lived in the file name or the folder path, it would
be lost the first time someone reorganised their files or copied two batches into one
place. In the record, it travels with the data.

It also costs nothing — one short string per line, on a line we are already writing.

### What the compare page can filter by

The browser has **no access to the files**. It only ever sees the JSON that the Python
side sends back. So the page can only group and filter by fields that Python puts into
each run summary — which is exactly why `source` and `batch_id` are fields and not
folder names.

Adding a "batch" filter dropdown then works the same way as the existing model, prompt
and recency filters. And comparing one batch against another drops straight into the
existing "two groups" mode, with no new comparison code.

---

## 6. Adding your own model

This is a real extension point, but a quiet one.

Why it exists: TransformerLens v2 already supports Gemma 3. The separate Gemma adapter
is **not** there because TransformerLens cannot load it — it is there because it strips
out the vision part, which makes the model small enough to run on this machine. That
adapter stays.

Other people might want the same kind of thing: a trimmed model, a personal fine-tune,
a more efficient loader.

How it should work:
- Add **one new Python file** to the models folder. That is the whole job.
- The user is expected to edit the library source. That is fine.
- We do not advertise this in the README. It is for people who look.
- Model names must not clash, and it must be **obvious** which models are stock
  TransformerLens ones and which are custom. So names get a prefix automatically:
  `tl:gpt2-small` versus `custom:gemma-3-4b-it`.

The prefix should show up everywhere — the dropdown, the log files, the filenames — so
you can never mistake a custom model's results for a stock one's.

---

## 7. Metrics

They currently live in four places: the dataclass fields, the metric group list, the log
file parser, and the frontend. Adding one metric means editing four files. That gets
fixed by a registry: one place declares a metric's name, label, group and function, and
everything else reads from it.

### Not the same pattern as models

Model files are objects with a life: load, run, unload, hold weights in memory. A metric
is a plain function — numbers in, one number out. Wrapping that in a class would be
ceremony for nothing.

So models use the adapter pattern; **metrics use a registry of functions**.

### Standard input: a plain tensor, never a complex object

Someone writing a metric should not have to learn an object model. Each metric declares
what it wants, and gets exactly that:

| declares | receives |
|---|---|
| `"residual"` | the layer's residual values, `[tokens, width]` |
| `"attention"` | the layer's attention probabilities, `[heads, tokens, tokens]` |
| `"logits"` | the layer's logit-lens output at the last token, `[vocab]` |
| `"logits_pair"` | this layer's and the previous layer's logits, for change measures |

These four cover all eight metrics that exist today. If something in future needs
different input, **add a fifth kind** — do not start passing a big object around.

### How "add your own metric" will work

One file per metric, in a folder the app can write to:

```
metrics/custom/
  my_sparsity.py
  entropy_ratio.py
```

Adding a metric means writing one file. Deleting means deleting the file. Loading each
one is wrapped so that a broken file shows an error next to its name and the rest keep
working. They reload by themselves next session, because the files are simply there.

This was chosen over appending user code to one shared file, where a single typo would
break every custom metric and deleting one would mean editing text.

The dashboard box that lets you type a metric does one thing: save what you typed to
`metrics/custom/<name>.py` and reload.

### This runs code from a browser box, on purpose

That feature executes whatever is typed, with the full rights of the Python process.
For a local single-user tool this is an acceptable trade, **but the server must stay
bound to `127.0.0.1`**. This is a deliberate decision, written down here so it is never
an accident.

### Timing

Build the registry and the `needs` contract as part of the restructuring, so the shape is
right. The dashboard box that writes custom metric files is **later, separate work**.
The point of doing the registry now is that this feature will not need another rewrite.

---

## 7b. Comparing: Python does the maths, JavaScript draws the lines

The split is fixed:

- **Python** reads the log files, puts every run's layers on the same 0-to-1 depth
  scale, resamples to a fixed grid, and works out means, spreads and differences. It
  returns arrays of numbers.
- **JavaScript** draws those numbers as lines. No maths beyond turning values into pixel
  positions.

The reason the maths is not in JavaScript: `compare_runs()` has to be callable from a
notebook. If the averaging lived in the browser it would only ever work in the browser.

Comparisons are never saved. They are worked out fresh each time the button is clicked.

### Using compare from a notebook

Returning nested dictionaries is not much use in a notebook, so the result object gets
three small helpers, built in — not an optional extra package:

| method | what it gives |
|---|---|
| `table("kurtosis")` | plain lists: depth, mean, spread. No dependencies at all. |
| `to_dataframe()` | a pandas table. pandas is already installed here (it comes with `datasets`). |
| `plot("kurtosis")` | a very simple line chart. |

All three stay **minimal on purpose**. They are for a quick look. Anyone who wants a
nice figure takes `table()` or `to_dataframe()` and draws it themselves.

Note: matplotlib is **not** currently installed in `.test-env`. So `plot()` imports it
inside the function and, if it is missing, raises one clear line telling you to install
it. It never becomes a requirement for using the rest of the library.

---

## 8. Code layout

Chosen: **one installable package, split by pipeline stage, with the web app as a
subfolder inside it.**

```
activation_storm/
  models/       one file per model type
  metrics/      the registry, the built-in metrics, and custom/
  ...           running, saving, comparing
  web/          server, routes, the two HTML pages
```

Turning activation numbers into small pictures does **not** get its own file. It is
about forty-five lines and lives in `web/routes.py`. Split it out only if that file gets
past roughly two hundred lines.

Rejected: two separate installable packages. Also rejected: a torch-free install for the
compare page only. The main use is running the whole thing on one laptop, so a single
install is right.

---

## 9. Language and naming

Write for a junior developer. Simple English.

**Do not use** words like: facade, handler, residency, evict, capture (as a noun),
orphan, collide, slot, lock, serialize, port, hexagonal, repository, dependency
injection.

**Do use** descriptive names that say what the thing does: "the file that remembers which
model is in memory", "turns activation numbers into a small picture", "reads log files
back".

This applies to code, comments, docs, and commit messages.

---

## 10. Things carried over from AGENTS.md

- The custom Gemma 3 path must stay unless explicitly asked to remove it.
- The list of TransformerLens models must stay easy to edit by hand.
- No eager model or config loading when a page opens.
- No hidden global warning suppression.
- Pythia-style models have no real `resid_after_attn` stage. Handle this with a shorter
  stage list, not a fake stage.
- `.test-env` is the working environment. `transformer-lens 2.18.0` works with the older
  Hugging Face stack there, not with `transformers 5.x`.

---

## 11. How this gets built

Agreed earlier in the same discussion:

- Work alone, no users, no CI, no code review.
- **Branch only for the TransformerLens v3 migration**, because that one might get thrown
  away and main must keep working.
- Everything else goes straight to main, one commit per feature. This matches existing
  habit — past single commits have been 900–1500 lines.
- Keep every commit on main runnable, so `git bisect` stays useful.
- Do the decoupling work first. Batch prompts, notebook support, and the metric-adder
  feature all get cheaper afterwards.

---

## 12. Explicitly not being built

No user accounts. No database. No background job queue. No async. No caching layer. No
plugin installer or entry-point discovery. No separate packages. No remote workers. No
message bus. No streaming responses.

One process, one machine, one model in memory at a time.
