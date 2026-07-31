# TODO List / Ideas

- [x] Fix zoom activation flickering (not a bug, just too many dimensions and too little pixels)
- [ ] Move the layer slider and play/pause button to bottom of screen, always visible floating
- [x] Add panel for logit / most probable next token - top 10
- [x] Add button for full model architecture printout (click model, window popup, `print(model)`)
- [x] Check if attn mlp resid correctly extracted (`debug/extraction-check`)
- [x] Add layer 0 (embeddings)
- [ ] Add per attn head vis
- [ ] Dynamic UI layout (Bootstrap or Tailwind, right now too many hardcoded CSS px values)
- [x] Add more llm models and families (llama, gemma2, pythia, qwen, mistral, etc)
- [x] Migrate to `transformer-lens` and use `run_with_cache`
    - [x] TransformerLens adapter
    - [x] Qwen loading problems (transformers 5.4 incompatibility)
    - [ ] Might have a memory leak (VRAM model switching is ok)
    - [ ] Pythia 160M final layer logits capping problems
    - [ ] `BeamSearchScorer` import problem (at Qwen 1.8B Chat)
- [ ] Migrate to `transformer-lens v3`  and use `TransformerBridge`
    - [ ] ~200 -> +9000 models supported (including OLMo-2-1b and Qwen3-safeRL)
        (https://huggingface.co/allenai/OLMo-2-0425-1B-early-training and https://huggingface.co/Qwen/Qwen3-4B-SafeRL)
- [ ] Input checking (no empty strings, strip whitespace, etc)
- [ ] Multi-token generation
    - Its still just a single matrix of activations (per layer)
- [x] Decouple code from dashboard (all actions should be callable from command line / scripts)
- [x] Add ipynb support (so it can be run on Google Colab or Kaggle):
    - [x] notebooks for simple and advanced code API usage
    - [x] 1 notebook, dashboard spinup (serve_kernel_port_as_iframe, or serve_kernel_port_as_window)
    - [ ] 1 notebook for kaggle + ngrok (https://medium.com/data-science-collective/create-a-remote-llm-server-using-kaggle-notebooks-and-ollama-acb299ead1e5)
- [x] Batch prompts 
    - [x] load files with multiple prompts (one per line, jsonl, txt, etc) - txt only, no jsonl yet
    - [x] visualize one or average over multiple prompts
    - [x] save metrics only / or also activations for later inspection
    - [x] new subfolder for batch run (in cross-inspect) - done as `batch_id` field + own log file, no subfolder (files get moved/merged, folders don't survive that)
- [ ] Easy add metrics to dashboard
    - [x] standardize metric interface
    - [ ] use writes code for metric in dashboard itself
    - [ ] save / cache metric code for later reuse (loads automatically next session)
- [x] Add activation metrics:
    - Residual anisotropy
    - Attention entropy
    - MLP activation kurtosis
    - Sink ratio
    - (also weight metrics, like QK spectral norm, etc)

## Value adds
- [x] Add LogitLens to each layer (or Patchscopes)
- [ ] Incorporate neuron descriptions
    - Transluce Llama-3.1 neuron [database](https://transluce.org/neuron-descriptions)
- [ ] Quasi circuits - select token -> highlight relevant neurons in each layer
- [x] Metrics dashboard - plot activation metrics across layers and tokens

## Second dashboard - "Cross-Inspect"
- [x] Load from first dashboard logs
    - [x] Average over prompts
    - [x] Compare two models side by side (metrics)
    - [x] Diff: same model, different prompts
    - [x] Diff: same prompt, different models
    - [x] Sort and filter by model, prompt, recency
    - [ ] Absolute layer depth (if models have same number of layers)
    - [x] Less bold text
    - [ ] Allow delete of logs
    - [ ] Allow archive of logs (just move to some outside folder)
    - [ ] Allow hidden selection
        - "The hidden-selection feature broke in commit dc94020. Selection state still persists, but selectedRunIds() and selectedGroupRunIds() were changed to consider only visibleRuns(). Consequently, hidden selections are excluded from counters, validation, and analysis payloads. That was an incorrect interpretation of filters as analysis scope."

## Cleanup after the A-D redesign

- [x] delete `src/main.py` (dead)
- [x] v1 logs - stop carrying two formats
    - [x] script to convert the old logs to v2 (work on a copy)
    - [x] generate `run_id`s for the converted records
    - [x] delete `_read_version_1`, `VERSION_1_GROUPS`, `legacy_name` from saving.py + their tests
    - no model rerun needed, the numbers are already in the file
    - `rendered_prompt` / `prompt_token_mask` / `target_token_id` never existed in v1, write null (nothing reads them back anyway)
    - compare page doesn't use any of the fields that get lost
    - [x] remove scripts/convert_v1_logs.py and scripts/ full
- [x] move the math from `analysis_metrics.py` into `metrics/*.py`, then delete it
    - [x] fix the imports in test_capture.py
    - keep the weakref one-pass cache in attention.py (~180ms/prompt at 200 tokens)
    - copy the ndim handling too
- [x] model discovery - only `tl` built in, everything else custom
    - [x] rename `models/gemma3_small.py` -> `custom_gemma3_novision.py`
    - [x] drop it from the builders list in `build_registry`
    - [x] document the rule: custom model files are `custom_*.py` with `build_model_files()`
    - [x] fix target-design.md §7 (shows `my_finetune.py`, no prefix)
    - [x] show broken custom files in the model dropdown, not just stdout
    - model id comes from `build_model_files()` not the filename, so old logs still match
- [ ] batch should actually batch (batch size 1 forever right now)
    - [ ] batched forward pass in both model files
    - [ ] give the metrics a real batch dim
    - [ ] save_run in batch form, one call for N records
    - careful: `compute_participation_ratio` reshapes >2D into one matrix and `compute_activation_kurtosis` averages over all leading dims - batched, they give one number for the whole batch
    - keep pictures out of the batch path, the base64 strings accumulate
- [ ] memory (do before batching)
    - [ ] stop `capture._detach_hidden` upcasting to fp32 - gemma holds 2x what TL does
    - [ ] drop the `.float()` in `Activations.selected()`
    - [ ] memoise `selected()` - `resid_after_mlp` gets copied twice per layer in the web path
    - the derived copies are transient, so the upcast is the real cost, not duplication
- [ ] test `analyze()` (nothing covers it)
- [ ] `scale` - use it or stop sending it
    - computed per step and never read by app.js, so every layer is coloured relative to its own 99.5th percentile
- [x] docs
    - [x] README points at `TL_MODEL_SPECS` in `adapters.py` (deleted)
    - [x] AGENTS.md points at `cross_inspect.py` and `python -m src.activation_storm`
    - [x] delete `img/screenshot_2026-03-26.png` and `_2026-03-28.png` (unreferenced)
    - [x] remove tmp/ from git (rename design-constraints.md and target-design.md - then commit "empty" tmp/ folder)
    - [x] refresh README , and add new screenshots
- [ ] frontend tests (2100 lines, zero tests, `fetchJson`/`setStatus` duplicated in app.js and compare.js)

## Third phase - AutoML using activation metrics
