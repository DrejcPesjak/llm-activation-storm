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
- [ ] Decouple code from dashboard (all actions should be callable from command line / scripts)
- [x] Add ipynb support (so it can be run on Google Colab or Kaggle):
    - [x] notebooks for simple and advanced code API usage
    - [x] 1 notebook, dashboard spinup (serve_kernel_port_as_iframe, or serve_kernel_port_as_window)
- [ ] Batch prompts 
    - [ ] load files with multiple prompts (one per line, jsonl, txt, etc)
    - [ ] visualize one or average over multiple prompts
    - [ ] save metrics only / or also activations for later inspection
    - [ ] new subfolder for batch run (in cross-inspect)
- [ ] Easy add metrics to dashboard
    - [ ] standardize metric interface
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

## Third phase - AutoML using activation metrics
