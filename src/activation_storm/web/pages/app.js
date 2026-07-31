const state = {
  payload: null,
  layers: [],
  models: [],
  allTextures: [],
  visibleTextures: [],
  visibleIndex: 0,
  playing: false,
  timer: null,
  lastPromptWasDefault: true,
  analysisRequestToken: 0,
  loadedModel: null,
  loggingEnabled: true,
  phase: "empty",
};

const elements = {
  modelSelect: document.getElementById("model-select"),
  promptInput: document.getElementById("prompt-input"),
  loadButton: document.getElementById("load-button"),
  unloadButton: document.getElementById("unload-button"),
  analyzeButton: document.getElementById("analyze-button"),
  saveRun: document.getElementById("save-run"),
  saveActivations: document.getElementById("save-activations"),
  saveStatus: document.getElementById("save-status"),
  playButton: document.getElementById("play-button"),
  architectureButton: document.getElementById("architecture-button"),
  stepSlider: document.getElementById("step-slider"),
  stepSliderShell: document.getElementById("step-slider-shell"),
  stepSliderThumb: document.getElementById("step-slider-thumb"),
  stepLabel: document.getElementById("step-label"),
  stepCounter: document.getElementById("step-counter"),
  tokenStrip: document.getElementById("token-strip"),
  analysisNote: document.getElementById("analysis-note"),
  logitsMeta: document.getElementById("logits-meta"),
  logitsList: document.getElementById("logits-list"),
  metricsMeta: document.getElementById("metrics-meta"),
  metricsTitle: document.getElementById("metrics-title"),
  metricsGrid: document.getElementById("metrics-grid"),
  attentionMeta: document.getElementById("attention-meta"),
  attentionTitle: document.getElementById("attention-title"),
  attentionGrid: document.getElementById("attention-grid"),
  depthMeta: document.getElementById("depth-meta"),
  depthTitle: document.getElementById("depth-title"),
  depthInfo: document.getElementById("depth-info"),
  depthList: document.getElementById("depth-list"),
  trendMeta: document.getElementById("trend-meta"),
  metricTrends: document.getElementById("metric-trends"),
  statusPill: document.getElementById("status-pill"),
  modelMeta: document.getElementById("model-meta"),
  skippedModels: document.getElementById("skipped-models"),
  canvas: document.getElementById("storm-canvas"),
  toggleEmb: document.getElementById("toggle-emb"),
  toggleAttn: document.getElementById("toggle-attn"),
  toggleResid: document.getElementById("toggle-resid"),
  toggleMlp: document.getElementById("toggle-mlp"),
  toggleSpecial: document.getElementById("toggle-special"),
  architectureDialog: document.getElementById("architecture-dialog"),
  architectureTitle: document.getElementById("architecture-title"),
  architectureContent: document.getElementById("architecture-content"),
  architectureClose: document.getElementById("architecture-close"),
  busyOverlay: document.getElementById("busy-overlay"),
  busyMessage: document.getElementById("busy-message"),
};

const POSITIVE = [94, 234, 212];
const NEGATIVE = [249, 168, 212];
const ACTIVE = "#fef08a";
const OVERVIEW_HEIGHT = 208;
const TOKEN_ROW_HEIGHT = 24;
const DETAIL_TOP_GAP = 72;
const CANVAS_TOP_PADDING = 28;
const CANVAS_BOTTOM_PADDING = 54;
const DETAIL_META_SPACE = 34;
const DETAIL_LEFT_GUTTER = 152;
const PANEL_GAP = 2;
const GROUP_GAP = 7;
const EMBEDDING_GROUP_GAP = 12;
const EMBEDDING_LABEL_OFFSET = 18;

const STAGE_FAMILY = {
  embeddings: "emb",
  attn_out: "attn",
  resid_after_attn: "resid",
  mlp_out: "mlp",
  resid_after_mlp: "resid",
};

async function fetchJson(url, options = {}) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (_error) {
    throw new Error(`Network request failed for ${url}. Check that the local server is still running.`);
  }

  const raw = await response.text();
  let payload = {};
  if (raw) {
    try {
      payload = JSON.parse(raw);
    } catch (_error) {
      if (!response.ok) {
        throw new Error(`Request failed with HTTP ${response.status}.`);
      }
      throw new Error(`Invalid JSON response from ${url}.`);
    }
  }

  if (!response.ok) {
    throw new Error(payload.error || `Request failed with HTTP ${response.status}.`);
  }
  return payload;
}

function setStatus(label, className) {
  elements.statusPill.textContent = label;
  elements.statusPill.className = `pill ${className}`;
}

function setAppState(phase, message = "") {
  state.phase = phase;
  const busy = phase === "loading" || phase === "running";
  const hasSelection = Boolean(elements.modelSelect.value);
  elements.modelSelect.disabled = busy;
  elements.promptInput.disabled = busy;
  elements.loadButton.disabled = busy || !hasSelection;
  elements.unloadButton.disabled = busy || !state.loadedModel;
  elements.analyzeButton.disabled = busy || !hasSelection;
  elements.architectureButton.disabled = busy || !state.loadedModel;
  elements.saveRun.disabled = busy || !state.loggingEnabled;
  elements.saveActivations.disabled = (
    busy || !state.loggingEnabled || !elements.saveRun.checked
  );
  elements.busyOverlay.hidden = !busy;
  if (busy) {
    elements.busyMessage.textContent = message;
  }

  if (phase === "empty") {
    setStatus("Idle", "idle");
  } else if (phase === "ready") {
    setStatus("Ready", "ready");
  } else if (phase === "loading") {
    setStatus("Loading", "busy");
  } else if (phase === "running") {
    setStatus("Analyzing", "busy");
  }
}

function stopPlayback() {
  state.playing = false;
  elements.playButton.textContent = "Play";
  if (state.timer) {
    window.clearInterval(state.timer);
    state.timer = null;
  }
}

function selectedFamilies() {
  return {
    emb: elements.toggleEmb.checked,
    attn: elements.toggleAttn.checked,
    resid: elements.toggleResid.checked,
    mlp: elements.toggleMlp.checked,
  };
}

function activeTexture() {
  if (!state.visibleTextures.length) {
    return null;
  }
  return state.visibleTextures[state.visibleIndex];
}

function familyForStep(step) {
  return STAGE_FAMILY[step.stage] || "resid";
}

function layerDisplayIndex(step) {
  return step.layer + 1;
}

function stepTitle(step) {
  return `Layer ${layerDisplayIndex(step)} • ${step.stage_label}`;
}

function base64ToBytes(base64) {
  const binary = window.atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return bytes;
}

function visibleTokenMask() {
  if (!state.payload?.tokens?.length) {
    return [];
  }
  const mask = state.payload.prompt_token_mask;
  if (Array.isArray(mask) && mask.length === state.payload.tokens.length) {
    return mask;
  }
  return state.payload.tokens.map(() => true);
}

function displayRowIndices() {
  if (!state.payload?.tokens?.length) {
    return [];
  }
  if (elements.toggleSpecial.checked) {
    return state.payload.tokens.map((_token, index) => index);
  }
  const mask = visibleTokenMask();
  return mask.flatMap((isVisible, index) => (isVisible ? [index] : []));
}

function displayTokens() {
  if (!state.payload?.tokens?.length) {
    return [];
  }
  const rowIndices = displayRowIndices();
  return rowIndices.map((index) => state.payload.tokens[index]);
}

function analysisSummary() {
  if (!state.payload) {
    return "";
  }
  const visibleCount = visibleTokenMask().filter(Boolean).length;
  const tokenSummary = elements.toggleSpecial.checked
    ? `${state.payload.tokens.length} total tokens across ${state.payload.steps.length} stage steps, including special tokens.`
    : `${visibleCount} visible prompt tokens shown out of ${state.payload.tokens.length} total tokens across ${state.payload.steps.length} stage steps.`;
  return tokenSummary;
}

function lerpColor(base, magnitude) {
  const eased = Math.pow(magnitude, 0.75);
  const floor = 8;
  return [
    Math.round(floor + (base[0] - floor) * eased),
    Math.round(floor + (base[1] - floor) * eased),
    Math.round(floor + (base[2] - floor) * eased),
  ];
}

function createTextureCanvas(step, bytes) {
  const canvas = document.createElement("canvas");
  canvas.width = step.cols;
  canvas.height = step.rows;
  const context = canvas.getContext("2d", { willReadFrequently: false });
  const image = context.createImageData(step.cols, step.rows);
  const hotspots = [];

  for (let offset = 0; offset < bytes.length; offset += 1) {
    const byte = bytes[offset];
    const norm = (byte / 127.5) - 1;
    const magnitude = Math.abs(norm);
    const base = norm >= 0 ? POSITIVE : NEGATIVE;
    const [r, g, b] = lerpColor(base, magnitude);
    const pixel = offset * 4;
    image.data[pixel] = r;
    image.data[pixel + 1] = g;
    image.data[pixel + 2] = b;
    image.data[pixel + 3] = Math.max(18, Math.round(255 * magnitude));

    if (magnitude > 0.84 && offset % 11 === 0) {
      const x = offset % step.cols;
      const y = Math.floor(offset / step.cols);
      hotspots.push({ x, y, norm, magnitude });
    }
  }

  context.putImageData(image, 0, 0);
  return { canvas, hotspots };
}

function createTexture(step) {
  const bytes = base64ToBytes(step.pixels);
  const { canvas, hotspots } = createTextureCanvas(step, bytes);
  return { ...step, canvas, hotspots, sourceBytes: bytes, fullRows: step.rows };
}

function filterTextureRows(step, rowIndices) {
  if (rowIndices.length === step.fullRows) {
    return step;
  }

  const filteredBytes = new Uint8Array(rowIndices.length * step.cols);
  rowIndices.forEach((rowIndex, filteredRowIndex) => {
    const sourceStart = rowIndex * step.cols;
    const targetStart = filteredRowIndex * step.cols;
    filteredBytes.set(step.sourceBytes.subarray(sourceStart, sourceStart + step.cols), targetStart);
  });

  const filteredStep = { ...step, rows: rowIndices.length };
  const { canvas, hotspots } = createTextureCanvas(filteredStep, filteredBytes);
  return { ...filteredStep, canvas, hotspots };
}

function desiredCanvasHeight() {
  if (!state.payload) {
    return 760;
  }

  const tokenCount = Math.max(displayTokens().length, 1);
  return CANVAS_TOP_PADDING + OVERVIEW_HEIGHT + DETAIL_TOP_GAP + (tokenCount * TOKEN_ROW_HEIGHT) + DETAIL_META_SPACE + CANVAS_BOTTOM_PADDING;
}

function resizeCanvas() {
  elements.canvas.style.height = `${desiredCanvasHeight()}px`;

  const ratio = window.devicePixelRatio || 1;
  const rect = elements.canvas.getBoundingClientRect();
  elements.canvas.width = Math.floor(rect.width * ratio);
  elements.canvas.height = Math.floor(rect.height * ratio);
  const context = elements.canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  render();
  updateStepSliderVisual();
}

function renderTokenStrip() {
  elements.tokenStrip.innerHTML = "";
  if (!state.payload) {
    return;
  }

  displayTokens().forEach((token) => {
    const chip = document.createElement("span");
    chip.className = "token-chip";
    chip.textContent = token === " " ? "␠" : token;
    elements.tokenStrip.appendChild(chip);
  });
}

function layerMap() {
  if (!state.layers?.length) {
    return new Map();
  }
  return new Map(state.layers.map((entry) => [entry.layer, entry]));
}

function renderLogitList(container, topTokens, emptyText) {
  container.innerHTML = "";
  if (!topTokens?.length) {
    const empty = document.createElement("div");
    empty.className = "logit-empty";
    empty.textContent = emptyText;
    container.appendChild(empty);
    return;
  }

  topTokens.forEach((entry) => {
    const row = document.createElement("div");
    row.className = "logit-row";

    const token = document.createElement("span");
    token.className = "logit-token";
    token.textContent = entry.token === " " ? "␠" : entry.token;

    const value = document.createElement("span");
    value.className = "logit-value";
    value.textContent = entry.logit.toFixed(2);

    row.appendChild(token);
    row.appendChild(value);
    container.appendChild(row);
  });
}

function formatMetricValue(value, decimals = 2, suffix = "") {
  if (value == null || Number.isNaN(value)) {
    return "—";
  }
  return `${Number(value).toFixed(decimals)}${suffix}`;
}

function metricGroup(name) {
  return state.payload?.metric_catalog?.find((group) => group.group === name) || null;
}

function metricSpecs() {
  return (state.payload?.metric_catalog || []).flatMap((group) => group.metrics || []);
}

function metricMultiplier(spec) {
  return spec?.unit === "percent" ? 100 : 1;
}

function metricSuffix(spec) {
  return spec?.unit === "percent" ? "%" : "";
}

function displayMetricValue(value, spec) {
  return value == null ? value : value * metricMultiplier(spec);
}

function formatRegisteredMetric(value, spec) {
  return formatMetricValue(
    displayMetricValue(value, spec),
    spec?.decimals ?? 2,
    metricSuffix(spec),
  );
}

function renderMetricGrid(container, metrics, specs, emptyText) {
  container.innerHTML = "";
  if (!metrics) {
    const empty = document.createElement("div");
    empty.className = "logit-empty";
    empty.textContent = emptyText;
    container.appendChild(empty);
    return;
  }

  specs.forEach((spec) => {
    const card = document.createElement("div");
    card.className = "metric-card";

    const labelRow = document.createElement("div");
    labelRow.className = "metric-label-row";

    const label = document.createElement("span");
    label.className = "metric-label";
    label.textContent = spec.label;

    const info = document.createElement("span");
    info.className = "metric-info";
    info.textContent = "i";
    info.tabIndex = 0;
    info.setAttribute("role", "img");
    info.setAttribute("aria-label", `${spec.label}: ${spec.description}`);
    info.dataset.tooltip = spec.description;

    const value = document.createElement("span");
    value.className = "metric-value";
    value.textContent = formatRegisteredMetric(metrics[spec.name], spec);

    labelRow.appendChild(label);
    labelRow.appendChild(info);
    card.appendChild(labelRow);
    card.appendChild(value);
    container.appendChild(card);
  });
}

function renderDepthList(container, entries, activeLayerIndex, spec) {
  container.innerHTML = "";
  if (!entries?.length || !spec) {
    const empty = document.createElement("div");
    empty.className = "logit-empty";
    empty.textContent = "Run a prompt to inspect layer contribution shifts.";
    container.appendChild(empty);
    return;
  }

  const values = entries.map((entry) => entry.metrics[spec.name]);
  const finiteValues = values.filter((value) => Number.isFinite(value));
  const maxMagnitude = Math.max(
    ...finiteValues.map((value) => Math.abs(value)),
    1e-6,
  );
  entries.forEach((entry) => {
    const metricValue = entry.metrics[spec.name];
    const row = document.createElement("div");
    row.className = `depth-row${entry.layer === activeLayerIndex ? " active" : ""}`;

    const value = document.createElement("span");
    value.className = "depth-value";
    value.textContent = formatRegisteredMetric(metricValue, spec);

    const barWrap = document.createElement("div");
    barWrap.className = "depth-bar-wrap";

    const bar = document.createElement("div");
    const isNegative = Number.isFinite(metricValue) && metricValue < 0;
    bar.className = `depth-bar${isNegative ? " negative" : ""}`;
    bar.style.height = `${Number.isFinite(metricValue) ? (Math.abs(metricValue) / maxMagnitude) * 100 : 0}%`;
    barWrap.appendChild(bar);

    const label = document.createElement("span");
    label.className = "depth-label";
    label.textContent = `L${String(entry.layer + 1).padStart(2, "0")}`;

    row.appendChild(value);
    row.appendChild(barWrap);
    row.appendChild(label);
    container.appendChild(row);
  });
}

function extractMetricSeries(entries, spec) {
  return entries.map((entry) => {
    const value = entry?.metrics?.[spec.name];
    if (value == null || Number.isNaN(value)) {
      return Number.NaN;
    }
    return displayMetricValue(value, spec);
  });
}

function paddedMetricRange(values) {
  const finite = values.filter((value) => Number.isFinite(value));
  if (!finite.length) {
    return { min: 0, max: 1 };
  }
  const min = Math.min(...finite);
  const max = Math.max(...finite);
  if (Math.abs(max - min) < 1e-9) {
    const pad = Math.max(Math.abs(max) * 0.02, 0.02);
    return { min: min - pad, max: max + pad };
  }
  const pad = (max - min) * 0.08;
  return { min: min - pad, max: max + pad };
}

function buildMetricTrendSvg(values, activeLayerIndex) {
  const width = 320;
  const height = 108;
  const left = 12;
  const right = width - 12;
  const top = 10;
  const bottom = height - 18;
  const plotWidth = Math.max(right - left, 1);
  const plotHeight = Math.max(bottom - top, 1);
  const finiteIndices = values.flatMap((value, index) => (Number.isFinite(value) ? [index] : []));
  if (!finiteIndices.length) {
    return "";
  }

  const range = paddedMetricRange(values);
  const xFor = (index) => {
    if (values.length <= 1) {
      return left + plotWidth / 2;
    }
    return left + (index / (values.length - 1)) * plotWidth;
  };
  const yFor = (value) => {
    const normalized = (value - range.min) / Math.max(range.max - range.min, 1e-9);
    return bottom - (normalized * plotHeight);
  };

  const path = finiteIndices
    .map((index, offset) => `${offset === 0 ? "M" : "L"} ${xFor(index).toFixed(2)} ${yFor(values[index]).toFixed(2)}`)
    .join(" ");

  const points = finiteIndices
    .map((index) => {
      const isActive = index === activeLayerIndex;
      const radius = isActive ? 4.5 : 2.5;
      const klass = isActive ? "trend-point active" : "trend-point";
      return `<circle class="${klass}" cx="${xFor(index).toFixed(2)}" cy="${yFor(values[index]).toFixed(2)}" r="${radius}"></circle>`;
    })
    .join("");

  const activeLine = activeLayerIndex >= 0 && activeLayerIndex < values.length
    ? `<line class="trend-active-line" x1="${xFor(activeLayerIndex).toFixed(2)}" y1="${top}" x2="${xFor(activeLayerIndex).toFixed(2)}" y2="${bottom}"></line>`
    : "";

  return `
    <svg viewBox="0 0 ${width} ${height}" class="metric-trend-svg" aria-hidden="true">
      <line class="trend-baseline" x1="${left}" y1="${bottom}" x2="${right}" y2="${bottom}"></line>
      ${activeLine}
      <path class="trend-line" d="${path}"></path>
      ${points}
    </svg>
  `;
}

function renderMetricTrends(container, entries, activeLayerIndex) {
  container.innerHTML = "";
  if (!entries?.length) {
    const empty = document.createElement("div");
    empty.className = "logit-empty";
    empty.textContent = "Run a prompt to inspect layer-by-layer metric trends.";
    container.appendChild(empty);
    return;
  }

  metricSpecs().forEach((spec) => {
    const values = extractMetricSeries(entries, spec);
    const currentValue = activeLayerIndex >= 0 ? values[activeLayerIndex] : Number.NaN;
    const finiteValues = values.filter((value) => Number.isFinite(value));

    const card = document.createElement("article");
    card.className = "trend-card";

    const header = document.createElement("div");
    header.className = "trend-card-header";

    const titleRow = document.createElement("div");
    titleRow.className = "metric-label-row";

    const title = document.createElement("span");
    title.className = "metric-label";
    title.textContent = spec.label;

    const info = document.createElement("span");
    info.className = "metric-info";
    info.textContent = "i";
    info.tabIndex = 0;
    info.setAttribute("role", "img");
    info.setAttribute("aria-label", `${spec.label}: ${spec.description}`);
    info.dataset.tooltip = spec.description;

    titleRow.appendChild(title);
    titleRow.appendChild(info);

    const current = document.createElement("span");
    current.className = "trend-current";
    current.textContent = `L${String(activeLayerIndex + 1).padStart(2, "0")} ${formatMetricValue(currentValue, spec.decimals, metricSuffix(spec))}`;

    header.appendChild(titleRow);
    header.appendChild(current);

    const axis = document.createElement("div");
    axis.className = "trend-axis";

    const maxLabel = document.createElement("span");
    maxLabel.textContent = finiteValues.length
      ? formatMetricValue(Math.max(...finiteValues), spec.decimals, metricSuffix(spec))
      : "—";

    const minLabel = document.createElement("span");
    minLabel.textContent = finiteValues.length
      ? formatMetricValue(Math.min(...finiteValues), spec.decimals, metricSuffix(spec))
      : "—";

    axis.appendChild(maxLabel);
    axis.appendChild(minLabel);

    const svgWrap = document.createElement("div");
    svgWrap.className = "trend-chart";
    svgWrap.innerHTML = buildMetricTrendSvg(values, activeLayerIndex);

    const chartRow = document.createElement("div");
    chartRow.className = "trend-chart-row";
    chartRow.appendChild(axis);
    chartRow.appendChild(svgWrap);

    card.appendChild(header);
    card.appendChild(chartRow);
    container.appendChild(card);
  });
}

function renderAnalysisPanels() {
  if (!state.payload) {
    elements.logitsMeta.textContent = "Awaiting analysis";
    renderLogitList(elements.logitsList, [], "Run a prompt to inspect layer LogitLens results.");
    elements.metricsTitle.textContent = "Activation Metrics";
    elements.attentionTitle.textContent = "Attention + Sink";
    elements.depthTitle.textContent = "Depth Utilization";
    elements.metricsMeta.textContent = "Current layer";
    elements.attentionMeta.textContent = "Current layer";
    elements.depthMeta.textContent = "Logit shift by layer";
    elements.depthInfo.setAttribute(
      "aria-label",
      "Depth Utilization: Run a prompt to inspect the registered contribution metric.",
    );
    elements.depthInfo.dataset.tooltip = "Run a prompt to inspect the registered contribution metric.";
    elements.trendMeta.textContent = "Layer-by-layer metric shapes";
    renderMetricGrid(elements.metricsGrid, null, [], "Run a prompt to inspect activation metrics.");
    renderMetricGrid(elements.attentionGrid, null, [], "Run a prompt to inspect attention metrics.");
    renderDepthList(elements.depthList, [], -1, null);
    renderMetricTrends(elements.metricTrends, [], -1);
    return;
  }

  const activationGroup = metricGroup("activation");
  const attentionGroup = metricGroup("attention");
  const contributionGroup = metricGroup("contribution");
  const contributionSpec = contributionGroup?.metrics?.[0] || null;
  elements.metricsTitle.textContent = activationGroup?.label || "Activation Metrics";
  elements.attentionTitle.textContent = attentionGroup?.label || "Attention Metrics";
  elements.depthTitle.textContent = contributionGroup?.label || "Layer Contribution";
  elements.depthMeta.textContent = contributionSpec
    ? `${contributionSpec.label} by layer`
    : "No contribution metric";
  const contributionDescription = contributionSpec?.description || "No contribution metric is registered.";
  elements.depthInfo.setAttribute(
    "aria-label",
    `${contributionSpec?.label || "Layer Contribution"}: ${contributionDescription}`,
  );
  elements.depthInfo.dataset.tooltip = contributionDescription;

  const active = activeTexture();
  if (!active) {
    elements.logitsMeta.textContent = "Select a step";
    renderLogitList(elements.logitsList, [], "No LogitLens data available.");
    renderMetricGrid(elements.metricsGrid, null, [], "No activation metrics available.");
    renderMetricGrid(elements.attentionGrid, null, [], "No attention metrics available.");
    renderDepthList(elements.depthList, state.layers || [], -1, contributionSpec);
    renderMetricTrends(elements.metricTrends, state.layers || [], -1);
    return;
  }

  const layerIndex = Math.max(active.layer, 0);
  const layerEntry = layerMap().get(layerIndex) || null;
  const topTokens = layerEntry?.top_tokens || [];
  const targetToken = state.payload.target_token === " " ? "␠" : state.payload.target_token;
  const isFinalLayer = state.payload.model && layerIndex === (state.payload.model.layer_count - 1);
  elements.logitsMeta.textContent = isFinalLayer
    ? `Final logits after ${targetToken}`
    : `Layer ${layerIndex + 1} logits after ${targetToken}`;
  renderLogitList(
    elements.logitsList,
    topTokens,
    state.layers.length ? "No LogitLens data for the current layer." : "Computing LogitLens and metrics…",
  );
  elements.metricsMeta.textContent = `Layer ${layerIndex + 1}`;
  elements.attentionMeta.textContent = `Layer ${layerIndex + 1}`;
  elements.depthMeta.textContent = contributionSpec
    ? `${contributionSpec.label} • current: Layer ${layerIndex + 1}`
    : `Current: Layer ${layerIndex + 1}`;
  elements.trendMeta.textContent = `Current marker: Layer ${layerIndex + 1}`;
  renderMetricGrid(
    elements.metricsGrid,
    layerEntry?.metrics,
    activationGroup?.metrics || [],
    state.layers.length ? "No activation metrics for the current layer." : "Computing activation metrics…",
  );
  renderMetricGrid(
    elements.attentionGrid,
    layerEntry?.metrics,
    attentionGroup?.metrics || [],
    state.layers.length ? "No attention metrics for the current layer." : "Computing attention metrics…",
  );
  renderDepthList(elements.depthList, state.layers || [], layerIndex, contributionSpec);
  renderMetricTrends(elements.metricTrends, state.layers || [], layerIndex);
}

function updateVisibleSteps(preferredStepIndex = null) {
  const families = selectedFamilies();
  const active = activeTexture();
  const keepStepIndex = preferredStepIndex ?? (active ? active.step_index : null);
  const rowIndices = displayRowIndices();

  state.visibleTextures = state.allTextures
    .filter((step) => families[familyForStep(step)])
    .map((step) => filterTextureRows(step, rowIndices));

  if (!state.visibleTextures.length) {
    state.visibleIndex = 0;
    elements.stepSlider.disabled = true;
    elements.playButton.disabled = true;
    elements.stepLabel.textContent = "Step: Select at least one stage family";
    elements.stepCounter.textContent = "0 / 0";
    renderAnalysisPanels();
    resizeCanvas();
    return;
  }

  const matchedIndex = state.visibleTextures.findIndex((step) => step.step_index === keepStepIndex);
  state.visibleIndex = matchedIndex >= 0 ? matchedIndex : 0;
  elements.stepSlider.disabled = false;
  elements.playButton.disabled = false;
  elements.stepSlider.max = String(Math.max(state.visibleTextures.length - 1, 0));
  elements.stepSlider.value = String(state.visibleIndex);
  updateStepLabel();
  renderAnalysisPanels();
  resizeCanvas();
}

function updateStepLabel() {
  const step = activeTexture();
  if (!step) {
    elements.stepLabel.textContent = "Step: —";
    elements.stepCounter.textContent = "0 / 0";
    updateStepSliderVisual();
    return;
  }
  elements.stepLabel.textContent = `Step: ${stepTitle(step)}`;
  elements.stepCounter.textContent = `${state.visibleIndex + 1} / ${state.visibleTextures.length}`;
  updateStepSliderVisual();
}

function describeModel(model) {
  if (!model) {
    return "Model metadata unavailable.";
  }
  if (model.layer_count > 0 && model.layer_width > 0) {
    return `${model.label} • ${model.layer_count} layers • width ${model.layer_width}`;
  }
  return `${model.label} • metadata unavailable until model config is accessible`;
}

function modelSource(model) {
  return model?.id?.startsWith("custom:") ? "custom" : "tl";
}

function defaultPromptForModel(model) {
  return model?.default_prompt || "The capital of France is";
}

function updateSelectedModelUi({ resetPrompt = false } = {}) {
  const active = state.models.find((model) => model.id === elements.modelSelect.value) || null;
  const loadedNote = active?.id === state.loadedModel ? " • loaded" : " • not loaded";
  elements.modelMeta.textContent = `${describeModel(active)}${active ? loadedNote : ""}`;
  elements.modelSelect.dataset.source = modelSource(active);

  if (!active) {
    return;
  }

  if (resetPrompt || state.lastPromptWasDefault) {
    elements.promptInput.value = defaultPromptForModel(active);
    state.lastPromptWasDefault = true;
  }
}

function clearResults() {
  stopPlayback();
  state.analysisRequestToken += 1;
  state.payload = null;
  state.layers = [];
  state.allTextures = [];
  state.visibleTextures = [];
  state.visibleIndex = 0;
  elements.tokenStrip.innerHTML = "";
  elements.analysisNote.textContent = "";
  elements.saveStatus.textContent = "";
  elements.stepLabel.textContent = "Step: —";
  elements.stepCounter.textContent = "0 / 0";
  elements.stepSlider.max = "0";
  elements.stepSlider.value = "0";
  elements.stepSlider.disabled = true;
  elements.stepSliderThumb.hidden = true;
  elements.playButton.disabled = true;
  renderAnalysisPanels();
  resizeCanvas();
}

function setVisibleStep(index) {
  if (!state.visibleTextures.length) {
    return;
  }

  state.visibleIndex = Math.max(0, Math.min(index, state.visibleTextures.length - 1));
  elements.stepSlider.value = String(state.visibleIndex);
  updateStepLabel();
  renderAnalysisPanels();
  render();
}

function togglePlayback() {
  if (!state.visibleTextures.length) {
    return;
  }

  if (state.playing) {
    stopPlayback();
    return;
  }

  state.playing = true;
  elements.playButton.textContent = "Pause";
  state.timer = window.setInterval(() => {
    const nextIndex = (state.visibleIndex + 1) % state.visibleTextures.length;
    setVisibleStep(nextIndex);
  }, 260);
}


async function showArchitecture() {
  if (!state.loadedModel) {
    return;
  }

  elements.architectureTitle.textContent = "Loading architecture…";
  elements.architectureContent.textContent = "Loading…";
  if (typeof elements.architectureDialog.showModal === "function") {
    if (!elements.architectureDialog.open) {
      elements.architectureDialog.showModal();
    }
  } else {
    elements.architectureDialog.setAttribute("open", "open");
  }

  try {
    const payload = await fetchJson("/api/architecture");
    elements.architectureTitle.textContent = payload.model.label;
    elements.architectureContent.textContent = payload.architecture;
  } catch (error) {
    elements.architectureTitle.textContent = "Architecture";
    elements.architectureContent.textContent = error.message;
  }
}

function closeArchitecture() {
  if (typeof elements.architectureDialog.close === "function") {
    elements.architectureDialog.close();
  } else {
    elements.architectureDialog.removeAttribute("open");
  }
}

function drawBackdrop(context, width, height) {
  const sky = context.createLinearGradient(0, 0, 0, height);
  sky.addColorStop(0, "rgba(6, 16, 28, 0.96)");
  sky.addColorStop(0.55, "rgba(3, 11, 20, 0.98)");
  sky.addColorStop(1, "rgba(1, 6, 12, 1)");
  context.fillStyle = sky;
  context.fillRect(0, 0, width, height);

  const glow = context.createRadialGradient(width * 0.5, height * 1.05, 20, width * 0.5, height * 1.05, width * 0.55);
  glow.addColorStop(0, "rgba(105, 143, 224, 0.42)");
  glow.addColorStop(0.45, "rgba(47, 86, 146, 0.15)");
  glow.addColorStop(1, "rgba(0, 0, 0, 0)");
  context.fillStyle = glow;
  context.fillRect(0, 0, width, height);
}

function groupKey(step) {
  return step.stage === "embeddings" ? "embeddings" : `layer-${step.layer}`;
}

function groupLabel(step) {
  return step.stage === "embeddings" ? "EMB" : `L${String(layerDisplayIndex(step)).padStart(2, "0")}`;
}

function buildOverviewLayout(steps, overview) {
  const groupKeys = steps.map(groupKey);
  const groupStarts = [];
  let groupBreakCount = 0;

  steps.forEach((step, index) => {
    if (index === 0 || groupKeys[index] !== groupKeys[index - 1]) {
      groupStarts.push(index);
      if (index > 0) {
        groupBreakCount += 1;
      }
    }
  });

  const embeddingGapBonus = steps.some((step) => step.stage === "embeddings") ? (EMBEDDING_GROUP_GAP - GROUP_GAP) : 0;
  const totalGap = (Math.max(steps.length - 1, 0) * PANEL_GAP) + (groupBreakCount * GROUP_GAP) + embeddingGapBonus + EMBEDDING_LABEL_OFFSET;
  const unitWidth = Math.max((overview.width - totalGap) / Math.max(steps.length, 1), 3.5);
  const positions = [];
  let cursor = overview.x + EMBEDDING_LABEL_OFFSET;

  steps.forEach((step, index) => {
    if (index > 0) {
      cursor += PANEL_GAP;
      if (groupKeys[index] !== groupKeys[index - 1]) {
        cursor += groupKeys[index - 1] === "embeddings" ? EMBEDDING_GROUP_GAP : GROUP_GAP;
      }
    }
    positions.push(cursor);
    cursor += unitWidth;
  });

  return { unitWidth, positions, groupStarts };
}

function updateStepSliderVisual() {
  const active = activeTexture();
  const width = elements.canvas.clientWidth;
  if (!active || !state.allTextures.length || width <= 48) {
    elements.stepSliderThumb.hidden = true;
    return;
  }

  const overview = { x: 24, width: width - 48 };
  const layout = buildOverviewLayout(state.allTextures, overview);
  const activeIndex = state.allTextures.findIndex(
    (step) => step.step_index === active.step_index,
  );
  if (activeIndex < 0) {
    elements.stepSliderThumb.hidden = true;
    return;
  }

  const center = layout.positions[activeIndex] + (layout.unitWidth / 2);
  const position = ((center - overview.x) / overview.width) * 100;
  elements.stepSliderShell.style.setProperty(
    "--step-position",
    `${Math.max(0, Math.min(position, 100)).toFixed(3)}%`,
  );
  elements.stepSliderThumb.hidden = false;
}

function drawOverview(context, overview) {
  const steps = state.allTextures;
  const active = activeTexture();
  const families = selectedFamilies();
  const layout = buildOverviewLayout(steps, overview);

  context.save();
  context.strokeStyle = "rgba(155, 212, 255, 0.08)";
  context.strokeRect(overview.x, overview.y, overview.width, overview.height);

  steps.forEach((step, index) => {
    const x = layout.positions[index];
    const y = overview.y + 24;
    const width = layout.unitWidth;
    const height = overview.height - 36;
    const enabled = families[familyForStep(step)];

    context.globalAlpha = active && step.step_index === active.step_index ? 1 : enabled ? 0.32 : 0.08;
    context.imageSmoothingEnabled = false;
    context.drawImage(step.canvas, x, y, width, height);

    if (index < steps.length - 1 && groupKey(steps[index + 1]) !== groupKey(step)) {
      context.globalAlpha = 1;
      context.fillStyle = "rgba(149, 192, 255, 0.08)";
      context.fillRect(x + width + 3, y - 10, 1, height + 20);
    }

    if (index === 0 || groupKey(steps[index - 1]) !== groupKey(step)) {
      context.globalAlpha = 1;
      context.fillStyle = "rgba(228, 243, 255, 0.52)";
      context.font = "11px IBM Plex Sans";
      const labelX = step.stage === "embeddings" ? x - EMBEDDING_LABEL_OFFSET + 2 : x;
      context.fillText(groupLabel(step), labelX, overview.y + 14);
    }
  });

  if (active) {
    const activeIndex = steps.findIndex((step) => step.step_index === active.step_index);
    const activeX = layout.positions[activeIndex];
    const activeWidth = layout.unitWidth;
    context.globalAlpha = 1;
    context.shadowColor = ACTIVE;
    context.shadowBlur = 20;
    context.strokeStyle = ACTIVE;
    context.lineWidth = 2;
    context.strokeRect(activeX - 2, overview.y + 20, activeWidth + 4, overview.height - 28);
  }
  context.restore();
}

function drawHotspots(context, detail, step) {
  if (!step.hotspots.length) {
    return;
  }

  context.save();
  const count = Math.min(140, step.hotspots.length);

  for (let index = 0; index < count; index += 1) {
    const hotspot = step.hotspots[(index * 29 + step.step_index * 17) % step.hotspots.length];
    const baseX = detail.x + ((hotspot.x + 0.5) / step.cols) * detail.width;
    const baseY = detail.y + ((hotspot.y + 0.5) / Math.max(step.rows, 1)) * detail.height;
    const color = hotspot.norm >= 0 ? "rgba(94, 234, 212, 0.34)" : "rgba(249, 168, 212, 0.34)";
    const radius = 1.2 + hotspot.magnitude * 3.8;

    context.fillStyle = color;
    context.shadowColor = color;
    context.shadowBlur = 10 + hotspot.magnitude * 10;
    context.beginPath();
    context.arc(baseX, baseY, radius, 0, Math.PI * 2);
    context.fill();
  }

  context.restore();
}

function drawDetail(context, detail) {
  const step = activeTexture();
  if (!step) {
    context.fillStyle = "rgba(228, 243, 255, 0.56)";
    context.font = "500 18px IBM Plex Sans";
    context.fillText("Enable at least one stage family to inspect a slice.", 28, detail.y + 18);
    return;
  }

  context.save();
  context.fillStyle = "rgba(10, 24, 41, 0.72)";
  context.fillRect(detail.x - 1, detail.y - 1, detail.width + 2, detail.height + 2);
  context.imageSmoothingEnabled = false;
  context.drawImage(step.canvas, detail.x, detail.y, detail.width, detail.height);
  drawHotspots(context, detail, step);

  context.fillStyle = "rgba(228, 243, 255, 0.92)";
  context.font = "600 18px IBM Plex Sans";
  context.fillText(stepTitle(step), detail.x, detail.y - 18);
  context.font = "12px IBM Plex Sans";
  context.fillStyle = "rgba(169, 207, 241, 0.72)";
  context.fillText(`${step.rows} tokens × ${step.cols} hidden dims`, detail.x, detail.y + detail.height + 18);

  const tokens = displayTokens();
  const tokenLabelCount = tokens.length;
  const fontSize = 12;
  context.font = `${fontSize}px IBM Plex Sans`;
  for (let index = 0; index < tokenLabelCount; index += 1) {
    const y = detail.y + ((index + 0.5) * TOKEN_ROW_HEIGHT);
    context.fillStyle = "rgba(212, 233, 255, 0.72)";
    context.fillText(tokens[index], detail.x - 116, y + 4);
  }
  context.restore();
}

function render() {
  const context = elements.canvas.getContext("2d");
  const width = elements.canvas.clientWidth;
  const height = elements.canvas.clientHeight;

  context.clearRect(0, 0, width, height);
  drawBackdrop(context, width, height);

  if (!state.payload) {
    context.fillStyle = "rgba(228, 243, 255, 0.56)";
    context.font = "500 20px IBM Plex Sans";
    context.fillText("Run a prompt to map the layer-by-layer flow.", 28, 42);
    return;
  }

  const tokenCount = displayTokens().length;
  const detailHeight = Math.max(tokenCount, 1) * TOKEN_ROW_HEIGHT;
  const overview = {
    x: 24,
    y: CANVAS_TOP_PADDING,
    width: width - 48,
    height: OVERVIEW_HEIGHT,
  };
  const detail = {
    x: DETAIL_LEFT_GUTTER,
    y: overview.y + overview.height + DETAIL_TOP_GAP,
    width: width - DETAIL_LEFT_GUTTER - 28,
    height: detailHeight,
  };

  drawOverview(context, overview);
  drawDetail(context, detail);
}

function renderSkippedModels(skipped) {
  const line = elements.skippedModels;
  if (!line) {
    return;
  }
  if (!skipped.length) {
    line.hidden = true;
    line.textContent = "";
    return;
  }
  const described = skipped
    .map((entry) => `${entry.name}.py (${entry.error})`)
    .join(", ");
  line.textContent = `Skipped ${skipped.length === 1 ? "model file" : "model files"}: ${described}`;
  line.hidden = false;
}

async function loadModels() {
  const payload = await fetchJson("/api/models");
  state.models = payload.models;
  state.loggingEnabled = Boolean(payload.logging_enabled);
  renderSkippedModels(payload.skipped || []);
  if (!state.loggingEnabled) {
    elements.saveRun.checked = false;
    elements.saveActivations.checked = false;
  }
  elements.modelSelect.innerHTML = "";
  payload.models.forEach((model) => {
    const option = document.createElement("option");
    option.value = model.id;
    const source = modelSource(model);
    option.textContent = `${source === "custom" ? "◆" : "●"}  ${model.label}`;
    option.className = `model-option-${source}`;
    option.title = source === "custom"
      ? "Custom backend"
      : "TransformerLens backend";
    elements.modelSelect.appendChild(option);
  });
  state.loadedModel = payload.loaded;
  elements.modelSelect.value = payload.loaded || payload.models[0]?.id || "";
  updateSelectedModelUi({ resetPrompt: true });
  setAppState(state.loadedModel ? "ready" : "empty");
}

async function loadSelectedModel() {
  const name = elements.modelSelect.value;
  if (!name) {
    throw new Error("Select a model first.");
  }

  setAppState("loading", "Loading model…");
  try {
    const payload = await fetchJson("/api/model/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });
    state.loadedModel = payload.model.id;
    updateSelectedModelUi();
    setAppState("ready");
    return payload.model;
  } catch (error) {
    state.loadedModel = null;
    updateSelectedModelUi();
    setAppState("empty");
    setStatus("Error", "busy");
    throw error;
  }
}

async function unloadModel() {
  setAppState("loading", "Unloading model…");
  try {
    await fetchJson("/api/model/unload", { method: "POST" });
    state.loadedModel = null;
    updateSelectedModelUi();
    setAppState("empty");
  } catch (error) {
    setAppState(state.loadedModel ? "ready" : "empty");
    setStatus("Error", "busy");
    elements.modelMeta.textContent = error.message;
  }
}

async function analyzePrompt() {
  stopPlayback();
  const requestToken = state.analysisRequestToken + 1;
  state.analysisRequestToken = requestToken;
  const requestedModel = elements.modelSelect.value;

  try {
    if (state.loadedModel !== requestedModel) {
      await loadSelectedModel();
    }
    setAppState("running", "Running prompt…");
    const payload = await fetchJson("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: elements.promptInput.value,
        save: elements.saveRun.checked,
        save_activations: elements.saveActivations.checked,
      }),
    });

    if (requestToken !== state.analysisRequestToken) {
      return;
    }
    state.loadedModel = payload.model?.id || null;
    updateSelectedModelUi();
    if (state.loadedModel !== requestedModel) {
      throw new Error(
        `The loaded model changed to ${payload.model?.label || state.loadedModel} in another client. Analyze again to use the selected model.`,
      );
    }
    state.payload = payload;
    state.layers = payload.layers || [];
    state.allTextures = payload.steps.map(createTexture);
    renderTokenStrip();
    renderAnalysisPanels();
    elements.analysisNote.textContent = analysisSummary();
    elements.saveStatus.textContent = payload.saved_to
      ? `Saved to ${payload.saved_to}`
      : "";
    resizeCanvas();
    updateVisibleSteps();
    setAppState("ready");
  } catch (error) {
    if (requestToken !== state.analysisRequestToken) {
      return;
    }
    clearResults();
    setAppState(state.loadedModel ? "ready" : "empty");
    setStatus("Error", "busy");
    elements.stepLabel.textContent = `Step: ${error.message}`;
  }
}

elements.loadButton.addEventListener("click", async () => {
  try {
    await loadSelectedModel();
  } catch (error) {
    elements.modelMeta.textContent = error.message;
  }
});
elements.unloadButton.addEventListener("click", unloadModel);
elements.analyzeButton.addEventListener("click", analyzePrompt);
elements.saveRun.addEventListener("change", () => {
  if (!elements.saveRun.checked) {
    elements.saveActivations.checked = false;
  }
  setAppState(state.phase);
});
elements.playButton.addEventListener("click", togglePlayback);
elements.architectureButton.addEventListener("click", showArchitecture);
elements.architectureClose.addEventListener("click", closeArchitecture);
elements.architectureDialog.addEventListener("click", (event) => {
  if (event.target === elements.architectureDialog) {
    closeArchitecture();
  }
});
elements.stepSlider.addEventListener("input", (event) => {
  setVisibleStep(Number(event.target.value));
});
[elements.toggleEmb, elements.toggleAttn, elements.toggleResid, elements.toggleMlp].forEach((toggle) => {
  toggle.addEventListener("change", () => {
    stopPlayback();
    updateVisibleSteps();
  });
});
elements.toggleSpecial.addEventListener("change", () => {
  stopPlayback();
  if (state.payload) {
    renderTokenStrip();
    const active = activeTexture();
    updateVisibleSteps(active ? active.step_index : null);
    elements.analysisNote.textContent = analysisSummary();
  }
});
window.addEventListener("resize", resizeCanvas);
elements.promptInput.addEventListener("input", () => {
  const active = state.models.find((model) => model.id === elements.modelSelect.value) || null;
  state.lastPromptWasDefault = elements.promptInput.value === defaultPromptForModel(active);
});
elements.modelSelect.addEventListener("change", () => {
  clearResults();
  updateSelectedModelUi({ resetPrompt: true });
  setAppState(state.loadedModel ? "ready" : "empty");
});

loadModels()
  .then(() => {
    renderAnalysisPanels();
    resizeCanvas();
  })
  .catch((error) => {
    setAppState("empty");
    setStatus("Error", "busy");
    elements.modelMeta.textContent = error.message;
    renderAnalysisPanels();
    resizeCanvas();
  });
