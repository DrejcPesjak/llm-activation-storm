const state = {
  runs: [],
  selections: new Map(),
  result: null,
  loadedDir: null,
  filters: {
    sort: "timestamp_desc",
    timeWindow: "all",
    prompt: "",
    batch: "all",
    modelIds: new Set(),
    layerCounts: new Set(),
    promptModes: new Set(),
  },
};

const elements = {
  statusPill: document.getElementById("status-pill"),
  runCount: document.getElementById("run-count"),
  runList: document.getElementById("run-list"),
  logDirInput: document.getElementById("log-dir-input"),
  promptFilterInput: document.getElementById("prompt-filter-input"),
  batchFilterSelect: document.getElementById("batch-filter-select"),
  refreshRunsButton: document.getElementById("refresh-runs-button"),
  selectAllButton: document.getElementById("select-all-button"),
  selectAllIcon: document.getElementById("select-all-icon"),
  clearFiltersToolbarButton: document.getElementById("clear-filters-toolbar-button"),
  sortButton: document.getElementById("sort-button"),
  filterButton: document.getElementById("filter-button"),
  clearFiltersButton: document.getElementById("clear-filters-button"),
  sortSelect: document.getElementById("sort-select"),
  timeFilterSelect: document.getElementById("time-filter-select"),
  modelFilterOptions: document.getElementById("model-filter-options"),
  layerFilterOptions: document.getElementById("layer-filter-options"),
  modeFilterOptions: document.getElementById("mode-filter-options"),
  modeSelect: document.getElementById("mode-select"),
  analyzeButton: document.getElementById("analyze-button"),
  selectionSummary: document.getElementById("selection-summary"),
  selectionError: document.getElementById("selection-error"),
  resultsTitle: document.getElementById("results-title"),
  resultsMeta: document.getElementById("results-meta"),
  groupSummary: document.getElementById("group-summary"),
  metricSections: document.getElementById("metric-sections"),
  differenceSection: document.getElementById("difference-section"),
  sortDialog: document.getElementById("sort-dialog"),
  sortCloseButton: document.getElementById("sort-close-button"),
  filterDialog: document.getElementById("filter-dialog"),
  filterCloseButton: document.getElementById("filter-close-button"),
};

const COLORS = {
  a: "#8ad3ee",
  b: "#f4b6d9",
  difference: "#fef08a",
};

async function fetchJson(url, options = {}) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (_error) {
    throw new Error(`Network request failed for ${url}.`);
  }
  const raw = await response.text();
  const payload = raw ? JSON.parse(raw) : {};
  if (!response.ok) {
    throw new Error(payload.error || `Request failed with HTTP ${response.status}.`);
  }
  return payload;
}

function setStatus(label, className) {
  elements.statusPill.textContent = label;
  elements.statusPill.className = `pill ${className}`;
}

function runLookup(runId) {
  return state.runs.find((run) => run.run_id === runId) || null;
}

function ensureSelection(runId) {
  if (!state.selections.has(runId)) {
    state.selections.set(runId, { checked: false, group: "a" });
  }
  return state.selections.get(runId);
}

function currentTimeCutoffMs() {
  const durations = {
    "30m": 30 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
    "3d": 3 * 24 * 60 * 60 * 1000,
    "7d": 7 * 24 * 60 * 60 * 1000,
  };
  const duration = durations[state.filters.timeWindow];
  return duration ? Date.now() - duration : null;
}

function visibleRuns() {
  const cutoff = currentTimeCutoffMs();
  const promptNeedle = state.filters.prompt.trim().toLocaleLowerCase();
  const filtered = state.runs.filter((run) => {
    if (state.filters.modelIds.size && !state.filters.modelIds.has(run.model_id)) {
      return false;
    }
    if (state.filters.layerCounts.size && !state.filters.layerCounts.has(String(run.layer_count))) {
      return false;
    }
    if (state.filters.promptModes.size && !state.filters.promptModes.has(run.prompt_mode)) {
      return false;
    }
    if (promptNeedle && !run.prompt.toLocaleLowerCase().includes(promptNeedle)) {
      return false;
    }
    if (state.filters.batch === "none" && run.batch_id !== null) {
      return false;
    }
    if (state.filters.batch !== "all" && state.filters.batch !== "none" && run.batch_id !== state.filters.batch) {
      return false;
    }
    if (cutoff !== null && new Date(run.timestamp).getTime() < cutoff) {
      return false;
    }
    return true;
  });
  const comparators = {
    timestamp_desc: (left, right) => new Date(right.timestamp) - new Date(left.timestamp),
    timestamp_asc: (left, right) => new Date(left.timestamp) - new Date(right.timestamp),
    model_asc: (left, right) => left.model_label.localeCompare(right.model_label) || new Date(right.timestamp) - new Date(left.timestamp),
    model_desc: (left, right) => right.model_label.localeCompare(left.model_label) || new Date(right.timestamp) - new Date(left.timestamp),
  };
  return filtered.sort(comparators[state.filters.sort] || comparators.timestamp_desc);
}

function selectedRunIds() {
  return visibleRuns().flatMap((run) => (
    ensureSelection(run.run_id).checked ? [run.run_id] : []
  ));
}

function selectedGroupRunIds(group) {
  return visibleRuns().flatMap((run) => {
    const selection = ensureSelection(run.run_id);
    return selection.checked && selection.group === group ? [run.run_id] : [];
  });
}

function formatTimestamp(timestamp) {
  return timestamp
    .replace("T", " ")
    .replace(/(\d{2}:\d{2}):\d{2}(?:\.\d+)?/, "$1");
}

function validationMessage() {
  const mode = elements.modeSelect.value;
  const selected = selectedRunIds();
  const selectedRuns = selected.map(runLookup).filter(Boolean);
  const modelIds = new Set(selectedRuns.map((run) => run.model_id));
  if (mode === "average") {
    if (!selected.length) {
      return "Select at least one visible run to average.";
    }
    return modelIds.size > 1 ? "Average selected requires one model." : "";
  }
  if (mode === "two_runs") {
    if (selected.length !== 2) {
      return "Compare two runs requires exactly two visible runs.";
    }
    return modelIds.size > 1 ? "Compare two runs requires one model." : "";
  }
  const groupA = selectedGroupRunIds("a").map(runLookup).filter(Boolean);
  const groupB = selectedGroupRunIds("b").map(runLookup).filter(Boolean);
  if (!groupA.length || !groupB.length) {
    return "Group comparison requires at least one visible run in each group.";
  }
  if (new Set(groupA.map((run) => run.model_id)).size > 1) {
    return "Group A must contain one model.";
  }
  if (new Set(groupB.map((run) => run.model_id)).size > 1) {
    return "Group B must contain one model.";
  }
  return "";
}

function updateSelectionMeta() {
  const selected = selectedRunIds();
  const mode = elements.modeSelect.value;
  elements.selectionSummary.textContent = mode === "two_groups"
    ? `Selected ${selected.length} visible runs • Group A ${selectedGroupRunIds("a").length} • Group B ${selectedGroupRunIds("b").length}`
    : `Selected ${selected.length} visible runs`;
  elements.selectionError.textContent = validationMessage();
}

function renderCheckboxFilter(container, options, selectedSet, valueKey, labelKey) {
  container.innerHTML = "";
  options.forEach((option) => {
    const item = document.createElement("label");
    item.className = "cross-filter-item";
    const input = document.createElement("input");
    const value = String(option[valueKey]);
    input.type = "checkbox";
    input.checked = selectedSet.has(value);
    input.addEventListener("change", () => {
      if (input.checked) {
        selectedSet.add(value);
      } else {
        selectedSet.delete(value);
      }
      renderRunList();
      updateSelectionMeta();
    });
    const text = document.createElement("span");
    text.textContent = option[labelKey];
    item.append(input, text);
    container.appendChild(item);
  });
}

function renderFilters() {
  const models = Array.from(new Map(state.runs.map((run) => [
    run.model_id,
    { id: run.model_id, label: run.model_label },
  ])).values()).sort((left, right) => left.label.localeCompare(right.label));
  const layers = Array.from(new Set(state.runs.map((run) => run.layer_count)))
    .sort((left, right) => left - right)
    .map((count) => ({ count, label: `${count} layers` }));
  const modes = Array.from(new Set(state.runs.map((run) => run.prompt_mode)))
    .sort()
    .map((mode) => ({ mode, label: mode }));
  renderCheckboxFilter(elements.modelFilterOptions, models, state.filters.modelIds, "id", "label");
  renderCheckboxFilter(elements.layerFilterOptions, layers, state.filters.layerCounts, "count", "label");
  renderCheckboxFilter(elements.modeFilterOptions, modes, state.filters.promptModes, "mode", "label");

  const previousBatch = state.filters.batch;
  elements.batchFilterSelect.innerHTML = "";
  [["all", "All batches"], ["none", "No batch"], ...Array.from(
    new Set(state.runs.map((run) => run.batch_id).filter(Boolean)),
  ).sort().map((batchId) => [batchId, batchId])].forEach(([value, label]) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = label;
    elements.batchFilterSelect.appendChild(option);
  });
  state.filters.batch = Array.from(elements.batchFilterSelect.options)
    .some((option) => option.value === previousBatch) ? previousBatch : "all";
  elements.batchFilterSelect.value = state.filters.batch;
}

function clearAllFilters() {
  state.filters.sort = "timestamp_desc";
  state.filters.timeWindow = "all";
  state.filters.prompt = "";
  state.filters.batch = "all";
  state.filters.modelIds.clear();
  state.filters.layerCounts.clear();
  state.filters.promptModes.clear();
  elements.sortSelect.value = state.filters.sort;
  elements.timeFilterSelect.value = state.filters.timeWindow;
  elements.promptFilterInput.value = "";
  renderFilters();
  renderRunList();
  updateSelectionMeta();
}

function renderRunList() {
  elements.runList.innerHTML = "";
  const runs = visibleRuns();
  elements.runCount.textContent = `${state.runs.length} total • ${runs.length} visible`;
  const allSelected = runs.length > 0 && runs.every((run) => ensureSelection(run.run_id).checked);
  elements.selectAllIcon.textContent = allSelected ? "check_box" : "check_box_outline_blank";
  elements.selectAllButton.title = allSelected ? "Deselect all visible" : "Select all visible";
  if (!runs.length) {
    const empty = document.createElement("p");
    empty.className = "cross-panel-note";
    empty.textContent = state.runs.length
      ? "No logged runs match the active filters."
      : "No metrics logs found in this folder.";
    elements.runList.appendChild(empty);
    return;
  }
  const showGroups = elements.modeSelect.value === "two_groups";
  runs.forEach((run) => {
    const selection = ensureSelection(run.run_id);
    const card = document.createElement("label");
    card.className = `run-card${selection.checked ? " selected" : ""}`;
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = selection.checked;
    checkbox.addEventListener("change", () => {
      selection.checked = checkbox.checked;
      if (!selection.checked) {
        selection.group = "a";
      }
      renderRunList();
      updateSelectionMeta();
    });
    const body = document.createElement("div");
    body.className = "run-card-body";
    const top = document.createElement("div");
    top.className = "run-card-top";
    const model = document.createElement("strong");
    model.textContent = run.model_label;
    const timestamp = document.createElement("span");
    timestamp.className = "run-card-time";
    timestamp.textContent = formatTimestamp(run.timestamp);
    const origin = document.createElement("span");
    origin.className = `run-card-origin run-card-origin-${run.source}`;
    origin.textContent = run.source.toUpperCase();
    const meta = document.createElement("span");
    meta.className = "run-card-meta";
    meta.append(origin, timestamp);
    top.append(model, meta);
    const prompt = document.createElement("div");
    prompt.className = "run-card-prompt";
    prompt.textContent = run.prompt_preview;
    const tags = document.createElement("div");
    tags.className = "run-card-tags";
    [run.batch_id].filter(Boolean).forEach((text) => {
      const tag = document.createElement("span");
      tag.className = "run-card-tag";
      tag.textContent = text;
      tags.appendChild(tag);
    });
    body.append(top, prompt);
    if (tags.childElementCount) {
      body.appendChild(tags);
    }
    if (showGroups && selection.checked) {
      const row = document.createElement("div");
      row.className = "group-toggle-row";
      ["a", "b"].forEach((group) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = `group-chip${selection.group === group ? " active" : ""}`;
        button.textContent = `Group ${group.toUpperCase()}`;
        button.addEventListener("click", (event) => {
          event.preventDefault();
          selection.group = group;
          renderRunList();
          updateSelectionMeta();
        });
        row.appendChild(button);
      });
      body.appendChild(row);
    }
    card.append(checkbox, body);
    elements.runList.appendChild(card);
  });
}

function clearResults() {
  state.result = null;
  elements.resultsTitle.textContent = "Awaiting analysis";
  elements.resultsMeta.textContent = "Select logged runs and choose an action.";
  elements.groupSummary.innerHTML = "";
  elements.metricSections.innerHTML = "";
  elements.differenceSection.innerHTML = "";
}

const CHART = { left: 64, right: 334, top: 18, bottom: 125, width: 352 };

function xPosition(depth) {
  return CHART.left + (0.04 + depth * 0.92) * (CHART.right - CHART.left);
}

function yPosition(value, bounds) {
  return CHART.top + (1 - (value - bounds.min) / (bounds.max - bounds.min || 1))
    * (CHART.bottom - CHART.top);
}

function finite(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function paddedBounds(series, includeZero = false) {
  const values = series.flatMap((points) => points.flatMap((point) => (
    finite(point.mean) ? [point.mean - (point.std || 0), point.mean + (point.std || 0)] : []
  )));
  if (includeZero) {
    values.push(0);
  }
  if (!values.length) {
    return { min: 0, max: 1 };
  }
  let min = Math.min(...values);
  let max = Math.max(...values);
  const padding = (max - min || Math.abs(max) || 1) * 0.1;
  min -= padding;
  max += padding;
  return { min, max };
}

function linePath(points, bounds) {
  let drawing = false;
  return points.map((point) => {
    if (!finite(point.mean)) {
      drawing = false;
      return "";
    }
    const command = drawing ? "L" : "M";
    drawing = true;
    return `${command} ${xPosition(point.relative_depth).toFixed(2)} ${yPosition(point.mean, bounds).toFixed(2)}`;
  }).filter(Boolean).join(" ");
}

function bandPaths(points, bounds) {
  const segments = [];
  let segment = [];
  points.forEach((point) => {
    if (finite(point.mean) && finite(point.std)) {
      segment.push(point);
    } else if (segment.length) {
      segments.push(segment);
      segment = [];
    }
  });
  if (segment.length) {
    segments.push(segment);
  }
  return segments.map((pointsInSegment) => {
    const upper = pointsInSegment.map((point) => (
      `${xPosition(point.relative_depth).toFixed(2)} ${yPosition(point.mean + point.std, bounds).toFixed(2)}`
    ));
    const lower = [...pointsInSegment].reverse().map((point) => (
      `${xPosition(point.relative_depth).toFixed(2)} ${yPosition(point.mean - point.std, bounds).toFixed(2)}`
    ));
    return `M ${upper.join(" L ")} L ${lower.join(" L ")} Z`;
  });
}

function metricMultiplier(metric) {
  return metric.unit === "percent" ? 100 : 1;
}

function displaySeries(points, metric, difference = false) {
  const multiplier = metricMultiplier(metric);
  return points.map((point) => ({
    relative_depth: point.relative_depth,
    mean: (difference ? point.mean_delta : point.mean) === null
      ? null
      : (difference ? point.mean_delta : point.mean) * multiplier,
    std: difference || point.std === null ? 0 : point.std * multiplier,
  }));
}

function formatRaw(value, metric) {
  if (!finite(value)) {
    return "—";
  }
  const suffix = metric.unit === "percent" ? "%" : "";
  return `${(value * metricMultiplier(metric)).toFixed(metric.decimals ?? 2)}${suffix}`;
}

function formatAxisValue(value, metric) {
  const absolute = Math.abs(value);
  const suffix = metric.unit === "percent" ? "%" : "";
  if (absolute >= 10000 || (absolute > 0 && absolute < 0.001)) {
    return `${value.toExponential(1)}${suffix}`;
  }
  return `${value.toFixed(Math.min(metric.decimals ?? 2, 3))}${suffix}`;
}

function addChartAxes(chart, bounds, metric) {
  for (let index = 0; index < 4; index += 1) {
    const value = bounds.min + (bounds.max - bounds.min) * index / 3;
    const y = yPosition(value, bounds);
    const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
    line.setAttribute("x1", CHART.left);
    line.setAttribute("x2", CHART.right);
    line.setAttribute("y1", y.toFixed(2));
    line.setAttribute("y2", y.toFixed(2));
    line.setAttribute("class", "cross-grid-line");
    chart.appendChild(line);
    const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
    label.setAttribute("x", "58");
    label.setAttribute("y", (y + 4).toFixed(2));
    label.setAttribute("text-anchor", "end");
    label.setAttribute("class", "cross-tick-label");
    label.textContent = formatAxisValue(value, metric);
    chart.appendChild(label);
  }
  [0, 0.5, 1].forEach((depth) => {
    const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
    label.setAttribute("x", xPosition(depth).toFixed(2));
    label.setAttribute("y", "140");
    label.setAttribute("text-anchor", "middle");
    label.setAttribute("class", "cross-tick-label");
    label.textContent = `${depth * 100}%`;
    chart.appendChild(label);
  });
}

function appendSeries(chart, points, bounds, color, fill) {
  bandPaths(points, bounds).forEach((pathData) => {
    const band = document.createElementNS("http://www.w3.org/2000/svg", "path");
    band.setAttribute("d", pathData);
    band.setAttribute("fill", fill);
    chart.appendChild(band);
  });
  const line = document.createElementNS("http://www.w3.org/2000/svg", "path");
  line.setAttribute("d", linePath(points, bounds));
  line.setAttribute("stroke", color);
  line.setAttribute("class", "cross-line");
  chart.appendChild(line);
}

function createMetricCard(metric, result) {
  const card = document.createElement("article");
  card.className = "cross-metric-card";
  const header = document.createElement("div");
  header.className = "cross-metric-card-header";
  const title = document.createElement("strong");
  title.textContent = metric.label;
  header.appendChild(title);
  const chart = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  chart.setAttribute("viewBox", `0 0 ${CHART.width} 156`);
  chart.setAttribute("class", "cross-chart");
  const seriesA = displaySeries(result.group_a.metric_trends[metric.name], metric);
  const seriesB = result.group_b
    ? displaySeries(result.group_b.metric_trends[metric.name], metric)
    : null;
  const bounds = paddedBounds([seriesA, ...(seriesB ? [seriesB] : [])]);
  addChartAxes(chart, bounds, metric);
  appendSeries(chart, seriesA, bounds, COLORS.a, "rgba(138, 211, 238, 0.18)");
  if (seriesB) {
    appendSeries(chart, seriesB, bounds, COLORS.b, "rgba(244, 182, 217, 0.18)");
  }
  const footer = document.createElement("div");
  footer.className = "cross-metric-footer";
  const summaryA = result.group_a.metric_summaries[metric.name];
  const rows = [`A final ${formatRaw(summaryA.final_value, metric)} • peak ${formatRaw(summaryA.peak_value, metric)} @ ${formatRaw(summaryA.peak_depth, { unit: "percent", decimals: 0 })}`];
  if (result.group_b) {
    const summaryB = result.group_b.metric_summaries[metric.name];
    rows.push(`B final ${formatRaw(summaryB.final_value, metric)} • peak ${formatRaw(summaryB.peak_value, metric)} @ ${formatRaw(summaryB.peak_depth, { unit: "percent", decimals: 0 })}`);
  }
  footer.innerHTML = rows.map((row) => `<span>${row}</span>`).join("");
  card.append(header, chart, footer);
  return card;
}

function createDifferenceCard(metric, result) {
  const card = document.createElement("article");
  card.className = "cross-metric-card difference";
  const header = document.createElement("div");
  header.className = "cross-metric-card-header";
  const title = document.createElement("strong");
  title.textContent = `${metric.label} · B − A`;
  header.appendChild(title);
  const chart = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  chart.setAttribute("viewBox", `0 0 ${CHART.width} 156`);
  chart.setAttribute("class", "cross-chart");
  const series = displaySeries(result.difference.metric_trends[metric.name], metric, true);
  const bounds = paddedBounds([series], true);
  addChartAxes(chart, bounds, metric);
  const zero = document.createElementNS("http://www.w3.org/2000/svg", "line");
  zero.setAttribute("x1", CHART.left);
  zero.setAttribute("x2", CHART.right);
  zero.setAttribute("y1", yPosition(0, bounds).toFixed(2));
  zero.setAttribute("y2", yPosition(0, bounds).toFixed(2));
  zero.setAttribute("class", "cross-zero-line");
  chart.appendChild(zero);
  appendSeries(chart, series, bounds, COLORS.difference, "transparent");
  const summary = result.difference.metric_summaries[metric.name];
  const footer = document.createElement("div");
  footer.className = "cross-metric-footer";
  footer.innerHTML = [
    `Final ${formatRaw(summary.final_value, metric)} • largest ${formatRaw(summary.peak_value, metric)} @ ${formatRaw(summary.peak_depth, { unit: "percent", decimals: 0 })}`,
    `Mean ${formatRaw(summary.series_mean, metric)} • depth spread ${formatRaw(summary.series_std, metric)}`,
  ].map((row) => `<span>${row}</span>`).join("");
  card.append(header, chart, footer);
  return card;
}

function renderGroupSummary(result) {
  elements.groupSummary.innerHTML = "";
  [["Group A", result.group_a], ["Group B", result.group_b]].forEach(([title, group]) => {
    if (!group) {
      return;
    }
    const card = document.createElement("div");
    card.className = "cross-summary-card";
    const heading = document.createElement("strong");
    heading.textContent = title;
    const body = document.createElement("span");
    body.textContent = `${group.model.label} • ${group.run_count} run${group.run_count === 1 ? "" : "s"}`;
    card.append(heading, body);
    elements.groupSummary.appendChild(card);
  });
}

function renderMetricSections(result) {
  elements.metricSections.innerHTML = "";
  result.metric_catalog.forEach((group) => {
    const section = document.createElement("section");
    section.className = "cross-metric-section";
    const header = document.createElement("div");
    header.className = "cross-metric-section-header";
    const title = document.createElement("h3");
    title.textContent = group.label;
    header.appendChild(title);
    const grid = document.createElement("div");
    grid.className = "cross-metric-grid";
    group.metrics.forEach((metric) => grid.appendChild(createMetricCard(metric, result)));
    section.append(header, grid);
    elements.metricSections.appendChild(section);
  });
}

function renderDifferenceSection(result) {
  elements.differenceSection.innerHTML = "";
  if (!result.difference) {
    return;
  }
  const title = document.createElement("h2");
  title.className = "cross-difference-title";
  title.textContent = "Difference (B − A)";
  elements.differenceSection.appendChild(title);
  result.metric_catalog.forEach((group) => {
    const section = document.createElement("section");
    section.className = "cross-metric-section";
    const heading = document.createElement("div");
    heading.className = "cross-metric-section-header";
    const label = document.createElement("h3");
    label.textContent = group.label;
    heading.appendChild(label);
    const grid = document.createElement("div");
    grid.className = "cross-metric-grid";
    group.metrics.forEach((metric) => grid.appendChild(createDifferenceCard(metric, result)));
    section.append(heading, grid);
    elements.differenceSection.appendChild(section);
  });
}

function renderResults(result) {
  state.result = result;
  renderGroupSummary(result);
  renderMetricSections(result);
  renderDifferenceSection(result);
  if (result.mode === "average") {
    elements.resultsTitle.textContent = "Average result";
    elements.resultsMeta.textContent = `${result.group_a.model.label} averaged across ${result.group_a.run_count} runs`;
  } else if (result.mode === "two_runs") {
    elements.resultsTitle.textContent = "Two-run comparison";
    elements.resultsMeta.textContent = `${result.group_a.model.label} prompt-to-prompt comparison`;
  } else {
    elements.resultsTitle.textContent = "Group comparison";
    elements.resultsMeta.textContent = `${result.group_a.model.label} vs ${result.group_b.model.label} on relative depth`;
  }
}

async function loadRuns(useServerDefault = false) {
  setStatus("Loading", "busy");
  const requested = elements.logDirInput.value.trim();
  const url = useServerDefault || !requested
    ? "/api/runs"
    : `/api/runs?dir=${encodeURIComponent(requested)}`;
  const payload = await fetchJson(url);
  if (state.loadedDir !== null && state.loadedDir !== payload.dir) {
    state.selections.clear();
    clearResults();
  }
  state.loadedDir = payload.dir;
  elements.logDirInput.value = payload.dir;
  state.runs = payload.runs || [];
  const knownIds = new Set(state.runs.map((run) => run.run_id));
  Array.from(state.selections.keys()).forEach((runId) => {
    if (!knownIds.has(runId)) {
      state.selections.delete(runId);
    }
  });
  renderFilters();
  renderRunList();
  updateSelectionMeta();
  setStatus("Ready", "ready");
}

function requestPayload() {
  const mode = elements.modeSelect.value;
  const payload = { mode, dir: state.loadedDir };
  if (mode === "two_groups") {
    payload.group_a_run_ids = selectedGroupRunIds("a");
    payload.group_b_run_ids = selectedGroupRunIds("b");
  } else {
    payload.run_ids = selectedRunIds();
  }
  return payload;
}

async function analyzeSelection() {
  const message = validationMessage();
  updateSelectionMeta();
  if (message) {
    clearResults();
    return;
  }
  setStatus("Analyzing", "busy");
  elements.analyzeButton.disabled = true;
  try {
    const result = await fetchJson("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(requestPayload()),
    });
    renderResults(result);
    setStatus("Ready", "ready");
  } catch (error) {
    clearResults();
    elements.selectionError.textContent = error.message;
    setStatus("Idle", "idle");
  } finally {
    elements.analyzeButton.disabled = false;
  }
}

function openDialog(dialog) {
  if (typeof dialog.showModal === "function") {
    dialog.showModal();
  } else {
    dialog.setAttribute("open", "open");
  }
}

function closeDialog(dialog) {
  if (typeof dialog.close === "function") {
    dialog.close();
  } else {
    dialog.removeAttribute("open");
  }
}

function selectAllVisible() {
  const runs = visibleRuns();
  const shouldSelect = runs.some((run) => !ensureSelection(run.run_id).checked);
  runs.forEach((run) => {
    const selection = ensureSelection(run.run_id);
    selection.checked = shouldSelect;
    if (!shouldSelect) {
      selection.group = "a";
    }
  });
  renderRunList();
  updateSelectionMeta();
}

elements.modeSelect.addEventListener("change", () => {
  renderRunList();
  updateSelectionMeta();
  clearResults();
});
elements.refreshRunsButton.addEventListener("click", () => loadRuns(false).catch(handleLoadError));
elements.logDirInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    loadRuns(false).catch(handleLoadError);
  }
});
elements.selectAllButton.addEventListener("click", selectAllVisible);
elements.clearFiltersButton.addEventListener("click", clearAllFilters);
elements.clearFiltersToolbarButton.addEventListener("click", clearAllFilters);
elements.sortButton.addEventListener("click", () => openDialog(elements.sortDialog));
elements.filterButton.addEventListener("click", () => openDialog(elements.filterDialog));
elements.sortCloseButton.addEventListener("click", () => closeDialog(elements.sortDialog));
elements.filterCloseButton.addEventListener("click", () => closeDialog(elements.filterDialog));
elements.sortSelect.addEventListener("change", () => {
  state.filters.sort = elements.sortSelect.value;
  renderRunList();
});
elements.timeFilterSelect.addEventListener("change", () => {
  state.filters.timeWindow = elements.timeFilterSelect.value;
  renderRunList();
  updateSelectionMeta();
});
elements.promptFilterInput.addEventListener("input", () => {
  state.filters.prompt = elements.promptFilterInput.value;
  renderRunList();
  updateSelectionMeta();
});
elements.batchFilterSelect.addEventListener("change", () => {
  state.filters.batch = elements.batchFilterSelect.value;
  renderRunList();
  updateSelectionMeta();
});
elements.analyzeButton.addEventListener("click", analyzeSelection);
[elements.sortDialog, elements.filterDialog].forEach((dialog) => {
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) {
      closeDialog(dialog);
    }
  });
});

function handleLoadError(error) {
  setStatus("Idle", "idle");
  elements.runCount.textContent = error.message;
  elements.selectionError.textContent = error.message;
}

loadRuns(true).catch(handleLoadError);
