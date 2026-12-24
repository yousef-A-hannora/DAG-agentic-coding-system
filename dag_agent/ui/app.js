// DAG Coding Agent UI. Plain JavaScript, no build step.
// The whole view is derived from the run's trace events, streamed over SSE.

"use strict";

const TIER_FOR_SCORE = [null, "fast", "fast", "fast", "fast", "medium", "medium", "medium", "strong", "strong", "strong"];
const FINISHED = ["passed", "failed", "blocked"];

let currentRunId = null;
let eventSource = null;
let state = emptyState();
let selectedTaskId = null;
let elapsedTimer = null;

// ---------------------------------------------------------------- helpers

function $(id) {
  return document.getElementById(id);
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

async function getJson(url) {
  const response = await fetch(url);
  return response.json();
}

function formatTime(iso) {
  if (!iso) return "";
  return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function formatDuration(seconds) {
  if (seconds === null || seconds === undefined || isNaN(seconds)) return "-";
  if (seconds < 60) return seconds.toFixed(1) + "s";
  const minutes = Math.floor(seconds / 60);
  return minutes + "m " + Math.round(seconds % 60) + "s";
}

function formatNumber(value) {
  return (value || 0).toLocaleString();
}

function secondsBetween(startIso, endIso) {
  return (new Date(endIso) - new Date(startIso)) / 1000;
}

// ---------------------------------------------------------------- state from trace events

function emptyState() {
  return {
    events: [],
    runStart: null,
    runEnd: null,
    plan: null,
    tasks: {},        // id -> task from the plan
    specs: {},        // id -> subagent_spec event
    status: {},       // id -> pending | running | passed | failed | blocked
    attempts: {},     // id -> [attempt events]
    runningSince: {}, // id -> ts of the current attempt start
    planRejections: [],
    repairs: [],
  };
}

function applyEvent(record) {
  state.events.push(record);
  const kind = record.event;
  if (kind === "run_start") state.runStart = record;
  if (kind === "run_end") state.runEnd = record;
  if (kind === "plan") applyPlan(record.plan);
  if (kind === "plan_rejected") state.planRejections.push(record);
  if (kind === "subagent_spec") state.specs[record.task_id] = record;
  if (kind === "task_state") applyTaskState(record);
  if (kind === "attempt") {
    if (!state.attempts[record.task_id]) state.attempts[record.task_id] = [];
    state.attempts[record.task_id].push(record);
  }
  if (kind === "repair") state.repairs.push(record);
}

function applyPlan(plan) {
  state.plan = plan;
  const tasks = {};
  for (const task of plan.tasks) {
    tasks[task.id] = task;
    if (!state.status[task.id]) state.status[task.id] = "pending";
  }
  state.tasks = tasks;
}

function applyTaskState(record) {
  if (record.status === "replaced") {
    delete state.status[record.task_id];
    return;
  }
  state.status[record.task_id] = record.status;
  if (record.status === "running") state.runningSince[record.task_id] = record.ts;
}

function runStatus() {
  if (state.runEnd) return state.runEnd.status;
  if (state.runStart) return "running";
  return "starting";
}

// ---------------------------------------------------------------- plan layout

function topologicalOrder(tasks) {
  const order = [];
  const placed = new Set();
  let progress = true;
  while (progress) {
    progress = false;
    for (const task of tasks) {
      if (placed.has(task.id)) continue;
      const ready = task.deps.every(function (dep) { return placed.has(dep); });
      if (ready) {
        order.push(task.id);
        placed.add(task.id);
        progress = true;
      }
    }
  }
  return order;
}

function planLevels(plan) {
  const byId = {};
  for (const task of plan.tasks) byId[task.id] = task;
  const depth = {};
  const levels = [];
  for (const id of topologicalOrder(plan.tasks)) {
    let deepest = 0;
    for (const dep of byId[id].deps) deepest = Math.max(deepest, depth[dep] || 0);
    depth[id] = deepest + 1;
    while (levels.length < depth[id]) levels.push([]);
    levels[depth[id] - 1].push(id);
  }
  return levels;
}

// ---------------------------------------------------------------- rendering: header and stats

function render() {
  $("empty-state").hidden = true;
  $("run-view").hidden = false;
  renderHeader();
  renderStats();
  renderGraph();
  renderTimeline();
  renderSummary();
  renderEvents();
  if (selectedTaskId) renderDrawer(selectedTaskId);
}

function renderHeader() {
  const status = runStatus();
  $("run-id").textContent = currentRunId + (state.runStart && state.runStart.plan_only ? "  ·  plan only" : "");
  $("run-request").textContent = state.runStart ? state.runStart.request : "";
  const badge = $("run-status");
  badge.className = "badge " + status;
  badge.textContent = status.replace("_", " ");
  $("plan-summary").textContent = state.plan ? state.plan.summary : "";
  updateElapsed();
}

function updateElapsed() {
  if (!state.runStart) {
    $("run-elapsed").textContent = "";
    return;
  }
  const end = state.runEnd ? state.runEnd.ts : new Date().toISOString();
  $("run-elapsed").textContent = formatDuration(secondsBetween(state.runStart.ts, end));
}

function countTokens() {
  let input = 0;
  let output = 0;
  for (const list of Object.values(state.attempts)) {
    for (const attempt of list) {
      input += attempt.tokens.input + (attempt.reviewer_tokens ? attempt.reviewer_tokens.input : 0);
      output += attempt.tokens.output + (attempt.reviewer_tokens ? attempt.reviewer_tokens.output : 0);
    }
  }
  if (state.runEnd && state.runEnd.planner_tokens) {
    input += state.runEnd.planner_tokens.input_tokens;
    output += state.runEnd.planner_tokens.output_tokens;
  }
  return { input: input, output: output };
}

function renderStats() {
  const ids = Object.keys(state.status);
  let passed = 0;
  let running = 0;
  let failed = 0;
  for (const id of ids) {
    if (state.status[id] === "passed") passed += 1;
    if (state.status[id] === "running") running += 1;
    if (state.status[id] === "failed" || state.status[id] === "blocked") failed += 1;
  }
  let attempts = 0;
  let retries = 0;
  for (const list of Object.values(state.attempts)) {
    attempts += list.length;
    retries += Math.max(0, list.length - 1);
  }
  const tokens = countTokens();
  const stats = [
    [passed + " / " + ids.length, "tasks passed"],
    [running, "running now"],
    [failed, "failed or blocked"],
    [attempts, "attempts"],
    [retries, "retries"],
    [formatNumber(tokens.input + tokens.output), "tokens" + (state.runEnd ? "" : " (so far)")],
  ];
  const box = $("stats");
  box.replaceChildren();
  for (const [value, label] of stats) {
    const stat = el("div", "stat");
    stat.append(el("div", "stat-value", value), el("div", "stat-label", label));
    box.append(stat);
  }
}

// ---------------------------------------------------------------- rendering: graph

function renderGraph() {
  const levelsBox = $("levels");
  levelsBox.replaceChildren();
  if (!state.plan) {
    $("graph-hint").hidden = false;
    $("graph-hint").textContent = planHint();
    $("edges").replaceChildren();
    return;
  }
  $("graph-hint").hidden = true;

  planLevels(state.plan).forEach(function (level, index) {
    const column = el("div", "level");
    column.append(el("div", "level-title", "Level " + (index + 1)));
    for (const id of level) column.append(buildNode(state.tasks[id]));
    levelsBox.append(column);
  });
  requestAnimationFrame(drawEdges);
}

function planHint() {
  if (state.runEnd && state.runEnd.status === "planning_failed") return "Planning failed. See the Summary tab.";
  if (state.runEnd) return "No plan was produced. See the Summary tab.";
  if (state.planRejections.length > 0) return "The planner's draft was rejected by the validator; replanning...";
  return "Waiting for the planner...";
}

function buildNode(task) {
  const status = state.status[task.id] || "pending";
  const tier = (state.specs[task.id] && state.specs[task.id].tier) || TIER_FOR_SCORE[task.score];
  const node = el("div", "node " + status + (task.id === selectedTaskId ? " selected" : ""));
  node.dataset.id = task.id;

  const top = el("div", "node-top");
  top.append(el("span", "node-id", task.id), el("span", "tier " + tier, tier));
  const attempts = (state.attempts[task.id] || []).length;
  const running = status === "running" ? 1 : 0;
  const meta = el("div", "node-meta");
  const statusLine = el("span");
  statusLine.append(el("i", "dot " + status), document.createTextNode(" " + status));
  meta.append(statusLine, el("span", "", "attempt " + Math.max(attempts + running, attempts) + "/3 · score " + task.score));

  node.append(top, el("div", "node-title", task.title), meta);
  node.addEventListener("click", function () { openDrawer(task.id); });
  return node;
}

function drawEdges() {
  const svg = $("edges");
  svg.replaceChildren();
  if (!state.plan) return;
  const graphBox = $("graph").getBoundingClientRect();
  const nodes = {};
  for (const node of document.querySelectorAll(".node")) nodes[node.dataset.id] = node.getBoundingClientRect();

  for (const task of state.plan.tasks) {
    for (const dep of task.deps) {
      const from = nodes[dep];
      const to = nodes[task.id];
      if (!from || !to) continue;
      const x1 = from.right - graphBox.left;
      const y1 = from.top + from.height / 2 - graphBox.top;
      const x2 = to.left - graphBox.left;
      const y2 = to.top + to.height / 2 - graphBox.top;
      const bend = Math.max(30, (x2 - x1) / 2);
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", "M" + x1 + "," + y1 + " C" + (x1 + bend) + "," + y1 + " " + (x2 - bend) + "," + y2 + " " + x2 + "," + y2);
      if (state.status[dep] === "passed") path.setAttribute("class", "done");
      svg.append(path);
    }
  }
}

// ---------------------------------------------------------------- rendering: timeline

function renderTimeline() {
  const box = $("timeline");
  box.replaceChildren();
  if (!state.runStart || !state.plan) {
    box.append(el("p", "hint", "The timeline fills in as attempts run."));
    return;
  }
  const bars = timelineBars();
  if (bars.length === 0) {
    box.append(el("p", "hint", state.runStart.plan_only ? "Plan-only run: nothing was executed." : "No attempts yet."));
    return;
  }
  const origin = new Date(bars[0].start).getTime();
  let last = origin;
  for (const bar of bars) last = Math.max(last, new Date(bar.end).getTime());
  const span = Math.max(1, last - origin);

  for (const id of rowsInStartOrder(bars)) {
    const row = el("div", "tl-row");
    const track = el("div", "tl-track");
    for (const bar of bars) {
      if (bar.taskId !== id) continue;
      const left = ((new Date(bar.start).getTime() - origin) / span) * 100;
      const width = ((new Date(bar.end).getTime() - new Date(bar.start).getTime()) / span) * 100;
      const piece = el("div", "tl-bar " + bar.result, bar.label);
      piece.style.left = left + "%";
      piece.style.width = width + "%";
      piece.title = id + " · " + bar.label + " · " + formatDuration(secondsBetween(bar.start, bar.end));
      track.append(piece);
    }
    row.append(el("div", "tl-label", id), track);
    row.addEventListener("click", function () { openDrawer(id); });
    box.append(row);
  }
  const axis = el("div", "tl-axis");
  const labels = el("div", "tl-axis-labels");
  labels.append(el("span", "", "0s"), el("span", "", formatDuration(span / 2000)), el("span", "", formatDuration(span / 1000)));
  axis.append(el("span"), labels);
  box.append(axis);
}

function timelineBars() {
  const bars = [];
  for (const [id, list] of Object.entries(state.attempts)) {
    for (const attempt of list) {
      bars.push({ taskId: id, start: attempt.start, end: attempt.end, result: attempt.result, label: "#" + attempt.attempt + " " + attempt.model });
    }
  }
  for (const [id, status] of Object.entries(state.status)) {
    if (status === "running" && state.runningSince[id]) {
      const attemptNumber = (state.attempts[id] || []).length + 1;
      bars.push({ taskId: id, start: state.runningSince[id], end: new Date().toISOString(), result: "running", label: "#" + attemptNumber + " running" });
    }
  }
  bars.sort(function (a, b) { return new Date(a.start) - new Date(b.start); });
  return bars;
}

function rowsInStartOrder(bars) {
  const rows = [];
  for (const bar of bars) {
    if (!rows.includes(bar.taskId)) rows.push(bar.taskId);
  }
  return rows;
}

// ---------------------------------------------------------------- rendering: summary

function renderSummary() {
  const box = $("summary");
  box.replaceChildren();
  const end = state.runEnd;
  if (!end) {
    box.append(el("p", "hint", "The summary appears when the run ends."));
    appendRejections(box);
    return;
  }

  const grid = el("div", "summary-grid");
  grid.append(summaryCard("Result", resultTable(end)));
  if (end.tokens_by_model || end.planner_tokens) grid.append(summaryCard("Tokens per model", tokenTable(end)));
  if (end.execution_order) grid.append(summaryCard("Execution order", orderTable(end)));
  box.append(grid);

  if (end.error || end.errors) {
    const errorBox = el("div", "error-box");
    errorBox.append(el("strong", "", "Error"));
    errorBox.append(el("pre", "", end.error || end.errors.join("\n")));
    box.append(errorBox);
  }
  appendRejections(box);
  appendRepairs(box);
}

function summaryCard(title, content) {
  const card = el("div", "card");
  card.append(el("h2", "", title), content);
  return card;
}

function table(headers, rows) {
  const tableNode = el("table");
  const head = el("tr");
  for (const header of headers) head.append(el("th", "", header));
  tableNode.append(head);
  for (const row of rows) {
    const line = el("tr");
    row.forEach(function (cell, index) { line.append(el("td", index > 0 && typeof cell === "number" ? "num" : "", cell)); });
    tableNode.append(line);
  }
  return tableNode;
}

function resultTable(end) {
  const rows = [["Status", end.status.replace("_", " ")]];
  if (end.total_seconds !== undefined) rows.push(["Scheduler time", formatDuration(end.total_seconds)]);
  if (state.runStart) rows.push(["Wall time", formatDuration(secondsBetween(state.runStart.ts, end.ts))]);
  if (end.retries !== undefined) rows.push(["Retries", String(end.retries)]);
  if (end.repair_used !== undefined) rows.push(["Planner repair used", end.repair_used ? "yes" : "no"]);
  if (end.statuses) {
    const failed = [];
    const blocked = [];
    for (const [id, status] of Object.entries(end.statuses)) {
      if (status === "failed") failed.push(id);
      if (status === "blocked") blocked.push(id);
    }
    rows.push(["Failed", failed.join(", ") || "-"]);
    rows.push(["Blocked", blocked.join(", ") || "-"]);
  }
  return table(["", ""], rows);
}

function modelLabel(attempt) {
  const answered = attempt.answered_by || [];
  if (answered.length === 0 || (answered.length === 1 && answered[0] === attempt.model)) return attempt.model;
  return attempt.model + " (answered by " + answered.join(", ") + ")";
}

function tokenTable(end) {
  const totals = {};
  for (const [model, usage] of Object.entries(end.tokens_by_model || {})) {
    totals[model] = { input: usage.input_tokens, output: usage.output_tokens };
  }
  if (end.planner_tokens_by_model) {
    for (const [model, usage] of Object.entries(end.planner_tokens_by_model)) {
      const entry = totals[model] || { input: 0, output: 0 };
      entry.input += usage.input_tokens;
      entry.output += usage.output_tokens;
      totals[model] = entry;
    }
  } else if (end.planner_tokens && end.planner_model) {
    const entry = totals[end.planner_model] || { input: 0, output: 0 };
    entry.input += end.planner_tokens.input_tokens;
    entry.output += end.planner_tokens.output_tokens;
    totals[end.planner_model] = entry;
  }
  const rows = [];
  for (const [model, usage] of Object.entries(totals)) rows.push([model, usage.input, usage.output]);
  return table(["Model", "Input", "Output"], rows);
}

function orderTable(end) {
  const rows = [];
  end.execution_order.forEach(function (id, index) {
    rows.push([index + 1 + ". " + id, (end.statuses && end.statuses[id]) || "", (state.attempts[id] || []).length]);
  });
  return table(["Task", "Status", "Attempts"], rows);
}

function appendRejections(box) {
  for (const rejection of state.planRejections) {
    const errorBox = el("div", "error-box");
    errorBox.append(el("strong", "", "Planner draft " + rejection.planner_attempt + " rejected by validation"));
    errorBox.append(el("pre", "", rejection.errors.join("\n")));
    box.append(errorBox);
  }
}

function appendRepairs(box) {
  for (const repair of state.repairs) {
    const errorBox = el("div", "error-box");
    errorBox.append(el("strong", "", "Planner repair for " + repair.task_id + ": " + (repair.accepted ? "accepted" : "rejected")));
    if (repair.errors) errorBox.append(el("pre", "", repair.errors.join("\n")));
    box.append(errorBox);
  }
}

// ---------------------------------------------------------------- rendering: events

function renderEvents() {
  const list = $("event-list");
  list.replaceChildren();
  for (const record of state.events) {
    const item = el("li");
    item.append(el("span", "ev-time", formatTime(record.ts)), el("span", "ev-name", record.event), el("span", "ev-text", describeEvent(record)));
    list.append(item);
  }
}

function describeEvent(record) {
  switch (record.event) {
    case "run_start": return record.request;
    case "plan": return record.plan.tasks.length + " tasks (" + record.source + ")";
    case "plan_rejected": return record.errors.join("; ");
    case "subagent_spec": return record.task_id + " → " + record.spec.name + " on " + record.model;
    case "task_state": return record.task_id + " → " + record.status;
    case "attempt": return record.task_id + " #" + record.attempt + " " + record.model + " " + record.result;
    case "retry": return record.task_id + " → attempt " + record.next_attempt + " on " + record.model + " (" + record.reason + ")";
    case "repair": return record.task_id + (record.accepted ? " accepted" : " rejected");
    case "run_end": return record.status;
    default: return "";
  }
}

// ---------------------------------------------------------------- drawer: one task

function openDrawer(taskId) {
  selectedTaskId = taskId;
  $("drawer").hidden = false;
  renderDrawer(taskId);
  renderGraph();
}

function closeDrawer() {
  selectedTaskId = null;
  $("drawer").hidden = true;
  renderGraph();
}

function section(body, title, content) {
  body.append(el("h3", "", title));
  body.append(content);
}

function chips(values) {
  const box = el("div", "chips");
  if (values.length === 0) box.append(el("span", "chip", "none"));
  for (const value of values) box.append(el("span", "chip", value));
  return box;
}

function renderDrawer(taskId) {
  const body = $("drawer-body");
  body.replaceChildren();
  const task = state.tasks[taskId];
  if (!task) {
    body.append(el("p", "hint", "This task was replaced by a planner repair."));
    return;
  }
  const status = state.status[taskId] || "pending";
  const spec = state.specs[taskId];

  body.append(el("div", "run-id", taskId));
  body.append(el("div", "task-heading", task.title));
  const statusLine = el("div", "chips");
  statusLine.append(el("span", "badge " + (status === "passed" ? "success" : status), status));
  statusLine.append(el("span", "tier " + ((spec && spec.tier) || TIER_FOR_SCORE[task.score]), "score " + task.score + " · " + ((spec && spec.model) || "")));
  body.append(statusLine);

  section(body, "Description", el("p", "", task.description));
  section(body, "Depends on", chips(task.deps));
  section(body, "May write", chips(task.files));
  const check = task.acceptance_check;
  section(body, "Acceptance check", el("pre", "block", check.kind === "tests" ? check.command : "review: " + check.criteria));

  const agent = el("div");
  agent.append(el("p", "", task.subagent.name));
  agent.append(chips(task.subagent.tools));
  const prompt = el("details");
  prompt.append(el("summary", "", "System prompt"), el("pre", "block", task.subagent.system_prompt));
  agent.append(prompt);
  section(body, "Subagent", agent);

  const attemptsBox = el("div");
  const attempts = state.attempts[taskId] || [];
  if (attempts.length === 0) attemptsBox.append(el("p", "hint", status === "running" ? "First attempt running..." : "No attempts yet."));
  for (const attempt of attempts) attemptsBox.append(buildAttempt(attempt));
  if (status === "running" && attempts.length > 0) attemptsBox.append(el("p", "hint", "Attempt " + (attempts.length + 1) + " running..."));
  section(body, "Attempts", attemptsBox);
}

function buildAttempt(attempt) {
  const box = el("div", "attempt");
  const head = el("div", "attempt-head");
  head.append(el("span", "", "#" + attempt.attempt + " · " + modelLabel(attempt)), el("span", "result " + attempt.result, attempt.result));
  box.append(head);
  const meta = formatDuration(secondsBetween(attempt.start, attempt.end)) + " · " + attempt.tool_calls + " tool calls · " +
    formatNumber(attempt.tokens.input) + " in / " + formatNumber(attempt.tokens.output) + " out";
  box.append(el("div", "attempt-meta", meta));
  if (attempt.files_written && attempt.files_written.length > 0) box.append(chips(attempt.files_written));
  if (attempt.worker_message) {
    const message = el("details");
    message.append(el("summary", "", "Worker's final message (not trusted)"), el("pre", "block", attempt.worker_message));
    box.append(message);
  }
  const output = el("details");
  if (attempt.result === "failed") output.open = true;
  output.append(el("summary", "", attempt.result === "failed" ? "Error and check output" : "Check output"));
  output.append(el("pre", "block", attempt.error || attempt.check_output || ""));
  box.append(output);
  return box;
}

// ---------------------------------------------------------------- files

async function loadFiles() {
  const list = $("file-list");
  list.replaceChildren();
  if (!currentRunId) return;
  const data = await getJson("/api/runs/" + currentRunId + "/files");
  if (data.files.length === 0) list.append(el("li", "hint", "No files yet."));
  for (const path of data.files) {
    const item = el("li", "", path);
    item.addEventListener("click", function () { showFile(path, item); });
    list.append(item);
  }
}

async function showFile(path, item) {
  for (const other of document.querySelectorAll(".file-list li")) other.classList.remove("selected");
  item.classList.add("selected");
  const data = await getJson("/api/runs/" + currentRunId + "/file?path=" + encodeURIComponent(path));
  $("file-name").textContent = path;
  $("file-content").textContent = data.content !== undefined ? data.content : data.error;
}

// ---------------------------------------------------------------- tabs

function showTab(name) {
  for (const tab of document.querySelectorAll(".tab")) tab.classList.toggle("active", tab.dataset.tab === name);
  for (const panel of document.querySelectorAll(".tab-panel")) panel.hidden = panel.id !== "panel-" + name;
  if (name === "files") loadFiles();
  if (name === "graph") requestAnimationFrame(drawEdges);
}

// ---------------------------------------------------------------- runs: open, list, start

function openRun(runId) {
  if (eventSource) eventSource.close();
  currentRunId = runId;
  state = emptyState();
  selectedTaskId = null;
  $("drawer").hidden = true;
  markSelectedRun();
  render();

  eventSource = new EventSource("/api/runs/" + runId + "/events");
  let pending = false;
  eventSource.onmessage = function (message) {
    applyEvent(JSON.parse(message.data));
    if (!pending) {
      pending = true;  // batch bursts of events into one render
      requestAnimationFrame(function () { pending = false; render(); });
    }
  };
  eventSource.addEventListener("done", function () {
    eventSource.close();
    render();
    refreshRuns();
  });
  clearInterval(elapsedTimer);
  elapsedTimer = setInterval(function () {
    if (!state.runEnd) {
      updateElapsed();
      if (!$("panel-timeline").hidden) renderTimeline();
    }
  }, 1000);
}

function markSelectedRun() {
  for (const item of document.querySelectorAll(".runs-list li")) item.classList.toggle("selected", item.dataset.id === currentRunId);
}

async function refreshRuns() {
  const data = await getJson("/api/runs");
  const list = $("runs-list");
  list.replaceChildren();
  if (data.runs.length === 0) list.append(el("li", "runs-empty", "No runs yet."));
  for (const run of data.runs) {
    const item = el("li");
    item.dataset.id = run.run_id;
    const line = el("div", "run-line");
    line.append(el("i", "dot " + run.status), el("span", "run-title", run.request || run.run_id));
    item.append(line, el("div", "run-meta", run.run_id.replace("run_", "") + " · " + run.status.replace("_", " ") + (run.plan_only ? " · plan only" : "")));
    item.title = run.request;
    item.addEventListener("click", function () { openRun(run.run_id); });
    list.append(item);
  }
  markSelectedRun();
}

async function refreshStatus() {
  const data = await getJson("/api/status");
  const pills = $("status-pills");
  pills.replaceChildren();
  pills.append(el("span", "pill " + (data.has_api_key ? "ok" : "bad"), data.has_api_key ? "API key set" : "No API key in .env"));
  pills.append(el("span", "pill " + (data.docker ? "ok" : "bad"), data.docker ? "Docker" : "Docker not found"));
  const models = data.settings.models;
  pills.append(el("span", "pill", data.settings.provider + ": " + models.fast + " / " + models.medium + " / " + models.strong));
  $("start-button").disabled = !data.has_api_key || data.running.length > 0;
  $("form-message").textContent = data.has_api_key ? "" : "Set LLM_API_KEY in .env to start a run (the page re-checks every few seconds).";
  if (data.running.length > 0 && data.has_api_key) $("form-message").textContent = "A run is in progress.";
}

async function startRun(event) {
  event.preventDefault();
  $("form-message").textContent = "";
  $("start-button").disabled = true;
  const response = await fetch("/api/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      request: $("request").value,
      plan_only: $("plan-only").checked,
      max_workers: Number($("max-workers").value),
    }),
  });
  const data = await response.json();
  if (!response.ok) {
    $("form-message").textContent = data.error;
    await refreshStatus();
    return;
  }
  await refreshRuns();
  openRun(data.run_id);
  showTab("graph");
  refreshStatus();
}

// ---------------------------------------------------------------- start up

$("run-form").addEventListener("submit", startRun);
$("drawer-close").addEventListener("click", closeDrawer);
for (const tab of document.querySelectorAll(".tab")) {
  tab.addEventListener("click", function () { showTab(tab.dataset.tab); });
}
window.addEventListener("resize", function () { requestAnimationFrame(drawEdges); });

refreshStatus();
refreshRuns().then(function () {
  const first = document.querySelector(".runs-list li[data-id]");
  if (first) openRun(first.dataset.id);
});
setInterval(refreshStatus, 4000);
