const SAMPLES = [
  { id: "japan", label: "Capital of Japan", query: "What is the capital of Japan?" },
  { id: "refund", label: "Two refund policies", query: "Compare the refund windows of Northwind and Harbor, including digital goods." },
  { id: "pencils", label: "Pencil count", query: "A clerk sold 3 boxes of 24 pencils, then 15 were returned. How many pencils remain?" },
  { id: "pin", label: "Start that count on the small model", query: "A clerk sold 3 boxes of 24 pencils, then 15 were returned. How many pencils remain?", pin: "P1" },
  { id: "named", label: "Lumenox and Brivafen", query: "Can Lumenox and Brivafen be taken together?" },
  { id: "class", label: "Blood thinner and painkiller", query: "Is it safe to use the painkiller leaflet with the blood thinner?" },
  { id: "zephyr", label: "Unknown company", query: "What is Zephyr Labs' refund window?" },
  { id: "receipt", label: "Receipt plaque", query: "What is the total on this receipt?", image: "/assets/receipt.png" },
  { id: "label", label: "Medicine label", query: "What does this label say about taking these together?", image: "/assets/label.png" },
  { id: "audio", label: "Spoken question", query: "Answer the spoken question.", audio: "/assets/france.wav" },
];

const $ = (sel) => document.querySelector(sel);
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const ICONS = { perceive: "\u25d0", retrieve: "\u2315", tool: "\u0192", solve: "\u25c6", verify: "\u2713", control: "\u00b7" };

let activeModels = {};
let lastTrace = null;
let runToken = 0;
let nodeNotes = {};

function el(tag, attrs, kids) {
  const node = document.createElement(tag);
  Object.entries(attrs || {}).forEach(([key, value]) => {
    if (key === "class") node.className = value;
    else if (key === "hidden") node.hidden = Boolean(value);
    else node.setAttribute(key, value);
  });
  (kids || []).forEach((kid) => node.append(kid instanceof Node ? kid : document.createTextNode(String(kid))));
  return node;
}

function money(value) {
  if (value == null || Number.isNaN(value)) return "\u2014";
  if (value >= 0.01) return `$${value.toFixed(3)}`;
  return `$${value.toFixed(5)}`;
}

function pct(value) {
  return `${Math.round(value * 100)}%`;
}

function shortModel(name) {
  if (!name) return "";
  const tail = String(name).split("/").pop();
  return tail
    .replace(/-instruct-\d+$/i, "")
    .replace(/-instruct$/i, "")
    .replace(/-it$/i, "")
    .replace(/-2512$/i, "")
    .slice(0, 18);
}

function showView(name) {
  ["route", "ledger"].forEach((view) => {
    $(`#view-${view}`).hidden = view !== name;
  });
  document.querySelectorAll(".nav").forEach((button) => {
    button.classList.toggle("on", button.dataset.view === name);
  });
  if (name === "ledger") loadLedger();
}

document.querySelectorAll(".nav").forEach((button) => {
  button.addEventListener("click", () => showView(button.dataset.view));
});

function buildSamples() {
  const host = $("#samples");
  SAMPLES.forEach((sample) => {
    const button = el("button", { type: "button", class: "chip" }, [sample.label]);
    button.addEventListener("click", () => applySample(sample, button));
    host.append(button);
  });
}

async function applySample(sample, button) {
  document.querySelectorAll(".chip").forEach((chip) => chip.classList.remove("on"));
  button.classList.add("on");
  $("#query").value = sample.query;
  $("#pin").value = sample.pin || "";
  $("#image").value = "";
  $("#audio").value = "";
  syncAttach();
  const body = new FormData();
  body.set("query", sample.query);
  body.set("risk", $("#risk").value);
  body.set("pin_first", sample.pin || "");
  if (sample.image) body.set("image", await (await fetch(sample.image)).blob(), "plaque.png");
  if (sample.audio) body.set("audio", await (await fetch(sample.audio)).blob(), "clip.wav");
  submit(body);
}

$("#ask").addEventListener("submit", (event) => {
  event.preventDefault();
  const body = new FormData();
  body.set("query", $("#query").value);
  body.set("risk", $("#risk").value);
  body.set("pin_first", $("#pin").value);
  const image = $("#image").files[0];
  const audio = $("#audio").files[0];
  if (image) body.set("image", image);
  if (audio) body.set("audio", audio);
  submit(body);
});

function setBanner(message) {
  const box = $("#banner");
  box.hidden = !message;
  box.textContent = message || "";
}

function setInspector(tag, text, tone = "soft") {
  const badge = $("#insp-tag");
  badge.className = `tag ${tone}`;
  badge.textContent = tag;
  $("#insp-text").textContent = text;
}

function defaultNotes() {
  return {
    input: ["gateway", "Reads the question and any attachment, detects modality (text, image, audio), and sets the risk floor (low, medium, high)."],
    "gate-media": ["gate · media?", "Routes images to Vision (OCR) and audio clips to faster-whisper. Text queries bypass straight to the Estimator."],
    perceive: ["perception", `Vision (${activeModels.vision || "OCR"}) or Speech-to-text (${activeModels.asr || "faster-whisper"}) converts media into working text.`],
    estimator: ["planner", "Scores P1\u2013P8 using expected accuracy minus cost and latency penalties, then dispatches the winning opening path."],
    "gate-prep": ["gate · tools?", "Decides whether the chosen path needs BM25 document retrieval, the Python arithmetic sandbox, or goes straight to a model tier."],
    retrieve: ["retrieve", "Local BM25 search over the document corpus. Low relevance (< 0.34) triggers a query rewrite and second pass."],
    code: ["code tool", "Whitelisted AST arithmetic and date calculator. Fires on P5 or automatically when solver samples disagree on a number."],
    small: ["tier 1 · small", `Model: ${activeModels.small || "small tier"}. Fastest, cheapest path with 3-sample self-consistency check.`],
    medium: ["tier 2 · medium", `Model: ${activeModels.medium || "medium tier"}. Default solver for multi-doc retrieval and moderate reasoning.`],
    large: ["tier 3 · large", `Model: ${activeModels.large || "large tier"}. High-capability tier for complex, high-risk, or escalated queries.`],
    "gate-conf": ["gate · conf?", "Fuses sample agreement, estimator prior, retrieval relevance, tool agreement, and verifier verdict against the risk-tier bar."],
    "gate-risk": ["gate · risk?", "High-risk queries (medical, safety, legal, financial risk) cannot stop until a different model family checks the draft."],
    verifier: ["verifier", `Cross-family check (${activeModels.verifier || "verifier"}). Rejections loop the objection back to a stronger tier.`],
    answer: ["output · answer", "Emitted when confidence clears the risk bar and any mandatory verification passes."],
    abstain: ["output · abstain", "Held back or returned as a refusal when evidence does not settle the question or confidence stays under the bar."],
    escalation: ["escalation loop", "Cause-aware feedback: low relevance \u2192 retrieve repair, number clash \u2192 code tool, wording doubt \u2192 tier upgrade, reject \u2192 resend."],
  };
}

function resetFlow(statusLabel = "blueprint") {
  const svg = $("#flow-svg");
  svg.classList.remove("has-run");
  svg.querySelectorAll(".wire, .fnode, .fgate, .esc-pill").forEach((elNode) => {
    elNode.classList.remove("on", "warn", "selected");
  });
  $("#sub-input").textContent = "text \u00b7 risk";
  $("#title-perceive").textContent = "Vision / ASR";
  $("#sub-perceive").textContent = "OCR \u00b7 whisper";
  $("#sub-estimator").textContent = "score P1\u2013P8";
  $("#sub-retrieve").textContent = "bm25 corpus";
  $("#sub-code").textContent = "python-sandbox";
  $("#sub-small").textContent = shortModel(activeModels.small) || "tier 1";
  $("#sub-medium").textContent = shortModel(activeModels.medium) || "tier 2";
  $("#sub-large").textContent = shortModel(activeModels.large) || "tier 3";
  $("#sub-verifier").textContent = shortModel(activeModels.verifier) || "cross-family";
  $("#meta-conf").textContent = "score \u2265 bar";
  $("#meta-risk").textContent = "high \u2192 verify";
  $("#esc-text").textContent = "Escalation loop \u00b7 low relevance \u2192 repair \u00b7 number clash \u2192 code \u00b7 doubt \u2192 upgrade";
  $("#flow-badge").className = "tag soft";
  $("#flow-badge").textContent = statusLabel;
  $("#replay").hidden = !lastTrace;
  nodeNotes = defaultNotes();
}

function resetResult() {
  runToken += 1;
  $("#conf-num").textContent = "\u2014";
  $("#conf-fill").style.width = "0%";
  $("#conf-tick").hidden = true;
  $("#risk-tag").textContent = "no run yet";
  $("#conf-note").textContent = "The bar is fitted per risk tier on held-out data.";
  ["run-cost", "heavy-cost"].forEach((id) => { $(`#${id}`).textContent = "\u2014"; });
  ["run-ms", "heavy-ms"].forEach((id) => { $(`#${id}`).innerHTML = "&nbsp;"; });
  $("#verdict").className = "tag soft";
  $("#verdict").textContent = "working";
  $("#step-count").textContent = "0 nodes";
  $("#answer-body").replaceChildren(el("p", { class: "muted" }, ["Scoring paths and running the one it chose."]));
  $("#path-body").replaceChildren();
  $("#log-body").replaceChildren();
  resetFlow("running");
  setInspector("running", "Sending the query down the pipeline\u2026");
}

async function submit(body) {
  const button = $("#go");
  button.disabled = true;
  button.textContent = "Routing";
  setBanner("");
  resetResult();
  try {
    const response = await fetch("/api/route", { method: "POST", body });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || payload.detail || "The route failed.");
    lastTrace = payload;
    await play(payload);
  } catch (error) {
    setBanner(error.message);
    $("#answer-body").replaceChildren(el("p", { class: "muted" }, ["Nothing was routed."]));
    $("#verdict").textContent = "error";
    resetFlow("error");
    setInspector("error", error.message, "warn");
  } finally {
    button.disabled = false;
    button.textContent = "Route this";
  }
}

function renderScore(trace) {
  const confidence = Number(trace.confidence || 0);
  const threshold = Number(trace.threshold || 0);
  $("#conf-num").textContent = pct(confidence);
  $("#conf-fill").style.width = `${Math.max(0, Math.min(100, confidence * 100))}%`;
  const tick = $("#conf-tick");
  tick.hidden = false;
  tick.style.left = `${Math.max(0, Math.min(100, threshold * 100))}%`;
  $("#risk-tag").textContent = `${trace.risk} risk \u00b7 bar ${pct(threshold)}`;
  $("#conf-note").textContent = trace.abstained
    ? "This is confidence in the refusal, not in an answer."
    : `Cleared the ${trace.risk}-risk bar of ${pct(threshold)}.`;
  $("#run-cost").textContent = money(trace.cost_usd);
  $("#run-ms").textContent = `${Math.round(trace.latency_ms || 0)} ms`;
  $("#heavy-cost").textContent = money(trace.heavy_cost_usd);
  $("#heavy-ms").textContent = `${Math.round(trace.heavy_latency_ms || 0)} ms`;
}

function renderAnswer(trace) {
  const verdict = $("#verdict");
  verdict.className = trace.abstained ? "tag warn" : "tag ok";
  verdict.textContent = trace.abstained ? "abstained" : "answered";
  const body = $("#answer-body");
  body.replaceChildren(el("p", { class: "answer-text" }, [trace.answer || "No answer was emitted."]));
  if (trace.abstain_reason) body.append(el("p", { class: "notice" }, [trace.abstain_reason]));
  if (trace.question && trace.question !== trace.query) {
    body.append(el("p", { class: "hint" }, [`Working question: ${trace.question}`]));
  }
  body.append(el("p", { class: "hint" }, [trace.stop_reason || ""]));
  body.append(el("p", { class: "hint" }, ["Latency is the price-card reference unless the node says measured."]));
}

function tierKey(node) {
  const t = (node.title || "").toLowerCase();
  if (t.includes("small")) return "small";
  if (t.includes("medium")) return "medium";
  if (t.includes("large")) return "large";
  return "medium";
}

function light(id, cls = "on") {
  const target = $(`#${id}`);
  if (!target) return;
  target.classList.remove("on", "warn");
  target.classList.add(cls);
}

async function playFlow(trace, token) {
  const svg = $("#flow-svg");
  resetFlow("running");
  svg.classList.add("has-run");
  const pause = reduceMotion ? 0 : 190;
  const beat = async () => { if (pause) await wait(pause); };

  const nodes = trace.nodes || [];
  const steps = (trace.steps || []).filter((s) => s.kind !== "perceive");
  const perceiveNode = nodes.find((n) => n.type === "perceive");
  const estNode = nodes.find((n) => n.type === "control");
  const firstStep = steps[0];
  const bar = Number(trace.threshold || 0.9);

  // Stage 1: Input & Modality gate
  $("#sub-input").textContent = `${trace.modality} \u00b7 ${trace.risk}`;
  nodeNotes.input = ["gateway", `Modality: ${trace.modality}. Risk: ${trace.risk}. ${trace.risk_reason || ""}`];
  light("n-input");
  light("w-in-mod");
  light("g-media");
  if (perceiveNode) {
    $("#title-perceive").textContent = perceiveNode.title || "Perceive";
    $("#sub-perceive").textContent = `${Math.round(perceiveNode.latency_ms)} ms \u00b7 ${money(perceiveNode.cost_usd)}`;
    nodeNotes["gate-media"] = ["gate · media?", `Detected ${trace.modality} upload \u2192 routed to ${perceiveNode.title}.`];
    nodeNotes.perceive = [perceiveNode.title.toLowerCase(), `${perceiveNode.model} \u00b7 ${Math.round(perceiveNode.latency_ms)} ms \u00b7 ${perceiveNode.detail || ""}`];
    light("w-mod-perc");
    await beat();
    if (token !== runToken) return;
    light("n-perceive");
    light("w-perc-est");
  } else {
    nodeNotes["gate-media"] = ["gate · media?", "Text input \u2192 bypassed perception straight to the Estimator."];
    light("w-mod-text");
  }
  await beat();
  if (token !== runToken) return;

  // Stage 2: Estimator
  if (firstStep) {
    $("#sub-estimator").textContent = `${firstStep.action} \u00b7 ${firstStep.score != null ? firstStep.score.toFixed(2) : ""}`.trim();
    nodeNotes.estimator = ["estimator", `${firstStep.reason || ""} (${estNode ? Math.round(estNode.latency_ms) : 8} ms)`];
  }
  light("n-estimator");
  light("w-est-prep");
  light("g-prep");
  await beat();
  if (token !== runToken) return;

  // Stage 3..6: Execute each step, updating tools, model tiers, gates, and escalation rail
  let prevTier = null;
  let retrieveRuns = 0;
  let verifierRan = false;
  let verifierAccepted = null;
  const escalationReasons = [];

  for (let sIdx = 0; sIdx < steps.length; sIdx += 1) {
    if (token !== runToken) return;
    const step = steps[sIdx];
    const stepNodes = step.nodes || [];
    const isEsc = step.kind === "escalate";

    if (isEsc) {
      const label = step.title || step.action;
      escalationReasons.push(label);
      const isReject = step.action === "resend";
      const railTone = isReject ? "warn" : "on";
      if (step.action !== "verify") {
        light(isReject ? "w-esc-ver" : "w-esc-conf", railTone);
      }
      if (step.action === "retrieve" || step.action === "retrieve_repair") light("w-esc-ret", railTone);
      else if (step.action === "code") light("w-esc-code", railTone);
      else if (step.action === "upgrade" || step.action === "resend") light("w-esc-tier", railTone);
      light("esc-banner", railTone);
      $("#esc-text").textContent = `Escalated (${escalationReasons.length}\u00d7): ${escalationReasons.join(" \u2192 ")}`;
      nodeNotes.escalation = ["escalation", step.reason || `Added ${label}.`, railTone === "warn" ? "warn" : "ok"];
      await beat();
      if (token !== runToken) return;
    }

    const hadPrepInStep0 = sIdx === 0 && stepNodes.some((n) => n.type === "retrieve" || n.type === "tool");
    if (sIdx === 0 && !hadPrepInStep0) {
      light("w-prep-bypass");
      nodeNotes["gate-prep"] = ["gate · tools?", `${step.action} needs no retrieval or sandbox tool \u2192 straight to the model tier.`];
    }

    for (const node of stepNodes) {
      if (token !== runToken) return;
      if (node.type === "retrieve") {
        retrieveRuns += 1;
        if (sIdx === 0) light("w-prep-ret");
        light("n-retrieve");
        light("w-ret-bus");
        const relMatch = /relevance\s+([0-9.]+)/i.exec(node.output || node.detail || "");
        $("#sub-retrieve").textContent = `${retrieveRuns > 1 ? "\u00d72 " : ""}${relMatch ? `rel ${relMatch[1]}` : `${Math.round(node.latency_ms)} ms`}`;
        nodeNotes.retrieve = ["retrieve", `${node.title} (${node.model}) \u00b7 ${Math.round(node.latency_ms)} ms \u00b7 ${node.output || node.detail || ""}`];
        nodeNotes["gate-prep"] = ["gate · tools?", "Routed through local BM25 retrieval before solving."];
      } else if (node.type === "tool") {
        if (sIdx === 0) light("w-prep-code");
        light("n-code");
        light("w-code-bus");
        $("#sub-code").textContent = `${String(node.output || "").slice(0, 12)} \u00b7 ${Math.round(node.latency_ms)} ms`;
        nodeNotes.code = ["code tool", `${node.model} \u00b7 ${Math.round(node.latency_ms)} ms \u00b7 ${node.detail || ""} \u2192 ${node.output || ""}`];
        nodeNotes["gate-prep"] = ["gate · tools?", "Routed through the Python arithmetic sandbox."];
      } else if (node.type === "solve") {
        const tier = tierKey(node);
        if (!prevTier) {
          light(`w-bus-${tier === "medium" ? "med" : tier}`);
        } else if (prevTier !== tier) {
          if (prevTier === "small" && tier === "medium") light("w-up-sm");
          else if (prevTier === "medium" && tier === "large") light("w-up-ml");
          else light(`w-bus-${tier === "medium" ? "med" : tier}`);
        }
        prevTier = tier;
        light(`n-${tier}`);
        $(`#sub-${tier}`).textContent = `${shortModel(node.model)} \u00b7 ${Math.round(node.latency_ms)}ms`;
        nodeNotes[tier] = [
          `${tier} tier`,
          `${node.model} \u00b7 ${Math.round(node.latency_ms)} ms \u00b7 ${money(node.cost_usd)}${node.measured ? " (measured)" : ""} \u00b7 ${node.detail || ""}`,
        ];
        light(`w-${tier === "medium" ? "med" : tier}-conf`);
      } else if (node.type === "verify") {
        verifierRan = true;
        verifierAccepted = String(node.output || "").toLowerCase().startsWith("accept");
        light("w-conf-risk");
        light("g-risk", "on");
        light("w-risk-ver", verifierAccepted ? "on" : "warn");
        light("n-verifier", verifierAccepted ? "on" : "warn");
        $("#sub-verifier").textContent = `${verifierAccepted ? "accept" : "reject"} \u00b7 ${Math.round(node.latency_ms)}ms`;
        $("#meta-risk").textContent = verifierAccepted ? "verified \u2713" : "rejected \u2717";
        nodeNotes.verifier = [
          verifierAccepted ? "verifier · accept" : "verifier · reject",
          `${node.model} \u00b7 ${Math.round(node.latency_ms)} ms \u00b7 ${money(node.cost_usd)} \u00b7 ${node.detail || ""}`,
          verifierAccepted ? "ok" : "warn",
        ];
        nodeNotes["gate-risk"] = ["gate · risk?", `Risk is ${trace.risk}. Cross-family verifier ${verifierAccepted ? "accepted" : "rejected"} the draft.`];
      }
      await beat();
    }

    // Update Confidence Gate after this step
    const stepConf = Number(step.confidence || 0);
    const moreSteps = sIdx < steps.length - 1;
    const confCleared = stepConf >= bar;
    const confTone = confCleared ? "on" : "warn";
    light("g-conf", confTone);
    $("#meta-conf").textContent = `${pct(stepConf)} ${confCleared ? "\u2265" : "<"} ${pct(bar)}`;
    nodeNotes["gate-conf"] = [
      confCleared ? "gate · conf pass" : "gate · conf below bar",
      `Fused confidence ${pct(stepConf)} vs ${trace.risk}-risk bar ${pct(bar)}. ${moreSteps ? "Triggered next step." : trace.stop_reason || ""}`,
      confCleared ? "ok" : "warn",
    ];
    await beat();
  }

  if (token !== runToken) return;

  // Final Risk Gate & Terminal Output
  light("w-conf-risk");
  if (!verifierRan) {
    const blockedHigh = trace.risk === "high";
    light("g-risk", blockedHigh ? "warn" : "on");
    $("#meta-risk").textContent = blockedHigh ? "unverified" : `skip (${trace.risk})`;
    nodeNotes["gate-risk"] = [
      "gate · risk?",
      blockedHigh
        ? "High-risk query stopped before verification, so it cannot emit an answer."
        : `Risk is ${trace.risk}; mandatory cross-family verification is only required for high risk.`,
      blockedHigh ? "warn" : "ok",
    ];
  }

  if (trace.abstained) {
    light(verifierRan ? "w-ver-abs" : "w-risk-abs", "warn");
    light("n-abstain", "warn");
    nodeNotes.abstain = ["abstained", `${trace.abstain_reason || ""} ${trace.stop_reason || ""}`.trim(), "warn"];
  } else {
    light(verifierRan ? "w-ver-ans" : "w-risk-ans", "on");
    light("n-answer", "on");
    nodeNotes.answer = ["answered", `${trace.stop_reason || ""} Cost ${money(trace.cost_usd)}, ${Math.round(trace.latency_ms)} ms.`, "ok"];
  }

  const actionSeq = steps.map((s) => s.action).join(" \u2192 ");
  $("#flow-badge").className = trace.abstained ? "tag warn" : "tag ok";
  $("#flow-badge").textContent = `${actionSeq || "done"} \u00b7 ${escalationReasons.length} esc`;
  $("#replay").hidden = false;

  const summary = [
    `Path ${actionSeq || "\u2014"}`,
    `risk ${trace.risk}`,
    `conf ${pct(trace.confidence)} / ${pct(bar)}`,
    verifierRan ? `verifier ${verifierAccepted ? "accepted" : "rejected"}` : "verifier skipped",
    trace.abstained ? "abstained" : "answered",
  ].join(" \u00b7 ");
  setInspector(trace.abstained ? "abstained" : "complete", summary, trace.abstained ? "warn" : "ok");
}

async function play(trace) {
  const token = ++runToken;
  const path = $("#path-body");
  const log = $("#log-body");
  path.replaceChildren();
  log.replaceChildren();
  const nodes = trace.nodes || [];
  $("#step-count").textContent = `${nodes.length} node${nodes.length === 1 ? "" : "s"}`;

  nodes.forEach((node) => path.append(renderNode(node)));
  (trace.steps || []).forEach((step) => {
    if (step.kind === "perceive") return;
    log.append(el("article", {}, [
      el("strong", {}, [step.title || step.action]),
      el("p", {}, [step.reason || ""]),
    ]));
  });
  renderScore(trace);
  renderAnswer(trace);
  await playFlow(trace, token);
}

function renderNode(node) {
  const meta = [node.model, node.detail].filter(Boolean).join(" \u00b7 ");
  return el("article", { class: `node ${node.type || ""}` }, [
    el("span", { class: "ico", "aria-hidden": "true" }, [ICONS[node.type] || ICONS.control]),
    el("div", {}, [
      el("b", {}, [node.title || node.type]),
      el("span", { class: "meta" }, [meta]),
    ]),
    el("div", { class: "num" }, [money(node.cost_usd), el("span", {}, [`${Math.round(node.latency_ms || 0)} ms`])]),
  ]);
}

function wait(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function bindFlowInspector() {
  $("#flow-svg").querySelectorAll("[data-node]").forEach((elNode) => {
    const inspect = () => {
      $("#flow-svg").querySelectorAll(".selected").forEach((s) => s.classList.remove("selected"));
      elNode.classList.add("selected");
      const key = elNode.getAttribute("data-node");
      const entry = nodeNotes[key] || [key, "Station in the NeuroRoute pipeline."];
      setInspector(entry[0], entry[1], entry[2] || "soft");
    };
    elNode.addEventListener("click", inspect);
    elNode.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        inspect();
      }
    });
  });

  $("#replay").addEventListener("click", () => {
    if (!lastTrace) return;
    const token = ++runToken;
    playFlow(lastTrace, token);
  });
}

async function loadHealth() {
  try {
    const payload = await (await fetch("/api/health")).json();
    activeModels = payload.models || {};
    const live = payload.backend === "live";
    $("#backend").classList.toggle("live", live);
    $("#backend span").textContent = live ? "Live models" : "Simulated tiers";
    $("#backend").title = payload.detail;
    if (!lastTrace) resetFlow("blueprint");
  } catch {
    $("#backend span").textContent = "No answer from the service";
  }
}

async function loadLedger() {
  const host = $("#ledger-list");
  host.replaceChildren(el("p", { class: "hint" }, ["Loading this session\u2026"]));
  const response = await fetch("/api/traces");
  const payload = await response.json();
  host.replaceChildren();
  if (!payload.traces || !payload.traces.length) {
    host.append(el("p", {}, ["No runs yet. Route a question and it will show up here."]));
    return;
  }
  payload.traces.forEach((row) => {
    const button = el("button", { type: "button", class: "ledger-item" });
    button.append(el("strong", {}, [row.query || "(attachment)"]));
    button.append(el("span", {}, [
      `${row.created_at} \u00b7 ${row.risk} \u00b7 ${row.abstained ? "abstained" : "answered"} \u00b7 ${money(row.cost_usd)} \u00b7 ${Math.round(row.latency_ms)} ms`,
    ]));
    button.addEventListener("click", async () => {
      const detail = await (await fetch(`/api/traces/${row.id}`)).json();
      lastTrace = detail;
      showView("route");
      resetResult();
      play(detail);
    });
    host.append(button);
  });
}

function syncAttach() {
  [["image", "Image"], ["audio", "Audio"]].forEach(([id, name]) => {
    const file = $(`#${id}`).files[0];
    const label = $(`#attach-${id}`);
    label.classList.toggle("has", Boolean(file));
    label.firstChild.textContent = file ? file.name.slice(0, 18) : name;
  });
}
["image", "audio"].forEach((id) => $(`#${id}`).addEventListener("change", syncAttach));

buildSamples();
bindFlowInspector();
resetFlow("blueprint");
loadHealth();
