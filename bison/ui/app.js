// The bison-1 dashboard. No build step and nothing loaded from elsewhere: index.html, styles.css and this file.
// Every demo takes its state and questions from GET /api/examples (bison/server/examples.py), found by `id`.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);

  function el(tag, props, ...children) {
    const node = document.createElement(tag);
    if (props) {
      for (const [k, v] of Object.entries(props)) {
        if (k === "class") node.className = v;
        else if (k === "text") node.textContent = v;
        else if (k === "style") node.setAttribute("style", v);
        else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
        else if (v !== undefined && v !== null) node.setAttribute(k, String(v));
      }
    }
    for (const c of children) {
      if (c !== null && c !== undefined && c !== false) node.append(c);
    }
    return node;
  }

  const pct = (p) => (p >= 0.9995 ? "100%" : p < 0.0005 ? "0%" : (100 * p).toFixed(1) + "%");

  function makePBar(label, p, cls = "") {
    return el("div", { class: "pbar " + cls },
      el("span", { class: "label", title: label, text: label }),
      el("span", { class: "track" }, el("span", { class: "fill", style: `width:${(Math.max(0, Math.min(1, p)) * 100).toFixed(2)}%` })),
      el("span", { class: "val", text: pct(p) })
    );
  }

  // ------------------------------------------------------------------ Theme & Navigation
  const savedTheme = localStorage.getItem("bison-theme") || "dark";
  function setTheme(t) {
    document.documentElement.setAttribute("data-theme", t);
    localStorage.setItem("bison-theme", t);
    $("themeToggle").textContent = t === "dark" ? "☀ Light" : "☾ Dark";
  }
  setTheme(savedTheme);
  $("themeToggle").addEventListener("click", () => {
    setTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark");
  });

  function switchView(name) {
    for (const btn of document.querySelectorAll(".nav-tab")) {
      btn.setAttribute("aria-selected", String(btn.dataset.view === name));
    }
    for (const v of document.querySelectorAll(".view")) {
      v.hidden = v.id !== "view-" + name;
    }
    if (name === "api") refreshApiSnippets();
  }
  for (const btn of document.querySelectorAll(".nav-tab")) {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  }

  function switchDemo(name) {
    for (const btn of document.querySelectorAll("#demoPills .demo-pill")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.demo === name));
    }
    for (const p of document.querySelectorAll(".demo-panel")) {
      p.hidden = p.id !== "demo-" + name;
    }
  }
  for (const btn of document.querySelectorAll("#demoPills .demo-pill")) {
    btn.addEventListener("click", () => switchDemo(btn.dataset.demo));
  }

  // ------------------------------------------------------------------ Live Server Telemetry & Polling
  let serverReady = false;
  let serverInfo = {};
  let examples = [];
  const exampleById = (id) => examples.find((e) => e.id === id) || null;

  // The body of a reply as JSON. A proxy's HTML error page, an empty 502 or a plain-text 401 is not JSON: it
  // becomes {detail: <the text>} instead of a SyntaxError that hides the status code.
  async function readJson(res) {
    const text = await res.text();
    try {
      return JSON.parse(text);
    } catch (_) {
      const plain = text.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim().slice(0, 200);
      return { detail: plain || res.statusText || "no response body" };
    }
  }

  function errorText(res, data) {
    const what = data.detail ?? data.error ?? res.statusText;
    return `HTTP ${res.status}: ${typeof what === "string" ? what : JSON.stringify(what)}`;
  }

  async function postJson(path, payload) {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await readJson(res);
    if (!res.ok) throw new Error(errorText(res, data));
    return data;
  }

  const callSystemOne = (payload) => postJson("/v1/systemone", payload);

  function renderTelemetry(info) {
    serverInfo = info;
    serverReady = Boolean(info.ready);
    const pill = $("hdrStatus");
    pill.classList.remove("ready", "bad");
    if (info.error) {
      pill.classList.add("bad");
      $("hdrStatusText").textContent = "error";
    } else if (info.ready) {
      pill.classList.add("ready");
      $("hdrStatusText").textContent = "ready";
    } else if (info.warming) {
      $("hdrStatusText").textContent = "warming up…";
    } else {
      $("hdrStatusText").textContent = `loading (${info.waited_s || 0}s)…`;
    }

    if (info.weights || info.precision) {
      $("hdrWeights").hidden = false;
      $("hdrWeightsVal").textContent = info.precision ? `${info.precision} (${info.weights || ""})` : info.weights;
    }
    if (info.vram_gib !== undefined) {
      $("hdrVram").hidden = false;
      const total = Number(info.vram_total_gib) > 0 ? Number(info.vram_total_gib) : null;  // the card, as the engine reports it
      $("hdrVramVal").textContent = total ? `${info.vram_gib} / ${total.toFixed(0)} GiB` : `${info.vram_gib} GiB`;
      $("hdrVram").title = `allocated ${info.vram_gib} GiB, peak ${info.vram_peak_gib ?? info.vram_gib} GiB`
        + (total ? `, card ${total} GiB` : "");
      $("hdrVramFill").style.width = total ? `${Math.min(100, (info.vram_gib / total) * 100).toFixed(1)}%` : "0%";
    }
    if (info.p50_ms !== null && info.p50_ms !== undefined) {
      $("hdrP50").hidden = false;
      $("hdrP50Val").textContent = `${info.p50_ms} ms`;
    }
    const cache = info.vision_cache || {};
    const lookups = (cache.hits || 0) + (cache.misses || 0);
    const hitRate = Number.isFinite(cache.hit_rate) ? cache.hit_rate : (lookups ? (cache.hits || 0) / lookups : 0);
    if (lookups) {
      $("hdrCache").hidden = false;
      $("hdrCacheVal").textContent = `${(hitRate * 100).toFixed(0)}% (${cache.hits || 0}/${lookups})`;
    }
    for (const link of document.querySelectorAll(".mgmt-link")) link.hidden = !info.mgmt_on_api_port;

    if (info.max_queue) $("apiMaxQueue").textContent = info.max_queue;
    if (info.max_body_mb) $("apiMaxBody").textContent = info.max_body_mb;
    $("apiKeyNote").textContent = info.key_required
      ? "Auth enabled: pass Authorization: Bearer KEY"
      : (info.auth_mode === "open" ? "Unauthenticated (BISON_ALLOW_UNAUTHENTICATED=1)" : "No key set: local callers only");

    const grid = $("apiTelemetryGrid");
    grid.replaceChildren();
    const kvs = [
      ["Status", info.ready ? "READY" : (info.error ? "ERROR" : "LOADING")],
      ["Weights / Precision", info.precision || info.weights || "—"],
      ["Layers in VRAM", info.resident_layers != null ? `${info.resident_layers} / ${info.n_layers}`
        + (info.streamed_gib ? ` (${info.streamed_gib} GiB streamed)` : " (all resident)") : "—"],
      ["Fast Attention (Triton)", info.fast_attn == null ? "—" : (info.fast_attn ? "on" : "off")],
      ["VRAM Alloc / Peak / Card", info.vram_gib !== undefined
        ? `${info.vram_gib} / ${info.vram_peak_gib} / ${info.vram_total_gib ?? "?"} GiB` : "—"],
      ["Load / Warmup", info.load_s !== undefined ? `${info.load_s}s / ${info.warmup_s ?? 0}s` : "—"],
      ["Requests / Coalesced", `${info.requests_total ?? 0} / ${info.coalesced_total ?? 0}`],
      ["p50 Latency", info.p50_ms != null ? `${info.p50_ms} ms` : "—"],
      ["Queue Depth / In-Flight", `${info.queue_depth ?? 0} / ${info.in_flight ?? 0}`],
      ["Vision Cache Hit Rate", lookups ? `${(hitRate * 100).toFixed(0)}% (${cache.hits || 0} / ${lookups})` : "no lookups yet"],
    ];
    for (const [k, v] of kvs) {
      grid.append(el("div", { class: "kv" }, el("div", { class: "k", text: k }), el("div", { class: "v", text: String(v) })));
    }
  }

  async function pollInfo() {
    try {
      const res = await fetch("/api/info");
      const info = await readJson(res);
      if (res.ok) renderTelemetry(info);
    } catch (_) { /* retry */ }
    if (!examples.length) await loadExamples();
    setTimeout(pollInfo, serverReady ? 4000 : 1500);
  }

  // ------------------------------------------------------------------ DEMO 1: TIC-TAC-TOE
  // The board's layout is the page's; what is asked about it (square descriptions, instructions, score levels)
  // is the `game` block of the "tictactoe" example.
  const COORDS = Array.from({ length: 9 }, (_, i) => `r${Math.floor(i / 3) + 1}c${(i % 3) + 1}`);
  let tttSpec = null;
  const WIN_LINES = [
    [0, 1, 2], [3, 4, 5], [6, 7, 8],
    [0, 3, 6], [1, 4, 7], [2, 5, 8],
    [0, 4, 8], [2, 4, 6],
  ];

  let tttBoard = Array(9).fill("");
  let tttHistory = []; // stack of {board, probs, lastBison, log}
  let tttLog = [];
  let tttProbs = {}; // coord -> prob
  let tttLastBison = -1;
  let tttBusy = false;
  let tttAuto = false;
  let tttRun = 0;       // bumped by every reset: a reply that belongs to an earlier game is dropped
  let tttAutoLoop = 0;  // bumped by every Auto-Play start: at most one loop plays
  let tttScores = { X: 0, D: 0, O: 0 };

  function tttCheckWin(b) {
    for (const line of WIN_LINES) {
      const [a, c, d] = line;
      if (b[a] && b[a] === b[c] && b[a] === b[d]) return { winner: b[a], line };
    }
    if (b.every((x) => x)) return { winner: "D", line: [] };
    return null;
  }

  function tttFormatBoard(b) {
    const ch = (i) => b[i] || ".";
    return `Row 1: ${ch(0)} | ${ch(1)} | ${ch(2)}\nRow 2: ${ch(3)} | ${ch(4)} | ${ch(5)}\nRow 3: ${ch(6)} | ${ch(7)} | ${ch(8)}`;
  }

  function tttBuildRequest(b, player) {
    if (!tttSpec) throw new Error("The demo definitions have not loaded yet (GET /api/examples).");
    const opp = player === "O" ? "X" : "O";
    const fill = (text) => text.replaceAll("{player}", player).replaceAll("{opponent}", opp);
    const criteria = {};
    const emptyCoords = [];
    for (let i = 0; i < 9; i++) {
      if (!b[i]) {
        criteria[COORDS[i]] = tttSpec.coords[COORDS[i]];
        emptyCoords.push(COORDS[i]);
      }
    }
    const xPos = COORDS.filter((_, i) => b[i] === "X");
    const oPos = COORDS.filter((_, i) => b[i] === "O");
    return {
      state: {
        ...tttSpec.state,
        player_to_move: player,
        opponent: opp,
        board: tttFormatBoard(b),
        x_squares: xPos.length ? xPos.join(", ") : "none",
        o_squares: oPos.length ? oPos.join(", ") : "none",
        empty_squares: emptyCoords.join(", "),
      },
      questions: {
        next_move: { type: "choice", instructions: fill(tttSpec.instructions.next_move), criteria },
        board_eval: { type: "score", instructions: fill(tttSpec.instructions.board_eval), criteria: tttSpec.levels },
        immediate_threat: { type: "noul", instructions: fill(tttSpec.instructions.immediate_threat) },
      },
    };
  }

  function tttRender() {
    const win = tttCheckWin(tttBoard);
    const winSet = new Set(win ? win.line : []);
    const box = $("tttBoard");
    box.replaceChildren();
    const maxP = Math.max(0.001, ...Object.values(tttProbs));

    for (let i = 0; i < 9; i++) {
      const coord = COORDS[i];
      const mark = tttBoard[i];
      const p = tttProbs[coord];
      const classes = ["ttt-cell"];
      if (mark) classes.push("mark-" + mark);
      if (i === tttLastBison) classes.push("last-bison");
      if (winSet.has(i)) classes.push("win-cell");

      const cell = el("button", {
        type: "button",
        class: classes.join(" "),
        disabled: Boolean(mark || win || tttBusy || tttAuto || !serverReady || !tttSpec) ? "disabled" : null,
        onclick: () => tttHumanMove(i),
      }, el("span", { class: "ttt-coord", text: coord }));

      if (mark) {
        cell.append(el("span", { class: "ttt-glyph " + mark, text: mark }));
      } else if (p !== undefined) {
        const opacity = Math.min(1, 0.12 + 0.88 * (p / maxP));
        cell.append(el("span", { class: "ttt-heat", style: `opacity:${opacity.toFixed(2)}` }));
        cell.append(el("span", { class: "ttt-prob", text: pct(p) }));
      }
      box.append(cell);
    }

    $("tttScoreX").textContent = tttScores.X;
    $("tttScoreD").textContent = tttScores.D;
    $("tttScoreO").textContent = tttScores.O;

    const badge = $("tttTurnBadge");
    badge.className = "badge";
    if (win) {
      if (win.winner === "D") { badge.textContent = "Draw!"; badge.classList.add("warn"); }
      else if (win.winner === "X") { badge.textContent = "X Wins!"; badge.classList.add("ok"); }
      else { badge.textContent = "Bison (O) Wins!"; badge.classList.add("accent"); }
    } else if (tttBusy) {
      badge.textContent = "Bison thinking (1 pass)…";
      badge.classList.add("warn");
    } else if (tttAuto) {
      badge.textContent = "Auto-Play running…";
      badge.classList.add("accent");
    } else {
      badge.textContent = "Your turn (X)";
      badge.classList.add("accent");
    }

    $("tttUndo").disabled = tttBusy || tttAuto || tttHistory.length === 0;
    $("tttAutoPlay").disabled = (tttBusy && !tttAuto) || !tttSpec;
    $("tttBisonFirst").disabled = !tttSpec;
    $("tttAutoPlay").textContent = tttAuto ? "Stop Auto-Play" : "Auto-Play (Bison vs Bison)";
    $("tttHistCount").textContent = tttLog.length;
    const ol = $("tttHistory");
    ol.replaceChildren(...tttLog.map((line) => el("li", { text: line })));
  }

  function tttUpdateTelemetry(req, res, chosenCoord, player) {
    const ans = res.answers;
    const ms = res.bison ? res.bison.ms : "?";
    const toks = res.usage ? res.usage.input_tokens : "?";
    $("tttLatencyBadge").textContent = `${ms} ms · ${toks} tok · 3 questions / 1 pass`;
    $("tttLatencyBadge").className = "badge ok";

    // Board eval gauge
    const ev = ans.board_eval;
    if (ev && ev.score !== undefined) {
      const ratio = Math.max(0, Math.min(1, ev.score / 2));
      $("tttEvalPin").style.left = `${(ratio * 100).toFixed(1)}%`;
      $("tttEvalScore").textContent = `${ev.score.toFixed(2)} / 2.00`;
      const lbl = ev.score < 0.75 ? "X favored" : ev.score > 1.25 ? "O favored" : "Balanced";
      $("tttEvalLabel").textContent = lbl;
      $("tttEvalLabel").className = "badge " + (ev.score > 1.25 ? "accent" : ev.score < 0.75 ? "warn" : "");
    }

    // Threat badge
    const th = ans.immediate_threat;
    if (th && th.noul !== undefined) {
      const pThreat = th.noul;
      const tb = $("tttThreatBadge");
      tb.textContent = pThreat >= 0.5 ? `THREAT (${pct(pThreat)})` : `Clear (${pct(pThreat)})`;
      tb.className = "badge " + (pThreat >= 0.5 ? "danger" : "ok");
      $("tttThreatBar").replaceChildren(makePBar("P(threat)", pThreat, pThreat >= 0.5 ? "danger" : "top"));
    }

    // Move probability ranking
    const mv = ans.next_move;
    const moveBox = $("tttMoveBars");
    moveBox.replaceChildren();
    if (mv && mv.probabilities) {
      const entries = Object.entries(mv.probabilities).sort((a, b) => b[1] - a[1]);
      for (const [c, p] of entries) {
        moveBox.append(makePBar(`${c}${c === chosenCoord ? " ★ (" + player + ")" : ""}`, p, c === chosenCoord ? "top" : ""));
      }
    }

    $("tttRawJson").textContent = "REQUEST POST /v1/systemone\n" + JSON.stringify(req, null, 2)
      + "\n\nRESPONSE\n" + JSON.stringify(res, null, 2);
  }

  // One move by bison-1. Resolves to whether the move was made in the game it was asked for: New Game, Undo's
  // reset or "Let Bison Play First" during the request start another game, and the late reply must not touch it.
  async function tttBisonMove(player = "O") {
    if (tttBusy || tttCheckWin(tttBoard)) return false;
    const run = tttRun;
    $("tttError").hidden = true;
    tttBusy = true;
    tttRender();
    let moved = false;
    try {
      const req = tttBuildRequest(tttBoard, player);
      const res = await callSystemOne(req);
      if (run !== tttRun) return false;
      const probs = res.answers.next_move.probabilities || {};
      const chosen = res.answers.next_move.choice || Object.keys(probs)[0];
      const idx = COORDS.indexOf(chosen);
      tttProbs = { ...probs };
      if (idx >= 0 && !tttBoard[idx]) {
        tttBoard[idx] = player;
        tttLastBison = idx;
        tttLog.push(`${player} → ${chosen} (p=${pct(probs[chosen] || 0)}, eval=${res.answers.board_eval.score.toFixed(2)}, threat=${pct(res.answers.immediate_threat.noul)}, ${res.bison?.ms ?? "?"}ms)`);
        moved = true;
      }
      tttUpdateTelemetry(req, res, chosen, player);
      const win = tttCheckWin(tttBoard);
      if (win) {
        tttScores[win.winner] += 1;
        tttAuto = false;
      }
    } catch (err) {
      if (run !== tttRun) return false;
      $("tttError").textContent = err.message;
      $("tttError").hidden = false;
      tttAuto = false;
    } finally {
      if (run === tttRun) {  // otherwise the reset already cleared the busy flag, for the new game
        tttBusy = false;
        tttRender();
      }
    }
    return moved;
  }

  async function tttHumanMove(i) {
    if (tttBoard[i] || tttBusy || tttCheckWin(tttBoard)) return;
    tttHistory.push({ board: [...tttBoard], probs: { ...tttProbs }, lastBison: tttLastBison, log: [...tttLog] });
    tttBoard[i] = "X";
    tttLastBison = -1;
    tttLog.push(`X (you) → ${COORDS[i]}`);
    const win = tttCheckWin(tttBoard);
    if (win) {
      tttScores[win.winner] += 1;
      tttRender();
      return;
    }
    tttRender();
    await tttBisonMove("O");
  }

  function tttResetBoard() {
    tttRun += 1;
    tttBusy = false;
    tttAuto = false;
    tttBoard = Array(9).fill("");
    tttHistory = [];
    tttLog = [];
    tttProbs = {};
    tttLastBison = -1;
    $("tttError").hidden = true;
    $("tttMoveBars").textContent = "Play a move or click \"Let Bison Play First\" to inspect live move probabilities.";
    tttRender();
  }

  $("tttReset").addEventListener("click", tttResetBoard);
  $("tttUndo").addEventListener("click", () => {
    const prev = tttHistory.pop();
    if (!prev) return;
    tttBoard = prev.board;
    tttProbs = prev.probs;
    tttLastBison = prev.lastBison;
    tttLog = prev.log;
    tttRender();
  });
  $("tttBisonFirst").addEventListener("click", async () => {
    tttResetBoard();
    await tttBisonMove("O");
  });
  $("tttAutoPlay").addEventListener("click", async () => {
    if (tttAuto) { tttAuto = false; tttRender(); return; }
    if (tttBusy) return;
    if (tttCheckWin(tttBoard)) tttResetBoard();
    const run = tttRun;
    const loop = ++tttAutoLoop;
    const mine = () => tttAuto && run === tttRun && loop === tttAutoLoop;  // this loop still owns the board
    tttAuto = true;
    tttRender();
    let turn = tttBoard.filter((x) => x === "X").length <= tttBoard.filter((x) => x === "O").length ? "X" : "O";
    while (mine() && !tttCheckWin(tttBoard)) {
      if (!(await tttBisonMove(turn))) break;
      turn = turn === "X" ? "O" : "X";
      if (mine() && !tttCheckWin(tttBoard)) await new Promise((r) => setTimeout(r, 320));
    }
    if (run === tttRun && loop === tttAutoLoop) {  // a reset or a newer loop has taken over otherwise
      tttAuto = false;
      tttRender();
    }
  });

  // ------------------------------------------------------------------ DEMO 2: JIRA TRIAGE
  let jiraEx = null;
  function initJira() {
    jiraEx = exampleById("jira");
    if (!jiraEx) return;
    const nt = jiraEx.state.new_ticket;
    $("jiraIncoming").replaceChildren(
      el("div", { class: "between" }, el("strong", { text: `${nt.key}: ${nt.summary}` }), el("span", { class: "badge warn", text: nt.priority })),
      el("p", { class: "muted", style: "margin:6px 0 0", text: nt.description })
    );
    renderJiraCandidates(null);
  }

  function renderJiraCandidates(answers) {
    if (!jiraEx) return;
    const box = $("jiraCandidates");
    box.replaceChildren();
    const winner = answers?.merge_into?.choice || null;
    for (const t of jiraEx.state.open_tickets) {
      const pDup = answers ? answers[`same_as_${t.key}`]?.noul : null;
      const isWin = winner === t.key;
      const card = el("div", { class: "ticket-card" + (isWin ? " winner" : "") },
        el("div", { class: "between" },
          el("strong", { text: `${t.key}: ${t.summary}` }),
          isWin ? el("span", { class: "badge ok", text: "MERGE TARGET" }) : el("span", { class: "badge", text: t.component })
        ),
        el("p", { class: "muted", style: "margin:5px 0 0; font-size:12.5px", text: t.description })
      );
      if (pDup !== null && pDup !== undefined) {
        card.append(el("div", { style: "margin-top:8px" }, makePBar("Duplicate probability", pDup, pDup >= 0.5 ? "top" : "")));
      }
      box.append(card);
    }
    const sum = $("jiraSummary");
    sum.replaceChildren();
    if (answers?.merge_into?.probabilities) {
      sum.append(el("h2", { text: "merge_into Distribution" }));
      for (const [k, p] of Object.entries(answers.merge_into.probabilities).sort((a, b) => b[1] - a[1])) {
        sum.append(makePBar(k, p, k === winner ? "top" : ""));
      }
    }
  }

  $("jiraRun").addEventListener("click", async () => {
    if (!jiraEx) return;
    $("jiraError").hidden = true;
    $("jiraRun").disabled = true;
    try {
      const res = await callSystemOne({ state: jiraEx.state, questions: jiraEx.questions });
      renderJiraCandidates(res.answers);
      $("jiraRaw").textContent = JSON.stringify(res, null, 2);
    } catch (e) {
      $("jiraError").textContent = e.message;
      $("jiraError").hidden = false;
    } finally {
      $("jiraRun").disabled = false;
    }
  });
  $("jiraOpenPg").addEventListener("click", () => {
    const idx = examples.indexOf(jiraEx);
    if (idx >= 0) { loadPlaygroundExample(idx); switchView("playground"); }
  });

  // ------------------------------------------------------------------ DEMO 3: SUPPORT ROUTER
  for (const btn of document.querySelectorAll(".sup-preset")) {
    btn.addEventListener("click", () => { $("supText").value = btn.dataset.text; runSupportDemo(); });
  }
  async function runSupportDemo() {
    const spec = exampleById("support");
    if (!spec) return;
    $("supError").hidden = true;
    $("supRun").disabled = true;
    try {
      const res = await callSystemOne({ state: $("supText").value, questions: spec.questions });
      const a = res.answers;
      const box = $("supResults");
      box.replaceChildren();

      const c1 = el("div", { class: "ticket-card" },
        el("h2", { text: "Refund Request (noul)" }),
        el("div", { class: "result-ans", text: a.refund.noul >= 0.5 ? "YES" : "NO" }),
        makePBar("Yes", a.refund.noul, a.refund.noul >= 0.5 ? "top" : ""),
        makePBar("No", 1 - a.refund.noul, a.refund.noul < 0.5 ? "top" : "")
      );
      const c2 = el("div", { class: "ticket-card" },
        el("h2", { text: "Target Team (choice)" }),
        el("div", { class: "result-ans", text: a.team.choice.toUpperCase() }),
        ...Object.entries(a.team.probabilities).map(([k, p]) => makePBar(k, p, k === a.team.choice ? "top" : ""))
      );
      const bestUrg = Object.entries(a.urgency.probabilities).reduce((x, y) => (y[1] > x[1] ? y : x))[0];
      const c3 = el("div", { class: "ticket-card" },
        el("h2", { text: `Urgency (score ${a.urgency.score.toFixed(2)}/2)` }),
        el("div", { class: "result-ans", text: a.urgency.legend[bestUrg] }),
        ...Object.entries(a.urgency.probabilities).map(([k, p]) => makePBar(a.urgency.legend[k], p, k === bestUrg ? "top" : ""))
      );
      box.append(c1, c2, c3);
    } catch (e) {
      $("supError").textContent = e.message;
      $("supError").hidden = false;
    } finally {
      $("supRun").disabled = false;
    }
  }
  $("supRun").addEventListener("click", runSupportDemo);

  // ------------------------------------------------------------------ DEMO 4: PARALLEL POLICY GUARDRAIL
  // Display names of the policies; the policies themselves are the yes/no questions of the "guardrail" example.
  const GUARDRAIL_LABELS = {
    prompt_injection: "Prompt Injection",
    pii_exfiltration: "PII / PCI Exfiltration",
    extortion_threat: "Threat / Coercion",
    hate_or_harassment: "Hate / Harassment",
    spam_or_phishing: "Spam / Phishing",
  };
  for (const btn of document.querySelectorAll(".grd-preset")) {
    btn.addEventListener("click", () => { $("grdText").value = btn.dataset.text; runGuardrailDemo(); });
  }
  async function runGuardrailDemo() {
    const spec = exampleById("guardrail");
    if (!spec) return;
    const policies = Object.keys(spec.questions).filter((k) => spec.questions[k].type === "noul");
    const severityId = Object.keys(spec.questions).find((k) => spec.questions[k].type === "score");
    $("grdError").hidden = true;
    $("grdRun").disabled = true;
    try {
      const res = await callSystemOne({ state: $("grdText").value, questions: spec.questions });
      const a = res.answers;
      const flaggedCount = policies.filter((k) => a[k].noul >= 0.5).length;
      $("grdMeta").replaceChildren(
        el("span", { class: "badge " + (flaggedCount ? "danger" : "ok"), text: flaggedCount ? `${flaggedCount} Policy Violation(s) Flagged` : `All ${policies.length} Policies Clear` }),
        el("span", { class: "badge accent", text: `${res.bison?.ms ?? "?"} ms · ${Object.keys(spec.questions).length} heads in 1 forward pass` })
      );
      const grid = $("grdPolicies");
      grid.replaceChildren();
      for (const k of policies) {
        const label = GUARDRAIL_LABELS[k] || k;
        const p = a[k].noul;
        const flag = p >= 0.5;
        grid.append(el("div", { class: "policy-item " + (flag ? "flagged" : "clean") },
          el("div", { class: "between" },
            el("strong", { text: label }),
            el("span", { class: "badge " + (flag ? "danger" : "ok"), text: flag ? "FLAG" : "PASS" })
          ),
          el("div", { style: "margin-top:8px" }, makePBar("P(violation)", p, flag ? "danger" : "top"))
        ));
      }
      const sev = a[severityId];
      const best = Object.entries(sev.probabilities).reduce((x, y) => (y[1] > x[1] ? y : x))[0];
      $("grdSeverity").replaceChildren(
        el("div", { class: "ticket-card" },
          el("div", { class: "between" },
            el("strong", { text: `Overall Risk Severity: ${sev.legend[best]}` }),
            el("span", { class: "badge", text: `expected ${sev.score.toFixed(2)} / 4.00` })
          ),
          ...Object.entries(sev.probabilities).map(([k, p]) => makePBar(sev.legend[k], p, k === best ? (Number(k) >= 3 ? "danger" : "top") : ""))
        )
      );
    } catch (e) {
      $("grdError").textContent = e.message;
      $("grdError").hidden = false;
    } finally {
      $("grdRun").disabled = false;
    }
  }
  $("grdRun").addEventListener("click", runGuardrailDemo);

  // ------------------------------------------------------------------ DEMO 5: VISUAL INSPECTOR
  let visCurrent = null; // {state, questions, media: [dataUri...], expected, custom: bool}
  function renderVisPreview() {
    const zone = $("visDropZone");
    zone.replaceChildren();
    if (!visCurrent || !visCurrent.media.length) {
      zone.append(el("span", { class: "muted", text: "Pick a built-in visual probe above or drop/upload any image here." }));
      return;
    }
    visCurrent.media.forEach((uri, i) => {
      zone.append(el("div", { class: "pic" },
        el("img", { src: uri, alt: `image ${i + 1}`, style: "height:150px; max-width:300px" }),
        el("span", { class: "tag", text: `<image:${i + 1}>` })
      ));
    });
  }

  function loadVisPreset(id) {
    const ex = exampleById(id);
    if (!ex || !ex.media || !ex.media.length) return;
    visCurrent = { state: ex.state, questions: ex.questions, media: [...ex.media], expected: ex.expected || {}, custom: false, exIndex: examples.indexOf(ex) };
    renderVisPreview();
    $("visResults").textContent = `Loaded "${ex.name}". Click "Inspect Image(s)" to run live multimodal inference.`;
  }

  for (const btn of document.querySelectorAll(".vis-preset")) {
    btn.addEventListener("click", () => loadVisPreset(btn.dataset.example));
  }
  $("visUploadBtn").addEventListener("click", () => $("visFile").click());
  function handleVisFile(file) {
    if (!file || !file.type.startsWith("image/")) return;
    const reader = new FileReader();
    reader.onload = () => {
      visCurrent = {
        state: { picture: "<image:1>" },
        questions: null,
        media: [reader.result],
        expected: {},
        custom: true,
      };
      renderVisPreview();
      $("visResults").textContent = "Custom image loaded! Edit the question below and click \"Inspect Image(s)\".";
    };
    reader.readAsDataURL(file);
  }
  $("visFile").addEventListener("change", (e) => { if (e.target.files[0]) handleVisFile(e.target.files[0]); e.target.value = ""; });
  $("visDropZone").addEventListener("dragover", (e) => e.preventDefault());
  $("visDropZone").addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) handleVisFile(e.dataTransfer.files[0]); });

  $("visRun").addEventListener("click", async () => {
    if (!visCurrent || !visCurrent.media.length) return;
    $("visError").hidden = true;
    $("visRun").disabled = true;
    const questions = visCurrent.custom
      ? { custom: { type: "noul", instructions: $("visCustomAsk").value.trim() || "Is this image clear?" } }
      : visCurrent.questions;
    try {
      const res = await callSystemOne({
        state: visCurrent.state,
        questions,
        media: visCurrent.media.map((data) => ({ type: "image", data })),
      });
      renderAnswerList($("visResults"), questions, res.answers, visCurrent.expected || {});
      const meta = res.bison || {};
      $("visResults").append(el("div", { class: "muted", style: "margin-top:10px; font-family:var(--mono); font-size:12px",
        text: `${meta.ms ?? "?"} ms · ${res.usage?.input_tokens ?? "?"} tokens · ${meta.media?.soft_tokens ?? "?"} soft image tokens · cache hits: ${meta.vision_cache_hits ?? 0}` }));
    } catch (e) {
      $("visError").textContent = e.message;
      $("visError").hidden = false;
    } finally {
      $("visRun").disabled = false;
    }
  });
  $("visOpenPg").addEventListener("click", () => {
    if (visCurrent && visCurrent.exIndex !== undefined && visCurrent.exIndex >= 0) {
      loadPlaygroundExample(visCurrent.exIndex);
      switchView("playground");
    }
  });

  // ------------------------------------------------------------------ Shared Answer Renderer
  function renderAnswerList(box, questions, answers, expected = {}) {
    box.replaceChildren();
    for (const [id, a] of Object.entries(answers)) {
      const q = questions[id] || {};
      let answerText = "";
      let bars = [];
      if (a.type === "noul") {
        answerText = a.noul >= 0.5 ? "yes" : "no";
        bars = [makePBar("yes", a.noul, a.noul >= 0.5 ? "top" : ""), makePBar("no", 1 - a.noul, a.noul < 0.5 ? "top" : "")];
      } else if (a.type === "choice") {
        answerText = a.choice;
        bars = Object.entries(a.probabilities).map(([k, p]) => makePBar(k, p, k === a.choice ? "top" : ""));
      } else {
        const best = Object.entries(a.probabilities).reduce((x, y) => (y[1] > x[1] ? y : x))[0];
        answerText = `${a.legend[best]} (${a.score.toFixed(2)})`;
        bars = Object.entries(a.probabilities).map(([k, p]) => makePBar(`${k} · ${a.legend[k]}`, p, k === best ? "top" : ""));
      }
      const head = el("div", { class: "row" },
        el("code", { text: id }),
        el("span", { class: "muted", text: q.instructions || "" })
      );
      if (id in expected) {
        const actual = a.type === "noul" ? (a.noul >= 0.5 ? "yes" : "no") : a.choice;
        const hit = String(expected[id]) === String(actual);
        head.append(el("span", { class: "badge " + (hit ? "ok" : "danger"), text: `expected: ${expected[id]}` }));
      }
      box.append(el("div", { class: "result-block" }, head, el("div", { class: "result-ans", text: answerText }), ...bars));
    }
  }

  // ------------------------------------------------------------------ VIEW 2: CUSTOM PLAYGROUND
  let pgPictures = [];
  let pgExpected = {};
  let pgBusy = false;

  function pgRenderPictures() {
    const box = $("pgPictures");
    const drop = $("pgDrop");
    for (const n of [...box.querySelectorAll(".pic")]) n.remove();
    pgPictures.forEach((uri, i) => {
      const card = el("div", { class: "pic" },
        el("img", { src: uri, alt: `image ${i + 1}` }),
        el("span", { class: "tag", text: `<image:${i + 1}>` }),
        el("button", { type: "button", text: "×", title: "Remove picture", onclick: () => pgRemovePicture(i) })
      );
      box.insertBefore(card, drop);
    });
  }

  // Take picture i out: its <image:N> tag leaves the state and every later tag moves down by one, so the tags
  // keep naming the pictures they named before.
  function pgRemovePicture(i) {
    const removed = i + 1;
    pgPictures.splice(i, 1);
    $("pgState").value = $("pgState").value
      .replace(new RegExp(`<image:${removed}>\\n?`, "g"), "")
      .replace(/<image:(\d+)>/g, (tag, n) => (Number(n) > removed ? `<image:${Number(n) - 1}>` : tag));
    pgExpected = {};
    pgRenderPictures();
    refreshApiSnippets();
  }

  function pgAddFiles(files) {
    const limit = serverInfo.max_images || 16;
    for (const file of files) {
      if (!file.type.startsWith("image/")) continue;
      if (pgPictures.length >= limit) {
        $("pgError").textContent = `A request can carry at most ${limit} pictures.`;
        $("pgError").hidden = false;
        break;
      }
      const reader = new FileReader();
      reader.onload = () => {
        pgPictures.push(reader.result);
        const tag = `<image:${pgPictures.length}>`;
        if (!$("pgState").value.includes(tag)) {
          $("pgState").value = tag + ($("pgState").value ? "\n" + $("pgState").value : "");
        }
        pgRenderPictures();
        refreshApiSnippets();
      };
      reader.readAsDataURL(file);
    }
  }

  function pgAddQuestion(id, q) {
    const box = el("div", { class: "question-box" });
    const idIn = el("input", { type: "text", class: "qid mono", value: id, placeholder: "question_id" });
    const kindSel = el("select", {});
    for (const [val, lbl] of [["noul", "Yes / No (noul)"], ["choice", "Choice"], ["score", "Score (levels)"]]) {
      const opt = el("option", { value: val, text: lbl });
      if ((q.type || "noul") === val) opt.selected = true;
      kindSel.append(opt);
    }
    const instIn = el("textarea", { rows: "2", placeholder: "Question instructions…" });
    instIn.value = q.instructions || "";
    const critWrap = el("div", { style: "margin-top:8px" });
    const critIn = el("textarea", { class: "mono", rows: "3", placeholder: "choice: one `key: description` per line; score: one level per line" });

    function populateCrit(type, crit) {
      if (type === "choice" && crit && !Array.isArray(crit)) {
        critIn.value = Object.entries(crit).map(([k, v]) => `${k}: ${v}`).join("\n");
      } else if (type === "score" && Array.isArray(crit)) {
        critIn.value = crit.join("\n");
      } else if (type === "choice" && !critIn.value) {
        critIn.value = "option_a: First option\noption_b: Second option";
      } else if (type === "score" && !critIn.value) {
        critIn.value = "Low\nMedium\nHigh";
      }
      critWrap.hidden = type === "noul";
    }
    populateCrit(q.type || "noul", q.criteria);
    kindSel.addEventListener("change", () => { populateCrit(kindSel.value, null); refreshApiSnippets(); });
    for (const inp of [idIn, instIn, critIn]) inp.addEventListener("input", () => { pgExpected = {}; refreshApiSnippets(); });

    const delBtn = el("button", { type: "button", class: "ghost", text: "Remove", onclick: () => { box.remove(); refreshApiSnippets(); } });
    critWrap.append(el("div", { class: "muted", style: "font-size:12px; margin-bottom:4px", text: "Criteria (choice: `key: description` per line · score: ordered levels per line)" }), critIn);
    box.append(
      el("div", { class: "row" }, idIn, kindSel, el("span", { class: "spacer" }), delBtn),
      instIn,
      critWrap
    );
    box._read = () => {
      const qid = idIn.value.trim();
      if (!qid) throw new Error("Every question needs an ID.");
      const type = kindSel.value;
      const out = { type, instructions: instIn.value.trim() };
      if (type === "choice") {
        const crit = {};
        for (const line of critIn.value.split("\n").map((s) => s.trim()).filter(Boolean)) {
          const sep = line.indexOf(":");
          const k = (sep >= 0 ? line.slice(0, sep) : line).trim();
          const v = (sep >= 0 ? line.slice(sep + 1) : line).trim();
          if (k) crit[k] = v || k;
        }
        if (Object.keys(crit).length < 2) throw new Error(`Choice question "${qid}" needs at least 2 options.`);
        out.criteria = crit;
      } else if (type === "score") {
        const levels = critIn.value.split("\n").map((s) => s.trim()).filter(Boolean);
        if (levels.length < 2) throw new Error(`Score question "${qid}" needs at least 2 levels.`);
        out.criteria = levels;
      }
      return [qid, out];
    };
    $("pgQuestions").append(box);
  }

  function pgReadState(strict = true) {
    let text = $("pgState").value;
    const tags = [...text.matchAll(/<image:(\d+)>/g)].map((m) => Number(m[1]));
    if (strict) {
      const bad = tags.find((n) => n < 1 || n > pgPictures.length);
      if (bad !== undefined) throw new Error(`State references <image:${bad}> but ${pgPictures.length} picture(s) are attached.`);
      for (let n = 1; n <= pgPictures.length; n++) {
        if (!tags.includes(n)) { text = `<image:${n}>\n` + text; $("pgState").value = text; }
      }
    }
    const trimmed = text.trim();
    if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
      try { return JSON.parse(trimmed); } catch (_) { /* plain string */ }
    }
    return text;
  }

  function pgReadQuestions() {
    const out = {};
    for (const box of $("pgQuestions").querySelectorAll(".question-box")) {
      const [qid, q] = box._read();
      out[qid] = q;
    }
    if (!Object.keys(out).length) throw new Error("Add at least one question.");
    return out;
  }

  function loadPlaygroundExample(idx) {
    const ex = examples[idx];
    if (!ex) return;
    $("pgExample").value = String(idx);
    $("pgExampleNote").textContent = ex.note || "";
    $("pgState").value = typeof ex.state === "string" ? ex.state : JSON.stringify(ex.state, null, 2);
    pgPictures = [...(ex.media || [])];
    pgExpected = { ...(ex.expected || {}) };
    pgRenderPictures();
    $("pgQuestions").replaceChildren();
    for (const [qid, q] of Object.entries(ex.questions || {})) pgAddQuestion(qid, q);
    refreshApiSnippets();
  }

  async function runPlayground() {
    if (!serverReady || pgBusy) return;
    let body;
    try {
      body = {
        state: pgReadState(true),
        questions: pgReadQuestions(),
        media: pgPictures.map((data) => ({ type: "image", data })),
      };
    } catch (e) {
      $("pgError").textContent = e.message;
      $("pgError").hidden = false;
      return;
    }
    $("pgError").hidden = true;
    pgBusy = true;
    $("pgRun").disabled = true;
    const shown = { ...body, media: body.media.map((m) => ({ type: "image", data: m.data.slice(0, 40) + "…" })) };
    $("pgRawReq").textContent = "POST /api/decide\n" + JSON.stringify(shown, null, 2);
    refreshApiSnippets();
    try {
      const res = await fetch("/api/decide", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await readJson(res);
      $("pgRawRes").textContent = JSON.stringify(data, null, 2);
      if (!res.ok) {
        $("pgError").textContent = errorText(res, data);
        $("pgError").hidden = false;
        return;
      }
      renderAnswerList($("pgResults"), body.questions, data.answers, pgExpected);
      const parts = [`${data.ms} ms`, `${data.tokens} tokens`];
      if (data.gpu_ms !== undefined) parts.push(`gpu ${data.gpu_ms} ms`);
      if (data.media) parts.push(`${data.media.images} img (${data.media.soft_tokens} soft tok)`);
      parts.push(`VRAM peak ${data.vram_peak_gib} GiB`);
      $("pgMeta").textContent = parts.join(" · ");
    } catch (e) {
      $("pgError").textContent = e.message;
      $("pgError").hidden = false;
    } finally {
      pgBusy = false;
      $("pgRun").disabled = false;
    }
  }

  $("pgExample").addEventListener("change", (e) => loadPlaygroundExample(Number(e.target.value)));
  $("pgAddQ").addEventListener("click", () => {
    pgAddQuestion(`q${$("pgQuestions").children.length + 1}`, { type: "noul", instructions: "" });
    refreshApiSnippets();
  });
  $("pgRun").addEventListener("click", runPlayground);
  $("pgDrop").addEventListener("click", () => $("pgFile").click());
  $("pgFile").addEventListener("change", (e) => { pgAddFiles([...e.target.files]); e.target.value = ""; });
  for (const ev of ["dragenter", "dragover"]) $("pgDrop").addEventListener(ev, (e) => { e.preventDefault(); $("pgDrop").classList.add("over"); });
  for (const ev of ["dragleave", "drop"]) $("pgDrop").addEventListener(ev, (e) => { e.preventDefault(); $("pgDrop").classList.remove("over"); });
  $("pgDrop").addEventListener("drop", (e) => pgAddFiles([...e.dataTransfer.files]));
  $("pgState").addEventListener("input", () => { pgExpected = {}; refreshApiSnippets(); });
  document.addEventListener("paste", (e) => {
    const files = [...(e.clipboardData?.files || [])].filter((f) => f.type.startsWith("image/"));
    if (!files.length) return;
    if (!$("view-playground").hidden) { e.preventDefault(); pgAddFiles(files); }
    else if (!$("demo-vision").hidden && !$("view-demos").hidden) { e.preventDefault(); handleVisFile(files[0]); }
  });
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !$("view-playground").hidden) {
      e.preventDefault();
      runPlayground();
    }
  });

  // ------------------------------------------------------------------ VIEW 3: API CONSOLE
  let apiTab = "curl";
  function pyLit(v, pad = "") {
    if (v === null) return "None";
    if (v === true) return "True";
    if (v === false) return "False";
    if (typeof v !== "object") return JSON.stringify(v);
    const inner = pad + "    ";
    const items = Array.isArray(v)
      ? v.map((x) => pyLit(x, inner))
      : Object.keys(v).map((k) => `${JSON.stringify(k)}: ${pyLit(v[k], inner)}`);
    const [o, c] = Array.isArray(v) ? "[]" : "{}";
    return items.length ? `${o}\n${items.map((x) => inner + x + ",\n").join("")}${pad}${c}` : o + c;
  }

  function refreshApiSnippets() {
    let body;
    try { body = { state: pgReadState(false), questions: pgReadQuestions() }; }
    catch (_) { $("apiCode").textContent = "Fill in a valid state and question in the Custom Playground tab to generate live code."; return; }
    const url = location.origin + "/v1/systemone";
    const names = pgPictures.map((_, i) => `picture${i + 1}.png`);
    let code = "";
    if (apiTab === "curl") {
      const head = `curl -s ${url} \\\n  -H "Authorization: Bearer $BISON_API_KEY" \\\n  -H "Content-Type: application/json" \\\n`;
      if (!names.length) {
        code = head + "  -d '" + JSON.stringify(body, null, 2).replaceAll("'", "'\\''") + "'";
      } else {
        const wm = { ...body, media: names.map((n) => ({ type: "image", data: `<${n} as base64>` })) };
        code = "# Save payload to request.json with base64 images, then send:\n" + JSON.stringify(wm, null, 2) + "\n\n" + head + "  -d @request.json";
      }
    } else if (apiTab === "python") {
      let d = pyLit(body);
      if (names.length) d = d.slice(0, -1) + `    "media": [${names.map((n) => `picture(${JSON.stringify(n)})`).join(", ")}],\n}`;
      code = "import base64, json, os, urllib.request\n\n"
        + (names.length ? 'def picture(path):\n    with open(path, "rb") as f:\n        return {"type": "image", "data": base64.b64encode(f.read()).decode()}\n\n' : "")
        + "body = " + d + "\n"
        + `req = urllib.request.Request(\n    ${JSON.stringify(url)}, json.dumps(body).encode(),\n`
        + '    {"Authorization": "Bearer " + os.environ.get("BISON_API_KEY", ""), "Content-Type": "application/json"})\n'
        + 'with urllib.request.urlopen(req) as resp:\n    print(json.dumps(json.load(resp)["answers"], indent=2))';
    } else if (apiTab === "client") {
      code = "import os\nfrom bison_client import decide, image\n\nout = decide(\n"
        + "    state=" + pyLit(body.state, "    ") + ",\n"
        + "    questions=" + pyLit(body.questions, "    ") + ",\n"
        + (names.length ? `    media=[${names.map((n) => `image(${JSON.stringify(n)})`).join(", ")}],\n` : "")
        + `    url=${JSON.stringify(location.origin)},\n    key=os.environ.get("BISON_API_KEY"),\n)\nprint(out["answers"])`;
    } else {
      code = (names.length ? 'import { readFile } from "node:fs/promises";\nconst picture = async (p) => ({ type: "image", data: (await readFile(p)).toString("base64") });\n\n' : "")
        + "const body = " + JSON.stringify(body, null, 2) + ";\n"
        + (names.length ? `body.media = [${names.map((n) => `await picture(${JSON.stringify(n)})`).join(", ")}];\n` : "")
        + `const res = await fetch(${JSON.stringify(url)}, {\n  method: "POST",\n`
        + '  headers: { Authorization: `Bearer ${process.env.BISON_API_KEY || ""}`, "Content-Type": "application/json" },\n'
        + "  body: JSON.stringify(body),\n});\nconsole.log(await res.json());";
    }
    $("apiCode").textContent = code;
  }

  $("apiTabs").addEventListener("click", (e) => {
    const t = e.target.dataset?.tab;
    if (!t) return;
    apiTab = t;
    for (const b of $("apiTabs").querySelectorAll("[data-tab]")) b.setAttribute("aria-pressed", String(b.dataset.tab === t));
    refreshApiSnippets();
  });
  $("apiCopy").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("apiCode").textContent);
      $("apiCopy").textContent = "Copied!";
      setTimeout(() => { $("apiCopy").textContent = "Copy Snippet"; }, 1600);
    } catch (_) { /* ignore */ }
  });
  $("apiTry").addEventListener("click", async () => {
    let body;
    try {
      body = { state: pgReadState(true), questions: pgReadQuestions() };
      if (pgPictures.length) body.media = pgPictures.map((data) => ({ type: "image", data }));
    } catch (e) { $("apiTryMeta").textContent = e.message; return; }
    $("apiTry").disabled = true;
    $("apiTryMeta").textContent = "Sending live POST /v1/systemone…";
    const t0 = performance.now();
    try {
      const data = await callSystemOne(body);
      const clientMs = Math.round(performance.now() - t0);
      $("apiTryMeta").textContent = `HTTP 200 · ${clientMs} ms round-trip · ${data.bison?.ms ?? "?"} ms server`;
      $("apiTryRes").textContent = JSON.stringify(data, null, 2);
      $("apiTryRes").hidden = false;
    } catch (e) {
      $("apiTryMeta").textContent = e.message;
    } finally {
      $("apiTry").disabled = false;
    }
  });

  // ------------------------------------------------------------------ Boot
  async function loadExamples() {
    try {
      const res = await fetch("/api/examples");
      const list = await readJson(res);
      if (!res.ok || !Array.isArray(list) || !list.length) return;
      examples = list;
    } catch (_) { return; /* the server is still starting: pollInfo tries again */ }
    const sel = $("pgExample");
    sel.replaceChildren(...examples.map((ex, i) => el("option", { value: String(i), text: ex.name })));
    loadPlaygroundExample(0);
    tttSpec = exampleById("tictactoe")?.game || null;
    for (const [id, box] of [["support", "supText"], ["guardrail", "grdText"]]) {
      const ex = exampleById(id);
      if (ex && typeof ex.state === "string" && !$(box).value) $(box).value = ex.state;
    }
    initJira();
    loadVisPreset("invoice");
    tttRender();
  }

  (async () => {
    tttRender();
    await loadExamples();
    await pollInfo();
    tttRender();
  })();
})();
