"use strict";
// LLM Arena 관전 화면 — 빌드 없는 순수 JS.
// 서버(/api/stream)가 보내는 엔진 이벤트를 순서대로 적용해 화면을 그린다.
// Agent 발언은 모델 출력이므로 항상 textContent로만 넣는다(innerHTML 금지).

const $ = (sel) => document.querySelector(sel);
const COLORS = { P1: "#e8b04a", P2: "#5aa9e6", P3: "#5cbf8a", P4: "#c98ef0", P5: "#f08a5d" };
const ROLE_KO = { MAFIA: "마피아", POLICE: "경찰", DOCTOR: "의사", CITIZEN: "시민" };
const PHASE_KO = { DISCUSSION: "☀ 낮 토론", VOTE: "🗳 투표", NIGHT: "🌙 밤", FINISHED: "경기 종료" };
const WINNER_KO = { CITIZEN_WIN: "시민 진영 승리", MAFIA_WIN: "마피아 승리", DRAW: "무승부" };
const STATUS_KO = { LIVE: "진행 중", COMPLETED: "종료", ABORTED: "중단" };
const CLOSE_KO = { ALL_PASS: "모두 넘김", ALL_ENDED_OR_EXHAUSTED: "모두 종료·발언 소진", MAX_STEPS: "최대 40차례" };
const NO_ELIM_KO = { REVOTE_TIE: "재투표도 동률", NO_VALID_VOTES: "유효표 없음" };
const NIGHT_VERB = { ATTACK: "공격", INVESTIGATE: "조사", PROTECT: "보호" };

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = String(text);
  return e;
}

function store(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key);
    localStorage.setItem(key, value);
  } catch (_) { /* 저장소를 쓸 수 없는 환경 */ }
  return null;
}

// ------------------------------------------------------------------ state
const ui = { file: null, es: null, queue: [], timer: null, ended: false, matches: [] };
let G = freshState();

function freshState() {
  return {
    players: [], roles: {}, agents: {}, alive: {}, deaths: {},
    day: 0, phase: null, speeches: {}, step: 0,
    turn: null, turnPhase: null, voteRound: null, lastVote: null,
    finished: null,
  };
}

function label(pid) {
  return G.roles[pid] ? `${pid}(${ROLE_KO[G.roles[pid]]})` : pid;
}

// ------------------------------------------------------------------- feed
const feed = $("#feed");

function nearBottom() {
  return feed.scrollHeight - feed.scrollTop - feed.clientHeight < 120;
}

function push(node) {
  const stick = nearBottom();
  $("#feed-empty")?.remove();
  node.classList.add("item");
  feed.appendChild(node);
  if (stick) feed.scrollTop = feed.scrollHeight;
  return node;
}

function avatar(pid) {
  const a = el("div", "avatar", pid);
  a.style.background = COLORS[pid] || "#888";
  return a;
}

function sys(text, spec = false) {
  return push(el("div", "sys" + (spec ? " spec spec-only" : ""), text));
}

function card(cls, title, spec = false) {
  const c = el("div", "card " + cls + (spec ? " spec spec-only" : ""));
  const h = el("h4", null, title);
  if (spec) h.appendChild(el("span", "tag", "관전자"));
  c.appendChild(h);
  return c;
}

// ---------------------------------------------------------------- events
function apply(ev) {
  const d = ev.data || {};
  switch (ev.type) {
    case "MATCH_SETUP": {
      G.roles = d.roles || {};
      G.agents = d.participants || {};
      G.players = Object.keys(G.roles);
      G.players.forEach((p) => { G.alive[p] = true; G.speeches[p] = 0; });
      const c = card("", `역할 배정 · ${d.match_id || ""}`, true);
      const grid = el("div", "roles-grid");
      G.players.forEach((p) => grid.appendChild(el("span", `badge ${G.roles[p]}`, `${p} ${ROLE_KO[G.roles[p]]}`)));
      c.appendChild(grid);
      push(c);
      break;
    }
    case "MATCH_START":
      if (!G.players.length) {
        G.players = d.players;
        G.players.forEach((p) => { G.alive[p] = true; G.speeches[p] = 0; });
      }
      break;
    case "PHASE_START":
      G.day = d.day;
      G.phase = d.phase;
      if (d.phase === "DISCUSSION") {
        G.players.forEach((p) => { G.speeches[p] = 0; });
        G.step = 0;
      }
      if (d.phase === "VOTE") G.lastVote = null;
      document.body.className = document.body.className.replace(/phase-\S+/g, "").trim() + ` phase-${d.phase}`;
      push(el("div", "banner", `${d.day}일차 · ${PHASE_KO[d.phase]}`));
      break;
    case "AGENT_TURN":
      G.turn = d.player_id;
      G.turnPhase = ev.phase;
      if (ev.phase === "DISCUSSION" && d.context) G.step = d.context.step;
      break;
    case "AGENT_ACTION": {
      G.turn = null;
      const v = d.validation;
      if (!v.valid) {
        const c = card("error", `형식 오류 · ${label(d.player_id)} → ${v.applied.action} 처리`, true);
        c.appendChild(el("div", "muted", `${v.error_type}: ${v.error_detail || ""}`));
        c.appendChild(el("div", "raw", (d.raw_output || "").slice(0, 600)));
        push(c);
      } else if (ev.phase === "NIGHT") {
        const a = v.applied;
        sys(a.action === "PASS"
          ? `🌙 ${label(d.player_id)} 행동하지 않음`
          : `🌙 ${label(d.player_id)} → ${a.target} ${NIGHT_VERB[a.action] || a.action}`, true);
      }
      break;
    }
    case "SPEECH": {
      G.speeches[d.player_id] = (G.speeches[d.player_id] || 0) + 1;
      const row = el("div", "speech");
      row.appendChild(avatar(d.player_id));
      const b = el("div", "bubble");
      const who = el("div", "who", d.player_id);
      if (G.roles[d.player_id]) who.appendChild(el("span", `badge ${G.roles[d.player_id]} spec-only`, ROLE_KO[G.roles[d.player_id]]));
      b.appendChild(who);
      b.appendChild(document.createTextNode(d.message));
      row.appendChild(b);
      push(row);
      break;
    }
    case "PLAYER_PASSED":
      sys(`${d.player_id} 넘김`);
      break;
    case "PLAYER_ENDED_DISCUSSION":
      sys(`${d.player_id} 오늘 토론 종료`);
      break;
    case "DISCUSSION_CLOSED":
      sys(`— 토론 종료 · ${CLOSE_KO[d.reason] || d.reason} · ${d.steps}차례 —`);
      break;
    case "VOTE_ROUND_START":
      G.voteRound = d.round;
      if (d.round > 1) push(el("div", "banner", `재투표 · 후보 ${(d.revote_candidates || []).join(", ")}`));
      break;
    case "VOTE_RESULT": {
      G.lastVote = d;
      const c = card("", d.round > 1 ? "재투표 결과" : "투표 결과");
      const grid = el("div", "ballots");
      Object.entries(d.ballots).forEach(([voter, b]) => {
        const cell = el("div", "ballot" + (b.choice === "ABSTAIN" ? " abstain" : ""));
        cell.appendChild(document.createTextNode(`${voter} → `));
        cell.appendChild(el("b", null, b.choice === "ABSTAIN" ? "기권" : b.target));
        grid.appendChild(cell);
      });
      c.appendChild(grid);
      push(c);
      renderVotes();
      break;
    }
    case "PLAYER_ELIMINATED": {
      G.alive[d.player_id] = false;
      G.deaths[d.player_id] = { day: ev.day, cause: d.cause };
      const c = card("elim", `☠ ${d.player_id} 탈락 (투표)`);
      c.appendChild(el("div", "muted", "탈락자의 역할은 공개되지 않습니다."));
      if (G.roles[d.player_id]) c.appendChild(el("div", "spec-only", `실제 역할: ${ROLE_KO[G.roles[d.player_id]]}`));
      push(c);
      break;
    }
    case "NO_ELIMINATION":
      push(card("", `탈락자 없음 · ${NO_ELIM_KO[d.reason] || d.reason}`));
      break;
    case "NIGHT_RESOLUTION": {
      const c = card("night", "밤 처리 내역", true);
      const lines = [];
      if (d.investigator) lines.push(`조사: ${label(d.investigator)} → ${d.investigate_target} = ${d.investigate_result === "MAFIA" ? "마피아" : "마피아 아님"}${d.police_result_delivered ? "" : " (경찰 사망, 결과 미전달)"}`);
      if (d.protect_target) lines.push(`보호: ${d.protect_target}`);
      lines.push(d.attack_target ? `공격: ${d.attack_target}${d.attack_blocked ? " → 보호로 막힘" : " → 사망"}` : "공격: 없음");
      lines.forEach((t) => c.appendChild(el("div", null, t)));
      push(c);
      break;
    }
    case "NIGHT_RESULT": {
      (d.deaths || []).forEach((p) => { G.alive[p] = false; G.deaths[p] = { day: ev.day, cause: "NIGHT" }; });
      const dead = d.deaths || [];
      push(card(dead.length ? "elim" : "night", dead.length ? `🌙 밤사이 ${dead.join(", ")} 사망` : "🌙 밤사이 사망자 없음"));
      break;
    }
    case "MATCH_ABORTED": {
      const c = card("error", "⚠ 시스템 오류로 경기 중단");
      c.appendChild(el("div", null, `${d.player_id} (${d.agent_id}) · ${d.error_class}`));
      c.appendChild(el("div", "raw", d.message || ""));
      c.appendChild(el("div", "muted", "모델 서버·GPU 장애는 Agent의 전략 실패로 집계하지 않습니다."));
      push(c);
      break;
    }
    case "MATCH_END":
      if (ev.visibility && ev.visibility.scope === "SERVER") finish(d);
      break;
    default:
      break;
  }
}

function finish(d) {
  G.finished = d;
  G.turn = null;
  G.phase = "FINISHED";
  document.body.className = document.body.className.replace(/phase-\S+/g, "").trim() + " phase-FINISHED";
  const c = el("div", "card final");
  c.appendChild(el("div", "muted", d.status === "ABORTED" ? "경기 중단" : `${d.final_day}일차 종료`));
  c.appendChild(el("div", "winner", d.status === "ABORTED" ? "결과 없음" : WINNER_KO[d.winner] || d.winner));
  const grid = el("div", "roles-grid");
  Object.entries(d.roles || {}).forEach(([p, r]) => grid.appendChild(el("span", `badge ${r}`, `${p} ${ROLE_KO[r]}`)));
  c.appendChild(grid);
  push(c);
  const panel = $("#result-panel");
  panel.replaceChildren(el("h3", null, "경기 결과"), el("div", "winner", c.querySelector(".winner").textContent));
  panel.classList.remove("hidden");
}

// --------------------------------------------------------------- render
function renderPlayers() {
  const box = $("#players");
  box.replaceChildren();
  G.players.forEach((p) => {
    const card = el("div", "player");
    if (!G.alive[p]) card.classList.add("dead");
    if (G.turn === p && (G.turnPhase !== "NIGHT" || document.body.classList.contains("spectator"))) card.classList.add("turn");
    card.appendChild(avatar(p));
    const meta = el("div", "pmeta");
    const name = el("div", "pname", p);
    if (G.roles[p]) name.appendChild(el("span", `badge ${G.roles[p]} spec-only`, ROLE_KO[G.roles[p]]));
    meta.appendChild(name);
    meta.appendChild(el("div", "agent", G.agents[p] || ""));
    let state = "생존";
    if (!G.alive[p]) {
      const dd = G.deaths[p];
      state = dd ? `탈락 · ${dd.day}일차 ${dd.cause === "VOTE" ? "투표" : "밤"}` : "탈락";
    } else if (G.turn === p && G.turnPhase !== "NIGHT") {
      state = "생각 중";
    }
    const st = el("div", "pstate" + (state === "생각 중" ? " thinking-dots" : ""), state);
    meta.appendChild(st);
    if (G.phase === "DISCUSSION" && G.alive[p]) {
      const dots = el("div", "dots");
      for (let i = 0; i < 5; i++) dots.appendChild(el("span", "dot" + (i < (G.speeches[p] || 0) ? " used" : "")));
      meta.appendChild(dots);
    }
    card.appendChild(meta);
    if (G.lastVote && G.phase === "VOTE") {
      const n = G.lastVote.counts[p];
      if (n) card.appendChild(el("div", "votes-in", `${n}표`));
    }
    box.appendChild(card);
  });
}

function renderVotes() {
  const box = $("#vote-bars");
  box.replaceChildren();
  const v = G.lastVote;
  if (!v) { box.appendChild(el("p", "muted", "아직 투표가 없습니다.")); return; }
  const max = Math.max(1, ...Object.values(v.counts));
  box.appendChild(el("div", "muted", `${G.day}일차 ${v.round > 1 ? "재투표" : "1차 투표"} · 기권 ${v.abstentions}`));
  G.players.forEach((p) => {
    const n = v.counts[p] || 0;
    const row = el("div", "vbar");
    row.appendChild(el("span", null, p));
    const track = el("div", "track");
    const fill = el("div", "fill");
    fill.style.width = `${(n / max) * 100}%`;
    track.appendChild(fill);
    row.appendChild(track);
    row.appendChild(el("b", null, n));
    box.appendChild(row);
  });
}

function renderStatus() {
  const pill = $("#live-pill");
  if (!ui.file) { pill.className = "pill idle"; pill.textContent = "대기 중"; }
  else if (G.finished) {
    const aborted = G.finished.status === "ABORTED";
    pill.className = "pill " + (aborted ? "aborted" : "done");
    pill.textContent = aborted ? "중단" : "종료";
  } else if (isReplay()) { pill.className = "pill replay"; pill.textContent = "리플레이"; }
  else { pill.className = "pill live"; pill.textContent = "LIVE"; }
  $("#day-label").textContent = G.day ? `${G.day}일차` : "—";
  $("#phase-label").textContent = G.finished ? "경기 종료" : (PHASE_KO[G.phase] || "");
  let prog = "";
  if (!G.finished && G.phase === "DISCUSSION") prog = `발언 차례 ${G.step}/40`;
  if (!G.finished && G.phase === "VOTE" && G.voteRound) prog = G.voteRound > 1 ? "재투표" : "1차 투표";
  $("#phase-progress").textContent = prog;

  const bal = $("#balance");
  bal.replaceChildren();
  if (G.players.length && Object.keys(G.roles).length) {
    const alive = G.players.filter((p) => G.alive[p]);
    const mafia = alive.filter((p) => G.roles[p] === "MAFIA").length;
    const r1 = el("div", "balance-row"); r1.appendChild(el("span", null, "생존 마피아")); r1.appendChild(el("b", "m", mafia));
    const r2 = el("div", "balance-row"); r2.appendChild(el("span", null, "생존 시민 진영")); r2.appendChild(el("b", "c", alive.length - mafia));
    bal.append(r1, r2);
  }

  const th = $("#thinking");
  if (G.turn && !G.finished) {
    const night = G.turnPhase === "NIGHT";
    th.className = "thinking" + (night ? " spec-only" : "");
    th.textContent = night ? `🌙 ${label(G.turn)} 행동을 고르는 중…` : `${G.turn} 생각 중…`;
  } else {
    th.className = "thinking hidden";
  }
}

function renderAll() { renderPlayers(); renderStatus(); }

// 이미 끝난 경기 로그를 다시 재생하는 중인지(실시간 경기와 구분해 표시한다)
function isReplay() {
  const m = ui.matches.find((x) => x.file === ui.file);
  return Boolean(m && m.status !== "LIVE");
}

// --------------------------------------------------------------- playback
function enqueue(ev) {
  ui.queue.push(ev);
  pump();
}

function pump() {
  if (ui.timer) return;
  const delay = Number($("#speed").value);
  if (delay === 0) {
    while (ui.queue.length) apply(ui.queue.shift());
    renderAll();
    return;
  }
  const step = () => {
    ui.timer = null;
    // 화면에 보이는 사건(발언·투표·밤 결과 등)마다 한 번씩 쉬어 간다
    let shown = false;
    while (ui.queue.length) {
      const ev = ui.queue.shift();
      apply(ev);
      if (VISIBLE.has(ev.type)) { shown = true; break; }
    }
    renderAll();
    // 보이는 사건 뒤에는 큐가 비어 있어도 쉬어 간다. 이벤트가 하나씩 도착하면(끝난 경기 재생 등)
    // 매번 즉시 적용되어 재생 속도가 무시되던 문제를 막는다.
    if (shown) ui.timer = setTimeout(step, Number($("#speed").value));
  };
  step();
}
const VISIBLE = new Set(["SPEECH", "PLAYER_PASSED", "PLAYER_ENDED_DISCUSSION", "VOTE_RESULT", "PLAYER_ELIMINATED",
  "NO_ELIMINATION", "NIGHT_RESULT", "PHASE_START", "MATCH_END", "NIGHT_RESOLUTION"]);

function connect(file) {
  if (ui.es) ui.es.close();
  if (ui.timer) clearTimeout(ui.timer);
  ui.timer = null;
  ui.queue = [];
  ui.ended = false;
  ui.file = file;
  G = freshState();
  feed.replaceChildren();
  $("#result-panel").classList.add("hidden");
  renderVotes();
  renderAll();
  if (!file) return;
  $("#match-select").value = file;
  const es = new EventSource(`/api/stream?file=${encodeURIComponent(file)}`);
  ui.es = es;
  es.addEventListener("game", (e) => enqueue(JSON.parse(e.data)));
  es.addEventListener("end", () => { ui.ended = true; es.close(); });
  es.onerror = () => {
    if (!ui.ended && !G.finished) { const pill = $("#live-pill"); pill.className = "pill idle"; pill.textContent = "재연결 중"; }
  };
}

// ------------------------------------------------------------ match list
async function refreshMatches() {
  let data;
  try {
    data = await (await fetch("/api/matches")).json();
  } catch (_) { return; }
  ui.matches = data.matches || [];
  const sel = $("#match-select");
  const current = ui.file;
  sel.replaceChildren();
  if (!ui.matches.length) sel.appendChild(el("option", null, "경기 없음"));
  ui.matches.forEach((m) => {
    const tail = m.status === "COMPLETED" ? ` · ${WINNER_KO[m.winner] || ""}` : "";
    const opt = el("option", null, `${m.match_id} · ${STATUS_KO[m.status] || m.status}${tail}`);
    opt.value = m.file;
    sel.appendChild(opt);
  });
  if (current) sel.value = current;
  const newest = ui.matches[0];
  if (newest && newest.file !== ui.file && $("#follow-latest").checked && (newest.status === "LIVE" || !ui.file)) {
    connect(newest.file);
  }
}

// --------------------------------------------------------------- results
async function loadResults() {
  const box = $("#results");
  box.replaceChildren(el("p", "muted", "불러오는 중…"));
  let data;
  try { data = await (await fetch("/api/summaries")).json(); } catch (_) { box.replaceChildren(el("p", "muted", "결과를 불러오지 못했습니다.")); return; }
  box.replaceChildren();
  if (!data.summaries.length) {
    box.appendChild(el("p", "muted", "아직 5경기 세트 결과가 없습니다. llm-arena rotation 으로 세트를 실행하세요."));
    return;
  }
  data.summaries.forEach(({ file, summary }) => {
    const sec = el("section", "set");
    sec.appendChild(el("h3", null, summary.set_id || file));
    sec.appendChild(el("div", "muted", file));
    const oc = el("div", "outcomes");
    const mo = summary.match_outcomes || {};
    [["CITIZEN_WIN", "시민 승"], ["MAFIA_WIN", "마피아 승"], ["DRAW", "무승부"], ["ABORTED", "중단"]].forEach(([k, t]) => oc.appendChild(el("span", null, `${t} ${mo[k] || 0}`)));
    sec.appendChild(oc);

    const table = el("table", "res");
    const head = el("tr");
    ["Adapter", "경기", "승", "패", "무", "중단", "마피아", "경찰", "의사", "시민", "무효 출력률", "평균 응답"].forEach((h) => head.appendChild(el("th", null, h)));
    table.appendChild(head);
    Object.entries(summary.adapters || {}).forEach(([name, a]) => {
      const tr = el("tr");
      tr.appendChild(el("td", null, name));
      tr.appendChild(el("td", null, a.matches));
      tr.appendChild(el("td", "w", a.wins));
      tr.appendChild(el("td", "l", a.losses));
      tr.appendChild(el("td", "d", a.draws));
      tr.appendChild(el("td", null, a.aborted));
      ["MAFIA", "POLICE", "DOCTOR", "CITIZEN"].forEach((r) => {
        const x = (a.by_role || {})[r];
        tr.appendChild(el("td", null, x ? `${x.WIN}-${x.LOSS}-${x.DRAW}` : "—"));
      });
      tr.appendChild(el("td", null, a.invalid_rate == null ? "—" : `${(a.invalid_rate * 100).toFixed(1)}%`));
      tr.appendChild(el("td", null, a.avg_latency_ms == null ? "—" : `${Math.round(a.avg_latency_ms)}ms`));
      table.appendChild(tr);
    });
    sec.appendChild(table);
    sec.appendChild(el("div", "muted", "역할별 칸은 승-패-무 입니다."));
    box.appendChild(sec);
  });
}

// ------------------------------------------------------------------ wiring
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
    const view = tab.dataset.view;
    $("#view-watch").classList.toggle("hidden", view !== "watch");
    $("#view-results").classList.toggle("hidden", view !== "results");
    $("#watch-controls").classList.toggle("hidden", view !== "watch");
    if (view === "results") loadResults();
  });
});

$("#match-select").addEventListener("change", (e) => {
  $("#follow-latest").checked = false;
  connect(e.target.value);
});
$("#replay").addEventListener("click", () => connect(ui.file));
$("#speed").addEventListener("change", () => store("speed", $("#speed").value));

const toggle = $("#spectator-toggle");
toggle.checked = store("spectator") === "1";
document.body.classList.toggle("spectator", toggle.checked);
toggle.addEventListener("change", () => {
  document.body.classList.toggle("spectator", toggle.checked);
  store("spectator", toggle.checked ? "1" : "0");
  renderAll();
});
const savedSpeed = store("speed");
if (savedSpeed !== null) $("#speed").value = savedSpeed;

// 주소로 재생 설정을 지정할 수 있다(시연 영상 녹화용):
//   /?file=<logs 기준 경로>&speed=<사건 간격 ms>&spectator=1
const params = new URLSearchParams(location.search);
if (params.has("speed")) {
  const v = String(Number(params.get("speed")) || 0);
  if (![...$("#speed").options].some((o) => o.value === v)) $("#speed").appendChild(el("option", null, `${v}ms`)).value = v;
  $("#speed").value = v;
}
if (params.has("spectator")) {
  toggle.checked = params.get("spectator") === "1";
  document.body.classList.toggle("spectator", toggle.checked);
}
if (params.has("file")) {
  $("#follow-latest").checked = false;
  refreshMatches().then(() => connect(params.get("file")));
} else {
  refreshMatches();
}
setInterval(refreshMatches, 3000);
