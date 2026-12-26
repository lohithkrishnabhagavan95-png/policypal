import { routeMap } from "./route.js";
import { claimsByLabel, closestSentences, el, paragraphs, renderAnswer, sentences } from "./text.js";

const $ = (id) => document.getElementById(id);
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const seconds = (ms) => `${(ms / 1000).toFixed(1)} s`;

async function api(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("PolicyPal's server is not responding. Check it is still running, then try again.");
  }
  if (response.ok) return response;
  const { detail } = await response.json().catch(() => ({}));
  throw new Error(typeof detail === "string" ? detail : "That request was not accepted. Check it and try again.");
}
const getJSON = (url, options) => api(url, options).then((r) => r.json());

// ---- Screens ----------------------------------------------------------------
const screens = {
  ask: { title: "PolicyPal", load: loadExamples },
  documents: { title: "Documents, PolicyPal", load: loadDocuments },
  reports: { title: "Reports, PolicyPal", load: loadReports },
};

function route() {
  if (location.hash === "#main") return; // the skip link
  const name = location.hash.slice(1) in screens ? location.hash.slice(1) : "ask";
  for (const key in screens) $(`screen-${key}`).hidden = key !== name;
  for (const link of document.querySelectorAll(".top nav a")) {
    if (link.hash === `#${name}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  document.title = screens[name].title;
  screens[name].load();
}

async function loadStatus() {
  try {
    const s = await getJSON("/api/status");
    $("model").textContent = s.model ? `Using ${s.model}` : "";
    $("problem").textContent = s.problem ?? "";
    $("problem").hidden = !s.problem;
  } catch (error) {
    $("problem").textContent = error.message;
    $("problem").hidden = false;
  }
}

// ---- Ask --------------------------------------------------------------------
const DOING = {
  retrieve: "Finding passages that may answer this",
  grade_documents: "Checking which passages are relevant",
  rewrite_query: "Rewording the question for another search",
  web_search: "Nothing relevant in your documents, trying the web",
  generate: "Writing an answer from the relevant passages",
  grade_answer: "Checking the answer against the passages",
};
const SAMPLE_QUESTIONS = [
  "Is flood damage covered?",
  "Someone walked in through an unlocked door and stole my laptop. Is that covered?",
  "What deductible applies to a burst pipe that leaks water?",
];
const showRoute = routeMap($("route"));
let running = null; // AbortController while a question is in flight

async function loadExamples() {
  const docs = await getJSON("/api/documents").catch(() => null);
  if (!docs) return;
  if (!docs.some((d) => d.passages)) {
    $("examples").replaceChildren(el("li", {}, "No documents yet. ", el("a", { href: "#documents" }, "Add a PDF"), " to start asking."));
    return;
  }
  const questions = docs.some((d) => d.name === "sample_policy.pdf") ? SAMPLE_QUESTIONS : [];
  $("examples").replaceChildren(...questions.map((q) =>
    el("li", {}, el("button", { type: "button", onclick: () => { if (!running) { $("question").value = q; ask(q); } } }, q))));
}

async function* events(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) yield JSON.parse(line);
  }
}

async function ask(question) {
  running = new AbortController();
  $("ask-button").textContent = "Stop";
  $("ask-error").hidden = true;
  $("result").hidden = true;

  const started = performance.now();
  const path = [];
  const facts = {};
  let found = 0;
  let status = "Starting";
  const tick = () => { $("route-status").textContent = `${status}, ${Math.round((performance.now() - started) / 1000)} s`; };
  const timer = setInterval(() => { if (!document.hidden) tick(); }, 1000);
  $("route-status").setAttribute("aria-live", "off"); // the ticking clock would be read out every second
  showRoute({});
  tick();

  try {
    const response = await api("/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
      signal: running.signal,
    });
    let result = null;
    for await (const event of events(response)) {
      if (event.type === "error") throw new Error(event.message);
      if (event.type === "result") result = event.result;
      if (event.type === "start") {
        status = DOING[event.node];
        showRoute({ path, active: event.node, facts });
      }
      if (event.type === "finish") {
        path.push(event.node);
        if (event.node === "retrieve") facts.retrieve = `${(found = event.passages)} found`;
        if (event.node === "grade_documents") facts.grade_documents = `Kept ${event.passages} of ${found}`;
        if (event.node === "grade_answer") facts.grade_answer = event.grounded ? "Passed" : "Not supported";
        if (event.node === "web_search") facts.web_search = event.passages ? `${event.passages} found` : "No results";
        if (event.node === "rewrite_query") facts.rewrite_query = `Try ${path.filter((n) => n === "rewrite_query").length + 1}`;
        showRoute({ path, facts });
      }
      tick();
    }
    if (!result) throw new Error("The connection closed before the answer was ready. Ask again.");
    showResult(question, result);
    status = `Took ${plural(path.length, "step")} and ${seconds(performance.now() - started)}`
      + (result.retries ? `, after rewording the question ${result.retries === 1 ? "once" : "twice"}` : "");
  } catch (error) {
    status = error.name === "AbortError" ? "Stopped" : "This question was not answered";
    if (error.name !== "AbortError") {
      $("ask-error").textContent = error.message;
      $("ask-error").hidden = false;
    }
    showRoute({ path, facts });
  } finally {
    clearInterval(timer);
    $("route-status").removeAttribute("aria-live");
    $("route-status").textContent = `${status}.`;
    $("ask-button").textContent = "Ask";
    running = null;
  }
}

function showResult(question, result) {
  const claims = claimsByLabel(result.answer);
  const clauses = new Map(); // label -> its cards

  const cite = (label) => {
    const passage = result.passages.find((p) => p.label === label);
    if (!passage) return `(${label})`;
    const name = passage.page ? `Page ${passage.page}` : URL.canParse(label) ? new URL(label).hostname : label;
    const button = el("button", { type: "button", className: "cite", title: `Show ${label}`, onclick: () => pick(label, button) }, name);
    button.setAttribute("aria-pressed", "false");
    return button;
  };
  const pick = (label, button) => {
    document.querySelectorAll(".cite").forEach((c) => c.setAttribute("aria-pressed", String(c === button)));
    document.querySelectorAll(".clause").forEach((c) => c.classList.toggle("picked", clauses.get(label)?.includes(c)));
    clauses.get(label)?.[0].scrollIntoView({ block: "nearest", behavior: "smooth" });
  };

  $("asked").textContent = question;
  $("answer").replaceChildren(...renderAnswer(result.answer, cite));

  const [verdict, doubt] = !result.passages.length ? ["No passage in your documents answers this.", true]
    : !result.checked ? ["The support check did not run for this answer. Read the evidence before relying on it.", true]
    : !result.grounded ? ["Not fully supported by the evidence, even after retrying. Read the clauses before relying on it.", true]
    : result.web_used ? ["Checked against the evidence. It comes from the web, not from your documents.", true]
    : ["Checked against the evidence shown here.", false];
  $("verdict").textContent = verdict;
  $("verdict").classList.toggle("doubt", doubt);

  const cards = result.passages.map((passage) => {
    const marks = closestSentences(passage.text, claims.get(passage.label) ?? []);
    const card = clauseCard(passage, marks);
    clauses.set(passage.label, [...(clauses.get(passage.label) ?? []), card]);
    return { card, cited: claims.has(passage.label), marked: marks.size > 0 };
  });
  // A page can hold several passages. If some match the answer, the rest of that page is background.
  const cited = cards.filter((c) => c.cited && (c.marked || !cards.some((o) => o.marked)));
  const others = cards.filter((c) => !cited.includes(c));
  const extra = el("details", { className: "others" }, el("summary", {}, `${plural(others.length, "other passage")} it read`), ...others.map((c) => c.card));
  if (!cited.length) extra.open = true;
  $("evidence").replaceChildren(
    ...(cards.length ? [el("h2", {}, "Evidence")] : []),
    ...cited.map((c) => c.card),
    ...(others.length ? [extra] : []),
  );
  $("evidence").hidden = !cards.length;
  $("copy").hidden = !cards.length;
  $("copy").textContent = "Copy answer";
  $("copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText(result.answer);
      $("copy").textContent = "Copied";
    } catch {
      $("copy").textContent = "Copying is blocked by your browser";
    }
  };
  $("result").hidden = false;
  $("asked").focus({ preventScroll: true });
  if ($("asked").getBoundingClientRect().top > innerHeight * 0.7) $("result").scrollIntoView({ behavior: "smooth" });
}

function clauseCard(passage, marks) {
  const paras = paragraphs(passage.text);
  const render = (list) => el("div", { className: "text" }, ...list.map((p) => p.heading
    ? el("p", { className: "heading" }, p.text)
    : el("p", {}, ...sentences(p.text).flatMap((s, i) => [i ? " " : "", marks.has(s) ? el("mark", {}, s) : s]))));

  const isWeb = !passage.page && URL.canParse(passage.label);
  const href = isWeb ? passage.label : `/api/documents/${encodeURIComponent(passage.source)}#page=${passage.page}`;
  const link = /^(https?:|\/)/.test(href) ? el("a", { href, target: "_blank", rel: "noopener noreferrer" }, isWeb ? "Open web page" : `Open page ${passage.page}`) : "";
  const card = el("article", { className: "clause" }, el("header", {}, el("span", {}, isWeb ? new URL(href).hostname : passage.source), link));

  // Lead with the paragraphs that hold a mark, each under its own heading; the rest is a click away.
  const lead = paras.flatMap((p, i) => !p.heading && sentences(p.text).some((s) => marks.has(s))
    ? [...(paras[i - 1]?.heading ? [paras[i - 1]] : []), p] : []);
  if (lead.length && lead.length < paras.length) {
    card.append(render(lead), el("details", {}, el("summary", {}, "Whole passage"), render(paras)));
  } else {
    card.append(render(paras));
  }
  return card;
}

$("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (running) return running.abort();
  const question = $("question").value.trim();
  if (question) ask(question);
  else $("question").focus();
});
$("question").addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  if (!running) $("ask-form").requestSubmit();
});

// ---- Documents --------------------------------------------------------------
function say(message, bad = false) {
  $("doc-status").textContent = message;
  $("doc-status").classList.toggle("bad", bad);
}

/** Run one change to the library, with the controls locked while it is being indexed. */
async function change(message, work) {
  say(message);
  $("drop").classList.add("busy");
  $("file").disabled = true;
  document.querySelectorAll(".library button").forEach((b) => (b.disabled = true));
  try {
    say(await work());
  } catch (error) {
    say(error.message, true);
  } finally {
    $("drop").classList.remove("busy");
    $("file").disabled = false;
    await loadDocuments();
  }
}

async function loadDocuments() {
  let docs;
  try {
    docs = await getJSON("/api/documents");
  } catch (error) {
    return say(error.message, true);
  }
  $("library").replaceChildren(...docs.map((doc) => {
    const facts = doc.passages
      ? `${doc.pages ? `${plural(doc.pages, "page")}, ` : ""}${plural(doc.passages, "searchable passage")}`
      : "Not searchable yet";
    const actions = [el("button", { type: "button", onclick: () => remove(doc.name) }, "Remove")];
    actions[0].setAttribute("aria-label", `Remove ${doc.name}`);
    if (!doc.passages) actions.unshift(el("button", { type: "button", onclick: () => change("Reading your documents", async () => {
      await api("/api/index", { method: "POST" });
      return "Your documents are ready to search.";
    }) }, "Make searchable"));
    return el("li", {},
      el("a", { href: `/api/documents/${encodeURIComponent(doc.name)}`, target: "_blank", rel: "noopener" }, doc.name),
      el("span", { className: "facts" }, facts), ...actions);
  }));
  if (!docs.length && !$("doc-status").textContent) say("No documents yet. Add a PDF to start asking questions.");
}

async function upload(files) {
  if (!files.length || $("file").disabled) return;
  await change(`Reading ${files.length === 1 ? files[0].name : plural(files.length, "file")}`, async () => {
    const problems = [];
    for (const file of files) {
      say(`Reading ${file.name}`);
      try {
        await api(`/api/documents/${encodeURIComponent(file.name)}`, { method: "PUT", body: file });
      } catch (error) {
        problems.push(`${file.name}: ${error.message}`);
      }
    }
    if (problems.length) throw new Error(problems.join(" "));
    return files.length === 1 ? `${files[0].name} is ready to search.` : `${plural(files.length, "file")} are ready to search.`;
  });
}

function remove(name) {
  const dialog = $("confirm");
  $("confirm-title").textContent = `Remove ${name}?`;
  dialog.returnValue = "cancel";
  dialog.onclose = () => {
    if (dialog.returnValue !== "remove") return;
    change(`Removing ${name}`, async () => {
      await api(`/api/documents/${encodeURIComponent(name)}`, { method: "DELETE" });
      return `${name} was removed.`;
    });
  };
  dialog.showModal();
}

$("file").addEventListener("change", async () => {
  await upload([...$("file").files]);
  $("file").value = ""; // so the same file can be chosen again
});
for (const type of ["dragover", "dragleave", "drop"]) {
  $("drop").addEventListener(type, (event) => {
    event.preventDefault();
    $("drop").classList.toggle("over", type === "dragover");
    if (type === "drop") upload([...event.dataTransfer.files]);
  });
}

// ---- Reports ----------------------------------------------------------------
const outcome = (q) => (q.error ? "Failed" : !q.grounded ? "Not supported" : q.n_sources ? "Answered" : "Nothing found");
const COLUMNS = [
  ["Asked", (q) => q.ts],
  ["Question", (q) => q.question.toLowerCase()],
  ["Time", (q) => q.latency_ms ?? 0],
  ["Retries", (q) => q.retries],
  ["Web", (q) => Number(q.web_used)],
  ["Outcome", outcome],
];
const showReportRoute = routeMap($("report-route"));
let queries = [];
let sort = { column: 0, down: true };

async function loadReports() {
  let report;
  try {
    report = await getJSON("/api/reports");
  } catch (error) {
    $("report-lede").textContent = error.message;
    return;
  }
  const { summary: s, nodes } = report;
  queries = report.queries;
  $("report-body").hidden = !s.count;
  $("report-lede").textContent = s.count
    ? "How PolicyPal has been performing, from the log on this computer."
    : "Nothing to report yet. Ask a question and it will show up here.";
  if (!s.count) return;

  showReportRoute({ path: [], facts: Object.fromEntries(Object.entries(nodes).map(([node, n]) => [node, n === 1 ? "Once" : `${n} times`])) });
  const share = (n) => `${Math.round((100 * n) / s.count)}%`;
  $("figures").replaceChildren(...[
    ["Questions", s.count],
    ["Typical time", seconds(s.median_ms)],
    ["Slowest 5% take over", seconds(s.p95_ms)],
    ["Needed rewording", share(s.rewrites)],
    ["Used the web", share(s.web)],
    ["Not supported", share(s.ungrounded)],
    ["Failed", s.errors],
  ].map(([name, value]) => el("div", {}, el("dt", {}, name), el("dd", {}, String(value)))));
  drawTable();
}

function drawTable() {
  $("table-heads").replaceChildren(...COLUMNS.map(([name], i) => {
    const th = el("th", { scope: "col" }, el("button", { type: "button", onclick: () => {
      sort = { column: i, down: sort.column === i ? !sort.down : i === 0 || i === 2 || i === 3 };
      drawTable();
      $("table-heads").children[i].firstChild.focus();
    } }, name));
    if (sort.column === i) th.setAttribute("aria-sort", sort.down ? "descending" : "ascending");
    return th;
  }));
  const key = COLUMNS[sort.column][1];
  const rows = [...queries].sort((a, b) => (key(a) < key(b) ? -1 : key(a) > key(b) ? 1 : 0) * (sort.down ? -1 : 1));
  $("table-rows").replaceChildren(...rows.map((q) => {
    const result = outcome(q);
    const bad = q.error || !q.grounded;
    return el("tr", {},
      el("td", {}, new Date(q.ts).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })),
      el("td", { className: "q" }, q.question),
      el("td", {}, seconds(q.latency_ms ?? 0)),
      el("td", {}, String(q.retries)),
      el("td", {}, q.web_used ? "Yes" : "No"),
      el("td", {}, bad ? el("span", { className: "flag", title: q.error ?? "" }, result) : result));
  }));
}

addEventListener("hashchange", route);
loadStatus();
route();
