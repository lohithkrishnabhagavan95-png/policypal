// The agent's workflow as a route map. The edges are the ones in src/graph.py.
const NAMES = {
  retrieve: "Find passages",
  grade_documents: "Check relevance",
  rewrite_query: "Rewrite question",
  web_search: "Search the web",
  generate: "Write answer",
  grade_answer: "Check answer",
};

// Stop centres and edge paths, laid out once for wide screens and once for phones.
const WIDE = {
  size: [1000, 216],
  width: 160,
  stops: { retrieve: [82, 104], grade_documents: [336, 104], rewrite_query: [336, 22], web_search: [500, 172], generate: [664, 104], grade_answer: [918, 104] },
  edges: {
    "retrieve>grade_documents": "M162 104H256",
    "grade_documents>generate": "M416 104H584",
    "generate>grade_answer": "M744 104H838",
    "grade_documents>rewrite_query": "M336 84V42",
    "rewrite_query>retrieve": "M256 22H82V84",
    "grade_answer>rewrite_query": "M918 84V22H416",
    "grade_documents>web_search": "M400 124V172H420",
    "web_search>generate": "M580 172H600V124",
  },
};
const NARROW = {
  size: [340, 420],
  width: 150,
  stops: { retrieve: [77, 22], grade_documents: [77, 126], rewrite_query: [247, 74], web_search: [247, 204], generate: [77, 282], grade_answer: [77, 376] },
  edges: {
    "retrieve>grade_documents": "M30 42V106",
    "grade_documents>generate": "M30 146V262",
    "generate>grade_answer": "M30 302V356",
    "grade_documents>rewrite_query": "M152 120H222V94",
    "rewrite_query>retrieve": "M247 54V22H152",
    "grade_answer>rewrite_query": "M152 376H334V74H322",
    "grade_documents>web_search": "M152 134H247V184",
    "web_search>generate": "M247 224V282H152",
  },
};

const phone = matchMedia("(max-width: 700px)");
const svg = (tag, attrs, text) => {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text) el.textContent = text;
  return el;
};

/** Draw the map into `host`. Returns show({path, active, facts}), which can be called repeatedly. */
export function routeMap(host) {
  let state = { path: [], active: null, facts: {} };

  function draw() {
    const map = phone.matches ? NARROW : WIDE;
    const root = svg("svg", { viewBox: `0 0 ${map.size.join(" ")}`, role: "img" });
    root.append(svg("title", {}, "The agent's route: find passages, check relevance, write the answer, check the answer. It can loop back through rewriting the question, or fall back to a web search."));

    const defs = svg("defs", {});
    for (const [id, cls] of [["tip", "tip"], ["tip-used", "tip used"]]) {
      const marker = svg("marker", { id: `${host.id}-${id}`, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 11, markerHeight: 11, markerUnits: "userSpaceOnUse", orient: "auto" });
      marker.append(svg("path", { d: "M0 0L10 5L0 10Z", class: cls }));
      defs.append(marker);
    }
    root.append(defs);

    const trail = state.active ? [...state.path, state.active] : state.path;
    const used = new Set(trail.slice(1).map((node, i) => `${trail[i]}>${node}`));
    const edges = Object.entries(map.edges).sort(([a], [b]) => used.has(a) - used.has(b)); // used ones on top
    for (const [id, d] of edges) {
      root.append(svg("path", { d, class: used.has(id) ? "edge used" : "edge", "marker-end": `url(#${host.id}-${used.has(id) ? "tip-used" : "tip"})` }));
    }

    for (const [node, [x, y]] of Object.entries(map.stops)) {
      const g = svg("g", { class: `stop ${node === state.active ? "active" : state.path.includes(node) ? "done" : ""}` });
      g.append(
        svg("rect", { x: x - map.width / 2, y: y - 20, width: map.width, height: 40, rx: 6 }),
        svg("text", { x, y: y + 5, class: "name" }, NAMES[node]),
      );
      // Step aside where an edge runs straight down through the caption.
      const crossed = node === "rewrite_query" || (phone.matches && (x < 100 || node === "web_search"));
      const factX = crossed ? x + 34 : x;
      if (state.facts[node]) g.append(svg("text", { x: factX, y: y + 37, class: "fact" }, state.facts[node]));
      root.append(g);
    }
    host.replaceChildren(root);
  }

  phone.addEventListener("change", draw);
  draw();
  return (next) => { state = { path: [], active: null, facts: {}, ...next }; draw(); };
}
