// Turning model output and PDF text into DOM. Everything goes in as text nodes, never as HTML.
const STOPWORDS = new Set("a an and any are as at be been by can do does for from if in is it its may more must no not of on or our than that the their then there this to up was we what when which who will with you your".split(" "));
const CITATION = /[[【]\s*source:\s*([^\]】]+)[\]】]/gi;

export const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

const words = (text) => new Set((text.toLowerCase().match(/[a-z]{2,}|\d[\d,.]*\d|\d/g) ?? []).filter((w) => !STOPWORDS.has(w)));

/** Split a PDF passage into headings and paragraphs, undoing the PDF's own line breaks. */
export function paragraphs(text) {
  const out = [];
  for (const line of text.split("\n").map((l) => l.trim()).filter(Boolean)) {
    const heading = line.length < 70 && !/[.;,]$/.test(line) && /^(\d+(\.\d+)*\.?\s+[A-Z]|(section|part|article|clause)\s+\w+)/i.test(line);
    const last = out.at(-1);
    if (heading || !last || last.heading) out.push({ heading, text: line });
    else last.text += ` ${line}`;
  }
  return out;
}

export const sentences = (text) => text.split(/(?<=[.!?])\s+(?=["“A-Z])/);

/** The passage sentences that best match what the answer says, as a Set. A guide for the eye, not proof. */
export function closestSentences(passage, claims) {
  const picked = new Set();
  const all = paragraphs(passage).filter((p) => !p.heading).flatMap((p) => sentences(p.text));
  for (const claim of claims.flatMap(sentences)) {
    const wanted = words(claim);
    let best = null, top = 0.3;
    for (const sentence of all) {
      const has = words(sentence);
      const shared = [...has].filter((w) => wanted.has(w)).length;
      const score = shared / Math.max(1, Math.min(has.size, wanted.size));
      if (shared >= 2 && score > top) [best, top] = [sentence, score];
    }
    if (best) picked.add(best);
  }
  return picked;
}

// Models often put a citation on its own line. Join it to the sentence it belongs to.
const attach = (answer) => answer.replace(/\s*\n\s*(?=[[【]\s*source:)/gi, " ");

const labelsIn = (body) => body.split(/[;,]\s*(?:source:\s*)?/i).map((s) => s.trim()).filter(Boolean);

/** For each cited label, the pieces of the answer that lean on it. */
export function claimsByLabel(answer) {
  const claims = new Map();
  for (const block of attach(answer).split("\n")) {
    let from = 0;
    let claim = "";
    for (const match of block.matchAll(CITATION)) {
      claim = block.slice(from, match.index).replace(/[*_#]/g, "").trim() || claim; // adjacent citations share a claim
      from = match.index + match[0].length;
      for (const label of labelsIn(match[1])) claims.set(label, [...(claims.get(label) ?? []), claim]);
    }
  }
  return claims;
}

function inline(text, onCite) {
  const nodes = [];
  let from = 0;
  const plain = (s) => {
    s.split(/\*\*(.+?)\*\*/g).forEach((part, i) => part && nodes.push(i % 2 ? el("strong", {}, part) : part));
  };
  for (const match of text.matchAll(CITATION)) {
    plain(text.slice(from, match.index));
    for (const label of labelsIn(match[1])) nodes.push(onCite(label), " ");
    from = match.index + match[0].length;
    if (/^[.,;:]/.test(text.slice(from))) nodes.pop(); // no gap before punctuation
  }
  plain(text.slice(from));
  return nodes;
}

/** The small slice of Markdown that models use in answers: paragraphs, lists, headings, bold. */
export function renderAnswer(text, onCite) {
  const out = [];
  let list = null;
  for (const raw of attach(text).split("\n")) {
    const line = raw.trim();
    const item = line.match(/^(?:[-*•]|(\d+)[.)])\s+(.*)/);
    if (item) {
      const tag = item[1] ? "OL" : "UL";
      if (list?.tagName !== tag) out.push((list = el(tag)));
      if (item[1] && !list.children.length) list.start = Number(item[1]);
      list.append(el("li", {}, ...inline(item[2], onCite)));
    } else if (line) {
      list = null;
      const heading = line.match(/^#{1,6}\s+(.*)/);
      out.push(heading ? el("p", {}, el("strong", {}, heading[1].replaceAll("**", ""))) : el("p", {}, ...inline(line, onCite)));
    }
  }
  return out;
}
