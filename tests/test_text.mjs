// Text handling for the web app. Needs Node: node tests/test_text.mjs
import assert from "node:assert/strict";
import { claimsByLabel, closestSentences, paragraphs } from "../web/text.js";

const PASSAGE = `Section 2: What is covered
2.1 Buildings
We cover damage to the structure of the home. The most we pay for buildings in any one claim is
$400,000.
2.2 Contents
The most we pay for contents in any one claim is $75,000.`;

assert.deepEqual(paragraphs(PASSAGE).map((p) => p.heading), [true, true, false, true, false]);
assert.match(paragraphs(PASSAGE)[2].text, /claim is \$400,000\.$/); // the PDF's line break is undone

const answer = "Buildings are covered up to $400,000 in any one claim [source: a.pdf p.2].\n- Contents have a $75,000 limit [source: a.pdf p.2; b.pdf p.1]";
const claims = claimsByLabel(answer);
assert.deepEqual([...claims.keys()], ["a.pdf p.2", "b.pdf p.1"]);
assert.equal(claims.get("a.pdf p.2").length, 2);

const only = closestSentences(PASSAGE, ["Buildings are covered up to $400,000 in any one claim"]);
assert.deepEqual([...only], ["The most we pay for buildings in any one claim is $400,000."]);
assert.equal(closestSentences(PASSAGE, ["Bananas are yellow"]).size, 0);
assert.deepEqual(claimsByLabel("The limit is $75,000.\n\n[source: a.pdf p.2]").get("a.pdf p.2"), ["The limit is $75,000."]);
console.log("ok   text handling");
