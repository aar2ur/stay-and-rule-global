// Execute the production component with a minimal DOM adapter; no npm packages.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const source = readFileSync(new URL("../ui/app.js", import.meta.url), "utf8");
const markup = readFileSync(new URL("../ui/app.html", import.meta.url), "utf8");
const styles = readFileSync(new URL("../ui/app.css", import.meta.url), "utf8");
assert.match(styles, /sentiment-positive/);
assert.match(styles, /sentiment-neutral/);
assert.match(source, /Негативный/);
assert.match(source, /1 nights/);
assert.match(markup, /review-distribution/);
assert.match(styles, /sentiment-value/);
assert.match(styles, /data-form="price"/);
const { default: mount } = await import("data:text/javascript;base64," + Buffer.from(source).toString("base64"));
const timers = new Map();
let nextTimer = 0;
globalThis.setTimeout = (fn) => { timers.set(++nextTimer, fn); return nextTimer; };
globalThis.clearTimeout = (id) => timers.delete(id);
globalThis.FormData = class { *[Symbol.iterator]() { yield ["review", "Great hotel room"]; } };

function fixture() {
  const results = new Map();
  const forms = ["price", "review", "rag", "combined"].map((kind) => {
    const form = {
      dataset: { form: kind }, button: { disabled: false }, attrs: {},
      querySelector() { return this.button; },
      setAttribute(key, value) { this.attrs[key] = value; },
      removeAttribute(key) { delete this.attrs[key]; },
      addEventListener(name, fn, options) {
        this.submit = fn;
        options.signal.addEventListener("abort", () => { if (this.submit === fn) this.submit = undefined; });
      },
    };
    return form;
  });
  const ui = {
    querySelectorAll(selector) { return selector === "[data-form]" ? forms : []; },
    querySelector(selector) {
      if (!results.has(selector)) results.set(selector, { dataset: {} });
      return results.get(selector);
    },
  };
  // Mirror HTMLElement.dataset: it is a read-only accessor whose returned
  // DOMStringMap remains mutable. Assigning ui.dataset must throw in modules.
  const dataset = {};
  Object.defineProperty(ui, "dataset", { configurable: false, enumerable: true, get: () => dataset });
  return { parentElement: { querySelector: () => ui }, forms, results, ui };
}

for (const rejected of [() => { throw Error("sync failure"); }, async () => { throw Error("async failure"); }]) {
  const f = fixture();
  const cleanup = mount({ ...f, data: {}, setTriggerValue: rejected });
  await f.forms[1].submit({ preventDefault() {} });
  assert.equal(f.forms[1].button.disabled, false);
  assert.equal(f.forms[1].dataset.pending, undefined);
  cleanup();
}

for (const kind of ["price", "review", "rag", "combined"]) {
  const f = fixture();
  const form = f.forms.find((item) => item.dataset.form === kind);
  let request;
  let cleanup = mount({ ...f, data: {}, setTriggerValue: (_, value) => { request = value; } });
  await form.submit({ preventDefault() {} });
  assert.equal(form.button.disabled, true);
  assert.equal(form.dataset.pending, request.id);
  cleanup();
  cleanup = mount({ ...f, data: { [kind]: { request_id: "stale", error: "stale" } }, setTriggerValue() {} });
  assert.equal(form.button.disabled, true);
  cleanup();
  cleanup = mount({ ...f, data: { [kind]: { request_id: request.id, error: "Model unavailable", error_type: "model" } }, setTriggerValue() {} });
  assert.equal(form.button.disabled, false);
  assert.equal(form.attrs["aria-busy"], undefined);
  cleanup();
  cleanup = mount({ ...f, data: {}, setTriggerValue: (_, value) => { request = value; } });
  await form.submit({ preventDefault() {} });
  for (const fn of [...timers.values()]) fn();
  assert.equal(form.button.disabled, false);
  await form.submit({ preventDefault() {} });
  assert.equal(form.button.disabled, true);
  cleanup();
}

{
  const originalFormData = globalThis.FormData;
  const fields = { destination: "PRT", citizenship: "USA", passport_type: "ordinary",
    purpose: "tourism", language: "en", question: "What is the short-stay passport validity rule?",
    start_date: "2026-12-12", end_date: "2026-12-13" };
  globalThis.FormData = class { *[Symbol.iterator]() { yield* Object.entries(fields); } };
  const f = fixture();
  const form = f.forms.find((item) => item.dataset.form === "rag");
  const requests = [];
  const render = (data = {}) => mount({ ...f, data, setTriggerValue: (_, value) => requests.push(value) });
  const submit = () => form.submit({ preventDefault() {} });
  let cleanup = render();
  await submit();
  await submit();
  assert.equal(requests.length, 1);
  cleanup();
  cleanup = render({ rag: { request_id: requests[0].id, status: "insufficient_evidence",
    reason: "controlled_input_required" } });
  assert.equal(form.button.disabled, false);
  fields.start_date = fields.end_date = "";
  await submit();
  assert.equal(requests.length, 2);
  assert.notEqual(requests[0].id, requests[1].id);
  assert.equal(requests[0].fields.start_date, "2026-12-12");
  assert.equal(requests[1].fields.start_date, "");
  assert.equal(requests[1].fields.end_date, "");
  cleanup();
  globalThis.FormData = originalFormData;
}

// Exercise the production review controller across component remounts.
{
  const f = fixture();
  const review = f.forms.find((item) => item.dataset.form === "review");
  function control() {
    return { disabled: false, value: "", focus() {},
      addEventListener(name, handler, { signal }) {
        this[name] = handler;
        signal.addEventListener("abort", () => { delete this[name]; });
      }
    };
  }
  const input = control(), back = control(), next = control(), reset = control();
  review.elements = { review: input };
  review.querySelector = (selector) => ({
    "[data-review-back]": back, "[data-review-next]": next, "[data-review-reset]": reset,
    "button[type=submit]": review.button
  })[selector];
  globalThis.document = { createElement: () => ({}) };
  const result = (name) => f.ui.querySelector(`[data-result="${name}"]`);
  for (const name of ["review-legend", "review-items"]) {
    Object.assign(result(name), { children: [], replaceChildren() { this.children = []; },
      append(child) { this.children.push(child); } });
  }
  for (const label of ["positive", "neutral", "negative"]) result("review-" + label).style = {};
  const requests = [];
  const mountReview = (data = {}) => mount({ ...f, data, setTriggerValue: (_, payload) => requests.push(payload) });
  const submit = () => review.submit({ preventDefault() {} });
  const edit = (value) => { input.value = value; input.input(); };
  let cleanup = mountReview();
  assert.equal(result("review-progress").textContent, "Review 1 of 10");
  assert.equal(back.disabled, true);
  next.click();
  await submit();
  assert.equal(requests.length, 0);
  edit("one");
  next.click();
  edit("two");
  next.click();
  edit("three");
  back.click();
  assert.equal(input.value, "two");
  edit("");
  await submit();
  assert.equal(requests.length, 0);
  edit("two revised");
  cleanup();
  cleanup = mountReview();
  assert.equal(input.value, "two revised");
  next.click();
  assert.equal(input.value, "three");
  await submit();
  await submit();
  assert.equal(requests.length, 1);
  assert.deepEqual(requests[0].fields.reviews, ["one", "two revised", "three"]);
  const completed = { review: { request_id: requests[0].id, total: 3, accepted: 1, rejected: 2,
    score: 100, counts: { positive: 1, neutral: 0, negative: 0 },
    percentages: { positive: 100, neutral: 0, negative: 0 },
    reviews: [{ status: "ok", label: "positive", confidence: 0.95 },
      { status: "uncertain", confidence: 0.4 }, { status: "unsupported_language", confidence: null }] } };
  cleanup();
  f.ui.dataset.language = "ru";
  cleanup = mountReview(completed);
  assert.equal(result("review-progress").textContent, "Отзыв 3 из 10");
  assert.match(result("review-score").textContent, /Общая оценка тональности: 100/);
  assert.match(result("review-items").children[1].textContent, /ниже порога/);
  assert.match(result("review-items").children[2].textContent, /Язык не поддерживается/);
  await submit();
  assert.equal(requests.length, 1);
  reset.click();
  assert.equal(input.value, "");
  assert.equal(result("review-progress").textContent, "Отзыв 1 из 10");
  cleanup();
  cleanup = mountReview(completed);
  assert.equal(result("review-card").hidden, true);
  for (let number = 1; number <= 10; number++) {
    edit("review " + number);
    if (number < 10) next.click();
  }
  assert.equal(next.disabled, true);
  next.click();
  assert.equal(result("review-progress").textContent, "Отзыв 10 из 10");
  await submit();
  assert.equal(requests[1].fields.reviews.length, 10);
  cleanup();
}
assert.equal(timers.size, 0);
{
  const f = fixture();
  const combined = f.forms.find((item) => item.dataset.form === "combined");
  const originalFormData = globalThis.FormData;
  globalThis.FormData = class {
    *[Symbol.iterator]() {
      yield ["start_date", "2031-01-01"];
      yield ["end_date", ""];
      yield ["duration_days", "4"];
    }
  };
  combined.elements = {
    check_in_date: { value: "2030-06-10" }, check_out_date: { value: "2030-06-15" },
    lead_time_override: { value: "" },
  };
  let request;
  let cleanup = mount({ ...f, data: {}, setTriggerValue: (_, payload) => { request = payload; } });
  await combined.submit({ preventDefault() {} });
  assert.equal(request.fields.check_in_date, "2030-06-10");
  assert.equal(request.fields.check_out_date, "2030-06-15");
  assert.equal(request.fields.start_date, "2031-01-01");
  assert.equal(request.fields.end_date, "");
  assert.equal(request.fields.duration_days, "4");
  cleanup();
  const guidance = {
    status: "answered", answer: "Under the last-verified rule: Visa required.",
    guidance_mode: "last_known", visa_outcome: "visa_required",
    travel_start_date: "2030-06-10", travel_end_date: "2030-06-15",
    evidence_review_dates: ["2026-12-02"], temporal_warning: "Consult official authorities.",
  };
  cleanup = mount({ ...f, data: { rag: guidance,
    combined: { request_id: request.id, price: { error: "Lead time outside range" }, rag: guidance } },
    setTriggerValue: (_, payload) => { request = payload; } });
  const result = (name) => f.results.get(`[data-result="${name}"]`);
  assert.equal(result("rag-temporal").hidden, false);
  assert.equal(result("rag-temporal").textContent, result("combined-temporal").textContent);
  assert.equal(result("rag-metadata").textContent, result("combined-metadata").textContent);
  assert.match(result("rag-metadata").textContent, /2030-06-10.*2026-12-02/);
  combined.elements.check_out_date.value = "2030-06-09";
  request = undefined;
  await combined.submit({ preventDefault() {} });
  assert.equal(request, undefined);
  cleanup();
  globalThis.FormData = originalFormData;
}
console.log("UI lifecycle: sync/async errors, IDs, stale replies, model errors, timeout and retry passed");
