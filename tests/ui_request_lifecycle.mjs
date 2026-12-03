// Execute the production component with a minimal DOM adapter; no npm packages.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const source = readFileSync(new URL("../ui/app.js", import.meta.url), "utf8");
const markup = readFileSync(new URL("../ui/app.html", import.meta.url), "utf8");
const styles = readFileSync(new URL("../ui/app.css", import.meta.url), "utf8");
assert.match(source, /sentiment_positive/);
assert.match(source, /sentiment-neutral/);
assert.match(source, /Негативный/);
assert.match(source, /1 nights/);
assert.match(markup, /sentiment-confidence/);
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
  return { parentElement: { querySelector: () => ui }, forms, results };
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
assert.equal(timers.size, 0);
console.log("UI lifecycle: sync/async errors, IDs, stale replies, model errors, timeout and retry passed");
