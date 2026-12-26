// A stand-in for the studio page that runs a studio script unchanged: the elements it touches, `window.pctool`, and the
// studio's own order of events for several photos and for project files (studio/app.js: runMulti, addMultiView, loadProject).
// tests/test_upstream_names.py checks that the pinned studio really has these names.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const SCRIPT = path.join(__dirname, "../../src/viewnext_rerun/runtime/static/geometry.js");
const at = (x) => ({ elements: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1] });
const vector = (...xyz) => ({ toArray: () => [...xyz] });
const key = (x) => ({ position: vector(x, 0, 0), quaternion: vector(0, 0, 0, 1), fov: 50 });
const dataURL = (name) => `data:image/jpeg;base64,${Buffer.from(name).toString("base64")}`;
const view = (name, header, x = 0) => ({ name, header, dataURL: dataURL(name), c2w: at(x), scale: 1, visible: true,
  index: new Uint32Array(1), points: new Float32Array(3), colors: new Uint8Array(3) });
const settle = () => new Promise((resolve) => setTimeout(resolve, 15));

/** `answer(form)` plays the server for lift_multi: {ok: false} or {ok: true}. */
async function openStudio({ views = [], keys = [], answer = async () => ({ ok: true }), health, script = fs.readFileSync(SCRIPT, "utf8"), storage = {} } = {}) {
  const listeners = {}, observers = [], ids = {}, requests = [], errors = [];
  function element() {
    const own = { listeners: {}, children: [], className: "" };
    const e = { dataset: {}, hidden: false, disabled: false, textContent: "", value: "", checked: false, attributes: {},
      setAttribute(name, value) { e.attributes[name] = value; },
      addEventListener(type, listener) { own.listeners[type] = listener; },
      click() { return e.disabled ? undefined : own.listeners.click?.(); },
      append(child) { own.children.push(child); }, insertBefore(child) { own.children.push(child); }, insertAdjacentHTML() {},
      closest: () => (own.parent ??= element()), querySelector: (selector) => ((own.found ??= {})[selector] ??= element()),
      querySelectorAll: () => e.querySelector(".seg").children, get children() { return own.children; }, get parentElement() { return (own.parent ??= element()); },
      get className() { return own.className; },
      set className(value) { own.className = value; notify(e); } };
    return e;
  }
  const notify = (target) => observers.filter((o) => o.target === target).forEach((o) => queueMicrotask(o.callback));
  const $ = (id) => (ids[id] ??= element());
  const activity = $("activity");
  let retry = null;

  async function runMulti(files) {   // runMulti + addMultiView: the scene is cleared only after a good answer
    activity.className = "running"; $("btnMulti").disabled = true;
    const form = new FormData();
    for (const file of files) form.append("images", file);
    const response = await sandbox.window.fetch("api/lift_multi", { method: "POST", body: form });
    if (!response.ok) { retry = () => runMulti(files); $("btnMulti").disabled = false; activity.className = "err"; return; }
    const { model } = JSON.parse(new TextDecoder().decode(await response.arrayBuffer()));
    pctool.views.length = 0; pctool.keys.length = 0;
    for (const [i, file] of files.entries()) {
      await null;
      pctool.views.push({ ...view(file.name, { [model]: {} }, i), dataURL: studio.changeDataURL ? "data:changed" : dataURL(file.name) });
    }
    $("btnMulti").disabled = false; activity.className = "done"; notify($("views"));
  }
  async function loadProject(file) {
    if (studio.projectFails) return void (activity.className = "err");
    const project = JSON.parse(await file.text());
    pctool.views.length = 0; pctool.keys.length = 0;
    pctool.views.push(...project.views.map((v) => ({ ...v, c2w: { elements: v.c2w } })));
    pctool.keys.push(...project.keys.map((k) => ({ position: vector(...k.position), quaternion: vector(...k.quaternion), fov: k.fov })));
    notify($("views"));
  }
  const pctool = { views: [...views], keys: [...keys], camera: { position: vector(0, 0, 0), fov: 50 }, controls: { target: vector(0, 0, 1) }, selectKey() {},
    handleFiles: (files) => (files[0].name.endsWith(".json") ? loadProject(files[0]) : runMulti(files)) };
  const models = [{ id: "loopmap", label: "LoopMap", error: null }, { id: "mapanything", label: "MapAnything", error: null }];
  async function serve(resource, init) {
    if (String(resource).startsWith("data:")) return fetch(resource);
    if (String(resource).endsWith("api/health")) return Response.json(health ?? { geometry: { default: "loopmap", models } });
    if (String(resource).endsWith("templates.json")) return Response.json({ cache: init?.cache ?? "default" });
    requests.push({ path: String(resource), geometry: init.body.get("geometry") });
    const { ok } = await answer(init.body);
    return Response.json({ model: init.body.get("geometry") ?? "server default" }, { status: ok ? 200 : 500 });
  }
  const sandbox = { document: { getElementById: $, createElement: element, head: element() }, location: { pathname: "/studio/" },
    localStorage: { getItem: (k) => storage[k] ?? null, setItem: (k, v) => { storage[k] = v; } },
    MutationObserver: class { constructor(callback) { this.callback = callback; } observe(target) { observers.push({ target, callback: this.callback }); } },
    FormData, File, Blob, Response, btoa, console: { error: (...words) => errors.push(words.join(" ")) }, fetch: serve, pctool,
    addEventListener: (type, listener) => { listeners[type] = listener; } };
  sandbox.window = sandbox;
  const studio = { pctool, requests, errors, $, addView: (v) => pctool.views.push(v),
    control: () => $("dropZone").children[0],
    choose: async (model) => { studio.control().querySelector(".seg").children.find((b) => b.dataset.model === model).click(); await settle(); },
    recomputeButton: () => studio.control().querySelector(".vx-geo-again"),
    recompute: async () => { studio.recomputeButton().click(); await settle(); },
    hint: () => studio.control().querySelector(".hint").textContent,
    retry: async () => { retry(); await settle(); }, openPhotos: async (names) => { runMulti(names.map((n) => new File([n], n, { type: "image/jpeg" }))); await settle(); },
    fetch: (...request) => sandbox.window.fetch(...request) };
  vm.runInNewContext(script, sandbox);
  await listeners.DOMContentLoaded();
  await settle();
  return studio;
}

module.exports = { openStudio, view, key, settle, SCRIPT };
