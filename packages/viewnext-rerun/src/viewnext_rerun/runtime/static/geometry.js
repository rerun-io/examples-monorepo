// viewnext-local: the choice of geometry model for several photos in the studio.
// The control sits where photos are added: in step 1 and in the empty scene's drop zone. It adds a `geometry` field to
// the studio's own several-photos request, and shows which model made the scene that is open.
// The models, their names and what is wrong with them come from the server (`api/health`); no model is named here.
// Provenance is the lift header each view keeps: one record, under the model's id. The studio saves headers in the
// project file, so a project opens with the model it was made with, and opening one never computes anything.
// The control only sets the choice. Its Recompute button sends the open photos again; the camera path and added views stay.
// `window.fetch` below is the one place that sees each request and its answer, so it owns the state of a recompute.
// Tests: tests/js/geometry.test.cjs (the pure helpers) and tests/js/geometry_page.test.cjs (the script in a page).
(() => {
  const STORE = "viewnext-geometry";

  /** The model that placed this view among several photos, or null (a single photo, or a view added by hand). */
  function madeBy(view) {
    const isRecord = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
    return Object.keys(view.header).find((id) => isRecord(view.header[id])) ?? null;
  }

  /** What is open: {kind: "empty" | "single" | "multi", model}. */
  function sceneOf(views) {
    if (!views.length) return { kind: "empty", model: null };
    const first = views.find(madeBy), model = first ? madeBy(first) : null;
    const note = first?.header[model].note;   // what the model could not do for these photos
    return { kind: model ? "multi" : "single", model, ...(note && { note }) };
  }

  /** The display name of a model; its id when this server does not know it (an older or newer project). */
  function labelOf(id, health) {
    return health.models.find((model) => model.id === id)?.label ?? id;
  }

  /** The line under the control. */
  function describe(scene, chosen, health) {
    if (scene.kind === "empty") return "For 2–8 photos of one place. One photo uses MoGe-2 alone, so this choice changes nothing there.";
    if (scene.kind === "single") return "This scene starts from one photo: MoGe-2 made its points, and this choice changes nothing. It applies to 2–8 photos opened together.";
    const made = `${labelOf(scene.model, health)} made this scene's geometry.${scene.note ? ` ${scene.note}` : ""}`, next = labelOf(chosen, health);
    return scene.model === chosen ? made : `${made} Press Recompute to solve its photos again with ${next}. New photos will use ${next}.`;
  }

  /** The model to use at start: the remembered one if this server has it, else the server's default. */
  function startChoice(remembered, health) {
    const usable = (id) => health.models.some((model) => model.id === id && !model.error);
    return usable(remembered) ? remembered : health.default;
  }

  /** The model for "Make all views agree": the one that made the scene, so an older project keeps its model. */
  function solverOf(scene, chosen) {
    return scene.model ?? chosen;
  }

  /** The model a request must name, or null when the request has no geometry choice. */
  function geometryFor(path, views, chosen) {
    if (path.endsWith("api/lift_multi")) return chosen;
    if (path.endsWith("api/lift_posed")) return solverOf(sceneOf(views), chosen);
    return null;
  }

  /** a * b for column-major 4x4 matrices (three.js `elements`). */
  function multiply(a, b) {
    return Array.from({ length: 16 }, (_, k) => [0, 1, 2, 3].reduce((sum, i) => sum + a[(k % 4) + 4 * i] * b[4 * Math.floor(k / 4) + i], 0));
  }

  /** One view as a project file stores it (the studio's own format, version 1). */
  function storedView(view, encode) {
    return { name: view.name, dataURL: view.dataURL, header: view.header, scale: view.scale, visible: view.visible,
             c2w: [...view.c2w.elements ?? view.c2w], index: encode(view.index), points: encode(view.points), colors: encode(view.colors) };
  }

  /** The old scene with new geometry for the views that were `sent`; `lifted` holds the answer in the same order. All
   *  other views stay, and so do hidden states and the world frame: the new cameras come relative to the first photo
   *  sent, which need not be the world any more (the user may have deleted the one that was). */
  function withNewGeometry(oldViews, sent, lifted) {
    const frame = sent[0].c2w.elements;
    return oldViews.map((view) => {
      const i = sent.indexOf(view);
      return i < 0 ? view : { ...lifted[i], visible: view.visible, c2w: multiply(frame, lifted[i].c2w.elements) };
    });
  }

  if (typeof module !== "undefined") {
    module.exports = { sceneOf, describe, labelOf, startChoice, solverOf, geometryFor, withNewGeometry };
    return;
  }

  const $ = (id) => document.getElementById(id);
  const STYLE = `
.vx-geo { margin: 8px 0; }
.vx-geo-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.vx-geo .hint { display: block; margin: 6px 0 0; }
.vx-geo .vx-geo-label { color: var(--muted); font-size: 12px; }
.vx-geo button.vx-geo-again { margin-top: 6px; background: var(--amber); color: var(--amber-ink); border-color: var(--amber); }
#vxMadeBy { font-size: 11px; margin-right: -4px; }
#step1 .step-title { flex-shrink: 0; }
#step1 #badge1 { overflow: hidden; text-overflow: ellipsis; }
#dropZone .vx-geo { max-width: 460px; margin: 12px auto 0; }
#dropZone .vx-geo-row { justify-content: center; }`;
  const nativeFetch = window.fetch.bind(window);
  const base64 = (array) => {
    const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
    let text = "";
    for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    return btoa(text);
  };

  let models = null;    // the health answer's `geometry`
  let chosen = null;    // the model for the next photos opened together
  let pending = null;   // a recompute: {files, sent (their views), scene (what to put back, once the answer is there)}
  let preparing = false;   // Recompute was pressed and its request is not out yet
  let note = null;      // an error of a recompute; the line under the control shows it until the next choice or request
  const controls = [];

  window.fetch = async (resource, init) => {
    const path = String(resource), body = init?.body;
    // VIEWNEXT_EXAMPLES changes this list, and a browser that has an older copy would show that one without asking.
    if (path === "templates/templates.json") return nativeFetch(resource, { ...init, cache: "no-cache" });
    const geometry = chosen && body instanceof FormData ? geometryFor(path, window.pctool.views, chosen) : null;
    if (geometry) body.set("geometry", geometry);
    if (!geometry || !path.endsWith("api/lift_multi")) return nativeFetch(resource, init);
    note = null;
    // Retry sends the same File objects again; any other photos start a new scene.
    const photos = body.getAll("images");
    if (pending && !(photos.length === pending.files.length && photos.every((file, i) => file === pending.files[i]))) pending = null;
    const response = await nativeFetch(resource, init);
    if (!pending || !response.ok) return response;
    // The studio clears the scene as soon as it has the whole answer: keep the scene of this moment, with all edits.
    const answer = await response.arrayBuffer();
    pending.scene ??= openScene(pending.sent);
    if (!pending.scene) pending = null;
    return new Response(answer, { status: response.status, headers: response.headers });
  };

  /** What a recompute has to put back, or null when none of the photos sent is open any more (another scene is). */
  function openScene(sent) {
    const { views, keys, camera, controls: orbit } = window.pctool;
    if (!views.some((view) => sent.includes(view))) return null;
    return { views: [...views], keys: [...keys], viewport: { position: camera.position.toArray(), target: orbit.target.toArray(), fov: camera.fov } };
  }

  function build(parent, before) {
    const box = document.createElement("div");
    box.className = "vx-geo";
    box.innerHTML = '<div class="vx-geo-row"><span class="vx-geo-label">Geometry of several photos</span>'
      + '<div class="seg" role="radiogroup" aria-label="Geometry model for several photos"></div></div>'
      + '<p class="hint" aria-live="polite"></p><button type="button" class="vx-geo-again" hidden></button>';
    for (const { id, label, error } of models.models) {
      const button = document.createElement("button");
      Object.assign(button, { type: "button", textContent: label, title: error ? `Not available: ${error}` : `Use ${label} for 2–8 photos of one place` });
      button.dataset.model = id;
      button.setAttribute("role", "radio");
      button.addEventListener("click", () => choose(id));
      box.querySelector(".seg").append(button);
    }
    box.querySelector(".vx-geo-again").addEventListener("click", recompute);
    parent.insertBefore(box, before);
    controls.push(box);
  }

  function refresh() {
    const scene = sceneOf(window.pctool.views), busy = $("btnMulti").disabled;
    const errors = Object.fromEntries(models.models.map(({ id, error }) => [id, error])), failed = errors[chosen];
    for (const box of controls) {
      for (const button of box.querySelectorAll(".seg button")) {
        button.disabled = busy || Boolean(errors[button.dataset.model]);
        button.setAttribute("aria-checked", String(button.dataset.model === chosen));
      }
      box.querySelector(".hint").textContent = note ?? (failed ? `${labelOf(chosen, models)} is not available: ${failed}` : describe(scene, chosen, models));
      const again = box.querySelector(".vx-geo-again");
      again.hidden = scene.kind !== "multi" || scene.model === chosen;
      again.disabled = busy || preparing || Boolean(failed);
      again.textContent = `Recompute this scene with ${labelOf(chosen, models)}`;
    }
    $("vxMadeBy").textContent = scene.model ? labelOf(scene.model, models) : "";
    $("vxSolver").textContent = `Views will be solved together with ${labelOf(solverOf(scene, chosen), models)}.`;
  }

  function choose(id) {
    chosen = id;
    note = null;
    localStorage.setItem(STORE, id);
    refresh();
  }

  function tell(text, error) {
    note = text;
    if (error) console.error("viewnext geometry:", error);
    refresh();
  }

  /** Send the open photos to the chosen model through the studio's own "Open photos…", which shows progress and errors. */
  async function recompute() {
    if (preparing) return;
    const { views, handleFiles } = window.pctool;
    const sent = views.filter(madeBy);   // views added by hand are not sent again
    if (sent.length < 2) return tell("This scene has fewer than 2 of its photos left, so there is nothing to solve together.");
    preparing = true;
    refresh();
    try {
      const files = await Promise.all(sent.map(async (view) => {
        const blob = await (await nativeFetch(view.dataURL)).blob();
        return new File([blob], view.name, { type: blob.type });
      }));
      pending = { files, sent, scene: null };
      handleFiles(files, "new");   // returns when the model is done; from here on the studio's own job blocks a second click
    } catch (error) {
      tell(`The photos could not be sent again: ${error.message}`, error);
    } finally {
      preparing = false;
      refresh();
    }
  }

  /** The new geometry is there: put back the camera path, the added views and the viewport. */
  async function finish() {
    if (!pending?.scene) return;
    const { sent, scene } = pending, { views, keys, selectKey, handleFiles } = window.pctool;
    pending = null;
    const lifted = [...views], { model } = sceneOf(lifted);   // not the choice at the first click: a Retry uses the choice of now
    try {
      const settings = Object.fromEntries(["frames", "aspect", "resolution", "prompt", "ahead"].map((id) => [id, $(id).value]));
      const project = {
        version: 1, views: withNewGeometry(scene.views, sent, lifted).map((view) => storedView(view, base64)),
        keys: scene.keys.map((key) => ({ position: key.position.toArray(), quaternion: key.quaternion.toArray(), fov: key.fov })),
        settings: { ...settings, faceForward: $("faceForward").checked }, viewport: scene.viewport,
      };
      await handleFiles([new File([JSON.stringify(project)], "the scene again with its new geometry.json", { type: "application/json" })]);
      if (views.includes(lifted[0]) || views.length !== scene.views.length) throw new Error("the studio did not open the scene again");
    } catch (error) {
      if (!keys.length) { keys.push(...scene.keys); selectKey(-1); }
      return tell(`${labelOf(model, models)} made the new geometry, but the old scene could not be put back around it: its added views and hidden photos are missing (${error.message}).`, error);
    }
    const added = scene.views.filter((view) => !sent.includes(view)).length;
    const kept = [scene.keys.length && "the camera path", added && `${added} added view${added > 1 ? "s" : ""}`].filter(Boolean).join(" and ");
    $("activity").querySelector(".act-detail").textContent = `${labelOf(model, models)} made the geometry${kept ? ` · kept ${kept}` : ""}`;
    refresh();
  }

  addEventListener("DOMContentLoaded", async () => {
    const missing = ["btnMulti", "badge1", "solveTogether", "dropZone", "views", "activity"].filter((id) => !$(id));
    if (missing.length || !window.pctool) return console.error("viewnext geometry: no model choice, the studio page lacks", [...missing, window.pctool ? "" : "window.pctool"].join(" "));
    models = (await nativeFetch("api/health").then((answer) => answer.json()).catch(() => ({}))).geometry;
    if (!models) return console.error("viewnext geometry: no model choice, api/health has no list of geometry models");
    chosen = startChoice(localStorage.getItem(STORE), models);
    document.head.insertAdjacentHTML("beforeend", `<style>${STYLE}</style>`);
    const row = $("btnMulti").closest(".row");
    build(row.parentElement, row.nextSibling);
    build($("dropZone"), null);
    $("badge1").insertAdjacentHTML("beforebegin", '<span class="sub" id="vxMadeBy" title="The model that made this scene\'s geometry"></span>');
    $("solveTogether").closest("label").insertAdjacentHTML("beforeend", ' <span class="sub" id="vxSolver"></span>');
    new MutationObserver(refresh).observe($("views"), { childList: true });
    new MutationObserver(refresh).observe($("btnMulti"), { attributes: true, attributeFilter: ["disabled"] });
    new MutationObserver(() => { if ($("activity").className === "done") finish(); }).observe($("activity"), { attributes: true, attributeFilter: ["class"] });
    refresh();
  });
})();
