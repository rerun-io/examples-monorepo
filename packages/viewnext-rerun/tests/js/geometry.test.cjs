// Unit tests for the studio's geometry choice (viewnext_rerun/runtime/static/geometry.js).
// tests/test_studio_scripts.py runs this file with Node.
const test = require("node:test");
const assert = require("node:assert/strict");
const { sceneOf, describe, labelOf, startChoice, solverOf, geometryFor, withNewGeometry } = require("../../src/viewnext_rerun/runtime/static/geometry.js");

const at = (x) => ({ elements: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1] });   // column-major, moved along x
const view = (name, header, x = 0) => ({ name, header, c2w: at(x), visible: true });
const loopmap = (name, x) => view(name, { loopmap: {} }, x);
const mapanything = (name, x) => view(name, { mapanything: {} }, x);
const single = (name, x) => view(name, {}, x);

const health = { default: "loopmap", models: [{ id: "loopmap", label: "LoopMap", error: null }, { id: "mapanything", label: "MapAnything", error: null }, { id: "dmap", label: "LoopMap + DMap", error: null }] };

test("the lift headers say which model made the open scene", () => {
  assert.deepEqual(sceneOf([]), { kind: "empty", model: null });
  assert.deepEqual(sceneOf([single("a")]), { kind: "single", model: null });
  assert.deepEqual(sceneOf([mapanything("a"), mapanything("b"), single("added")]), { kind: "multi", model: "mapanything" });
});

test("a project made with MapAnything says so while LoopMap stays the choice for new photos", () => {
  const line = describe(sceneOf([mapanything("a"), mapanything("b")]), "loopmap", health);
  assert.match(line, /MapAnything made this scene/);
  assert.match(line, /Press Recompute to solve its photos again with LoopMap/);
  assert.match(line, /New photos will use LoopMap/);
});

test("the control says what the model could not do for these photos", () => {
  const note = "LoopMap only: the photos have different shapes.";
  const scene = sceneOf([view("a", { dmap: { note } }), view("b", { dmap: { note } })]);
  assert.equal(scene.model, "dmap");
  assert.equal(describe(scene, "dmap", health), `LoopMap + DMap made this scene's geometry. ${note}`);
});

test("a project of a model that this server does not know still opens with its name", () => {
  const scene = sceneOf([view("a", { "a-later-model": {}, K: [[1]], model: "moge-2" }), view("b", { "a-later-model": {} })]);
  assert.deepEqual(scene, { kind: "multi", model: "a-later-model" });
  assert.equal(labelOf(scene.model, health), "a-later-model");
  assert.equal(labelOf("mapanything", health), "MapAnything");
});

test("for one photo the control says that the choice changes nothing", () => {
  assert.match(describe(sceneOf([single("a")]), "loopmap", health), /MoGe-2.*changes nothing/);
});

test("the remembered model wins over the server's default unless it did not load", () => {
  assert.equal(startChoice(null, health), "loopmap");
  assert.equal(startChoice("mapanything", health), "mapanything");
  assert.equal(startChoice("vggt", health), "loopmap");
  assert.equal(startChoice("mapanything", { ...health, models: [health.models[0], { id: "mapanything", error: "gone" }] }), "loopmap");
});

test("views are solved together by the model that made the scene", () => {
  assert.equal(solverOf(sceneOf([mapanything("a"), mapanything("b")]), "loopmap"), "mapanything");
  assert.equal(solverOf(sceneOf([single("a")]), "loopmap"), "loopmap");
});

test("only the two requests for several photos name a model", () => {
  const views = [mapanything("a"), mapanything("b")];
  assert.equal(geometryFor("api/lift_multi", views, "loopmap"), "loopmap");
  assert.equal(geometryFor("api/lift_posed", views, "loopmap"), "mapanything");
  assert.equal(geometryFor("api/lift", views, "loopmap"), null);
  assert.equal(geometryFor("api/render", views, "loopmap"), null);
});

test("new geometry keeps added views, hidden photos and the order", () => {
  const old = [mapanything("a"), single("added", 9), { ...mapanything("b", 1), visible: false }];
  const scene = withNewGeometry(old, [old[0], old[2]], [loopmap("a"), loopmap("b", 2)]);
  assert.deepEqual(scene.map((v) => [v.name, v.visible, Boolean(v.header.loopmap)]), [["a", true, true], ["added", true, false], ["b", false, true]]);
  assert.equal(scene[1], old[1]);
  assert.equal(scene[2].c2w[12], 2);
});

test("when the first photo was deleted, the new cameras stay in the old world frame", () => {
  const old = [mapanything("b", 5), mapanything("c", 6)];
  const scene = withNewGeometry(old, old, [loopmap("b", 0), loopmap("c", 1.5)]);
  assert.deepEqual(scene.map((v) => v.c2w[12]), [5, 6.5]);
});
