// The geometry choice in the studio page: which requests it sends, and what survives a recompute.
const test = require("node:test");
const assert = require("node:assert/strict");
const { openStudio, view, key, settle } = require("./studio_page.cjs");

const oldProject = () => ({ views: [view("a.jpg", { mapanything: {} }), view("b.jpg", { mapanything: {} }, 1)], keys: [key(1), key(2)] });
const names = (studio) => studio.pctool.views.map((v) => `${v.name}:${v.header.loopmap ? "L" : v.header.mapanything ? "M" : "-"}`);
const path = (studio) => studio.pctool.keys.map((k) => k.position.toArray()[0]);

test("the control only sets the choice: no click on it solves an open scene again", async () => {
  const studio = await openStudio(oldProject());
  for (const model of ["mapanything", "loopmap", "loopmap", "mapanything", "loopmap"]) await studio.choose(model);
  assert.deepEqual(studio.requests, []);
});

test("after a switch the page asks for Recompute, and the button then sends the photos to the chosen model", async () => {
  const studio = await openStudio(oldProject());
  await studio.choose("mapanything");
  assert.equal(studio.recomputeButton().hidden, true);
  await studio.choose("loopmap");
  assert.equal(studio.recomputeButton().hidden, false);
  assert.match(studio.recomputeButton().textContent, /Recompute.*LoopMap/);
  assert.match(studio.hint(), /Press Recompute/);
  await studio.recompute();
  assert.deepEqual(studio.requests, [{ path: "api/lift_multi", geometry: "loopmap" }]);
  assert.deepEqual([names(studio), path(studio)], [["a.jpg:L", "b.jpg:L"], [1, 2]]);
});

test("new photos and views solved together are sent with a model", async () => {
  const studio = await openStudio();
  await studio.choose("mapanything");
  await studio.openPhotos(["a.jpg", "b.jpg"]);
  await studio.choose("loopmap");
  await studio.fetch("api/lift_posed", { method: "POST", body: new FormData() });
  assert.deepEqual(studio.requests.map((r) => r.geometry), ["mapanything", "mapanything"]);
});

test("edits between a failed recompute and Retry survive", async () => {
  let ok = false;
  const studio = await openStudio({ ...oldProject(), answer: async () => ({ ok }) });
  await studio.recompute();
  assert.deepEqual(names(studio), ["a.jpg:M", "b.jpg:M"]);
  studio.pctool.keys.push(key(3));
  studio.addView(view("added.jpg", {}));
  ok = true;
  await studio.retry();
  assert.deepEqual([names(studio), path(studio)], [["a.jpg:L", "b.jpg:L", "added.jpg:-"], [1, 2, 3]]);
});

test("edits while the model runs survive", async () => {
  let release;
  const studio = await openStudio({ ...oldProject(), answer: () => new Promise((resolve) => { release = () => resolve({ ok: true }); }) });
  await studio.recompute();
  studio.pctool.keys.push(key(3));
  release();
  await settle();
  assert.deepEqual([names(studio), path(studio)], [["a.jpg:L", "b.jpg:L"], [1, 2, 3]]);
});

test("the camera path survives when the browser writes the photo's data URL differently", async () => {
  const studio = await openStudio(oldProject());
  studio.changeDataURL = true;
  await studio.recompute();
  assert.deepEqual(path(studio), [1, 2]);
});

test("a scene that cannot be loaded again keeps its camera path and says what is missing", async () => {
  const studio = await openStudio({ views: [...oldProject().views, view("added.jpg", {})], keys: oldProject().keys });
  studio.projectFails = true;
  await studio.recompute();
  assert.deepEqual([names(studio), path(studio)], [["a.jpg:L", "b.jpg:L"], [1, 2]]);
  assert.match(studio.hint(), /added views/);
});

test("two quick clicks on Recompute send one request", async () => {
  const studio = await openStudio(oldProject());
  studio.recomputeButton().click();
  studio.recomputeButton().click();
  await settle();
  assert.equal(studio.requests.length, 1);
});

test("a photo deleted while the model runs stays deleted", async () => {
  let release;
  const project = oldProject();
  project.views.push(view("c.jpg", { mapanything: {} }, 2));
  const studio = await openStudio({ ...project, answer: () => new Promise((resolve) => { release = () => resolve({ ok: true }); }) });
  await studio.recompute();
  studio.pctool.views.splice(1, 1);
  release();
  await settle();
  assert.deepEqual(names(studio), ["a.jpg:L", "c.jpg:L"]);
});

test("Retry after another scene was opened does not mix the two scenes", async () => {
  let ok = false;
  const studio = await openStudio({ ...oldProject(), answer: async () => ({ ok }) });
  await studio.recompute();
  studio.pctool.views.splice(0, 9, view("x.jpg", { mapanything: {} }), view("y.jpg", { mapanything: {} }));
  ok = true;
  await studio.retry();
  assert.deepEqual(names(studio), ["a.jpg:L", "b.jpg:L"]);
});

test("other photos opened after a failed recompute start a new scene", async () => {
  let ok = false;
  const studio = await openStudio({ ...oldProject(), answer: async () => ({ ok }) });
  await studio.recompute();
  ok = true;
  await studio.openPhotos(["new.jpg", "other.jpg"]);
  assert.deepEqual([names(studio), path(studio)], [["new.jpg:L", "other.jpg:L"], []]);
});

test("a page without a model list says so in the console", async () => {
  const studio = await openStudio({ health: { ok: true } });
  assert.match(studio.errors.join("\n"), /geometry/);
});

test("the example list never comes from the browser's old copy", async () => {
  const studio = await openStudio();
  assert.deepEqual(await (await studio.fetch("templates/templates.json")).json(), { cache: "no-cache" });
});
