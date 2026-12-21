// Unit tests for the studio's paste button (viewnext_rerun/runtime/static/paste.js): the clipboard-to-File logic.
// Run: node --test packages/viewnext-rerun/tests/js/paste.test.cjs
const test = require("node:test");
const assert = require("node:assert/strict");
const { pickImageType, imageFilesFromClipboard, inputFor } = require("../../src/viewnext_rerun/runtime/static/paste.js");

const item = (parts) => ({
  types: Object.keys(parts),
  getType: async (type) => new Blob([parts[type]], { type }),
});

test("an item's image type is the first of PNG, JPEG or WebP it offers", () => {
  assert.equal(pickImageType(["text/plain", "image/png"]), "image/png");
  assert.equal(pickImageType(["image/jpeg", "image/png"]), "image/jpeg");
  assert.equal(pickImageType(["image/webp"]), "image/webp");
});

test("an item without a PNG, JPEG or WebP image has no image type", () => {
  assert.equal(pickImageType(["text/plain", "text/html"]), null);
  assert.equal(pickImageType(["image/tiff"]), null);
  assert.equal(pickImageType([]), null);
});

test("clipboard items become one File per image item, text items are skipped", async () => {
  const files = await imageFilesFromClipboard([item({ "text/plain": "hello" }), item({ "image/png": "PNGDATA", "text/html": "<img>" })], 1700000000000);
  assert.equal(files.length, 1);
  assert.equal(files[0].type, "image/png");
  assert.equal(files[0].name, "pasted-1700000000000-1.png");
  assert.equal(await files[0].text(), "PNGDATA");
});

test("each image item gets its own name with the extension of its type", async () => {
  const files = await imageFilesFromClipboard([item({ "image/jpeg": "a" }), item({ "image/webp": "b" })], 5);
  assert.deepEqual(files.map((f) => f.name), ["pasted-5-1.jpg", "pasted-5-2.webp"]);
});

test("no image on the clipboard gives no files", async () => {
  assert.deepEqual(await imageFilesFromClipboard([item({ "text/plain": "x" })], 1), []);
  assert.deepEqual(await imageFilesFromClipboard([], 1), []);
});

test("one image goes to Open image's input, several to Open photos' input", () => {
  assert.equal(inputFor(0), null);
  assert.equal(inputFor(1), "fileFirst");
  assert.equal(inputFor(2), "fileMulti");
  assert.equal(inputFor(9), "fileMulti");   // runMulti itself refuses more than 8, as for Open photos
});
