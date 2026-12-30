// The path through the photos, with the pinned studio's own three.js and interpolator (VIEWNEXT_SPACE).
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { tour, spread } = require("../../src/viewnext_rerun/runtime/static/photo_path.js");

const studio = `${process.env.VIEWNEXT_SPACE}/studio`;
const source = fs.readFileSync(`${studio}/app.js`, "utf8").match(/function interpolate\(n\) \{[\s\S]*?\n\}\n/)[0];
const three = import(`${studio}/vendor/three.module.js`);
const setup = async () => {
  const THREE = await three;
  const pose = (x, degrees = 0) => ({ position: new THREE.Vector3(x, 0, 0), quaternion: new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), (degrees * Math.PI) / 180), fov: 50 });
  const join = (keys) => new Function("THREE", "keys", "$", `let keyFrames; ${source}; return interpolate(97);`)(THREE, keys, () => ({ checked: false }));
  return { THREE, pose, join };
};
const xs = (poses) => poses.map((p) => +p.position.x.toFixed(2));

test("the order has no zigzag, and cameras in one place are ordered by their turn", async () => {
  const { pose } = await setup();
  assert.deepEqual(xs(tour([0, 3, 1, 4, 2].map((x) => pose(x)))), [0, 1, 2, 3, 4]);
  const [a, b, c] = [pose(0, 0), pose(0, 80), pose(0, 40)];
  assert.deepEqual(tour([a, b, c]), [a, c, b]);
  const [left, middle, right] = [pose(0.5, 40), pose(0, 0), pose(1, -40)];   // a slightly longer way that pans once beats panning back
  assert.deepEqual(tour([middle, left, right]), [left, middle, right]);
});

test("a loop starts at the first photo and is the shortest round trip, not the shortest open way plus a jump back", async () => {
  const { THREE, pose } = await setup();
  const at = (x, z) => { const p = pose(x); p.position.z = z; return p; };
  const photos = [at(1, 1), at(0, 4), at(4, 0), at(2, 3), at(3, 2)];
  const order = tour(photos, true), length = (o) => o.slice(1).reduce((sum, p, i) => sum + p.position.distanceTo(o[i].position), 0);
  assert.equal(order.length, 6);
  assert.ok(order[0] === photos[0] && order[5] !== photos[0] && order[5].position.equals(photos[0].position));
  const open = tour(photos);
  assert.ok(length(order) < length([...open, open[0]]) - 2);
  assert.equal(tour(photos.slice(0, 2), true).length, 2);   // there and back would show everything twice
});

test("cameras on a loop are spread evenly, also over the seam, and none is there twice", async () => {
  const { pose } = await setup();
  const square = [[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]].map(([x, z]) => { const p = pose(x); p.position.z = z; return p; });
  const cameras = spread(square, 8);
  cameras.forEach((p, i) => assert.ok(Math.abs(p.position.distanceTo(cameras[(i + 1) % 8].position) - (i % 2 ? Math.SQRT2 : 2)) < 1e-6));
});

test("cameras are spread evenly by distance, and a turn on the spot gets cameras too", async () => {
  const { pose } = await setup();
  assert.deepEqual(xs(spread([pose(0), pose(1), pose(10)], 10)), [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5]);
  assert.equal(spread([pose(0), pose(1), pose(1, 180 / Math.PI)], 8).filter((p) => p.position.x === 1).length, 4);
});

test("two cameras turn the shortest way without a roll, whatever the sign of their quaternions", async () => {
  const { THREE, pose, join } = await setup();
  const from = pose(0, 170), to = pose(1, -170);
  to.quaternion.set(...to.quaternion.toArray().map((x) => -x));
  const path = spread(join([from, to]), 16);
  for (const { quaternion } of path) {
    assert.ok(quaternion.angleTo(from.quaternion) < (20.1 * Math.PI) / 180);
    assert.ok(new THREE.Vector3(0, 1, 0).applyQuaternion(quaternion).y > 0.9999);
  }
});

test("equal cameras give a path without NaN", async () => {
  const { pose, join } = await setup();
  for (const keys of [[pose(0), pose(0), pose(2)], [pose(1), pose(1)], [pose(1), pose(1, 40)]]) {
    for (const p of spread(join(tour(keys)), 6)) assert.ok([...p.position.toArray(), ...p.quaternion.toArray()].every(Number.isFinite));
  }
});
