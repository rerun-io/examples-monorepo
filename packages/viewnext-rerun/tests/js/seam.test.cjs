// The studio's interpolator as we serve it (VIEWNEXT_APP): smooth where a path ends at its first keyframe, unchanged on others.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");

const read = (file) => fs.readFileSync(file, "utf8").match(/function interpolate\(n\) \{[\s\S]*?\n\}\n/)[0];
const space = `${process.env.VIEWNEXT_SPACE}/studio`;
const setup = async () => {
  const THREE = await import(`${space}/vendor/three.module.js`);
  const key = (x, z, degrees) => ({ position: new THREE.Vector3(x, 0, z), quaternion: new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), (degrees * Math.PI) / 180), fov: 50 });
  const run = (file, keys) => new Function("THREE", "keys", "$", `let keyFrames; ${read(file)}; return interpolate(97);`)(THREE, keys, () => ({ checked: false }));
  return { key, run };
};

test("a closed path goes through its seam like through any other keyframe", async () => {
  const { key, run } = await setup();
  const frames = run(process.env.VIEWNEXT_APP, [key(0, 0, 0), key(4, 0, 90), key(4, 4, 180), key(0, 4, 270), key(0, 0, 360)]);   // 360 is -q of 0
  const step = (i) => frames[i + 1].position.clone().sub(frames[i].position);
  const turn = (i) => frames[i].quaternion.angleTo(frames[i + 1].quaternion);
  assert.ok(frames[96].position.distanceTo(frames[0].position) < 1e-6 && frames[96].quaternion.angleTo(frames[0].quaternion) < 1e-6);
  const bends = Array.from({ length: 95 }, (_, i) => step(i).angleTo(step(i + 1)));
  assert.ok(step(95).angleTo(step(0)) < 1.1 * Math.max(...bends));
  assert.ok(Math.abs(turn(95) / turn(0) - 1) < 0.1, `${turn(95)} ${turn(0)}`);
});

test("a path that does not close is exactly the Space's own", async () => {
  const { key, run } = await setup();
  for (const keys of [[key(0, 0, 0), key(4, 0, 170)], [key(0, 0, 0), key(4, 0, 90), key(4, 4, 200), key(1, 2, -80)]]) {
    const [ours, theirs] = [process.env.VIEWNEXT_APP, `${space}/app.js`].map((file) => run(file, keys).map((f) => [...f.position.toArray(), ...f.quaternion.toArray(), f.fov]));
    assert.deepEqual(ours, theirs);
  }
});
