// viewnext-local: "Path through my photos" in step 3 makes keyframes from the photos' own cameras; the studio joins them.
// Tests: tests/js/photo_path.test.cjs.
(() => {
  /** How far apart two cameras are: distance in units of `size`, plus the turn (the shortest way) in radians. */
  const gap = (a, b, size) => a.position.distanceTo(b.position) / size + a.quaternion.angleTo(b.quaternion);
  const sizeOf = (poses) => Math.max(...poses.flatMap((a) => poses.map((b) => a.position.distanceTo(b.position)))) || 1;

  /** The cameras in the order of the shortest way through all of them. A scene has at most 8 photos, so it tries every order.
   *  `loop`: the shortest round trip from the first photo back to it; not for two photos, which would only go there and back. */
  function tour(poses, loop) {
    const size = sizeOf(poses);
    let best = poses, shortest = Infinity;
    loop &&= poses.length > 2;
    (function walk(order, length) {
      if (order.length === poses.length && loop) length += gap(order.at(-1), poses[0], size);
      if (length > shortest - 1e-9) return;
      if (order.length === poses.length) { best = order; shortest = length; return; }
      for (const next of poses) if (!order.includes(next)) walk([...order, next], order.length ? length + gap(order.at(-1), next, size) : 0);
    })(loop ? [poses[0]] : [], 0);
    return loop ? [...best, { ...best[0], position: best[0].position.clone(), quaternion: best[0].quaternion.clone() }] : best;
  }

  /** `count` cameras in the middle of equal parts of the path, so between the photos too: at a photo they would only repeat it. */
  function spread(frames, count) {
    const size = sizeOf(frames), at = [0];
    for (let i = 1; i < frames.length; i++) at.push(at[i - 1] + gap(frames[i - 1], frames[i], size));
    return Array.from({ length: count }, (_, k) => {
      const target = ((k + 0.5) / count) * at.at(-1), i = Math.max(1, at.findIndex((x) => x >= target));
      const a = frames[i - 1], b = frames[i], s = (target - at[i - 1]) / (at[i] - at[i - 1] || 1);
      return { position: a.position.clone().lerp(b.position, s), quaternion: a.quaternion.clone().slerp(b.quaternion, s), fov: a.fov + s * (b.fov - a.fov) };
    });
  }

  if (typeof module !== "undefined") { module.exports = { tour, spread }; return; }

  const $ = (id) => document.getElementById(id);
  addEventListener("DOMContentLoaded", () => {
    const { THREE, keys, views, selectKey, setFrame } = window.pctool;
    $("btnKey").closest(".row").insertAdjacentHTML("beforebegin", `<div class="row"><button type="button" id="vxPath">Path through my photos</button>
      <label title="End where the path starts, at the first photo. Needs 3 or more photos."><input id="vxLoop" type="checkbox" checked> Close the loop</label>
      <label title="Images mode: 6 to 16 cameras per render, spread evenly along the path">Images: <input id="vxCameras" type="number" min="6" max="16" value="8" style="width:56px"> cameras (6–16)</label></div>
      <p id="vxPathWhy" style="color:var(--muted);font-size:12px">Needs 2 or more photos that were opened together.</p>`);

    // Photos that a model placed together carry its record in their header; a view added by hand has no such place.
    const photos = () => views.filter((view) => view.visible && Object.values(view.header).some((x) => x?.constructor === Object));
    const setKeys = (poses) => { keys.splice(0, keys.length, ...poses); selectKey(-1); };
    $("vxPath").addEventListener("click", () => {
      if (keys.length && !confirm(`Replace your ${keys.length} keyframes with a path through your photos?`)) return;
      setKeys(tour(photos().map(({ c2w, header }) => {
        const pose = { position: new THREE.Vector3(), quaternion: new THREE.Quaternion() };
        c2w.decompose(pose.position, pose.quaternion, new THREE.Vector3());
        return { ...pose, fov: THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(header.fov_x) / 2) * header.height / header.width)) };
      }), $("vxLoop").checked));
      const count = Math.min(16, Math.max(6, Math.round($("vxCameras").value)));
      $("vxCameras").value = count;
      if ($("segMode").querySelector('[data-v="image"]').getAttribute("aria-checked") === "true") setKeys(spread(window.pctool.pathFrames, count));
      setFrame(0);
    });
    const refresh = () => { $("vxPath").disabled = photos().length < 2; $("vxPathWhy").hidden = !$("vxPath").disabled; };
    new MutationObserver(refresh).observe($("views"), { childList: true });
    refresh();
  });
})();
