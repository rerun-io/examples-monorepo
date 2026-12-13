// Node replay of the browser (--target web) artifact. Args mirror replay_native.
import fs from 'node:fs';
import { initSync, SlamRs } from '/tmp/simplerecon-ios-web/mono-hardened/pkg/slam_rs_web.js';
const [config, profile, calib, imuCsv, clipJson, framesPath, framesInFile, camsInFile, useCams, nFrames, outCsv, wasmPath] = process.argv.slice(2);
initSync({ module: fs.readFileSync(wasmPath ?? './pkg/slam_rs_web_bg.wasm') });
const LOOK = Number(process.env.SLAM_IMU_LOOKAHEAD_MS ?? 0) * 1e6;
const rd = (p) => fs.readFileSync(p, 'utf8');
const s = new SlamRs(rd(config), profile === '-' ? '' : rd(profile), rd(calib));
const imu = rd(imuCsv).split('\n').filter((l) => l && !l.startsWith('#')).map((l) => l.split(',').map(Number));
const clip = JSON.parse(rd(clipJson));
const [w, h] = clip.resolution_wh[0];
const frames = fs.readFileSync(framesPath);
const size = w * h, cif = +camsInFile, uc = +useCams;
const n = Math.min(+nFrames, +framesInFile);
const lines = ['t_ns,status,tx,ty,tz,qx,qy,qz,qw,ms,vx,vy,vz,push_ms'];
let cur = 0, total = 0, tracked = 0, maxPush = 0;
for (let i = 0; i < n; i++) {
  const t = clip.frame_t_ns[i];
  const t0 = performance.now();
  while (cur < imu.length) {
    const r = imu[cur++];
    s.push_imu(r[0], r[1], r[2], r[3], r[4], r[5], r[6]);
    if (r[0] > t + LOOK) break;
  }
  const base = i * cif * size;
  const tp = performance.now();
  const st = s.push_frame(t, frames.subarray(base, base + uc * size), w, h);
  const now = performance.now(); const ms = now - t0; const pms = now - tp; maxPush = Math.max(maxPush, pms);
  total += ms;
  if (st[0] === 1) tracked++;
  lines.push([st[1], st[0], ...Array.from(st.slice(2, 9)), ms.toFixed(3), st[9], st[10], st[11], pms.toFixed(3)].join(','));
}
fs.writeFileSync(outCsv, lines.join('\n') + '\n');
console.error(`wasm: ${n} frames, ${tracked} tracking, mean ${(total / n).toFixed(2)} ms/frame, landmarks ${s.landmarks().length / 3}, features ${s.tracked_features().length / 4}, max push_frame ${maxPush.toFixed(1)} ms, restarts ${s.restarts()} '${s.last_restart_reason()}', time_offset_ns ${s.time_offset_ns()}, health ${Array.from(s.health()).map((x) => +x.toFixed(3))}`);
