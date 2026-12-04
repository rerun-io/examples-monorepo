// Rerun web viewer 0.42 helper for /rerun-viewer/<v>/embed.html (written next to the stock app page by scripts/rerun_viewer_install.py).
// Query parameter ?seek=<timeline>@<integer time> (nanoseconds for a temporal timeline, index for a
// sequence timeline) puts the time cursor there and pauses, once the recording has that timeline.
// It sends one Viewer Control API SetTimeCursorRequest through the page's WebHandle (window._handle).
(function () {
  const seek = new URLSearchParams(location.search).get("seek");
  if (!seek || seek.indexOf("@") < 0) return;
  const [timeline, value] = [seek.slice(0, seek.lastIndexOf("@")), Number(seek.slice(seek.lastIndexOf("@") + 1))];
  const varint = (n) => { const b = []; while (n >= 128) { b.push((n % 128) + 128); n = Math.floor(n / 128); } b.push(n); return b; };
  const len = (tag, bytes) => [tag, ...varint(bytes.length), ...bytes];
  const name = Array.from(new TextEncoder().encode(timeline));
  const req = len(0x12, len(0x0a, name)).concat(len(0x1a, [0x08, ...varint(value)]), [0x28, 0x01]); // timeline, time, PAUSED
  const bytes = new Uint8Array(len(0x32, req)); // ViewerControlRequest.set_time_cursor = 6
  let tries = 0;
  const attempt = () => {
    const h = window._handle;
    if (++tries > 240) return console.warn("seek: gave up", seek);
    if (!h) return setTimeout(attempt, 250);
    h.viewer_control(bytes).then(() => console.info("seek: cursor set", seek), () => setTimeout(attempt, 250));
  };
  attempt();
})();
