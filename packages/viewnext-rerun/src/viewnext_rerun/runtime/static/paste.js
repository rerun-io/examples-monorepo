// viewnext-local: a paste button in the studio's drop zone (next to Open image… / Open photos… / Open project…).
// It reads the clipboard with navigator.clipboard.read() (the tailnet page is HTTPS, a secure context) and hands the
// image to the studio exactly as "Open image…" does: the file goes into the same <input type="file"> and the studio's
// own change handler runs (same validation, upload and caption). Several images go to "Open photos…"'s input.
// Browsers expose a clipboard image as image/png (also macOS and Linux screenshots), so nothing is converted here.
// The pure helpers are exported for the unit tests (tests/js/paste.test.cjs).
(() => {
  const TYPES = { "image/png": "png", "image/jpeg": "jpg", "image/webp": "webp" };   // what the studio accepts

  /** The first PNG, JPEG or WebP type a clipboard item offers (in the item's own order), or null. */
  function pickImageType(types) {
    return types.find((type) => type in TYPES) ?? null;
  }

  /** One File per clipboard item that holds an image, named pasted-<now>-<n>.<ext>. */
  async function imageFilesFromClipboard(items, now) {
    const files = [];
    for (const item of items) {
      const type = pickImageType(item.types);
      if (!type) continue;
      const blob = await item.getType(type);
      files.push(new File([blob], `pasted-${now}-${files.length + 1}.${TYPES[type]}`, { type }));
    }
    return files;
  }

  /** The file input that takes `count` images: Open image…'s for one, Open photos…'s for several. */
  function inputFor(count) {
    return count === 0 ? null : count === 1 ? "fileFirst" : "fileMulti";
  }

  if (typeof module !== "undefined") {
    module.exports = { pickImageType, imageFilesFromClipboard, inputFor };
    return;
  }

  const ICON = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" '
    + 'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    + '<path d="M9 5h-2a2 2 0 0 0 -2 2v12a2 2 0 0 0 2 2h10a2 2 0 0 0 2 -2v-12a2 2 0 0 0 -2 -2h-2"/>'
    + '<path d="M9 5a2 2 0 0 1 2 -2h2a2 2 0 0 1 2 2a2 2 0 0 1 -2 2h-2a2 2 0 0 1 -2 -2"/></svg>';   // Tabler "clipboard"
  const STYLE = `
#emptyPaste { display: inline-flex; align-items: center; justify-content: center; min-width: 44px; min-height: 44px;
  padding: 0; background: transparent; border-color: transparent; color: var(--dim); }
#emptyPaste:hover:not(:disabled), #emptyPaste:focus-visible { color: var(--amber); background: transparent; border-color: transparent; }`;

  /** A short note in the studio's own toast stack (role=status), not an error. */
  function note(message) {
    const box = document.getElementById("toasts");
    if (!box) return;
    const toast = document.createElement("div");
    toast.className = "toast";
    toast.innerHTML = '<span class="t-msg"></span>';
    toast.querySelector(".t-msg").textContent = message;
    box.prepend(toast);
    setTimeout(() => toast.remove(), 4000);
  }

  let pasting = false;   // one paste at a time: a double click, or a click during a slow permission prompt

  /** Read the clipboard and hand its image(s) to Open image…'s (or Open photos…') input, unless a job started meanwhile. */
  async function paste(first) {
    if (pasting) return;
    pasting = true;
    try {
      if (!navigator.clipboard?.read) return note("This browser cannot read the clipboard here: use Open image… instead");
      let items;
      try {
        items = await navigator.clipboard.read();
      } catch {
        return note("The browser did not allow reading the clipboard");
      }
      const files = await imageFilesFromClipboard(items, Date.now());
      const id = inputFor(files.length);
      if (!id) return note("No image on the clipboard: copy a photo first");
      if (first.disabled) return note("Wait for the current job to finish, then paste again");
      const input = document.getElementById(id), transfer = new DataTransfer();
      files.forEach((file) => transfer.items.add(file));
      input.files = transfer.files;
      input.dispatchEvent(new Event("change", { bubbles: true }));
    } catch {
      note("Could not read the image on the clipboard");
    } finally {
      pasting = false;
    }
  }

  addEventListener("DOMContentLoaded", () => {
    const row = document.querySelector("#dropZone .row");
    const first = document.getElementById("emptyFirst");
    if (!row || !first) return;
    document.head.insertAdjacentHTML("beforeend", `<style>${STYLE}</style>`);
    row.insertAdjacentHTML("beforeend", `<button id="emptyPaste" type="button" aria-label="Paste image" title="Paste image from the clipboard">${ICON}</button>`);
    const button = document.getElementById("emptyPaste");
    button.addEventListener("click", () => paste(first));
    // busy like Open image…: the studio disables that button while a job runs
    const follow = () => { button.disabled = first.disabled; };
    follow();
    new MutationObserver(follow).observe(first, { attributes: true, attributeFilter: ["disabled"] });
  });
})();
