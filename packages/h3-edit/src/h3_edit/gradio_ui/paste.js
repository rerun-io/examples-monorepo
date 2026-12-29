// Ctrl+V anywhere on the page: a copied video file goes into the same file input that the upload area uses.
document.addEventListener("paste", (event) => {
  const video = [...(event.clipboardData?.files ?? [])].find((file) => file.type.startsWith("video/"));
  const input = document.querySelector("#source-video input[type=file]");
  if (!video || !input) return;
  event.preventDefault();
  const files = new DataTransfer();
  files.items.add(video);
  input.files = files.files;
  input.dispatchEvent(new Event("change", { bubbles: true }));
});
