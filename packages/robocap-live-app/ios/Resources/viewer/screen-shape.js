// The page side of the screen-shape layouts. The app owns the shape (scripts/ios/ScreenShape.swift): the page asks for it
// at every load (a reload or a rotation during load included) and follows the app's pushes. A layout file opens only once
// the stream's own default layout is in, because a file opened earlier loses to the stream's activation.
// Tested by packages/robocap-live-app/tests/run-screen-shape-test.sh.
export class ShapeFollower {
  #shape = "";
  #applied = "";
  #opening = "";
  #streamIn = false;
  #pushed = false;
  #seq = 0;

  /**
   * @param {{ askApp: () => Promise<string>, openLayout: (shape: string, seq: number) => Promise<unknown>,
   *           onEvent: (event: object) => void }} io
   */
  constructor(io) {
    this.io = io;
  }

  get shape() { return this.#shape; }

  /** At page load: ask the app. A push that arrived meanwhile is newer than the answer. */
  async load() {
    const asked = await this.io.askApp().catch(() => "");
    if (asked && !this.#pushed) this.#shape = asked;
    return this.#apply();
  }

  /** The app's push on a window change. */
  push(shape) {
    this.#pushed = true;
    this.#shape = shape;
    return this.#apply();
  }

  /** The stream's default layout is in: the shape's file may replace it now. */
  streamLayoutIn() {
    this.#streamIn = true;
    return this.#apply();
  }

  /** A new stream brings its default again. */
  streamReset() {
    this.#streamIn = false;
    this.#applied = "";
  }

  async #apply() {
    const shape = this.#shape;
    if (!shape || !this.#streamIn || shape === this.#applied || shape === this.#opening) return;
    this.#opening = shape;
    try {
      await this.io.openLayout(shape, ++this.#seq);
      this.#applied = shape;
      this.io.onEvent({ event: "layout", layout: shape });
    } catch (e) {
      this.io.onEvent({ event: "layout_error", layout: shape, msg: String(e) });
    } finally {
      if (this.#opening === shape) this.#opening = "";
    }
    if (this.#shape !== shape) return this.#apply(); // a push came in while this one opened
  }
}
