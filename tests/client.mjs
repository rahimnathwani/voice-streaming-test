// Run the actual client against a controllable socket and microphone permission prompt.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { setImmediate as tick } from "node:timers/promises";
import { runInNewContext } from "node:vm";

const catalog = JSON.parse(readFileSync(0, "utf8"));
const read = name => readFileSync(new URL("../web/" + name, import.meta.url), "utf8");
function element() {
  return {
    value: "", dataset: {}, style: {}, children: [],
    classList: { toggle() {}, remove() {} },
    appendChild(child) { this.children.push(child); if (!this.value) this.value = child.value; },
    append() {},
    querySelectorAll() { return []; },
    addEventListener(name, handler) { this[name] = handler; },
  };
}
const elements = new Map(Array.from(read("index.html").matchAll(/ id="([^"]+)"/g), m => [m[1], element()]));
const get = id => elements.get(id);
let socket, timer, grant;
const sent = [];
class Socket {
  static OPEN = 1;
  readyState = 1;
  constructor() { socket = this; }
  send(json) { sent.push(JSON.parse(json)); }
  receive(message) { this.onmessage({ data: JSON.stringify(message) }); }
}
class Context {
  sampleRate = 24000;
  audioWorklet = { async addModule() {} };
  async resume() {}
  async close() {}
  createMediaStreamSource() { return new Node(); }
  createGain() { return new Node(); }
}
class Node {
  port = {};
  gain = {};
  connect(node) { return node; }
}
runInNewContext(read("app.js"), {
  document: { getElementById: get, createElement: element },
  window: { addEventListener() {} }, location: {}, performance,
  setTimeout(fn) { timer = fn; }, clearTimeout() {}, setInterval() {},
  fetch: async () => ({ ok: true, json: async () => catalog }),
  WebSocket: Socket, AudioContext: Context, AudioWorkletNode: Node,
  navigator: { mediaDevices: { getUserMedia: () => new Promise(resolve => { grant = resolve; }) } },
});
await tick();
socket.onopen();
const start = get("btn-start"), stop = get("btn-stop");
assert.ok(start.disabled);
get("llm-model").value = "gpt-5.4-mini";
get("llm-model").change();
get("llm-reasoning").value = "off";
get("llm-reasoning").change();
timer();
const { revision } = sent.at(-1);
assert.equal(sent.at(-1).type, "config");
socket.receive({ type: "config_ok", revision: revision - 1 });
assert.ok(start.disabled);
socket.receive({ type: "error", revision, message: "Missing key" });
assert.equal(get("setup-status").textContent, "Missing key");
get("retry").click();
timer();
socket.receive({ type: "config_ok", revision: sent.at(-1).revision });
assert.ok(!start.disabled);

const track = { stops: 0, stop() { this.stops++; }, getSettings() { return {}; } };
const stream = { getTracks: () => [track], getAudioTracks: () => [track] };
const stale = start.click();
await tick();
const grantStale = grant;
stop.click();
const fresh = start.click();
await tick();
grantStale(stream);
await stale;
assert.equal(track.stops, 1);
assert.ok(start.disabled);
assert.equal(sent.at(-1).type, "config");
grant(stream);
await fresh;
assert.equal(sent.at(-1).type, "start");
stop.click();
assert.equal(track.stops, 2);
assert.equal(sent.at(-1).type, "stop");
assert.ok(start.disabled);
socket.receive({ type: "state", state: "idle" });
assert.ok(!start.disabled);
