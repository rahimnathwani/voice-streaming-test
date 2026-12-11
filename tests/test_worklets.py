import json
import shutil
import subprocess
from pathlib import Path

import pytest

WORKLETS = Path(__file__).resolve().parent.parent / "web" / "worklets.js"
NODE = shutil.which("node")

HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const registry = {};
let nowTime = 1.0;
let nowFrame = 0;

class AudioWorkletProcessor {
  constructor() {
    this.posted = [];
    this.port = {
      onmessage: null,
      postMessage: (msg) => this.posted.push(msg),
    };
  }
}

const ctx = vm.createContext({
  AudioWorkletProcessor,
  Float32Array,
  Int16Array,
  Set,
  Math,
  sampleRate: 48000,
  get currentTime() { return nowTime; },
  get currentFrame() { return nowFrame; },
  registerProcessor: (name, cls) => { registry[name] = cls; },
});

vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx);

// 1. MicProcessor: 48 kHz -> 16 kHz (3:1), 320 samples per packet = 960 input samples
const mic = new registry["mic-processor"]();
const input = new Float32Array(960);
input.fill(0.5);
for (let i = 0; i < input.length; i += 128) {
  mic.process([[input.subarray(i, Math.min(i + 128, input.length))]]);
}
const pcmMsgs = mic.posted.filter((m) => m.type === "pcm");
const levelMsgs = mic.posted.filter((m) => m.type === "level");
assert.strictEqual(pcmMsgs.length, 1);
assert.strictEqual(new Int16Array(pcmMsgs[0].pcm).length, 320);
assert.ok(Math.abs(new Int16Array(pcmMsgs[0].pcm)[0] - 16384) <= 1);
assert.ok(Math.abs(levelMsgs[0].rms - 0.5) < 1e-4);

// 2. PlayerProcessor: play, underrun, drain, clear (barge-in)
const ctx24 = vm.createContext({
  AudioWorkletProcessor,
  Float32Array,
  Int16Array,
  Set,
  Math,
  sampleRate: 24000,
  get currentTime() { return nowTime; },
  get currentFrame() { return nowFrame; },
  registerProcessor: (name, cls) => { registry["p24:" + name] = cls; },
});
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx24);
const player = new registry["p24:player-processor"]();
player.onMsg({ type: "chunk", turn: 1, samples: new Float32Array(200).fill(0.25) });
const out = new Float32Array(128);
player.process([], [[out]]); // plays 128 samples -> started
nowFrame += 128;
player.process([], [[out]]); // plays 72 samples, 56 zeros -> starved
nowFrame += 128;
player.onMsg({ type: "chunk", turn: 1, samples: new Float32Array(128).fill(0.25) });
player.onMsg({ type: "end", turn: 1 });
player.process([], [[out]]); // underrun + plays 128 -> 328 total
nowFrame += 128;
player.process([], [[out]]); // empty + ended -> drained
assert.deepStrictEqual(
  player.posted.map((m) => m.type),
  ["started", "underrun", "drained"]
);
assert.strictEqual(player.posted[2].played, 328);

// 3. Barge-in clear drops late chunks for that turn
player.posted = [];
player.onMsg({ type: "chunk", turn: 2, samples: new Float32Array(256).fill(0.5) });
player.process([], [[out]]);
player.onMsg({ type: "clear", turn: 2 });
player.onMsg({ type: "chunk", turn: 2, samples: new Float32Array(128).fill(0.5) });
assert.strictEqual(player.queue.length, 0);
const stopped = player.posted.find((m) => m.type === "stopped");
assert.strictEqual(stopped.played, 128);
assert.strictEqual(stopped.was_current, true);

console.log(JSON.stringify({ ok: true }));
"""


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_audio_worklets_in_node():
    res = subprocess.run([NODE, "-e", HARNESS, str(WORKLETS)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout) == {"ok": True}


@pytest.mark.skipif(NODE is None, reason="node not available")
def test_browser_setup_and_mic_lifecycle():
    from app.catalog import public_catalog

    script = Path(__file__).with_name("client.mjs")
    subprocess.run([NODE, script], input=json.dumps(public_catalog()), text=True, check=True, timeout=10)
