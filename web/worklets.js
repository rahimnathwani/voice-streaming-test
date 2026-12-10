// AudioWorklet processors: mic capture (-> 16 kHz int16 frames) and reply playback (24 kHz queue).

class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000; // e.g. 3 at 48 kHz
    this.pos = 0; // fractional read position into the input stream
    this.carry = new Float32Array(0);
    this.out = new Int16Array(320); // 20 ms @ 16 kHz
    this.outN = 0;
    this.levelAcc = 0;
    this.levelN = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    // concatenate carry + new input
    const buf = new Float32Array(this.carry.length + ch.length);
    buf.set(this.carry, 0);
    buf.set(ch, this.carry.length);
    const r = this.ratio;
    let p = this.pos;
    // box-filter average over each output sample's input window (cheap anti-aliasing)
    while (p + r <= buf.length) {
      const a = Math.floor(p);
      const b = Math.floor(p + r);
      let s = 0;
      for (let i = a; i < b; i++) s += buf[i];
      const v = b > a ? s / (b - a) : buf[a];
      this.levelAcc += v * v;
      this.levelN++;
      this.out[this.outN++] = Math.max(-32768, Math.min(32767, Math.round(v * 32767)));
      if (this.outN === this.out.length) {
        this.port.postMessage({ type: "pcm", pcm: this.out.buffer }, [this.out.buffer]);
        this.out = new Int16Array(320);
        this.outN = 0;
        const rms = Math.sqrt(this.levelAcc / Math.max(1, this.levelN));
        this.port.postMessage({ type: "level", rms });
        this.levelAcc = 0;
        this.levelN = 0;
      }
      p += r;
    }
    const keepFrom = Math.floor(p);
    this.carry = buf.slice(keepFrom);
    this.pos = p - keepFrom;
    return true;
  }
}

class PlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = []; // Float32Array chunks for the current turn
    this.offset = 0; // read offset into queue[0]
    this.turn = -1;
    this.played = 0;
    this.ended = false;
    this.started = false;
    this.starved = false;
    this.starvedAt = 0;
    this.cleared = new Set(); // turns stopped by a barge-in: late chunks for them are dropped
    this.port.onmessage = (e) => this.onMsg(e.data);
  }

  reset(turn) {
    this.queue = [];
    this.offset = 0;
    this.turn = turn;
    this.played = 0;
    this.ended = false;
    this.started = false;
    this.starved = false;
  }

  onMsg(m) {
    if (m.type === "chunk") {
      if (this.cleared.has(m.turn)) return;
      if (m.turn !== this.turn) this.reset(m.turn);
      this.queue.push(m.samples);
    } else if (m.type === "end") {
      if (m.turn === this.turn) this.ended = true;
      if (m.turn === this.turn && this.started && this.queue.length === 0) this.drained();
    } else if (m.type === "clear") {
      this.cleared.add(m.turn);
      if (this.cleared.size > 32) this.cleared.delete(this.cleared.values().next().value);
      const wasCurrent = m.turn === this.turn;
      const played = wasCurrent ? this.played : 0;
      if (wasCurrent) this.reset(-1);
      this.port.postMessage({ type: "stopped", turn: m.turn, played, was_current: wasCurrent });
    }
  }

  drained() {
    this.port.postMessage({ type: "drained", turn: this.turn, played: this.played });
    this.turn = -1;
    this.ended = false;
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    let i = 0;
    while (i < out.length && this.queue.length) {
      const head = this.queue[0];
      const n = Math.min(out.length - i, head.length - this.offset);
      out.set(head.subarray(this.offset, this.offset + n), i);
      i += n;
      this.offset += n;
      if (this.offset >= head.length) {
        this.queue.shift();
        this.offset = 0;
      }
    }
    if (i > 0) {
      if (!this.started) {
        this.started = true;
        this.port.postMessage({ type: "started", turn: this.turn, ctx_time: currentTime });
      }
      if (this.starved) {
        this.starved = false;
        const gapMs = ((currentFrame - this.starvedAt) / sampleRate) * 1000;
        this.port.postMessage({ type: "underrun", turn: this.turn, at_samples: this.played, gap_ms: Math.round(gapMs) });
      }
      this.played += i;
    }
    if (i < out.length) {
      out.fill(0, i);
      if (this.started && this.turn >= 0) {
        if (this.ended && this.queue.length === 0) this.drained();
        else if (!this.starved) {
          this.starved = true;
          this.starvedAt = currentFrame + i;
        }
      }
    }
    return true;
  }
}

registerProcessor("mic-processor", MicProcessor);
registerProcessor("player-processor", PlayerProcessor);
