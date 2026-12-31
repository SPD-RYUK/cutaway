import { easeInOut, mix, music, ramp } from "raea";
import data from "./data";

// Shared exact cutaway timing constants (single source of truth for visuals + audio!)
export const FPS = 30;
export const SECONDS = 16;
export const CUT_START = 2.75;
export const CUT_END = 7.25;

export const S = data.shell;
// Deliberate mechanical milling-machine sweep: smooth accel/decel with steady mid-sweep velocity
export const cutPageX = (t: number) => {
  const lin = ramp(t, CUT_START, CUT_END);
  const smooth = mix(lin, easeInOut(lin), 0.35);
  return mix(S.x0, S.x1 + 26, smooth);
};

// Invert cutPageX(t) = targetX via binary search so audio ticks lock to the exact millisecond!
export function timeWhenCutReaches(targetX: number): number {
  let lo = CUT_START;
  let hi = CUT_END;
  for (let i = 0; i < 24; i++) {
    const mid = (lo + hi) / 2;
    if (cutPageX(mid) < targetX) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

// Restrained, tactile industrial-acoustic score timed to the visible events on screen.
export const score = music(SECONDS, (T) => {
  const limiter = new T.Limiter(-2).toDestination();
  const reverb = new T.Reverb({ decay: 2.2, wet: 0.24 }).connect(limiter);
  const lowpass = new T.Filter({ frequency: 3400, type: "lowpass" }).connect(reverb);

  // 1. Subtle studio room warmth (soft architectural pad)
  const pad = new T.PolySynth(T.Synth, {
    oscillator: { type: "sine" },
    envelope: { attack: 1.0, decay: 0.6, sustain: 0.45, release: 2.0 },
    volume: -24,
  }).connect(lowpass);
  pad.triggerAttackRelease(["D2", "A2"], 13.6, 0.05);

  // 2. Crisp dry mechanical click-latch when the frosted glass wafer docks
  const click = new T.PolySynth(T.MembraneSynth, {
    pitchDecay: 0.012,
    octaves: 3,
    envelope: { attack: 0.001, decay: 0.09, sustain: 0, release: 0.05 },
    volume: -10,
  }).connect(limiter);
  click.triggerAttackRelease("G2", 0.06, 1.96);
  click.triggerAttackRelease("D3", 0.04, 2.04);

  // Soft filtered air-glide for the glass wafer sliding in (0.48s -> 1.85s)
  const glideFilter = new T.Filter({ frequency: 720, type: "bandpass", Q: 1.8 }).connect(reverb);
  const glide = new T.NoiseSynth({
    noise: { type: "pink" },
    envelope: { attack: 0.45, decay: 0.95, sustain: 0.05, release: 0.3 },
    volume: -26,
  }).connect(glideFilter);
  glide.triggerAttackRelease(1.25, 0.48);

  // 3. Section A-A drafting lock ping (2.22s)
  const ping = new T.PolySynth(T.Synth, {
    oscillator: { type: "triangle" },
    envelope: { attack: 0.004, decay: 0.22, sustain: 0, release: 0.15 },
    volume: -15,
  }).connect(lowpass);
  ping.triggerAttackRelease("A4", 0.18, 2.22);

  // 4. Precision rhythmic marimba-glass harmonic cascade as the section plane uncovers each stage
  const marimba = new T.PolySynth(T.Synth, {
    oscillator: { type: "triangle" },
    envelope: { attack: 0.003, decay: 0.24, sustain: 0.01, release: 0.35 },
    volume: -13,
  }).connect(lowpass);

  const stageNotes: Record<string, string> = {
    input: "D4",
    conv1: "E4",
    layer1: "F#4",
    layer2: "A4",
    layer3: "B4",
    layer4: "D5",
    avgpool: "E5",
    fc: "F#5",
  };

  const tick = new T.PolySynth(T.Synth, {
    oscillator: { type: "sine" },
    envelope: { attack: 0.001, decay: 0.035, sustain: 0, release: 0.02 },
    volume: -22,
  }).connect(limiter);

  const triggeredStages = new Set<string>();
  let lastTickT = -1;
  const scheduleTick = (at: number, note: string) => {
    const safeT = Math.max(at, lastTickT + 0.055);
    lastTickT = safeT;
    tick.triggerAttackRelease(note, 0.025, safeT);
  };

  for (const b of data.blocks) {
    const revealT = timeWhenCutReaches(b.x + b.w * 0.5);
    if (!triggeredStages.has(b.stage)) {
      triggeredStages.add(b.stage);
      const note = stageNotes[b.stage] ?? "A4";
      marimba.triggerAttackRelease(note, 0.22, revealT);
    } else if (b.kind === "add") {
      marimba.triggerAttackRelease("A5", 0.12, revealT);
      scheduleTick(revealT, "E6");
    } else if (b.kind === "conv" && b.activated) {
      scheduleTick(revealT, "B5");
    }
  }

  // 5. Orbital crane harmonic swell (7.35s -> 9.05s) + Crisp publication snap chord (9.06s)
  const swell = new T.PolySynth(T.Synth, {
    oscillator: { type: "sine" },
    envelope: { attack: 0.9, decay: 0.5, sustain: 0.35, release: 1.4 },
    volume: -19,
  }).connect(reverb);
  swell.triggerAttackRelease(["D3", "A3", "E4"], 1.55, 7.35);

  click.triggerAttackRelease("A2", 0.05, 9.04);
  marimba.triggerAttackRelease(["D4", "A4", "F#5"], 0.55, 9.06);

  // 6. Subtle inspection caliper accents during Beat 4 (9.85s and 11.20s)
  marimba.triggerAttackRelease("E5", 0.14, 9.85);
  marimba.triggerAttackRelease("F#5", 0.14, 11.2);

  // 7. Grounded warm architectural resolution chord on end card (13.35s)
  const endChord = new T.PolySynth(T.Synth, {
    oscillator: { type: "triangle" },
    envelope: { attack: 0.015, decay: 0.9, sustain: 0.18, release: 1.6 },
    volume: -15,
  }).connect(reverb);
  endChord.triggerAttackRelease(["D3", "A3", "E4", "F#4"], 1.2, 13.35);
  click.triggerAttackRelease("D3", 0.04, 13.35);
  scheduleTick(13.78, "A5");
  scheduleTick(13.88, "B5");
  scheduleTick(13.98, "D6");
});
