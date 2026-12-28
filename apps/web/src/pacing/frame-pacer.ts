// SPDX-License-Identifier: MIT
// rAF fractional accumulator frame pacer (60/120/144 Hz safe), max_frames_per_tick = 2,
// optional Auto-Frameskip, Fast-Forward (2x/4x/uncapped), and Rewind (1x/2x).

export type FastForwardMode = "off" | "2x" | "4x" | "uncapped";
export type RewindMode = "off" | "1x" | "2x";

export interface PacerConfig {
  nativeFpsNum: number;
  nativeFpsDen: number;
  maxFramesPerTick: number; // default 2 (spiral-of-death cap)
  autoFrameskip: boolean;
  fastForward: FastForwardMode;
  rewind: RewindMode;
}

export interface TickPlan {
  readonly action: "idle" | "forward" | "rewind";
  readonly steps: number;
  readonly skipVideoSteps: number; // number of leading steps that may skip 2D presentation
  readonly muteAudio: boolean;
}

export class FramePacer {
  private config: PacerConfig;
  private accumulatorMs = 0;
  private lastTimestampMs: number | null = null;
  private emaWorkerMs = 1.0;
  private fpsWindowStart = 0;
  private fpsFrames = 0;
  private currentFps = 0;

  constructor(config?: Partial<PacerConfig>) {
    this.config = {
      nativeFpsNum: config?.nativeFpsNum ?? 39375000,
      nativeFpsDen: config?.nativeFpsDen ?? 655171,
      maxFramesPerTick: Math.max(1, config?.maxFramesPerTick ?? 2),
      autoFrameskip: config?.autoFrameskip ?? false,
      fastForward: config?.fastForward ?? "off",
      rewind: config?.rewind ?? "off",
    };
  }

  get framePeriodMs(): number {
    return (1000 * this.config.nativeFpsDen) / Math.max(1, this.config.nativeFpsNum);
  }

  getConfig(): Readonly<PacerConfig> {
    return this.config;
  }

  updateConfig(patch: Partial<PacerConfig>): void {
    this.config = {
      ...this.config,
      ...patch,
      maxFramesPerTick: Math.max(1, patch.maxFramesPerTick ?? this.config.maxFramesPerTick),
    };
  }

  resetClock(): void {
    this.accumulatorMs = 0;
    this.lastTimestampMs = null;
  }

  recordWorkerMs(workerMs: number): void {
    this.emaWorkerMs = this.emaWorkerMs * 0.85 + workerMs * 0.15;
  }

  recordPresentedFrames(count: number, nowMs: number): number {
    if (this.fpsWindowStart === 0) {
      this.fpsWindowStart = nowMs;
    }
    this.fpsFrames += count;
    const elapsed = nowMs - this.fpsWindowStart;
    if (elapsed >= 500) {
      this.currentFps = (this.fpsFrames * 1000) / elapsed;
      this.fpsFrames = 0;
      this.fpsWindowStart = nowMs;
    }
    return this.currentFps;
  }

  get measuredFps(): number {
    return this.currentFps;
  }

  /**
   * Computes how many emulation or rewind steps to run for a rAF tick at `nowMs`.
   * Runs at exact native speed on 60 Hz, 120 Hz, 144 Hz, and VRR monitors without drift.
   */
  tick(nowMs: number): TickPlan {
    const period = this.framePeriodMs;

    if (this.lastTimestampMs === null) {
      this.lastTimestampMs = nowMs;
      // Prime first frame immediately for snappy startup
      return {
        action: this.config.rewind !== "off" ? "rewind" : "forward",
        steps: 1,
        skipVideoSteps: 0,
        muteAudio: this.config.rewind !== "off" || this.config.fastForward !== "off",
      };
    }

    let dt = nowMs - this.lastTimestampMs;
    this.lastTimestampMs = nowMs;

    // Guard against negative timestamps or tab-background stalls (> 100 ms)
    if (dt < 0) dt = 0;
    const maxAccum = period * (this.config.maxFramesPerTick + 0.5);
    if (dt > 100) {
      dt = period;
    }

    // Rewind mode: 1x or 2x reverse playback with audio muted
    if (this.config.rewind !== "off") {
      this.accumulatorMs = Math.min(this.accumulatorMs + dt, maxAccum);
      let baseSteps = 0;
      while (this.accumulatorMs >= period && baseSteps < this.config.maxFramesPerTick) {
        this.accumulatorMs -= period;
        baseSteps++;
      }
      if (baseSteps === 0) {
        return { action: "idle", steps: 0, skipVideoSteps: 0, muteAudio: true };
      }
      const mult = this.config.rewind === "2x" ? 2 : 1;
      return {
        action: "rewind",
        steps: baseSteps * mult,
        skipVideoSteps: 0,
        muteAudio: true,
      };
    }

    // Fast-Forward uncapped mode: burst up to 8 frames/tick (render last only), audio muted
    if (this.config.fastForward === "uncapped") {
      this.accumulatorMs = 0;
      const steps = this.emaWorkerMs > 4 ? 4 : 8;
      return {
        action: "forward",
        steps,
        skipVideoSteps: steps - 1,
        muteAudio: true,
      };
    }

    // Fast-Forward 2x / 4x mode
    if (this.config.fastForward === "2x" || this.config.fastForward === "4x") {
      const mult = this.config.fastForward === "4x" ? 4 : 2;
      this.accumulatorMs = Math.min(this.accumulatorMs + dt * mult, period * mult * 2);
      let steps = 0;
      const cap = Math.max(this.config.maxFramesPerTick * mult, mult);
      while (this.accumulatorMs >= period && steps < cap) {
        this.accumulatorMs -= period;
        steps++;
      }
      if (steps === 0) {
        return { action: "idle", steps: 0, skipVideoSteps: 0, muteAudio: true };
      }
      return {
        action: "forward",
        steps,
        skipVideoSteps: Math.max(0, steps - 1),
        muteAudio: true,
      };
    }

    // Normal 1x pacing with spiral-of-death cap (maxFramesPerTick = 2)
    this.accumulatorMs = Math.min(this.accumulatorMs + dt, maxAccum);
    let steps = 0;
    while (this.accumulatorMs >= period && steps < this.config.maxFramesPerTick) {
      this.accumulatorMs -= period;
      steps++;
    }

    if (steps === 0) {
      return { action: "idle", steps: 0, skipVideoSteps: 0, muteAudio: false };
    }

    // Optional Auto-Frameskip: skip video on catch-up frames when lagging behind budget
    const skipVideoSteps =
      this.config.autoFrameskip && steps > 1 && this.emaWorkerMs > period * 0.65
        ? steps - 1
        : 0;

    return {
      action: "forward",
      steps,
      skipVideoSteps,
      muteAudio: false,
    };
  }
}
