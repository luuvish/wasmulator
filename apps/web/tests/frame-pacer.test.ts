// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import { FramePacer } from "../src/pacing/frame-pacer.js";

test("FramePacer tracks native NES 60.0988 Hz accurately on 60/120/144 Hz displays", () => {
  for (const refreshHz of [60, 120, 144]) {
    const pacer = new FramePacer({
      nativeFpsNum: 39375000,
      nativeFpsDen: 655171,
      maxFramesPerTick: 2,
    });
    const tickDt = 1000 / refreshHz;
    let totalEmulated = 0;
    let now = 0;
    // Simulate 2 seconds
    const ticks = refreshHz * 2;
    for (let i = 0; i < ticks; i++) {
      const plan = pacer.tick(now);
      assert.ok(plan.steps <= 2, `steps (${plan.steps}) exceeded max_frames_per_tick=2`);
      totalEmulated += plan.steps;
      now += tickDt;
    }
    // Native NES runs ~120.2 frames in 2 seconds (allow +/- 2 frames for startup priming)
    assert.ok(
      totalEmulated >= 119 && totalEmulated <= 122,
      `refresh ${refreshHz}Hz produced ${totalEmulated} frames in 2s`,
    );
  }
});

test("FramePacer enforces max_frames_per_tick=2 spiral-of-death cap and Auto-Frameskip", () => {
  const pacer = new FramePacer({ maxFramesPerTick: 2, autoFrameskip: true });
  pacer.tick(0);
  // Simulate slow worker exceeding budget
  for (let i = 0; i < 20; i++) pacer.recordWorkerMs(14.5);

  const catchUp = pacer.tick(55); // > 3 native periods
  assert.equal(catchUp.steps, 2);
  assert.equal(catchUp.skipVideoSteps, 1);
  assert.equal(catchUp.muteAudio, false);

  // Tab background spike (> 100ms) is clamped cleanly to 1 period instead of stalling
  const afterTabReturn = pacer.tick(5000);
  assert.ok(afterTabReturn.steps <= 2);
});

test("FramePacer supports Fast-Forward (2x/4x/uncapped) and Rewind (1x/2x) with audio muted", () => {
  const pacer = new FramePacer();
  pacer.tick(0);

  pacer.updateConfig({ fastForward: "2x" });
  const ff2 = pacer.tick(16.7);
  assert.equal(ff2.action, "forward");
  assert.equal(ff2.steps, 2);
  assert.equal(ff2.muteAudio, true);

  pacer.updateConfig({ fastForward: "4x" });
  const ff4 = pacer.tick(33.4);
  assert.equal(ff4.steps, 4);
  assert.equal(ff4.muteAudio, true);

  pacer.updateConfig({ fastForward: "uncapped" });
  const ffMax = pacer.tick(50.1);
  assert.ok(ffMax.steps >= 4);
  assert.equal(ffMax.muteAudio, true);

  pacer.updateConfig({ fastForward: "off", rewind: "2x" });
  const rw2 = pacer.tick(66.8);
  assert.equal(rw2.action, "rewind");
  assert.equal(rw2.steps, 2);
  assert.equal(rw2.muteAudio, true);
});

test("AppShell startLoop guards workerClient.isBusy before pacer.tick so transient worker stalls never drop frames", () => {
  // 1. Verify AppShell.startLoop checks workerClient.isBusy strictly BEFORE pacer.tick(nowMs)
  const appShellSrc = readFileSync(resolve(process.cwd(), "src/ui/app-shell.ts"), "utf8");
  const loopStart = appShellSrc.indexOf("private startLoop()");
  assert.ok(loopStart >= 0, "startLoop() not found in app-shell.ts");
  const loopBody = appShellSrc.slice(loopStart, loopStart + 1000);
  const busyIdx = loopBody.indexOf("this.workerClient.isBusy");
  const tickIdx = loopBody.indexOf("this.pacer.tick(nowMs)");
  assert.ok(busyIdx > 0 && tickIdx > 0, "startLoop() must check workerClient.isBusy and call pacer.tick(nowMs)");
  assert.ok(busyIdx < tickIdx, "workerClient.isBusy guard must run BEFORE pacer.tick(nowMs)");

  // 2. Simulate 2 seconds of NDS (59.8261 Hz) on 60 Hz & 120 Hz rAF with periodic 19 ms worker spikes
  for (const refreshHz of [60, 120]) {
    const pacer = new FramePacer({
      nativeFpsNum: 33513982,
      nativeFpsDen: 560190,
      maxFramesPerTick: 2,
    });
    const tickDt = 1000 / refreshHz;
    let workerBusyUntilMs = -1;
    let dispatchedFrames = 0;
    let skippedBusyTicks = 0;
    let dispatchCount = 0;

    for (let i = 0; i < refreshHz * 2; i++) {
      const nowMs = i * tickDt;
      const isBusy = nowMs < workerBusyUntilMs;
      if (isBusy) {
        // Guard: skip pacer.tick(nowMs) so elapsed time is retained for the next rAF
        skippedBusyTicks++;
        continue;
      }
      const plan = pacer.tick(nowMs);
      if (plan.action === "idle" || plan.steps <= 0) continue;
      dispatchedFrames += plan.steps;
      dispatchCount++;
      // Every 6th dispatch takes 19 ms (exceeding one 16.67 ms 60 Hz rAF tick)
      const workerDurationMs = dispatchCount % 6 === 0 ? 19.0 : 3.5;
      workerBusyUntilMs = nowMs + workerDurationMs;
    }

    assert.ok(skippedBusyTicks > 0, `refresh ${refreshHz}Hz should encounter busy ticks`);
    // Native NDS runs ~119.65 frames in 2 seconds; busy guard must preserve full speed without drops
    assert.ok(
      dispatchedFrames >= 118 && dispatchedFrames <= 122,
      `refresh ${refreshHz}Hz with busy guard dispatched ${dispatchedFrames} frames in 2s (expected ~120)`,
    );
  }
});
