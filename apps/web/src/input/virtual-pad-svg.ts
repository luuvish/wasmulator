// SPDX-License-Identifier: MIT
// Original neutral MIT SVG virtual touch controller generator derived dynamically from
// SystemDescriptor.inputPorts. Contains ZERO hardware vendor logos, wordmarks, or
// trademarked geometric button glyphs.

import type { SystemDescriptor } from "../abi/types.js";

export interface VirtualPadHitRect {
  readonly id: string;
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

/** Non-overlapping D-pad touch hit boxes inside the 160x160 SVG coordinate space. */
export const DPAD_HIT_RECTS: readonly VirtualPadHitRect[] = [
  { id: "UP", x: 56, y: 10, width: 48, height: 46 },
  { id: "DOWN", x: 56, y: 104, width: 48, height: 46 },
  { id: "LEFT", x: 10, y: 56, width: 46, height: 48 },
  { id: "RIGHT", x: 104, y: 56, width: 46, height: 48 },
];

export interface VirtualPadButtonSpec {
  readonly id: string;
  readonly label: string;
  readonly cx: number;
  readonly cy: number;
  readonly r: number;
}

export interface VirtualPadLayout {
  readonly systemName: string;
  readonly hasShoulders: boolean;
  readonly actionButtons: readonly VirtualPadButtonSpec[];
  readonly centerButtons: readonly string[];
}

export function deriveVirtualPadLayout(descriptor: SystemDescriptor): VirtualPadLayout {
  const port0 = descriptor.inputPorts.find((p) => p.device.kind === "gamepad");
  const btns = port0 && port0.device.kind === "gamepad" ? port0.device.buttons : ["A", "B", "SELECT", "START"];
  const has = (name: string): boolean => btns.includes(name);

  const hasShoulders = has("L") || has("R");
  const actionButtons: VirtualPadButtonSpec[] = [];

  if (has("N") && has("S") && has("E") && has("W")) {
    // Neutral directional compass labels (N/S/E/W) — strictly zero trademarked glyphs
    actionButtons.push(
      { id: "N", label: "N", cx: 80, cy: 36, r: 22 },
      { id: "S", label: "S", cx: 80, cy: 124, r: 22 },
      { id: "W", label: "W", cx: 36, cy: 80, r: 22 },
      { id: "E", label: "E", cx: 124, cy: 80, r: 22 },
    );
  } else if (has("X") && has("Y")) {
    actionButtons.push(
      { id: "X", label: "X", cx: 80, cy: 36, r: 22 },
      { id: "B", label: "B", cx: 80, cy: 124, r: 22 },
      { id: "Y", label: "Y", cx: 36, cy: 80, r: 22 },
      { id: "A", label: "A", cx: 124, cy: 80, r: 22 },
    );
  } else {
    actionButtons.push(
      { id: "B", label: "B", cx: 52, cy: 96, r: 28 },
      { id: "A", label: "A", cx: 118, cy: 66, r: 28 },
    );
  }

  const centerButtons: string[] = [];
  if (has("SELECT")) centerButtons.push("SELECT");
  if (has("START")) centerButtons.push("START");

  return {
    systemName: descriptor.displayName,
    hasShoulders,
    actionButtons,
    centerButtons,
  };
}

/**
 * Generates clean, original, neutral MIT SVG markup for the virtual touch controller.
 */
export function renderVirtualPadSvgMarkup(descriptor: SystemDescriptor): string {
  const layout = deriveVirtualPadLayout(descriptor);

  const actionSvg = layout.actionButtons
    .map(
      (b) => `
      <g class="vpad-btn" data-btn="${b.id}" role="button" aria-label="${b.label}">
        <circle cx="${b.cx}" cy="${b.cy}" r="${b.r}" class="vpad-btn-bg" />
        <text x="${b.cx}" y="${b.cy + 5}" text-anchor="middle" class="vpad-btn-label">${b.label}</text>
      </g>`,
    )
    .join("");

  const shouldersHtml = layout.hasShoulders
    ? `<div class="vpad-shoulders">
        <button type="button" class="vpad-pill" data-btn="L" aria-label="Left Shoulder">L</button>
        <button type="button" class="vpad-pill" data-btn="R" aria-label="Right Shoulder">R</button>
      </div>`
    : "";

  const centerHtml = layout.centerButtons
    .map(
      (b) =>
        `<button type="button" class="vpad-pill" data-btn="${b}" aria-label="${b}">${b === "SELECT" ? "SEL" : b}</button>`,
    )
    .join("");

  const dpadHitsSvg = DPAD_HIT_RECTS.map(
    (r) =>
      `<rect x="${r.x}" y="${r.y}" width="${r.width}" height="${r.height}" rx="8" class="vpad-hit" data-btn="${r.id}" aria-label="${r.id}" />`,
  ).join("\n        ");

  return `
    ${shouldersHtml}
    <div class="vpad-main-row">
      <svg class="vpad-dpad" viewBox="0 0 160 160" width="144" height="144" aria-label="Directional Pad">
        <rect x="56" y="10" width="48" height="140" rx="10" class="vpad-cross-base" />
        <rect x="10" y="56" width="140" height="48" rx="10" class="vpad-cross-base" />
        <circle cx="80" cy="80" r="14" class="vpad-cross-hub" />
        ${dpadHitsSvg}
        <polygon points="80,22 70,38 90,38" class="vpad-arrow" />
        <polygon points="80,138 70,122 90,122" class="vpad-arrow" />
        <polygon points="22,80 38,70 38,90" class="vpad-arrow" />
        <polygon points="138,80 122,70 122,90" class="vpad-arrow" />
      </svg>
      <div class="vpad-center">${centerHtml}</div>
      <svg class="vpad-actions" viewBox="0 0 160 160" width="144" height="144" aria-label="Action Buttons">
        ${actionSvg}
      </svg>
    </div>
  `;
}

/**
 * Binds multi-touch PointerEvents on a rendered virtual touch pad container.
 */
export function bindVirtualPadPointerEvents(
  container: HTMLElement,
  onButtonChange: (button: string, pressed: boolean) => void,
): () => void {
  const activePointers = new Map<number, string>();

  const releasePointer = (pointerId: number): void => {
    const prevBtn = activePointers.get(pointerId);
    if (prevBtn) {
      activePointers.delete(pointerId);
      // Release only if no other finger holds the same button
      const stillHeld = Array.from(activePointers.values()).includes(prevBtn);
      if (!stillHeld) {
        onButtonChange(prevBtn, false);
        container
          .querySelectorAll(`[data-btn="${prevBtn}"]`)
          .forEach((el) => el.classList.remove("is-pressed"));
      }
    }
  };

  const resolveBtn = (target: EventTarget | null): string | null => {
    if (!(target instanceof Element)) return null;
    const hit = target.closest("[data-btn]");
    return hit?.getAttribute("data-btn") ?? null;
  };

  const onDown = (ev: PointerEvent): void => {
    const btn = resolveBtn(ev.target);
    if (!btn) return;
    ev.preventDefault();
    activePointers.set(ev.pointerId, btn);
    onButtonChange(btn, true);
    container
      .querySelectorAll(`[data-btn="${btn}"]`)
      .forEach((el) => el.classList.add("is-pressed"));
  };

  const onMove = (ev: PointerEvent): void => {
    if (!activePointers.has(ev.pointerId)) return;
    const el = document.elementFromPoint(ev.clientX, ev.clientY);
    const btn = resolveBtn(el);
    const prev = activePointers.get(ev.pointerId);
    if (btn && btn !== prev) {
      releasePointer(ev.pointerId);
      activePointers.set(ev.pointerId, btn);
      onButtonChange(btn, true);
      container
        .querySelectorAll(`[data-btn="${btn}"]`)
        .forEach((node) => node.classList.add("is-pressed"));
    }
  };

  const onUp = (ev: PointerEvent): void => {
    releasePointer(ev.pointerId);
  };

  container.addEventListener("pointerdown", onDown);
  container.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
  window.addEventListener("pointercancel", onUp);

  return () => {
    container.removeEventListener("pointerdown", onDown);
    container.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
    window.removeEventListener("pointercancel", onUp);
    for (const id of Array.from(activePointers.keys())) {
      releasePointer(id);
    }
  };
}
