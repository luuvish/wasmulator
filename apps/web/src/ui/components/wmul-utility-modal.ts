// SPDX-License-Identifier: MIT
// <wmul-utility-modal> Web Component & pure testable state controller for PSP `sceUtility`
// dialogs: SaveData (Load / Save / Delete confirmation & slot selection), MsgDialog (OK / Yes / No),
// and On-Screen Keyboard (OSK text entry). Pure Vanilla TypeScript with zero UI frameworks.

import type {
  PspUtilityDialogRequest,
  PspUtilityDialogResponse,
} from "../../abi/types.js";

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtSize(bytes?: number): string {
  if (bytes === undefined || bytes <= 0) return "";
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}

/**
 * Pure deterministic state machine for PSP `sceUtility` dialogs (testable directly in Node).
 */
export class PspUtilityModalController {
  private active: PspUtilityDialogRequest | null = null;
  private readonly queue: PspUtilityDialogRequest[] = [];
  private selectedSaveSlot = "";
  private oskText = "";
  private readonly onResponse?: (res: PspUtilityDialogResponse) => void;

  constructor(onResponse?: (res: PspUtilityDialogResponse) => void) {
    this.onResponse = onResponse;
  }

  open(request: PspUtilityDialogRequest): void {
    if (this.active) {
      if (this.active.requestId === request.requestId) return;
      this.queue.push(request);
      return;
    }
    this.activate(request);
  }

  getActiveRequest(): PspUtilityDialogRequest | null {
    return this.active;
  }

  getPendingCount(): number {
    return (this.active ? 1 : 0) + this.queue.length;
  }

  getSelectedSaveSlot(): string {
    return this.selectedSaveSlot;
  }

  setSelectedSaveSlot(slot: string): void {
    this.selectedSaveSlot = slot;
  }

  getOskText(): string {
    return this.oskText;
  }

  setOskText(raw: string): string {
    if (this.active?.kind === "osk") {
      const limit = Math.max(1, this.active.maxLength | 0);
      this.oskText = raw.slice(0, limit);
    } else {
      this.oskText = raw;
    }
    return this.oskText;
  }

  confirm(override?: { selectedSlot?: string; text?: string }): PspUtilityDialogResponse | null {
    const cur = this.active;
    if (!cur) return null;

    let res: PspUtilityDialogResponse;
    if (cur.kind === "savedata") {
      res = {
        requestId: cur.requestId,
        kind: "savedata",
        status: "confirmed",
        selectedSlot: override?.selectedSlot ?? (this.selectedSaveSlot || cur.saveName),
      };
    } else if (cur.kind === "msgdialog") {
      res = {
        requestId: cur.requestId,
        kind: "msgdialog",
        status: cur.options === "yes-no" ? "yes" : "confirmed",
      };
    } else {
      const limit = Math.max(1, cur.maxLength | 0);
      const finalText = (override?.text ?? this.oskText).slice(0, limit);
      res = {
        requestId: cur.requestId,
        kind: "osk",
        status: "confirmed",
        text: finalText,
      };
    }

    this.completeAndAdvance(res);
    return res;
  }

  respondNo(): PspUtilityDialogResponse | null {
    const cur = this.active;
    if (!cur) return null;
    const res: PspUtilityDialogResponse = {
      requestId: cur.requestId,
      kind: cur.kind,
      status: cur.kind === "msgdialog" && cur.options === "yes-no" ? "no" : "cancelled",
    };
    this.completeAndAdvance(res);
    return res;
  }

  cancel(): PspUtilityDialogResponse | null {
    const cur = this.active;
    if (!cur) return null;
    const res: PspUtilityDialogResponse = {
      requestId: cur.requestId,
      kind: cur.kind,
      status: "cancelled",
    };
    this.completeAndAdvance(res);
    return res;
  }

  clear(): void {
    this.active = null;
    this.queue.length = 0;
    this.selectedSaveSlot = "";
    this.oskText = "";
  }

  private activate(req: PspUtilityDialogRequest): void {
    this.active = req;
    if (req.kind === "savedata") {
      this.selectedSaveSlot = req.existingSlots?.[0] ?? req.saveName;
      this.oskText = "";
    } else if (req.kind === "osk") {
      this.selectedSaveSlot = "";
      this.oskText = req.initialText.slice(0, Math.max(1, req.maxLength | 0));
    } else {
      this.selectedSaveSlot = "";
      this.oskText = "";
    }
  }

  private completeAndAdvance(res: PspUtilityDialogResponse): void {
    const next = this.queue.shift() ?? null;
    if (next) {
      this.activate(next);
    } else {
      this.active = null;
      this.selectedSaveSlot = "";
      this.oskText = "";
    }
    this.onResponse?.(res);
  }
}

const HtmlElementBase: typeof HTMLElement =
  typeof HTMLElement !== "undefined"
    ? HTMLElement
    : (class {} as unknown as typeof HTMLElement);

export class WmulUtilityModalElement extends HtmlElementBase {
  private readonly ctrl = new PspUtilityModalController((res) => {
    this.dispatchEvent(new CustomEvent("wmul:psp-utility-response", { detail: res, bubbles: true }));
    this.render();
  });

  private keyHandler: ((ev: KeyboardEvent) => void) | null = null;

  connectedCallback(): void {
    this.render();
    this.keyHandler = (ev: KeyboardEvent) => {
      if (!this.ctrl.getActiveRequest()) return;
      if (ev.code === "Escape") {
        ev.preventDefault();
        this.ctrl.cancel();
      }
    };
    window.addEventListener("keydown", this.keyHandler);
  }

  disconnectedCallback(): void {
    if (this.keyHandler) {
      window.removeEventListener("keydown", this.keyHandler);
      this.keyHandler = null;
    }
  }

  openRequest(request: PspUtilityDialogRequest): void {
    this.ctrl.open(request);
    this.render();
  }

  clear(): void {
    this.ctrl.clear();
    this.render();
  }

  getActiveRequest(): PspUtilityDialogRequest | null {
    return this.ctrl.getActiveRequest();
  }

  private render(): void {
    const req = this.ctrl.getActiveRequest();
    if (!req) {
      this.innerHTML = "";
      this.hidden = true;
      return;
    }

    this.hidden = false;

    if (req.kind === "savedata") {
      const modeLabel =
        req.mode === "load" || req.mode === "list-load"
          ? "Load SaveData"
          : req.mode === "delete"
            ? "Delete SaveData"
            : "Save SaveData";
      const slots = req.existingSlots && req.existingSlots.length > 0 ? req.existingSlots : [req.saveName];
      const slotSelectHtml =
        slots.length > 1
          ? `
            <div class="wmul-field">
              <label for="wmul-util-slot">Memory Stick Slot (<code>ms0:/PSP/SAVEDATA/</code>)</label>
              <select id="wmul-util-slot" class="wmul-select" data-el="util-slot">
                ${slots
                  .map(
                    (s) =>
                      `<option value="${escapeHtml(s)}" ${s === this.ctrl.getSelectedSaveSlot() ? "selected" : ""}>${escapeHtml(s)}</option>`,
                  )
                  .join("")}
              </select>
            </div>
          `
          : `<p class="wmul-hint">Slot: <code>ms0:/PSP/SAVEDATA/${escapeHtml(req.saveName)}</code>${req.dataSizeBytes ? ` · ${fmtSize(req.dataSizeBytes)}` : ""}</p>`;

      this.innerHTML = `
        <div class="wmul-modal-backdrop" role="presentation">
          <div class="wmul-modal-card" role="dialog" aria-modal="true" aria-labelledby="wmul-util-title">
            <div class="wmul-panel-head">
              <h3 id="wmul-util-title" class="wmul-panel-title">${escapeHtml(req.title || modeLabel)}</h3>
              <span class="wmul-badge">${modeLabel}</span>
            </div>
            <p class="wmul-modal-subtitle"><strong>${escapeHtml(req.gameTitle)}</strong></p>
            ${slotSelectHtml}
            <p class="wmul-modal-body">${escapeHtml(req.detail)}</p>
            <div class="wmul-modal-actions">
              <button type="button" class="wmul-btn" data-util-action="cancel">Cancel</button>
              <button type="button" class="wmul-btn ${req.mode === "delete" ? "wmul-btn--danger" : "wmul-btn--accent"}" data-util-action="confirm">
                ${req.mode === "delete" ? "Delete" : "Confirm"}
              </button>
            </div>
          </div>
        </div>
      `;

      this.querySelector<HTMLSelectElement>('[data-el="util-slot"]')?.addEventListener("change", (ev) => {
        this.ctrl.setSelectedSaveSlot((ev.target as HTMLSelectElement).value);
      });
    } else if (req.kind === "msgdialog") {
      const buttonsHtml =
        req.options === "yes-no"
          ? `
              <button type="button" class="wmul-btn" data-util-action="cancel">Cancel</button>
              <button type="button" class="wmul-btn" data-util-action="no">No</button>
              <button type="button" class="wmul-btn wmul-btn--accent" data-util-action="confirm">Yes</button>
            `
          : `
              <button type="button" class="wmul-btn" data-util-action="cancel">Cancel</button>
              <button type="button" class="wmul-btn wmul-btn--accent" data-util-action="confirm">OK</button>
            `;

      this.innerHTML = `
        <div class="wmul-modal-backdrop" role="presentation">
          <div class="wmul-modal-card" role="dialog" aria-modal="true" aria-labelledby="wmul-util-title">
            <div class="wmul-panel-head">
              <h3 id="wmul-util-title" class="wmul-panel-title">${escapeHtml(req.title || "System Message")}</h3>
              <span class="wmul-badge">sceUtilityMsgDialog</span>
            </div>
            <p class="wmul-modal-body">${escapeHtml(req.message)}</p>
            <div class="wmul-modal-actions">${buttonsHtml}</div>
          </div>
        </div>
      `;
    } else {
      const maxLen = Math.max(1, req.maxLength | 0);
      const curText = this.ctrl.getOskText();
      this.innerHTML = `
        <div class="wmul-modal-backdrop" role="presentation">
          <div class="wmul-modal-card" role="dialog" aria-modal="true" aria-labelledby="wmul-util-title">
            <div class="wmul-panel-head">
              <h3 id="wmul-util-title" class="wmul-panel-title">${escapeHtml(req.title || "On-Screen Keyboard")}</h3>
              <span class="wmul-badge">sceUtilityOsk</span>
            </div>
            <form data-el="osk-form">
              <div class="wmul-field">
                <label for="wmul-osk-input">${escapeHtml(req.prompt || "Enter text")}</label>
                <input
                  id="wmul-osk-input"
                  type="text"
                  class="wmul-input"
                  maxlength="${maxLen}"
                  value="${escapeHtml(curText)}"
                  data-el="osk-input"
                  autocomplete="off"
                />
                <span class="wmul-hint"><strong data-el="osk-count">${curText.length}</strong> / ${maxLen} characters</span>
              </div>
              <div class="wmul-modal-actions">
                <button type="button" class="wmul-btn" data-util-action="cancel">Cancel</button>
                <button type="submit" class="wmul-btn wmul-btn--accent">Confirm</button>
              </div>
            </form>
          </div>
        </div>
      `;

      const inputEl = this.querySelector<HTMLInputElement>('[data-el="osk-input"]');
      const countEl = this.querySelector<HTMLElement>('[data-el="osk-count"]');
      inputEl?.addEventListener("input", () => {
        const clamped = this.ctrl.setOskText(inputEl.value);
        if (countEl) countEl.textContent = String(clamped.length);
      });
      this.querySelector<HTMLFormElement>('[data-el="osk-form"]')?.addEventListener("submit", (ev) => {
        ev.preventDefault();
        this.ctrl.confirm({ text: inputEl?.value ?? this.ctrl.getOskText() });
      });
      inputEl?.focus();
    }

    this.querySelector('[data-util-action="confirm"]')?.addEventListener("click", () => {
      this.ctrl.confirm();
    });
    this.querySelector('[data-util-action="no"]')?.addEventListener("click", () => {
      this.ctrl.respondNo();
    });
    this.querySelector('[data-util-action="cancel"]')?.addEventListener("click", () => {
      this.ctrl.cancel();
    });
  }
}

if (typeof customElements !== "undefined" && !customElements.get("wmul-utility-modal")) {
  customElements.define("wmul-utility-modal", WmulUtilityModalElement);
}
