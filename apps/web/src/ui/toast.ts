// SPDX-License-Identifier: MIT
// Lightweight Vanilla DOM toast manager for non-blocking warnings, shader fallback notices, and status updates.

export type ToastSeverity = "info" | "warn" | "error";

export class ToastManager {
  private readonly container: HTMLElement;

  constructor(parent: HTMLElement) {
    this.container = document.createElement("div");
    this.container.className = "wmul-toast-stack";
    this.container.setAttribute("role", "status");
    this.container.setAttribute("aria-live", "polite");
    parent.appendChild(this.container);
  }

  show(message: string, severity: ToastSeverity = "info", durationMs = 4500): void {
    const toast = document.createElement("div");
    toast.className = `wmul-toast wmul-toast--${severity}`;
    toast.textContent = message;

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "wmul-toast-close";
    closeBtn.setAttribute("aria-label", "Dismiss notification");
    closeBtn.textContent = "×";
    closeBtn.addEventListener("click", () => toast.remove());
    toast.appendChild(closeBtn);

    this.container.appendChild(toast);

    if (durationMs > 0) {
      setTimeout(() => {
        toast.classList.add("is-fading");
        setTimeout(() => toast.remove(), 220);
      }, durationMs);
    }
  }
}
