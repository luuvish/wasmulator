// SPDX-License-Identifier: MIT
// Multi-tab OPFS exclusive lock guard via BroadcastChannel("wasmulator-opfs-locks")
// plus NoModificationAllowedError detection fallback for non-destructive Read-Only mode.

export const OPFS_LOCK_CHANNEL_NAME = "wasmulator-opfs-locks";

export interface OpfsLockChannelLike {
  postMessage(message: unknown): void;
  addEventListener(type: "message", listener: (ev: MessageEvent) => void): void;
  removeEventListener(type: "message", listener: (ev: MessageEvent) => void): void;
  close(): void;
}

export type OpfsLockStatus = "owned" | "read-only-conflict" | "released";

export interface OpfsLockState {
  readonly resourceKey: string;
  readonly status: OpfsLockStatus;
  readonly conflictOwnerTabId?: string;
  readonly reason?: string;
}

interface LockWireMessage {
  type: "probe" | "held" | "acquire" | "conflict" | "release";
  resourceKey: string;
  tabId: string;
  targetTabId?: string;
}

export function isOpfsLockError(err: unknown): boolean {
  if (!err || typeof err !== "object") return false;
  const e = err as { name?: string; message?: string };
  if (e.name === "NoModificationAllowedError") return true;
  if (typeof e.message === "string" && e.message.includes("NoModificationAllowedError")) {
    return true;
  }
  return false;
}

/**
 * Coordinates exclusive OPFS save/storage locks across browser tabs.
 * Never silently overwrites or discards saves when another tab holds the lock;
 * instead transitions cleanly into Read-Only Conflict mode until the user claims the lock.
 */
export class OpfsLockManager {
  readonly tabId: string;
  private readonly channel: OpfsLockChannelLike | null;
  private readonly ownedKeys = new Set<string>();
  private readonly conflicts = new Map<string, OpfsLockState>();
  private readonly listeners = new Set<(state: OpfsLockState) => void>();
  private readonly onMessageBound: (ev: MessageEvent) => void;

  constructor(
    channelFactory?: () => OpfsLockChannelLike | null,
    tabId = `tab-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
  ) {
    this.tabId = tabId;
    if (channelFactory) {
      this.channel = channelFactory();
    } else if (typeof BroadcastChannel !== "undefined") {
      this.channel = new BroadcastChannel(OPFS_LOCK_CHANNEL_NAME);
    } else {
      this.channel = null;
    }

    this.onMessageBound = (ev: MessageEvent) => this.handleMessage(ev.data as LockWireMessage);
    this.channel?.addEventListener("message", this.onMessageBound);
  }

  onChange(listener: (state: OpfsLockState) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  /**
   * Probes other tabs over BroadcastChannel for `probeTimeoutMs` before acquiring.
   * If another tab answers `held` or `conflict`, returns `read-only-conflict` safely.
   */
  async acquire(resourceKey: string, probeTimeoutMs = 60): Promise<OpfsLockState> {
    if (this.ownedKeys.has(resourceKey)) {
      return { resourceKey, status: "owned" };
    }

    if (!this.channel) {
      this.ownedKeys.add(resourceKey);
      this.conflicts.delete(resourceKey);
      const state: OpfsLockState = { resourceKey, status: "owned" };
      this.emit(state);
      return state;
    }

    let conflictingOwner: string | null = null;
    const probeListener = (ev: MessageEvent): void => {
      const msg = ev.data as LockWireMessage | undefined;
      if (!msg || msg.tabId === this.tabId || msg.resourceKey !== resourceKey) return;
      if (msg.type === "held" || msg.type === "conflict") {
        conflictingOwner = msg.tabId;
      }
    };

    this.channel.addEventListener("message", probeListener);
    this.channel.postMessage({
      type: "probe",
      resourceKey,
      tabId: this.tabId,
    } satisfies LockWireMessage);

    await new Promise<void>((resolve) => setTimeout(resolve, probeTimeoutMs));
    this.channel.removeEventListener("message", probeListener);

    if (conflictingOwner) {
      const state: OpfsLockState = {
        resourceKey,
        status: "read-only-conflict",
        conflictOwnerTabId: conflictingOwner,
        reason: `Active in another browser tab (${conflictingOwner}). Opened in safe Read-Only mode.`,
      };
      this.conflicts.set(resourceKey, state);
      this.emit(state);
      return state;
    }

    this.ownedKeys.add(resourceKey);
    this.conflicts.delete(resourceKey);
    this.channel.postMessage({
      type: "acquire",
      resourceKey,
      tabId: this.tabId,
    } satisfies LockWireMessage);

    const state: OpfsLockState = { resourceKey, status: "owned" };
    this.emit(state);
    return state;
  }

  /**
   * Hard fallback invoked when `createSyncAccessHandle()` throws `NoModificationAllowedError`.
   */
  markSyncHandleConflict(resourceKey: string, reason?: string): OpfsLockState {
    this.ownedKeys.delete(resourceKey);
    const state: OpfsLockState = {
      resourceKey,
      status: "read-only-conflict",
      reason:
        reason ??
        "OPFS exclusive file lock (NoModificationAllowedError) held by another tab. Running in safe Read-Only mode.",
    };
    this.conflicts.set(resourceKey, state);
    this.emit(state);
    return state;
  }

  isReadOnly(resourceKey: string): boolean {
    return this.conflicts.get(resourceKey)?.status === "read-only-conflict";
  }

  hasAnyConflict(): boolean {
    return this.conflicts.size > 0;
  }

  getConflictingKeys(): string[] {
    return Array.from(this.conflicts.keys());
  }

  getFirstConflict(): OpfsLockState | null {
    for (const state of this.conflicts.values()) {
      return state;
    }
    return null;
  }

  getState(resourceKey: string): OpfsLockState {
    if (this.ownedKeys.has(resourceKey)) {
      return { resourceKey, status: "owned" };
    }
    return (
      this.conflicts.get(resourceKey) ?? {
        resourceKey,
        status: "released",
      }
    );
  }

  release(resourceKey: string): void {
    const wasOwned = this.ownedKeys.delete(resourceKey);
    this.conflicts.delete(resourceKey);
    if (wasOwned) {
      this.channel?.postMessage({
        type: "release",
        resourceKey,
        tabId: this.tabId,
      } satisfies LockWireMessage);
      this.emit({ resourceKey, status: "released" });
    }
  }

  releaseAll(): void {
    for (const key of Array.from(this.ownedKeys)) {
      this.release(key);
    }
  }

  dispose(): void {
    this.releaseAll();
    this.channel?.removeEventListener("message", this.onMessageBound);
    this.channel?.close();
    this.listeners.clear();
  }

  private handleMessage(msg: LockWireMessage | undefined): void {
    if (!msg || msg.tabId === this.tabId) return;

    if (msg.type === "probe" && this.ownedKeys.has(msg.resourceKey)) {
      this.channel?.postMessage({
        type: "held",
        resourceKey: msg.resourceKey,
        tabId: this.tabId,
        targetTabId: msg.tabId,
      } satisfies LockWireMessage);
    } else if (msg.type === "acquire" && this.ownedKeys.has(msg.resourceKey)) {
      this.channel?.postMessage({
        type: "conflict",
        resourceKey: msg.resourceKey,
        tabId: this.tabId,
        targetTabId: msg.tabId,
      } satisfies LockWireMessage);
    } else if (msg.type === "conflict" && msg.targetTabId === this.tabId) {
      this.ownedKeys.delete(msg.resourceKey);
      const state: OpfsLockState = {
        resourceKey: msg.resourceKey,
        status: "read-only-conflict",
        conflictOwnerTabId: msg.tabId,
        reason: `Lock conflict detected with tab ${msg.tabId}. Switched to safe Read-Only mode.`,
      };
      this.conflicts.set(msg.resourceKey, state);
      this.emit(state);
    } else if (msg.type === "release" && this.conflicts.has(msg.resourceKey)) {
      const state: OpfsLockState = {
        resourceKey: msg.resourceKey,
        status: "released",
        reason: "Other tab released the lock. Click 'Claim Lock' to re-enable saving.",
      };
      this.conflicts.delete(msg.resourceKey);
      this.emit(state);
    }
  }

  private emit(state: OpfsLockState): void {
    for (const listener of this.listeners) {
      listener(state);
    }
  }
}
