// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import test from "node:test";
import {
  BLOCK_CACHE_CHUNK_BYTES,
  FileReaderSyncBlockDevice,
  MemoryBlockDevice,
  selectMediaBackingStrategy,
  SMALL_MEDIA_MEMORY_LIMIT_BYTES,
  WorkerBlockStorageBridge,
} from "../src/storage/block-storage.js";
import { DebouncedFlushController } from "../src/storage/debounced-flush.js";
import {
  isOpfsLockError,
  OpfsLockManager,
  type OpfsLockChannelLike,
} from "../src/storage/opfs-lock.js";

test("BlockStorage selects RAM for <=64 MiB and FileReaderSync for >64 MiB with 64 KiB LRU chunk reads", () => {
  assert.equal(selectMediaBackingStrategy(SMALL_MEDIA_MEMORY_LIMIT_BYTES), "memory");
  assert.equal(selectMediaBackingStrategy(SMALL_MEDIA_MEMORY_LIMIT_BYTES + 1), "file-reader-sync");

  // Fake 192 KiB file spanning 3 x 64 KiB blocks
  const backing = new Uint8Array(BLOCK_CACHE_CHUNK_BYTES * 3);
  for (let i = 0; i < backing.length; i++) backing[i] = (i * 13 + 7) & 0xff;

  let readCalls = 0;
  const fakeBlob = {
    size: backing.byteLength,
    slice(start = 0, end = backing.byteLength) {
      return { _slice: backing.subarray(start, end) } as unknown as Blob;
    },
  };
  const fakeReader = {
    readAsArrayBuffer(blob: Blob): ArrayBuffer {
      readCalls++;
      const view = (blob as unknown as { _slice: Uint8Array })._slice;
      return view.slice().buffer;
    },
  };

  const dev = new FileReaderSyncBlockDevice("big.iso", fakeBlob, fakeReader);
  const bridge = new WorkerBlockStorageBridge();
  bridge.mount(0, dev);

  // Read across boundary between block 0 and block 1
  const out = new Uint8Array(128);
  const n = bridge.read(0, BLOCK_CACHE_CHUNK_BYTES - 32, out);
  assert.equal(n, 128);
  assert.deepEqual(out, backing.subarray(BLOCK_CACHE_CHUNK_BYTES - 32, BLOCK_CACHE_CHUNK_BYTES + 96));
  assert.equal(readCalls, 2);

  // Repeat read hits LRU cache with 0 additional FileReaderSync reads
  const out2 = new Uint8Array(128);
  bridge.read(0, BLOCK_CACHE_CHUNK_BYTES - 32, out2);
  assert.equal(readCalls, 2);
  assert.deepEqual(out2, out);

  // MemoryBlockDevice read/write check
  const mem = new MemoryBlockDevice("save.ram", new Uint8Array(256), true);
  bridge.mount(1, mem);
  assert.equal(bridge.write(1, 10, new Uint8Array([1, 2, 3, 4])), 4);
  const check = new Uint8Array(4);
  bridge.read(1, 10, check);
  assert.deepEqual(check, new Uint8Array([1, 2, 3, 4]));
});

test("DebouncedFlushController coalesces dirty writes and flushes immediately on pause/pagehide", async () => {
  const reasons: string[] = [];
  const ctrl = new DebouncedFlushController((reason) => {
    reasons.push(reason);
  }, 80);

  ctrl.markDirty();
  ctrl.markDirty();
  assert.equal(ctrl.getStatus().dirty, true);
  assert.equal(reasons.length, 0);

  // Immediate flush on pause cancels pending debounce timer
  await ctrl.flushNow("pause");
  assert.deepEqual(reasons, ["pause"]);
  assert.equal(ctrl.getStatus().dirty, false);

  // Debounced auto-flush fires after idle window
  ctrl.markDirty();
  await new Promise((r) => setTimeout(r, 120));
  assert.deepEqual(reasons, ["pause", "debounce-2s"]);
  ctrl.dispose();
});

test("OpfsLockManager detects multi-tab BroadcastChannel conflicts and NoModificationAllowedError", async () => {
  // In-memory BroadcastChannel bus connecting two simulated browser tabs
  const peers = new Set<(ev: MessageEvent) => void>();
  const makeChannel = (): OpfsLockChannelLike => {
    const localListeners = new Set<(ev: MessageEvent) => void>();
    return {
      postMessage(msg: unknown) {
        for (const fn of peers) {
          if (!localListeners.has(fn)) {
            setTimeout(() => fn({ data: msg } as MessageEvent), 0);
          }
        }
      },
      addEventListener(_type, listener) {
        localListeners.add(listener);
        peers.add(listener);
      },
      removeEventListener(_type, listener) {
        localListeners.delete(listener);
        peers.delete(listener);
      },
      close() {
        for (const fn of localListeners) peers.delete(fn);
        localListeners.clear();
      },
    };
  };

  const tab1 = new OpfsLockManager(makeChannel, "tab-1");
  const tab2 = new OpfsLockManager(makeChannel, "tab-2");

  const s1 = await tab1.acquire("nes-game", 25);
  assert.equal(s1.status, "owned");

  // Second tab opening same resource receives non-destructive read-only conflict
  const s2 = await tab2.acquire("nes-game", 25);
  assert.equal(s2.status, "read-only-conflict");
  assert.equal(tab2.isReadOnly("nes-game"), true);

  // Tab 1 closes/releases -> Tab 2 can claim lock cleanly
  tab1.release("nes-game");
  await new Promise((r) => setTimeout(r, 15));
  const s2Reclaim = await tab2.acquire("nes-game", 25);
  assert.equal(s2Reclaim.status, "owned");
  assert.equal(tab2.isReadOnly("nes-game"), false);

  // NoModificationAllowedError detection fallback
  assert.equal(isOpfsLockError({ name: "NoModificationAllowedError" }), true);
  assert.equal(isOpfsLockError(new Error("something else")), false);
  const conflictState = tab2.markSyncHandleConflict("nes-game");
  assert.equal(conflictState.status, "read-only-conflict");

  tab1.dispose();
  tab2.dispose();
});
