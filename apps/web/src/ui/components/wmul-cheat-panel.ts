// SPDX-License-Identifier: MIT
// <wmul-cheat-panel> Web Component: Cheat code list (Raw / Game Genie / GameShark / PAR / ARDS / CWCheat) + interactive RAM search.

import { getCheatFormatHint, getCheatPlaceholder } from "../../abi/cheats.js";
import type { CheatEntry, RamSearchHit, RamSearchOp, SystemSlug } from "../../abi/types.js";

export class WmulCheatPanelElement extends HTMLElement {
  private systemSlug: SystemSlug = "nes";
  private cheats: CheatEntry[] = [];
  private hits: RamSearchHit[] = [];
  private candidateCount = 0;
  private searchRegionId = 0;

  connectedCallback(): void {
    this.render();
  }

  setSystemSlug(systemSlug: SystemSlug): void {
    if (this.systemSlug === systemSlug) return;
    this.systemSlug = systemSlug;
    this.searchRegionId = 0;
    this.hits = [];
    this.candidateCount = 0;
    this.render();
  }

  getSearchRegionId(): number {
    return this.searchRegionId;
  }

  setSearchRegionId(regionId: number): void {
    const norm = regionId === 1 || regionId === 2 ? regionId : 0;
    if (this.searchRegionId === norm) return;
    this.searchRegionId = norm;
    this.hits = [];
    this.candidateCount = 0;
    this.render();
  }

  updateCheats(cheats: CheatEntry[]): void {
    this.cheats = cheats;
    this.render();
  }

  updateSearchResults(hits: RamSearchHit[], candidateCount: number): void {
    this.hits = hits;
    this.candidateCount = candidateCount;
    this.render();
  }

  private emit<T>(name: string, detail?: T): void {
    this.dispatchEvent(new CustomEvent(name, { detail, bubbles: true }));
  }

  private render(): void {
    const formatHint = getCheatFormatHint(this.systemSlug);
    const codePlaceholder = getCheatPlaceholder(this.systemSlug);
    const cheatListHtml =
      this.cheats.length === 0
        ? `<p class="wmul-hint" data-el="cheat-format-hint">No active cheats. ${formatHint}</p>`
        : this.cheats
            .map(
              (c) => `
              <div class="wmul-slot-row">
                <label class="wmul-check">
                  <input type="checkbox" data-cheat-toggle="${c.id}" ${c.enabled ? "checked" : ""} />
                  <span><strong>${c.name}</strong> <code>${c.code}</code></span>
                </label>
                <button type="button" class="wmul-btn wmul-btn--danger" data-cheat-del="${c.id}">×</button>
              </div>
            `,
            )
            .join("");

    const ramSearchEmptyHint =
      this.systemSlug === "pce"
        ? "Run a search to inspect live PCE / SuperGrafx work RAM ($2000–$3FFF / 0x0000–0x1FFF; mock core stores P1 X/Y at $0000/$0001)."
        : this.systemSlug === "md"
          ? "Run a search to inspect live Mega Drive 68k Work RAM ($FF0000–$FFFFFF / 0x0000–0xFFFF; mock core stores P1 X/Y at $0000/$0001)."
          : this.systemSlug === "sms"
            ? "Run a search to inspect live SMS / Game Gear 8 KiB Z80 Work RAM ($C000–$DFFF / 0x0000–0x1FFF; mock core stores P1 X/Y at $0000/$0001)."
            : this.systemSlug === "x68k"
              ? "Run a search to inspect live X68000 (24-bit $000000–$BFFFFF) / X68030 (32-bit $01000000+) Main RAM (mock core stores P1 X/Y at $000000/$000001)."
              : this.systemSlug === "pc98"
                ? "Run a search to inspect live PC-9801 / PC-9821 20-bit Conventional RAM ($00000–$9FFFF) & Extended RAM (mock core stores P1 X/Y at $00000/$00001)."
                : this.systemSlug === "n64"
                  ? "Run a search to inspect live N64 4/8 MiB RDRAM (0x80000000–0x807FFFFF; mock core stores P1 X/Y at $000000/$000001)."
                  : this.systemSlug === "dc"
                    ? "Run a search to inspect live Dreamcast 16 MiB SH-4 Main RAM (0x8C000000–0x8CFFFFFF; mock core stores P1 X/Y at $000000/$000001)."
                    : this.systemSlug === "saturn"
                      ? "Run a search to inspect live Sega Saturn 2 MiB SH-2 Work RAM (0x06000000–0x060FFFFF High + 0x00200000–0x002FFFFF Low; mock core stores P1 X/Y at $000000/$000001)."
                      : this.systemSlug === "32x"
                        ? "Run a search to inspect live Sega 32X 68k Work RAM ($FF0000–$FFFFFF) & SH-2 SDRAM (mock core stores P1 X/Y at $0000/$0001)."
                        : this.systemSlug === "neogeo"
                          ? "Run a search to inspect live Neo Geo 64 KiB 68k Work RAM ($100000–$10FFFF / 0x0000–0xFFFF; mock core stores P1 X/Y at $0000/$0001)."
                          : this.systemSlug === "cps"
                            ? "Run a search to inspect live CPS-1 / CPS-2 64 KiB 68k Work RAM ($FF0000–$FFFFFF / 0x0000–0xFFFF; mock core stores P1 X/Y at $0000/$0001)."
                            : this.systemSlug === "ws"
                              ? "Run a search to inspect live WonderSwan / Color Internal RAM ($0000–$FFFF: 16 KiB Mono / 64 KiB Color; mock core stores P1 X/Y at $0000/$0001)."
                              : this.systemSlug === "ngp"
                                ? "Run a search to inspect live Neo Geo Pocket 12 KiB Main RAM ($004000–$006FFF / 0x0000–0x2FFF; mock core stores P1 X/Y at $0000/$0001)."
                                : this.systemSlug === "vb"
                                  ? "Run a search to inspect live Virtual Boy 64 KiB Work RAM ($05000000–$0500FFFF / 0x0000–0xFFFF; mock core stores P1 X/Y at $0000/$0001)."
                                  : this.systemSlug === "dos"
                                    ? "Run a search to inspect live MS-DOS Conventional (640 KiB) & Extended RAM ($000000–$3FFFFFF; mock core stores P1 X/Y at $000000/$000001)."
                                    : this.systemSlug === "fmtowns"
                                      ? "Run a search to inspect live FM Towns 2–32 MiB Main RAM ($000000–$1FFFFFF; mock core stores P1 X/Y at $000000/$000001)."
                                      : this.systemSlug === "mcd"
                                        ? "Run a search to inspect live Mega-CD Main 68k WRAM ($FF0000–$FFFFFF / MAIN:/WRAM:), Sub 68k PRG-RAM (PRG:000000), & Shared Word RAM (WORD:000000)."
                                        : this.systemSlug === "c64"
                                          ? "Run a search to inspect live C64 64 KiB Main RAM ($0000–$FFFF; supports RAM:AAAA:VV & POKE <addr>,<val>; mock core stores P1 X/Y at $0000/$0001)."
                                          : this.systemSlug === "amiga"
                                            ? "Run a search to inspect live Amiga Chip ($000000–$1FFFFF), Fast ($200000–$9FFFFF), & Slow ($C00000–$D7FFFF) RAM (CHIP:/FAST:/SLOW:/24-bit AR; mock core stores P1 X/Y at $000000/$000001)."
                                            : this.systemSlug === "coleco"
                                              ? "Run a search to inspect live ColecoVision Z80 RAM ($6000–$7FFF base 1 KiB + optional 32 KiB SGM; supports RAM:/SGM:AAAA:VV & ROM:AAAA:VV[:CC]; mock core stores P1 X/Y at $0000/$0001)."
                                              : this.systemSlug === "atari"
                                                ? "Run a search to inspect live Atari 2600 RIOT (128B $0080–$00FF) / 7800 Work RAM (4 KiB $1800–$27FF) & Cart RAM (CART:/EXRAM:AAAA:VV; mock core stores P1 X/Y at $0000/$0001)."
                                                : this.systemSlug === "lynx"
                                                  ? "Run a search to inspect live Atari Lynx 64 KiB 65SC02 Main RAM ($0000–$FFFF; supports AAAA:VV, RAM:AAAA:VV, & ROM:AAAAAA:VV[:CC]; mock core stores P1 X/Y at $0000/$0001)."
                                                  : "Run a search to inspect live guest RAM (mock core stores P1 X/Y at $0000/$0001).";

    const addrPadWidth =
      this.systemSlug === "x68k" ||
      this.systemSlug === "n64" ||
      this.systemSlug === "dc" ||
      this.systemSlug === "saturn" ||
      this.systemSlug === "dos" ||
      this.systemSlug === "fmtowns" ||
      this.systemSlug === "mcd" ||
      this.systemSlug === "amiga"
        ? 6
        : this.systemSlug === "pc98"
          ? 5
          : 4;
    const formatAddr = (addr: number): string => {
      if (this.systemSlug === "amiga") {
        const prefix =
          this.searchRegionId === 1 ? "FAST:" : this.searchRegionId === 2 ? "SLOW:" : "CHIP:";
        const phys =
          this.searchRegionId === 1
            ? 0x200000 + addr
            : this.searchRegionId === 2
              ? 0xc00000 + addr
              : addr;
        return `${prefix}$${phys.toString(16).toUpperCase().padStart(6, "0")}`;
      }
      return `$${addr.toString(16).toUpperCase().padStart(addr > 0xffffff ? 8 : addr > 0xfffff && this.systemSlug === "pc98" ? 6 : addrPadWidth, "0")}`;
    };

    const amigaRegionSelectHtml =
      this.systemSlug === "amiga"
        ? `
        <div class="wmul-row wmul-mt">
          <select class="wmul-select" data-el="search-region" aria-label="Amiga RAM Region">
            <option value="0" ${this.searchRegionId === 0 ? "selected" : ""}>Chip RAM ($000000–$1FFFFF)</option>
            <option value="1" ${this.searchRegionId === 1 ? "selected" : ""}>Fast RAM ($200000–$9FFFFF)</option>
            <option value="2" ${this.searchRegionId === 2 ? "selected" : ""}>Slow RAM ($C00000–$D7FFFF)</option>
          </select>
        </div>`
        : "";

    const hitsHtml =
      this.hits.length === 0
        ? `<p class="wmul-hint">${ramSearchEmptyHint}</p>`
        : `<div class="wmul-ram-table">
            ${this.hits
              .slice(0, 20)
              .map(
                (h) => `
                <div class="wmul-ram-row">
                  <code>${formatAddr(h.addr)}</code>
                  <span>Now: <strong>${h.value}</strong> (0x${h.value.toString(16).toUpperCase().padStart(2, "0")})</span>
                  <span>Prev: ${h.previous}</span>
                  <button type="button" class="wmul-btn" data-ram-freeze="${h.addr}" data-ram-val="${h.value}">Freeze</button>
                </div>
              `,
              )
              .join("")}
          </div>`;

    this.innerHTML = `
      <section class="wmul-panel">
        <h3 class="wmul-panel-title">Universal Cheat Engine</h3>
        <form class="wmul-cheat-form" data-el="add-form">
          <input type="text" class="wmul-input" placeholder="${codePlaceholder}" data-el="code" required />
          <input type="text" class="wmul-input" placeholder="Label (optional)" data-el="name" />
          <button type="submit" class="wmul-btn wmul-btn--accent">Add</button>
        </form>
        ${this.cheats.length > 0 ? `<p class="wmul-hint wmul-mt" data-el="cheat-format-hint">${formatHint}</p>` : ""}
        <div class="wmul-mt">${cheatListHtml}</div>

        <hr class="wmul-sep" />
        <div class="wmul-panel-head">
          <h4>Interactive RAM Search</h4>
          <span class="wmul-hint">${this.candidateCount} matches</span>
        </div>
        ${amigaRegionSelectHtml}
        <div class="wmul-row">
          <select class="wmul-select" data-el="search-op">
            <option value="exact">Exact Value</option>
            <option value="changed">Changed</option>
            <option value="unchanged">Unchanged</option>
            <option value="increased">Increased</option>
            <option value="decreased">Decreased</option>
            <option value="lt">Less Than</option>
            <option value="gt">Greater Than</option>
          </select>
          <input type="number" class="wmul-input wmul-input--sm" min="0" max="255" value="0" data-el="search-val" />
        </div>
        <div class="wmul-row wmul-mt">
          <button type="button" class="wmul-btn wmul-btn--accent" data-el="search-run">Filter</button>
          <button type="button" class="wmul-btn" data-el="search-reset">Reset Search</button>
        </div>
        <div class="wmul-mt">${hitsHtml}</div>
      </section>
    `;

    this.querySelector<HTMLFormElement>('[data-el="add-form"]')?.addEventListener("submit", (ev) => {
      ev.preventDefault();
      const code = this.querySelector<HTMLInputElement>('[data-el="code"]')?.value ?? "";
      const name = this.querySelector<HTMLInputElement>('[data-el="name"]')?.value ?? "";
      this.emit("wmul:cheat-add", { code, name });
    });

    this.querySelectorAll<HTMLInputElement>("[data-cheat-toggle]").forEach((cb) => {
      cb.addEventListener("change", () =>
        this.emit("wmul:cheat-toggle", { id: cb.dataset.cheatToggle, enabled: cb.checked }),
      );
    });
    this.querySelectorAll<HTMLButtonElement>("[data-cheat-del]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:cheat-delete", { id: btn.dataset.cheatDel }),
      );
    });

    this.querySelector<HTMLSelectElement>('[data-el="search-region"]')?.addEventListener(
      "change",
      (ev) => {
        const nextRegion = Number((ev.target as HTMLSelectElement).value) || 0;
        this.searchRegionId = nextRegion === 1 || nextRegion === 2 ? nextRegion : 0;
        this.hits = [];
        this.candidateCount = 0;
        this.render();
      },
    );

    this.querySelector('[data-el="search-run"]')?.addEventListener("click", () => {
      const op = (this.querySelector<HTMLSelectElement>('[data-el="search-op"]')?.value ??
        "exact") as RamSearchOp;
      const targetValue = Number(
        this.querySelector<HTMLInputElement>('[data-el="search-val"]')?.value ?? 0,
      );
      this.emit("wmul:ram-search", {
        op,
        targetValue,
        reset: false,
        ...(this.systemSlug === "amiga" ? { regionId: this.searchRegionId } : {}),
      });
    });

    this.querySelector('[data-el="search-reset"]')?.addEventListener("click", () => {
      const op = (this.querySelector<HTMLSelectElement>('[data-el="search-op"]')?.value ??
        "exact") as RamSearchOp;
      const targetValue = Number(
        this.querySelector<HTMLInputElement>('[data-el="search-val"]')?.value ?? 0,
      );
      this.emit("wmul:ram-search", {
        op,
        targetValue,
        reset: true,
        ...(this.systemSlug === "amiga" ? { regionId: this.searchRegionId } : {}),
      });
    });

    this.querySelectorAll<HTMLButtonElement>("[data-ram-freeze]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const addr = Number(btn.dataset.ramFreeze ?? 0);
        const val = Number(btn.dataset.ramVal ?? 0);
        const hexVal = val.toString(16).toUpperCase().padStart(2, "0");
        if (this.systemSlug === "amiga") {
          const tag =
            this.searchRegionId === 1 ? "FAST" : this.searchRegionId === 2 ? "SLOW" : "CHIP";
          const physAddr =
            this.searchRegionId === 1
              ? 0x200000 + addr
              : this.searchRegionId === 2
                ? 0xc00000 + addr
                : addr;
          const hexAddr = physAddr.toString(16).toUpperCase().padStart(6, "0");
          this.emit("wmul:cheat-add", {
            code: `${tag}:${hexAddr}:${hexVal}`,
            name: `Freeze ${tag}:$${hexAddr}`,
          });
          return;
        }
        const width =
          addr > 0xffffff
            ? 8
            : this.systemSlug === "x68k" ||
                this.systemSlug === "n64" ||
                this.systemSlug === "dc" ||
                this.systemSlug === "saturn" ||
                this.systemSlug === "dos" ||
                this.systemSlug === "fmtowns" ||
                this.systemSlug === "mcd"
              ? 6
              : 4;
        const hexAddr = addr.toString(16).toUpperCase().padStart(width, "0");
        const hexCode = `${hexAddr}:${hexVal}`;
        this.emit("wmul:cheat-add", { code: hexCode, name: `Freeze $${hexAddr}` });
      });
    });
  }
}

if (typeof customElements !== "undefined" && !customElements.get("wmul-cheat-panel")) {
  customElements.define("wmul-cheat-panel", WmulCheatPanelElement);
}
