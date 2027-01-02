// SPDX-License-Identifier: MIT
// Original neutral MIT SVG virtual touch controller generator derived dynamically from
// SystemDescriptor.inputPorts. Supports D-Pad, neutral compass face buttons (N/S/E/W), A/B/X/Y
// (plus angled A/B handheld layout with L/R shoulders for GBA), PCE 2-button & 6-button layouts
// (I-VI + Select/Run), Start/Select/Home/Hold pills, and a responsive SVG Analog Thumbstick for PSP.
// Contains ZERO hardware vendor logos, wordmarks, or trademarked geometric button glyphs.

import type {
  AtariActiveModel,
  AtariControllerMode,
  ColecoControllerMode,
  LynxEffectiveOrientation,
  McdPadMode,
  MdPadMode,
  NeoGeoMachineMode,
  PcePadMode,
  SaturnPadMode,
  Sega32xPadMode,
  SmsProfile,
  SystemDescriptor,
  X68kJoypadMode,
} from "../abi/types.js";

export interface VirtualPadOptions {
  readonly pcePadMode?: PcePadMode;
  readonly mdPadMode?: MdPadMode;
  readonly mcdPadMode?: McdPadMode;
  readonly sega32xPadMode?: Sega32xPadMode;
  readonly saturnPadMode?: SaturnPadMode;
  readonly smsProfile?: SmsProfile;
  readonly x68kJoypadMode?: X68kJoypadMode;
  readonly neogeoMachineMode?: NeoGeoMachineMode;
  readonly wsVertical?: boolean;
  readonly amigaCd32Pad?: boolean;
  readonly colecoController?: ColecoControllerMode;
  readonly colecoKeypadOpen?: boolean;
  readonly atariController?: AtariControllerMode;
  readonly atariActiveModel?: AtariActiveModel;
  readonly lynxOrientation?: LynxEffectiveOrientation;
}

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

export interface VirtualPadDpadSpec {
  readonly up: string;
  readonly down: string;
  readonly left: string;
  readonly right: string;
  readonly label: string;
  readonly showButtonLabels?: boolean;
  readonly placement?: "left" | "right";
}

export interface VirtualPadLayout {
  readonly systemName: string;
  readonly hasShoulders: boolean;
  readonly hasL2R2: boolean;
  readonly hasZTrigger?: boolean;
  readonly shoulderLeftId: string;
  readonly shoulderRightId: string;
  readonly hasAnalogStick: boolean;
  readonly hasRightAnalogStick: boolean;
  readonly octagonalGate?: boolean;
  readonly dpadStyle?: "cross" | "thumbstick-8way";
  readonly adaptiveClass?: string;
  readonly hasColecoKeypad?: boolean;
  readonly colecoKeypadOpen?: boolean;
  readonly primaryDpad?: VirtualPadDpadSpec;
  readonly secondaryDpad?: VirtualPadDpadSpec;
  readonly actionButtons: readonly VirtualPadButtonSpec[];
  readonly centerButtons: readonly string[];
}

export function deriveVirtualPadLayout(
  descriptor: SystemDescriptor,
  options?: VirtualPadOptions,
): VirtualPadLayout {
  const port0 = descriptor.inputPorts.find((p) => p.device.kind === "gamepad");
  const btns = port0 && port0.device.kind === "gamepad" ? port0.device.buttons : ["A", "B", "SELECT", "START"];
  const axes = port0 && port0.device.kind === "gamepad" ? port0.device.axes : [];
  const has = (name: string): boolean => btns.includes(name);

  const isPce = descriptor.slug === "pce" || (has("I") && has("II") && has("RUN"));
  if (isPce) {
    const mode: PcePadMode = options?.pcePadMode === "6-button" ? "6-button" : "2-button";
    const actionButtons: VirtualPadButtonSpec[] =
      mode === "6-button"
        ? [
            { id: "IV", label: "IV", cx: 30, cy: 52, r: 20 },
            { id: "V", label: "V", cx: 80, cy: 52, r: 20 },
            { id: "VI", label: "VI", cx: 130, cy: 52, r: 20 },
            { id: "III", label: "III", cx: 30, cy: 108, r: 20 },
            { id: "II", label: "II", cx: 80, cy: 108, r: 20 },
            { id: "I", label: "I", cx: 130, cy: 108, r: 20 },
          ]
        : [
            { id: "II", label: "II", cx: 52, cy: 96, r: 28 },
            { id: "I", label: "I", cx: 118, cy: 66, r: 28 },
          ];
    const centerButtons: string[] = [];
    if (has("SELECT")) centerButtons.push("SELECT");
    if (has("RUN")) centerButtons.push("RUN");
    return {
      systemName: descriptor.displayName,
      hasShoulders: false,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: false,
      hasRightAnalogStick: false,
      actionButtons,
      centerButtons,
    };
  }

  if (descriptor.slug === "neogeo") {
    const centerButtons =
      options?.neogeoMachineMode === "mvs"
        ? ["SELECT", "COIN", "START", "SERVICE", "TEST"]
        : ["SELECT", "COIN", "START"];
    return {
      systemName: descriptor.displayName,
      hasShoulders: false,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: false,
      hasRightAnalogStick: false,
      actionButtons: [
        { id: "A", label: "A", cx: 24, cy: 114, r: 18 },
        { id: "B", label: "B", cx: 60, cy: 86, r: 18 },
        { id: "C", label: "C", cx: 98, cy: 64, r: 18 },
        { id: "D", label: "D", cx: 138, cy: 52, r: 18 },
      ],
      centerButtons,
    };
  }

  if (descriptor.slug === "cps") {
    return {
      systemName: descriptor.displayName,
      hasShoulders: false,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: false,
      hasRightAnalogStick: false,
      actionButtons: [
        { id: "LP", label: "LP", cx: 30, cy: 52, r: 20 },
        { id: "MP", label: "MP", cx: 80, cy: 52, r: 20 },
        { id: "HP", label: "HP", cx: 130, cy: 52, r: 20 },
        { id: "LK", label: "LK", cx: 30, cy: 108, r: 20 },
        { id: "MK", label: "MK", cx: 80, cy: 108, r: 20 },
        { id: "HK", label: "HK", cx: 130, cy: 108, r: 20 },
      ],
      centerButtons: ["COIN", "START"],
    };
  }

  if (descriptor.slug === "ws") {
    const vertical = Boolean(options?.wsVertical);
    return {
      systemName: descriptor.displayName,
      hasShoulders: false,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: false,
      hasRightAnalogStick: false,
      adaptiveClass: vertical ? "vpad-ws--vertical" : "vpad-ws--horizontal",
      primaryDpad: {
        up: "X1",
        down: "X3",
        left: "X4",
        right: "X2",
        label: "X-Pad (X1–X4)",
        showButtonLabels: true,
      },
      secondaryDpad: {
        up: "Y1",
        down: "Y3",
        left: "Y4",
        right: "Y2",
        label: "Y-Pad (Y1–Y4)",
        showButtonLabels: true,
        placement: vertical ? "right" : "left",
      },
      actionButtons: [
        { id: "B", label: "B", cx: 52, cy: 96, r: 28 },
        { id: "A", label: "A", cx: 118, cy: 66, r: 28 },
      ],
      centerButtons: ["START"],
    };
  }

  if (descriptor.slug === "ngp") {
    return {
      systemName: descriptor.displayName,
      hasShoulders: false,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: false,
      hasRightAnalogStick: false,
      dpadStyle: "thumbstick-8way",
      actionButtons: [
        { id: "A", label: "A", cx: 52, cy: 96, r: 28 },
        { id: "B", label: "B", cx: 118, cy: 66, r: 28 },
      ],
      centerButtons: ["OPTION"],
    };
  }

  if (descriptor.slug === "vb") {
    return {
      systemName: descriptor.displayName,
      hasShoulders: true,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: false,
      hasRightAnalogStick: false,
      primaryDpad: {
        up: "L_UP",
        down: "L_DOWN",
        left: "L_LEFT",
        right: "L_RIGHT",
        label: "Left D-Pad (L-Pad)",
      },
      secondaryDpad: {
        up: "R_UP",
        down: "R_DOWN",
        left: "R_LEFT",
        right: "R_RIGHT",
        label: "Right D-Pad (R-Pad)",
        placement: "right",
      },
      actionButtons: [
        { id: "B", label: "B", cx: 52, cy: 96, r: 26 },
        { id: "A", label: "A", cx: 118, cy: 66, r: 26 },
      ],
      centerButtons: ["SELECT", "START"],
    };
  }

  if (descriptor.slug === "saturn") {
    const mode: SaturnPadMode =
      options?.saturnPadMode === "3d-pad" ? "3d-pad" : "standard-6btn";
    return {
      systemName: descriptor.displayName,
      hasShoulders: true,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: mode === "3d-pad",
      hasRightAnalogStick: false,
      actionButtons: [
        { id: "X", label: "X", cx: 30, cy: 52, r: 20 },
        { id: "Y", label: "Y", cx: 80, cy: 52, r: 20 },
        { id: "Z", label: "Z", cx: 130, cy: 52, r: 20 },
        { id: "A", label: "A", cx: 30, cy: 108, r: 20 },
        { id: "B", label: "B", cx: 80, cy: 108, r: 20 },
        { id: "C", label: "C", cx: 130, cy: 108, r: 20 },
      ],
      centerButtons: has("START") ? ["START"] : [],
    };
  }

  if (descriptor.slug === "dos") {
    return {
      systemName: descriptor.displayName,
      hasShoulders: false,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: true,
      hasRightAnalogStick: false,
      actionButtons: [
        { id: "X", label: "X", cx: 80, cy: 36, r: 22 },
        { id: "B", label: "B", cx: 80, cy: 124, r: 22 },
        { id: "Y", label: "Y", cx: 36, cy: 80, r: 22 },
        { id: "A", label: "A", cx: 124, cy: 80, r: 22 },
      ],
      centerButtons: has("START") ? ["START"] : [],
    };
  }

  if (descriptor.slug === "fmtowns") {
    return {
      systemName: descriptor.displayName,
      hasShoulders: false,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: false,
      hasRightAnalogStick: false,
      actionButtons: [
        { id: "X", label: "X", cx: 30, cy: 52, r: 20 },
        { id: "Y", label: "Y", cx: 80, cy: 52, r: 20 },
        { id: "Z", label: "Z", cx: 130, cy: 52, r: 20 },
        { id: "A", label: "A", cx: 30, cy: 108, r: 20 },
        { id: "B", label: "B", cx: 80, cy: 108, r: 20 },
        { id: "C", label: "C", cx: 130, cy: 108, r: 20 },
      ],
      centerButtons: ["SELECT", "RUN"],
    };
  }

  if (descriptor.slug === "c64") {
    return {
      systemName: descriptor.displayName,
      hasShoulders: false,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: false,
      hasRightAnalogStick: false,
      actionButtons: [
        { id: "B", label: "2", cx: 50, cy: 98, r: 24 },
        { id: "A", label: "FIRE", cx: 114, cy: 66, r: 30 },
      ],
      centerButtons: [],
    };
  }

  if (descriptor.slug === "amiga") {
    if (options?.amigaCd32Pad) {
      return {
        systemName: descriptor.displayName,
        hasShoulders: true,
        hasL2R2: false,
        shoulderLeftId: "L",
        shoulderRightId: "R",
        hasAnalogStick: false,
        hasRightAnalogStick: false,
        actionButtons: [
          { id: "Y", label: "YEL", cx: 80, cy: 36, r: 22 },
          { id: "A", label: "RED", cx: 80, cy: 124, r: 22 },
          { id: "X", label: "GRN", cx: 36, cy: 80, r: 22 },
          { id: "B", label: "BLU", cx: 124, cy: 80, r: 22 },
        ],
        centerButtons: ["START"],
      };
    }
    return {
      systemName: descriptor.displayName,
      hasShoulders: false,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: false,
      hasRightAnalogStick: false,
      actionButtons: [
        { id: "B", label: "2", cx: 52, cy: 96, r: 26 },
        { id: "A", label: "FIRE", cx: 116, cy: 66, r: 28 },
      ],
      centerButtons: ["START"],
    };
  }

  if (descriptor.slug === "coleco") {
    const isSuperAction = options?.colecoController === "super-action";
    const actionButtons: VirtualPadButtonSpec[] = isSuperAction
      ? [
          { id: "FIRE_PURPLE", label: "PUR", cx: 80, cy: 34, r: 20 },
          { id: "FIRE_L", label: "L-F", cx: 34, cy: 86, r: 22 },
          { id: "FIRE_R", label: "R-F", cx: 126, cy: 86, r: 22 },
          { id: "FIRE_BLUE", label: "BLU", cx: 80, cy: 128, r: 20 },
        ]
      : [
          { id: "FIRE_L", label: "FIRE L", cx: 50, cy: 98, r: 26 },
          { id: "FIRE_R", label: "FIRE R", cx: 116, cy: 64, r: 26 },
        ];
    return {
      systemName: descriptor.displayName,
      hasShoulders: false,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: false,
      hasRightAnalogStick: false,
      hasColecoKeypad: true,
      colecoKeypadOpen: Boolean(options?.colecoKeypadOpen),
      actionButtons,
      centerButtons: [],
    };
  }

  if (descriptor.slug === "atari") {
    const ctrl = options?.atariController ?? "joystick";
    const is7800 = options?.atariActiveModel === "atari7800";
    if (ctrl === "paddle") {
      return {
        systemName: descriptor.displayName,
        hasShoulders: false,
        hasL2R2: false,
        shoulderLeftId: "L",
        shoulderRightId: "R",
        hasAnalogStick: true,
        hasRightAnalogStick: false,
        actionButtons: [
          { id: "B", label: "P2", cx: 50, cy: 98, r: 24 },
          { id: "A", label: "FIRE", cx: 114, cy: 66, r: 28 },
        ],
        centerButtons: ["SELECT", "START"],
      };
    }
    if (ctrl === "proline" || is7800) {
      return {
        systemName: descriptor.displayName,
        hasShoulders: false,
        hasL2R2: false,
        shoulderLeftId: "L",
        shoulderRightId: "R",
        hasAnalogStick: false,
        hasRightAnalogStick: false,
        actionButtons: [
          { id: "A", label: "L-F", cx: 52, cy: 96, r: 26 },
          { id: "B", label: "R-F", cx: 118, cy: 66, r: 26 },
        ],
        centerButtons: ["SELECT", "START"],
      };
    }
    return {
      systemName: descriptor.displayName,
      hasShoulders: false,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: false,
      hasRightAnalogStick: false,
      actionButtons: [{ id: "A", label: "FIRE", cx: 92, cy: 80, r: 34 }],
      centerButtons: ["SELECT", "START"],
    };
  }

  if (descriptor.slug === "lynx") {
    const ori = options?.lynxOrientation ?? "normal";
    const adaptiveClass =
      ori === "left-90"
        ? "vpad-lynx--left90"
        : ori === "right-90"
          ? "vpad-lynx--right90"
          : "vpad-lynx--normal";
    return {
      systemName: descriptor.displayName,
      hasShoulders: false,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: false,
      hasRightAnalogStick: false,
      adaptiveClass,
      actionButtons: [
        { id: "B", label: "B", cx: 52, cy: 96, r: 26 },
        { id: "A", label: "A", cx: 118, cy: 66, r: 28 },
      ],
      centerButtons: ["OPT1", "PAUSE", "OPT2"],
    };
  }

  const isMd =
    descriptor.slug === "md" ||
    descriptor.slug === "32x" ||
    descriptor.slug === "mcd" ||
    (has("C") && has("Z") && has("MODE"));
  if (isMd) {
    const rawMode =
      descriptor.slug === "32x"
        ? (options?.sega32xPadMode ?? options?.mdPadMode)
        : descriptor.slug === "mcd"
          ? (options?.mcdPadMode ?? options?.mdPadMode)
          : options?.mdPadMode;
    const mode: MdPadMode = rawMode === "3button" ? "3button" : "6button";
    const actionButtons: VirtualPadButtonSpec[] =
      mode === "6button"
        ? [
            { id: "X", label: "X", cx: 30, cy: 52, r: 20 },
            { id: "Y", label: "Y", cx: 80, cy: 52, r: 20 },
            { id: "Z", label: "Z", cx: 130, cy: 52, r: 20 },
            { id: "A", label: "A", cx: 30, cy: 108, r: 20 },
            { id: "B", label: "B", cx: 80, cy: 108, r: 20 },
            { id: "C", label: "C", cx: 130, cy: 108, r: 20 },
          ]
        : [
            { id: "A", label: "A", cx: 32, cy: 104, r: 22 },
            { id: "B", label: "B", cx: 80, cy: 84, r: 22 },
            { id: "C", label: "C", cx: 128, cy: 64, r: 22 },
          ];
    const centerButtons: string[] = [];
    if (mode === "6button" && has("MODE")) centerButtons.push("MODE");
    if (has("START")) centerButtons.push("START");
    return {
      systemName: descriptor.displayName,
      hasShoulders: false,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: false,
      hasRightAnalogStick: false,
      actionButtons,
      centerButtons,
    };
  }

  const isSms = descriptor.slug === "sms" || (has("1") && has("2"));
  if (isSms) {
    const actionButtons: VirtualPadButtonSpec[] = [
      { id: "1", label: "1", cx: 52, cy: 96, r: 28 },
      { id: "2", label: "2", cx: 118, cy: 66, r: 28 },
    ];
    const centerButtons: string[] = [];
    if (has("PAUSE") || has("START")) {
      centerButtons.push("PAUSE");
    }
    return {
      systemName: descriptor.displayName,
      hasShoulders: false,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: false,
      hasRightAnalogStick: false,
      actionButtons,
      centerButtons,
    };
  }

  if (descriptor.slug === "x68k") {
    const mode: X68kJoypadMode =
      options?.x68kJoypadMode === "atari-2btn" || options?.x68kJoypadMode === "cyberstick"
        ? options.x68kJoypadMode
        : "6-button";
    if (mode === "atari-2btn") {
      return {
        systemName: descriptor.displayName,
        hasShoulders: false,
        hasL2R2: false,
        shoulderLeftId: "L",
        shoulderRightId: "R",
        hasAnalogStick: false,
        hasRightAnalogStick: false,
        actionButtons: [
          { id: "B", label: "B", cx: 52, cy: 96, r: 28 },
          { id: "A", label: "A", cx: 118, cy: 66, r: 28 },
        ],
        centerButtons: ["SELECT", "START"],
      };
    }
    if (mode === "cyberstick") {
      return {
        systemName: descriptor.displayName,
        hasShoulders: true,
        hasL2R2: false,
        shoulderLeftId: "L",
        shoulderRightId: "R",
        hasAnalogStick: true,
        hasRightAnalogStick: true,
        actionButtons: [
          { id: "X", label: "X", cx: 80, cy: 36, r: 22 },
          { id: "B", label: "B", cx: 80, cy: 124, r: 22 },
          { id: "Y", label: "Y", cx: 36, cy: 80, r: 22 },
          { id: "A", label: "A", cx: 124, cy: 80, r: 22 },
        ],
        centerButtons: ["SELECT", "START"],
      };
    }
    // 6-button neutral grid (L/X/Y top row, A/B/R bottom row + SELECT/START/MODE pills)
    return {
      systemName: descriptor.displayName,
      hasShoulders: false,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: false,
      hasRightAnalogStick: false,
      actionButtons: [
        { id: "L", label: "L", cx: 30, cy: 52, r: 20 },
        { id: "X", label: "X", cx: 80, cy: 52, r: 20 },
        { id: "Y", label: "Y", cx: 130, cy: 52, r: 20 },
        { id: "A", label: "A", cx: 30, cy: 108, r: 20 },
        { id: "B", label: "B", cx: 80, cy: 108, r: 20 },
        { id: "R", label: "R", cx: 130, cy: 108, r: 20 },
      ],
      centerButtons: ["SELECT", "START", "MODE"],
    };
  }

  const isN64 =
    descriptor.slug === "n64" ||
    (has("C_UP") && has("C_DOWN") && has("C_LEFT") && has("C_RIGHT") && has("Z"));
  if (isN64) {
    return {
      systemName: descriptor.displayName,
      hasShoulders: true,
      hasL2R2: false,
      hasZTrigger: true,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: true,
      hasRightAnalogStick: false,
      octagonalGate: true,
      actionButtons: [
        { id: "B", label: "B", cx: 24, cy: 96, r: 19 },
        { id: "A", label: "A", cx: 56, cy: 126, r: 21 },
        { id: "C_UP", label: "CU", cx: 108, cy: 30, r: 16 },
        { id: "C_DOWN", label: "CD", cx: 108, cy: 94, r: 16 },
        { id: "C_LEFT", label: "CL", cx: 76, cy: 62, r: 16 },
        { id: "C_RIGHT", label: "CR", cx: 140, cy: 62, r: 16 },
      ],
      centerButtons: has("START") ? ["START"] : [],
    };
  }

  if (descriptor.slug === "dc") {
    return {
      systemName: descriptor.displayName,
      hasShoulders: true,
      hasL2R2: false,
      shoulderLeftId: "L",
      shoulderRightId: "R",
      hasAnalogStick: true,
      hasRightAnalogStick: false,
      actionButtons: [
        { id: "Y", label: "Y", cx: 80, cy: 36, r: 22 },
        { id: "A", label: "A", cx: 80, cy: 124, r: 22 },
        { id: "X", label: "X", cx: 36, cy: 80, r: 22 },
        { id: "B", label: "B", cx: 124, cy: 80, r: 22 },
      ],
      centerButtons: has("START") ? ["START"] : [],
    };
  }

  const hasShoulders = has("L") || has("R") || has("L1") || has("R1");
  const hasL2R2 = has("L2") || has("R2");
  const shoulderLeftId = has("L1") ? "L1" : "L";
  const shoulderRightId = has("R1") ? "R1" : "R";
  const hasAnalogStick = axes.length >= 2;
  const hasRightAnalogStick = axes.length >= 4;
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
  if (has("HOME")) centerButtons.push("HOME");
  if (has("SELECT")) centerButtons.push("SELECT");
  if (has("START")) centerButtons.push("START");
  if (has("HOLD")) centerButtons.push("HOLD");

  return {
    systemName: descriptor.displayName,
    hasShoulders,
    hasL2R2,
    shoulderLeftId,
    shoulderRightId,
    hasAnalogStick,
    hasRightAnalogStick,
    actionButtons,
    centerButtons,
  };
}

/**
 * Generates clean, original, neutral MIT SVG markup for the virtual touch controller.
 */
export function renderVirtualPadSvgMarkup(
  descriptor: SystemDescriptor,
  options?: VirtualPadOptions,
): string {
  const layout = deriveVirtualPadLayout(descriptor, options);

  const actionSvg = layout.actionButtons
    .map(
      (b) => `
      <g class="vpad-btn" data-btn="${b.id}" role="button" aria-label="${b.label}">
        <circle cx="${b.cx}" cy="${b.cy}" r="${b.r}" class="vpad-btn-bg" />
        <text x="${b.cx}" y="${b.cy + 5}" text-anchor="middle" class="vpad-btn-label${b.r <= 20 ? " vpad-btn-label--sm" : ""}">${b.label}</text>
      </g>`,
    )
    .join("");

  const shouldersHtml = layout.hasShoulders
    ? layout.hasL2R2
      ? `<div class="vpad-shoulders">
          <div class="vpad-shoulder-pair">
            <button type="button" class="vpad-pill" data-btn="L2" aria-label="Left Trigger L2">L2</button>
            <button type="button" class="vpad-pill" data-btn="${layout.shoulderLeftId}" aria-label="Left Shoulder ${layout.shoulderLeftId}">${layout.shoulderLeftId}</button>
          </div>
          <div class="vpad-shoulder-pair">
            <button type="button" class="vpad-pill" data-btn="${layout.shoulderRightId}" aria-label="Right Shoulder ${layout.shoulderRightId}">${layout.shoulderRightId}</button>
            <button type="button" class="vpad-pill" data-btn="R2" aria-label="Right Trigger R2">R2</button>
          </div>
        </div>`
      : layout.hasZTrigger
        ? `<div class="vpad-shoulders">
            <button type="button" class="vpad-pill" data-btn="${layout.shoulderLeftId}" aria-label="Left Shoulder">${layout.shoulderLeftId}</button>
            <button type="button" class="vpad-pill" data-btn="Z" aria-label="Z Trigger">Z</button>
            <button type="button" class="vpad-pill" data-btn="${layout.shoulderRightId}" aria-label="Right Shoulder">${layout.shoulderRightId}</button>
          </div>`
        : `<div class="vpad-shoulders">
            <button type="button" class="vpad-pill" data-btn="${layout.shoulderLeftId}" aria-label="Left Shoulder">${layout.shoulderLeftId}</button>
            <button type="button" class="vpad-pill" data-btn="${layout.shoulderRightId}" aria-label="Right Shoulder">${layout.shoulderRightId}</button>
          </div>`
    : "";

  const centerHtml = layout.centerButtons
    .map((b) => {
      const label =
        b === "SELECT"
          ? "SEL"
          : b === "HOME"
            ? "HOME"
            : b === "HOLD"
              ? "HOLD"
              : b === "START" && descriptor.slug === "atari"
                ? options?.atariActiveModel === "atari7800"
                  ? "PAUSE"
                  : "RESET"
                : b === "PAUSE"
                  ? descriptor.slug === "lynx"
                    ? "PAUSE"
                    : options?.smsProfile === "game-gear"
                      ? "START"
                      : "PAUSE/START"
                  : b;
      return `<button type="button" class="vpad-pill" data-btn="${b}" aria-label="${label}">${label}</button>`;
    })
    .join("");

  const colecoKeypadKeys: ReadonlyArray<readonly [string, string]> = [
    ["KEY_1", "1"],
    ["KEY_2", "2"],
    ["KEY_3", "3"],
    ["KEY_4", "4"],
    ["KEY_5", "5"],
    ["KEY_6", "6"],
    ["KEY_7", "7"],
    ["KEY_8", "8"],
    ["KEY_9", "9"],
    ["KEY_STAR", "*"],
    ["KEY_0", "0"],
    ["KEY_HASH", "#"],
  ];

  const colecoKeypadDrawerHtml = layout.hasColecoKeypad
    ? `
      <div class="vpad-coleco-keypad-wrap">
        <div class="vpad-coleco-keypad" data-el="coleco-keypad-drawer"${layout.colecoKeypadOpen ? "" : " hidden"}>
          <div class="vpad-keypad-grid" role="group" aria-label="ColecoVision 12-Key Numeric Keypad">
            ${colecoKeypadKeys
              .map(
                ([btnId, keyLabel]) =>
                  `<button type="button" class="vpad-keypad-key" data-btn="${btnId}" aria-label="Keypad ${keyLabel}">${keyLabel}</button>`,
              )
              .join("")}
          </div>
        </div>
        <button type="button" class="vpad-pill${layout.colecoKeypadOpen ? " is-pressed" : ""}" data-vpad-toggle="coleco-keypad" aria-expanded="${layout.colecoKeypadOpen ? "true" : "false"}" aria-label="Toggle 12-Key Numeric Keypad">12-Key</button>
      </div>`
    : "";

  const renderDpadSvg = (
    spec: VirtualPadDpadSpec,
    sizePx: number,
    style: "cross" | "thumbstick-8way" = "cross",
    extraClass = "",
  ): string => {
    const idByDir: Record<string, string> = {
      UP: spec.up,
      DOWN: spec.down,
      LEFT: spec.left,
      RIGHT: spec.right,
    };
    const hits = DPAD_HIT_RECTS.map((r) => {
      const btnId = idByDir[r.id] ?? r.id;
      return `<rect x="${r.x}" y="${r.y}" width="${r.width}" height="${r.height}" rx="8" class="vpad-hit" data-btn="${btnId}" aria-label="${btnId}" />`;
    }).join("\n        ");
    const ring =
      style === "thumbstick-8way"
        ? `<polygon points="104,12 148,56 148,104 104,148 56,148 12,104 12,56 56,12" class="vpad-stick-base" data-el="vpad-8way-gate" />`
        : "";
    const labels = spec.showButtonLabels
      ? `
          <text x="80" y="37" text-anchor="middle" class="vpad-btn-label vpad-btn-label--sm">${spec.up}</text>
          <text x="80" y="133" text-anchor="middle" class="vpad-btn-label vpad-btn-label--sm">${spec.down}</text>
          <text x="33" y="85" text-anchor="middle" class="vpad-btn-label vpad-btn-label--sm">${spec.left}</text>
          <text x="127" y="85" text-anchor="middle" class="vpad-btn-label vpad-btn-label--sm">${spec.right}</text>`
      : `
          <polygon points="80,22 70,38 90,38" class="vpad-arrow" />
          <polygon points="80,138 70,122 90,122" class="vpad-arrow" />
          <polygon points="22,80 38,70 38,90" class="vpad-arrow" />
          <polygon points="138,80 122,70 122,90" class="vpad-arrow" />`;
    return `
        <svg class="vpad-dpad${extraClass ? ` ${extraClass}` : ""}" viewBox="0 0 160 160" width="${sizePx}" height="${sizePx}" aria-label="${spec.label}">
          ${ring}
          <rect x="56" y="10" width="48" height="140" rx="10" class="vpad-cross-base" />
          <rect x="10" y="56" width="140" height="48" rx="10" class="vpad-cross-base" />
          <circle cx="80" cy="80" r="14" class="vpad-cross-hub" />
          ${hits}
          ${labels}
        </svg>`;
  };

  const primaryDpadSpec: VirtualPadDpadSpec = layout.primaryDpad ?? {
    up: "UP",
    down: "DOWN",
    left: "LEFT",
    right: "RIGHT",
    label: layout.dpadStyle === "thumbstick-8way" ? "8-Way Thumbstick D-Pad" : "Directional Pad",
  };
  const primaryDpadSvg = renderDpadSvg(primaryDpadSpec, 144, layout.dpadStyle ?? "cross");
  const secondaryLeftDpadSvg =
    layout.secondaryDpad && layout.secondaryDpad.placement !== "right"
      ? renderDpadSvg(layout.secondaryDpad, 112, "cross", "vpad-dpad--secondary")
      : "";
  const secondaryRightDpadSvg =
    layout.secondaryDpad && layout.secondaryDpad.placement === "right"
      ? renderDpadSvg(layout.secondaryDpad, 112, "cross", "vpad-dpad--secondary")
      : "";

  const analogStickSvg = layout.hasAnalogStick
    ? `
        <svg class="vpad-stick" data-el="vpad-stick" viewBox="0 0 120 120" width="112" height="112" role="slider" aria-label="${layout.octagonalGate ? "Octagonal Analog Thumbstick" : "Left Analog Thumbstick"}">
          ${
            layout.octagonalGate
              ? `<polygon points="81,10 110,39 110,81 81,110 39,110 10,81 10,39 39,10" class="vpad-stick-base" data-el="vpad-octagon-gate" />`
              : `<circle cx="60" cy="60" r="50" class="vpad-stick-base" />`
          }
          <line x1="60" y1="18" x2="60" y2="102" class="vpad-stick-axis" />
          <line x1="18" y1="60" x2="102" y2="60" class="vpad-stick-axis" />
          <circle cx="60" cy="60" r="22" class="vpad-stick-knob" data-el="vpad-stick-knob" />
        </svg>`
    : "";

  const rightAnalogStickSvg = layout.hasRightAnalogStick
    ? `
        <svg class="vpad-stick" data-el="vpad-stick-right" viewBox="0 0 120 120" width="112" height="112" role="slider" aria-label="Right Analog Thumbstick">
          <circle cx="60" cy="60" r="50" class="vpad-stick-base" />
          <line x1="60" y1="18" x2="60" y2="102" class="vpad-stick-axis" />
          <line x1="18" y1="60" x2="102" y2="60" class="vpad-stick-axis" />
          <circle cx="60" cy="60" r="22" class="vpad-stick-knob" data-el="vpad-stick-right-knob" />
        </svg>`
    : "";

  const rowClass = layout.adaptiveClass ? `vpad-main-row ${layout.adaptiveClass}` : "vpad-main-row";

  return `
    ${shouldersHtml}
    <div class="${rowClass}">
      <div class="vpad-left-cluster">
        ${primaryDpadSvg}
        ${secondaryLeftDpadSvg}
        ${analogStickSvg}
      </div>
      <div class="vpad-center">${centerHtml}${colecoKeypadDrawerHtml}</div>
      <div class="vpad-right-cluster">
        ${secondaryRightDpadSvg}
        ${rightAnalogStickSvg}
        <svg class="vpad-actions" viewBox="0 0 160 160" width="144" height="144" aria-label="Action Buttons">
          ${actionSvg}
        </svg>
      </div>
    </div>
  `;
}

/**
 * Pure normalized circular-clamped analog thumbstick displacement calculation (`[-1, 1]`)
 * shared by pointer handlers and Node tests.
 */
export function computeVirtualStickVector(
  clientX: number,
  clientY: number,
  rect: { readonly left: number; readonly top: number; readonly width: number; readonly height: number },
): readonly [number, number] {
  const cx = rect.left + rect.width * 0.5;
  const cy = rect.top + rect.height * 0.5;
  const radius = Math.max(1, Math.min(rect.width, rect.height) * 0.4);
  const dx = (clientX - cx) / radius;
  const dy = (clientY - cy) / radius;
  const mag = Math.hypot(dx, dy);
  if (mag <= 1) {
    return [dx, dy];
  }
  return [dx / mag, dy / mag];
}

/**
 * Binds multi-touch PointerEvents on a rendered virtual touch pad container,
 * supporting digital buttons and dual responsive SVG Analog Thumbsticks simultaneously.
 */
export function bindVirtualPadPointerEvents(
  container: HTMLElement,
  onButtonChange: (button: string, pressed: boolean) => void,
  onAnalogChange?: (x: number, y: number) => void,
  onRightAnalogChange?: (x: number, y: number) => void,
): () => void {
  const activePointers = new Map<number, string>();
  let stickPointerId: number | null = null;
  let rightStickPointerId: number | null = null;
  const stickEl = container.querySelector<SVGSVGElement>('[data-el="vpad-stick"]');
  const stickKnobEl = container.querySelector<SVGCircleElement>('[data-el="vpad-stick-knob"]');
  const rightStickEl = container.querySelector<SVGSVGElement>('[data-el="vpad-stick-right"]');
  const rightStickKnobEl = container.querySelector<SVGCircleElement>(
    '[data-el="vpad-stick-right-knob"]',
  );

  const updateStickVisual = (
    el: SVGSVGElement | null,
    knobEl: SVGCircleElement | null,
    nx: number,
    ny: number,
  ): void => {
    if (!knobEl) return;
    knobEl.setAttribute("cx", String(60 + nx * 28));
    knobEl.setAttribute("cy", String(60 + ny * 28));
    el?.classList.toggle("is-active", nx !== 0 || ny !== 0);
  };

  const releaseStick = (): void => {
    if (stickPointerId === null) return;
    stickPointerId = null;
    updateStickVisual(stickEl, stickKnobEl, 0, 0);
    onAnalogChange?.(0, 0);
  };

  const releaseRightStick = (): void => {
    if (rightStickPointerId === null) return;
    rightStickPointerId = null;
    updateStickVisual(rightStickEl, rightStickKnobEl, 0, 0);
    onRightAnalogChange?.(0, 0);
  };

  const releasePointer = (pointerId: number): void => {
    if (pointerId === stickPointerId) {
      releaseStick();
      return;
    }
    if (pointerId === rightStickPointerId) {
      releaseRightStick();
      return;
    }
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

  const isInsideEl = (target: EventTarget | null, el: SVGSVGElement | null, attr: string): boolean => {
    if (!el || !(target instanceof Element)) return false;
    return target.closest(`[data-el="${attr}"]`) === el;
  };

  const onDown = (ev: PointerEvent): void => {
    if (ev.target instanceof Element) {
      const toggleBtn = ev.target.closest<HTMLElement>('[data-vpad-toggle="coleco-keypad"]');
      if (toggleBtn) {
        ev.preventDefault();
        const drawer = container.querySelector<HTMLElement>('[data-el="coleco-keypad-drawer"]');
        if (drawer) {
          drawer.hidden = !drawer.hidden;
          const open = !drawer.hidden;
          toggleBtn.classList.toggle("is-pressed", open);
          toggleBtn.setAttribute("aria-expanded", open ? "true" : "false");
        }
        return;
      }
    }

    if (isInsideEl(ev.target, stickEl, "vpad-stick") && stickEl && stickPointerId === null) {
      ev.preventDefault();
      stickPointerId = ev.pointerId;
      const [nx, ny] = computeVirtualStickVector(
        ev.clientX,
        ev.clientY,
        stickEl.getBoundingClientRect(),
      );
      updateStickVisual(stickEl, stickKnobEl, nx, ny);
      onAnalogChange?.(nx, ny);
      return;
    }

    if (
      isInsideEl(ev.target, rightStickEl, "vpad-stick-right") &&
      rightStickEl &&
      rightStickPointerId === null
    ) {
      ev.preventDefault();
      rightStickPointerId = ev.pointerId;
      const [nx, ny] = computeVirtualStickVector(
        ev.clientX,
        ev.clientY,
        rightStickEl.getBoundingClientRect(),
      );
      updateStickVisual(rightStickEl, rightStickKnobEl, nx, ny);
      onRightAnalogChange?.(nx, ny);
      return;
    }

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
    if (ev.pointerId === stickPointerId && stickEl) {
      ev.preventDefault();
      const [nx, ny] = computeVirtualStickVector(
        ev.clientX,
        ev.clientY,
        stickEl.getBoundingClientRect(),
      );
      updateStickVisual(stickEl, stickKnobEl, nx, ny);
      onAnalogChange?.(nx, ny);
      return;
    }

    if (ev.pointerId === rightStickPointerId && rightStickEl) {
      ev.preventDefault();
      const [nx, ny] = computeVirtualStickVector(
        ev.clientX,
        ev.clientY,
        rightStickEl.getBoundingClientRect(),
      );
      updateStickVisual(rightStickEl, rightStickKnobEl, nx, ny);
      onRightAnalogChange?.(nx, ny);
      return;
    }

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
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
  window.addEventListener("pointercancel", onUp);

  return () => {
    container.removeEventListener("pointerdown", onDown);
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
    window.removeEventListener("pointercancel", onUp);
    releaseStick();
    releaseRightStick();
    for (const id of Array.from(activePointers.keys())) {
      releasePointer(id);
    }
  };
}
