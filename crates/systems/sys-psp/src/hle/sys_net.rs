// SPDX-License-Identifier: MIT
//! Clean-room HLE `sceRtc`, `scePower`, `sceUtility` (SaveData/MsgDialog/OSK JSON bridge + CLI
//! auto-confirm), `sceFont` (open procedural 8×8/16×16 glyph fallback + optional BYO font), and
//! local loopback network stubs (`sceNet`, `sceNetInet`, `sceNetApctl`, `sceWlan`, `sceNetAdhoc`,
//! `sceNetAdhocctl`, `sceNetAdhocMatching`).

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::bus::PspMemory;
use crate::hle::io::IoVfsState;
use crate::profile::PspConfig;

/// Deterministic RTC base epoch (`2025-01-01 00:00:00 UTC` in PSP 1-microsecond ticks since
/// year 0001-01-01: `63_871_286_400_000_000` us).
pub const PSP_RTC_BASE_EPOCH_US: u64 = 63_871_286_400_000_000;
/// Unix epoch offset (`2025-01-01 00:00:00 UTC` = `1_735_689_600` seconds).
pub const PSP_UNIX_BASE_EPOCH_SECS: u64 = 1_735_689_600;

/// PSP `sceUtility*GetStatus` lifecycle constants.
pub const PSP_UTILITY_DIALOG_NONE: i32 = 0;
pub const PSP_UTILITY_DIALOG_INIT: i32 = 1;
pub const PSP_UTILITY_DIALOG_VISIBLE: i32 = 2;
pub const PSP_UTILITY_DIALOG_QUIT: i32 = 3;
pub const PSP_UTILITY_DIALOG_FINISHED: i32 = 4;

/// Local loopback Ethernet MAC address (`02:57:4D:55:4C:01`, locally administered).
pub const LOOPBACK_ETHER_ADDR: [u8; 6] = [0x02, 0x57, 0x4D, 0x55, 0x4C, 0x01];

/// SaveData operation mode matching `apps/web/src/abi/types.ts` (`PspUtilitySaveDataMode`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PspUtilitySaveDataMode {
    #[serde(rename = "load")]
    Load,
    #[serde(rename = "save")]
    Save,
    #[serde(rename = "list-load")]
    ListLoad,
    #[serde(rename = "list-save")]
    ListSave,
    #[serde(rename = "delete")]
    Delete,
}

impl PspUtilitySaveDataMode {
    pub fn from_psp_mode(raw: u32) -> Self {
        match raw {
            0 | 4 | 6 => Self::Load,
            1 | 5 | 7 => Self::Save,
            2 | 8 => Self::ListLoad,
            3 | 9 => Self::ListSave,
            10..=13 => Self::Delete,
            _ => Self::Save,
        }
    }
}

/// MsgDialog button option matching `apps/web/src/abi/types.ts`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PspUtilityMsgOptions {
    #[serde(rename = "ok")]
    Ok,
    #[serde(rename = "yes-no")]
    YesNo,
}

/// Outbound dialog request serialized to JSON by `poll_utility_dialog_json()` matching
/// `apps/web/src/abi/types.ts` (`PspUtilityDialogRequest`) field-for-field.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum PspUtilityDialogRequest {
    #[serde(rename = "savedata", rename_all = "camelCase")]
    SaveData {
        request_id: u32,
        mode: PspUtilitySaveDataMode,
        title: String,
        game_title: String,
        save_name: String,
        detail: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        data_size_bytes: Option<u32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        existing_slots: Option<Vec<String>>,
    },
    #[serde(rename = "msgdialog", rename_all = "camelCase")]
    MsgDialog {
        request_id: u32,
        title: String,
        message: String,
        options: PspUtilityMsgOptions,
        #[serde(skip_serializing_if = "Option::is_none")]
        default_button: Option<String>,
    },
    #[serde(rename = "osk", rename_all = "camelCase")]
    Osk {
        request_id: u32,
        title: String,
        prompt: String,
        initial_text: String,
        max_length: u32,
    },
}

/// Inbound dialog response parsed from JSON by `respond_utility_dialog_json(json)` matching
/// `apps/web/src/abi/types.ts` (`PspUtilityDialogResponse`) field-for-field.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PspUtilityDialogResponse {
    pub request_id: u32,
    pub kind: String,
    pub status: String,
    #[serde(default)]
    pub selected_slot: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
}

/// Internal active `sceUtility` dialog state.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UtilityDialogState {
    pub status: i32,
    pub active_kind: Option<String>,
    pub params_addr: u32,
    pub active_request_id: u32,
    pub next_request_id: u32,
    pub pending_request: Option<PspUtilityDialogRequest>,
    pub pending_polled: bool,
    pub pending_response: Option<PspUtilityDialogResponse>,
    // Savedata captured metadata
    pub save_mode: u32,
    pub save_game_name: String,
    pub save_slot_name: String,
    pub save_file_name: String,
    pub save_data_buf: u32,
    pub save_data_size: u32,
    // OSK captured output buffer
    pub osk_out_text_addr: u32,
    pub osk_out_max_len: u32,
    pub osk_initial_text: String,
}

/// Local loopback socket entry (`sceNetInet` / `sceNetAdhoc`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopbackSocket {
    pub fd: i32,
    pub port: u16,
    pub connected: bool,
    pub rx_queue: VecDeque<Vec<u8>>,
}

/// Clean-room open font handle (`sceFont`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FontHandle {
    pub handle: u32,
    pub pixel_size: u8,
    pub uses_byo_font: bool,
}

/// Guest-serializable `sceRtc`, `scePower`, `sceUtility`, `sceFont`, and loopback network state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SysNetHleState {
    // scePower
    pub cpu_freq_mhz: u32,
    pub bus_freq_mhz: u32,
    pub pll_freq_mhz: u32,
    pub battery_percent: i32,
    pub power_callbacks: Vec<(i32, i32)>,

    // sceUtility
    pub utility: UtilityDialogState,

    // sceFont
    pub font_lib_handle: u32,
    pub font_handles: Vec<FontHandle>,
    pub next_font_handle: u32,

    // Local loopback network state
    pub net_inited: bool,
    pub inet_inited: bool,
    pub apctl_inited: bool,
    pub apctl_state: i32,
    pub adhoc_inited: bool,
    pub adhocctl_inited: bool,
    pub adhocctl_state: i32,
    pub adhocctl_group: String,
    pub adhoc_matching_inited: bool,
    pub adhoc_matching_running: bool,
    pub sockets: Vec<LoopbackSocket>,
    pub next_sock_fd: i32,
    pub last_net_errno: i32,
}

impl Default for SysNetHleState {
    fn default() -> Self {
        Self::new()
    }
}

impl SysNetHleState {
    pub fn new() -> Self {
        Self {
            cpu_freq_mhz: 222,
            bus_freq_mhz: 111,
            pll_freq_mhz: 222,
            battery_percent: 100,
            power_callbacks: Vec::new(),
            utility: UtilityDialogState {
                next_request_id: 1,
                ..UtilityDialogState::default()
            },
            font_lib_handle: 0,
            font_handles: Vec::new(),
            next_font_handle: 0x2000,
            net_inited: false,
            inet_inited: false,
            apctl_inited: false,
            apctl_state: 0,
            adhoc_inited: false,
            adhocctl_inited: false,
            adhocctl_state: 0,
            adhocctl_group: String::new(),
            adhoc_matching_inited: false,
            adhoc_matching_running: false,
            sockets: Vec::new(),
            next_sock_fd: 100,
            last_net_errno: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    // ---- sceRtc ----

    /// Writes a 16-byte `ScePspDateTime` struct into guest RAM derived deterministically from
    /// `PSP_RTC_BASE_EPOCH_US + system_time_us`.
    pub fn write_psp_datetime(mem: &mut PspMemory, dst_addr: u32, system_time_us: u64) {
        if dst_addr == 0 {
            return;
        }
        let total_secs = system_time_us / 1_000_000;
        let micro = (system_time_us % 1_000_000) as u32;
        let sec = (total_secs % 60) as u16;
        let min = ((total_secs / 60) % 60) as u16;
        let hour = ((total_secs / 3600) % 24) as u16;
        let days = (total_secs / 86_400) as u16;
        let year: u16 = 2025 + (days / 365);
        let day_in_year = days % 365;
        let month: u16 = (day_in_year / 30).min(11) + 1;
        let day: u16 = (day_in_year % 30) + 1;

        mem.write16(dst_addr, year);
        mem.write16(dst_addr.wrapping_add(2), month);
        mem.write16(dst_addr.wrapping_add(4), day);
        mem.write16(dst_addr.wrapping_add(6), hour);
        mem.write16(dst_addr.wrapping_add(8), min);
        mem.write16(dst_addr.wrapping_add(10), sec);
        mem.write32(dst_addr.wrapping_add(12), micro);
    }

    // ---- scePower ----

    pub fn power_set_clock_freq(&mut self, pll: u32, cpu: u32, bus: u32) -> i32 {
        self.pll_freq_mhz = pll.clamp(19, 333);
        self.cpu_freq_mhz = cpu.clamp(1, 333);
        self.bus_freq_mhz = bus.clamp(1, 166);
        0
    }

    // ---- sceUtility (SaveData, MsgDialog, OSK) ----

    /// Starts a `sceUtilityMsgDialogInitStart(params_addr)` dialog.
    ///
    /// Reads standard `pspUtilityMsgDialogParams` layout:
    /// - `+0x00..0x30`: `pspUtilityDialogCommon` (48 bytes; `+0x2C` = `result: i32`)
    /// - `+0x30`: `unknown: i32`
    /// - `+0x34`: `mode: i32` (`0` = error value, `1` = message text)
    /// - `+0x38`: `errorValue: u32`
    /// - `+0x3C`: `message: [u8; 512]`
    /// - `+0x23C`: `options: i32` (bit `0x10` = Yes/No dialog)
    /// - `+0x240`: `buttonPressed: i32` (`1` = YES/OK, `2` = NO, `3` = BACK)
    pub fn utility_msgdialog_init(&mut self, params_addr: u32, mem: &PspMemory) -> i32 {
        if params_addr == 0 {
            return -1;
        }
        let msg = mem.read_cstr(params_addr.wrapping_add(0x3C), 512);
        let opts_bits = mem.read32(params_addr.wrapping_add(0x23C));
        let yes_no = (opts_bits & 0x10) != 0;
        let req_id = self.utility.next_request_id;
        self.utility.next_request_id = self.utility.next_request_id.saturating_add(1);

        self.utility.status = PSP_UTILITY_DIALOG_INIT;
        self.utility.active_kind = Some(String::from("msgdialog"));
        self.utility.params_addr = params_addr;
        self.utility.active_request_id = req_id;
        self.utility.pending_polled = false;
        self.utility.pending_response = None;
        self.utility.pending_request = Some(PspUtilityDialogRequest::MsgDialog {
            request_id: req_id,
            title: String::from("System Message"),
            message: if msg.is_empty() {
                String::from("Continue?")
            } else {
                msg
            },
            options: if yes_no {
                PspUtilityMsgOptions::YesNo
            } else {
                PspUtilityMsgOptions::Ok
            },
            default_button: Some(String::from(if yes_no { "yes" } else { "ok" })),
        });
        0
    }

    /// Starts a `sceUtilitySavedataInitStart(params_addr)` dialog.
    ///
    /// Reads standard `SceUtilitySavedataParam` layout:
    /// - `+0x00..0x30`: `pspUtilityDialogCommon` (48 bytes; `+0x2C` = `result: i32`)
    /// - `+0x30`: `mode: u32` (`0`=Load, `1`=Save, `2`=ListLoad, `3`=ListSave, `10`=Delete)
    /// - `+0x3C`: `gameName: [u8; 13]`
    /// - `+0x4C`: `saveName: [u8; 20]`
    /// - `+0x64`: `fileName: [u8; 13]`
    /// - `+0x74`: `dataBuf: u32`
    /// - `+0x78`: `dataBufSize: u32`
    /// - `+0x7C`: `dataSize: u32`
    /// - `+0x80`: `sfoParam.title: [u8; 128]`
    /// - `+0x100`: `sfoParam.savedataTitle: [u8; 128]`
    /// - `+0x180`: `sfoParam.detail: [u8; 1024]`
    pub fn utility_savedata_init(
        &mut self,
        params_addr: u32,
        mem: &PspMemory,
        io: &IoVfsState,
    ) -> i32 {
        if params_addr == 0 {
            return -1;
        }
        let mode_raw = mem.read32(params_addr.wrapping_add(0x30));
        let game_name = mem.read_cstr(params_addr.wrapping_add(0x3C), 16);
        let save_name = mem.read_cstr(params_addr.wrapping_add(0x4C), 24);
        let file_name = mem.read_cstr(params_addr.wrapping_add(0x64), 16);
        let data_buf = mem.read32(params_addr.wrapping_add(0x74));
        let data_buf_size = mem.read32(params_addr.wrapping_add(0x78));
        let data_size = mem.read32(params_addr.wrapping_add(0x7C));
        let sfo_title = mem.read_cstr(params_addr.wrapping_add(0x80), 128);
        let sfo_detail = mem.read_cstr(params_addr.wrapping_add(0x180), 256);

        let clean_game = if game_name.is_empty() {
            String::from("HOMEBREW")
        } else {
            game_name
        };
        let clean_slot = if save_name.is_empty() {
            String::from("0000")
        } else {
            save_name
        };
        let clean_file = if file_name.is_empty() {
            String::from("DATA.BIN")
        } else {
            file_name
        };

        let existing_slots: Vec<String> = io
            .ms0_files
            .keys()
            .filter_map(|k| {
                let prefix = format!("PSP/SAVEDATA/{clean_game}");
                k.strip_prefix(&prefix)
                    .and_then(|rest| rest.split('/').next())
                    .map(String::from)
            })
            .collect();

        let req_id = self.utility.next_request_id;
        self.utility.next_request_id = self.utility.next_request_id.saturating_add(1);

        self.utility.status = PSP_UTILITY_DIALOG_INIT;
        self.utility.active_kind = Some(String::from("savedata"));
        self.utility.params_addr = params_addr;
        self.utility.active_request_id = req_id;
        self.utility.pending_polled = false;
        self.utility.pending_response = None;
        self.utility.save_mode = mode_raw;
        self.utility.save_game_name = clean_game.clone();
        self.utility.save_slot_name = clean_slot.clone();
        self.utility.save_file_name = clean_file;
        self.utility.save_data_buf = data_buf;
        self.utility.save_data_size = if data_size > 0 {
            data_size
        } else {
            data_buf_size
        };
        self.utility.pending_request = Some(PspUtilityDialogRequest::SaveData {
            request_id: req_id,
            mode: PspUtilitySaveDataMode::from_psp_mode(mode_raw),
            title: if sfo_title.is_empty() {
                String::from("Save Data Utility")
            } else {
                sfo_title
            },
            game_title: clean_game,
            save_name: clean_slot,
            detail: sfo_detail,
            data_size_bytes: Some(self.utility.save_data_size),
            existing_slots: if existing_slots.is_empty() {
                None
            } else {
                Some(existing_slots)
            },
        });
        0
    }

    /// Starts a `sceUtilityOskInitStart(params_addr)` on-screen keyboard dialog.
    ///
    /// Reads standard `SceUtilityOskParams` + first `SceUtilityOskData` entry:
    /// - `+0x00..0x30`: `pspUtilityDialogCommon`
    /// - `+0x30`: `datacount: i32`
    /// - `+0x34`: `data_ptr: u32` -> `SceUtilityOskData`:
    ///   - `+0x10`: `desc: u32` (UTF-16LE pointer)
    ///   - `+0x14`: `intext: u32` (UTF-16LE pointer)
    ///   - `+0x18`: `outtextlength: u32`
    ///   - `+0x1C`: `outtext: u32` (UTF-16LE output pointer)
    ///   - `+0x20`: `result: i32` (`2` = changed, `1` = unchanged, `3` = cancelled)
    ///   - `+0x24`: `outtextlimit: u32`
    pub fn utility_osk_init(&mut self, params_addr: u32, mem: &PspMemory) -> i32 {
        if params_addr == 0 {
            return -1;
        }
        let data_ptr = mem.read32(params_addr.wrapping_add(0x34));
        let (prompt, initial, out_addr, max_len) = if data_ptr != 0 {
            let desc_ptr = mem.read32(data_ptr.wrapping_add(0x10));
            let in_ptr = mem.read32(data_ptr.wrapping_add(0x14));
            let out_len = mem.read32(data_ptr.wrapping_add(0x18));
            let out_ptr = mem.read32(data_ptr.wrapping_add(0x1C));
            let limit = mem.read32(data_ptr.wrapping_add(0x24));
            let p = if desc_ptr != 0 {
                mem.read_utf16le(desc_ptr, 128)
            } else {
                String::from("Enter Text")
            };
            let init = if in_ptr != 0 {
                mem.read_utf16le(in_ptr, 128)
            } else {
                String::new()
            };
            let cap = if limit > 0 {
                limit
            } else if out_len > 0 {
                out_len.saturating_sub(1)
            } else {
                64
            };
            (p, init, out_ptr, cap)
        } else {
            (String::from("Enter Text"), String::new(), 0, 64)
        };

        let req_id = self.utility.next_request_id;
        self.utility.next_request_id = self.utility.next_request_id.saturating_add(1);

        self.utility.status = PSP_UTILITY_DIALOG_INIT;
        self.utility.active_kind = Some(String::from("osk"));
        self.utility.params_addr = params_addr;
        self.utility.active_request_id = req_id;
        self.utility.pending_polled = false;
        self.utility.pending_response = None;
        self.utility.osk_out_text_addr = out_addr;
        self.utility.osk_out_max_len = max_len;
        self.utility.osk_initial_text = initial.clone();
        self.utility.pending_request = Some(PspUtilityDialogRequest::Osk {
            request_id: req_id,
            title: String::from("On-Screen Keyboard"),
            prompt,
            initial_text: initial,
            max_length: max_len,
        });
        0
    }

    /// Advances the active `sceUtility` dialog by one update tick.
    pub fn utility_update(
        &mut self,
        mem: &mut PspMemory,
        io: &mut IoVfsState,
        config: &PspConfig,
    ) -> i32 {
        match self.utility.status {
            PSP_UTILITY_DIALOG_INIT => {
                self.utility.status = PSP_UTILITY_DIALOG_VISIBLE;
            }
            PSP_UTILITY_DIALOG_VISIBLE => {
                if self.utility.pending_response.is_none() && config.headless_utility_auto_confirm {
                    // Deterministic CLI auto-confirm response.
                    let kind = self
                        .utility
                        .active_kind
                        .clone()
                        .unwrap_or_else(|| String::from("msgdialog"));
                    let resp = PspUtilityDialogResponse {
                        request_id: self.utility.active_request_id,
                        kind: kind.clone(),
                        status: if kind == "msgdialog" {
                            String::from("yes")
                        } else {
                            String::from("confirmed")
                        },
                        selected_slot: Some(self.utility.save_slot_name.clone()),
                        text: Some(if self.utility.osk_initial_text.is_empty() {
                            String::from("PLAYER")
                        } else {
                            self.utility.osk_initial_text.clone()
                        }),
                    };
                    self.utility.pending_response = Some(resp);
                }

                if let Some(resp) = self.utility.pending_response.take() {
                    self.apply_utility_response(&resp, mem, io);
                    self.utility.pending_request = None;
                    self.utility.status = PSP_UTILITY_DIALOG_QUIT;
                }
            }
            PSP_UTILITY_DIALOG_FINISHED => {
                self.utility.status = PSP_UTILITY_DIALOG_NONE;
                self.utility.active_kind = None;
            }
            _ => {}
        }
        0
    }

    /// Commits a host/auto-confirmed [`PspUtilityDialogResponse`] into guest RAM and `ms0:/`.
    fn apply_utility_response(
        &mut self,
        resp: &PspUtilityDialogResponse,
        mem: &mut PspMemory,
        io: &mut IoVfsState,
    ) {
        let p = self.utility.params_addr;
        let cancelled = resp.status == "cancelled";
        match self.utility.active_kind.as_deref() {
            Some("msgdialog") => {
                let button = match resp.status.as_str() {
                    "yes" | "confirmed" => 1u32, // PSP_UTILITY_MSGDIALOG_RESULT_YES1
                    "no" => 2u32,                // PSP_UTILITY_MSGDIALOG_RESULT_NO
                    _ => 3u32,                   // PSP_UTILITY_MSGDIALOG_RESULT_BACK
                };
                if p != 0 {
                    mem.write32(p.wrapping_add(0x2C), 0); // common.result = 0
                    mem.write32(p.wrapping_add(0x240), button);
                }
            }
            Some("savedata") => {
                let slot = resp
                    .selected_slot
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&self.utility.save_slot_name);
                let rel_path = format!(
                    "PSP/SAVEDATA/{}{}/{}",
                    self.utility.save_game_name, slot, self.utility.save_file_name
                );
                let mode = PspUtilitySaveDataMode::from_psp_mode(self.utility.save_mode);
                let result: i32 = if cancelled {
                    1 // user cancelled
                } else {
                    match mode {
                        PspUtilitySaveDataMode::Save | PspUtilitySaveDataMode::ListSave => {
                            let sz = (self.utility.save_data_size as usize).min(4 * 1024 * 1024);
                            let mut buf = vec![0u8; sz];
                            if self.utility.save_data_buf != 0 && sz > 0 {
                                mem.read_bytes(self.utility.save_data_buf, &mut buf);
                            }
                            io.write_ms0_file(&rel_path, buf);
                            0
                        }
                        PspUtilitySaveDataMode::Load | PspUtilitySaveDataMode::ListLoad => {
                            if let Some(existing) = io.read_ms0_file(&rel_path) {
                                let copy_len =
                                    existing.len().min(self.utility.save_data_size as usize);
                                if self.utility.save_data_buf != 0 && copy_len > 0 {
                                    mem.write_bytes(
                                        self.utility.save_data_buf,
                                        &existing[..copy_len],
                                    );
                                }
                                if p != 0 {
                                    mem.write32(p.wrapping_add(0x7C), copy_len as u32);
                                }
                                0
                            } else {
                                0x8011_0307u32 as i32 // PSP_UTILITY_SAVEDATA_ERROR_LOAD_NO_DATA
                            }
                        }
                        PspUtilitySaveDataMode::Delete => {
                            if io.remove_ms0_file(&rel_path) {
                                0
                            } else {
                                0x8011_0347u32 as i32
                            }
                        }
                    }
                };
                if p != 0 {
                    mem.write32(p.wrapping_add(0x2C), result as u32);
                }
            }
            Some("osk") => {
                let text = resp
                    .text
                    .as_deref()
                    .unwrap_or(&self.utility.osk_initial_text);
                if !cancelled && self.utility.osk_out_text_addr != 0 {
                    mem.write_utf16le(
                        self.utility.osk_out_text_addr,
                        (self.utility.osk_out_max_len as usize).saturating_add(1),
                        text,
                    );
                }
                if p != 0 {
                    mem.write32(p.wrapping_add(0x2C), 0);
                    let data_ptr = mem.read32(p.wrapping_add(0x34));
                    if data_ptr != 0 {
                        let res = if cancelled { 3u32 } else { 2u32 };
                        mem.write32(data_ptr.wrapping_add(0x20), res);
                    }
                }
            }
            _ => {}
        }
    }

    /// `sceUtility*GetStatus()`: returns current status (`0..=4`) and transitions `FINISHED -> NONE`
    /// after reporting `FINISHED` once.
    pub fn utility_get_status(&mut self) -> i32 {
        let cur = self.utility.status;
        if cur == PSP_UTILITY_DIALOG_FINISHED {
            self.utility.status = PSP_UTILITY_DIALOG_NONE;
            self.utility.active_kind = None;
        }
        cur
    }

    /// `sceUtility*ShutdownStart()`.
    pub fn utility_shutdown_start(&mut self) -> i32 {
        self.utility.status = PSP_UTILITY_DIALOG_FINISHED;
        self.utility.pending_request = None;
        0
    }

    /// Web UI control-plane poll: returns JSON string of pending [`PspUtilityDialogRequest`] or
    /// empty string when idle.
    pub fn poll_utility_dialog_json(&mut self) -> String {
        if self.utility.pending_polled {
            return String::new();
        }
        let Some(req) = self.utility.pending_request.as_ref() else {
            return String::new();
        };
        self.utility.pending_polled = true;
        serde_json::to_string(req).unwrap_or_default()
    }

    /// Web UI control-plane response: parses [`PspUtilityDialogResponse`] JSON and queues it for
    /// immediate application (or applies right away if dialog is visible).
    pub fn respond_utility_dialog_json(
        &mut self,
        json: &str,
        mem: &mut PspMemory,
        io: &mut IoVfsState,
    ) -> Result<(), String> {
        let resp: PspUtilityDialogResponse = serde_json::from_str(json)
            .map_err(|e| format!("invalid utility response JSON: {e}"))?;
        if self.utility.status == PSP_UTILITY_DIALOG_VISIBLE
            || self.utility.status == PSP_UTILITY_DIALOG_INIT
        {
            self.apply_utility_response(&resp, mem, io);
            self.utility.pending_request = None;
            self.utility.status = PSP_UTILITY_DIALOG_QUIT;
        } else {
            self.utility.pending_response = Some(resp);
        }
        Ok(())
    }

    // ---- sceFont (Clean-Room Procedural Open 8x8/16x16 Glyph Rasterizer + BYO Font Slot) ----

    pub fn font_open(&mut self, uses_byo_font: bool) -> u32 {
        let handle = self.next_font_handle;
        self.next_font_handle = self.next_font_handle.saturating_add(1);
        self.font_handles.push(FontHandle {
            handle,
            pixel_size: 8,
            uses_byo_font,
        });
        handle
    }

    pub fn font_close(&mut self, handle: u32) -> i32 {
        if let Some(pos) = self.font_handles.iter().position(|f| f.handle == handle) {
            self.font_handles.remove(pos);
            0
        } else {
            -1
        }
    }

    /// Renders a clean-room procedural 8×8 monochrome glyph for `char_code` into guest RAM
    /// according to `GlyphImage` (`+0x00`: pixelFormat, `+0x04`: xPos64, `+0x08`: yPos64,
    /// `+0x0C`: bufWidth, `+0x0E`: bufHeight, `+0x10`: bytesPerLine, `+0x14`: buffer ptr).
    pub fn font_render_glyph(
        &self,
        char_code: u16,
        glyph_img_addr: u32,
        mem: &mut PspMemory,
    ) -> i32 {
        if glyph_img_addr == 0 {
            return -1;
        }
        let px_fmt = mem.read32(glyph_img_addr);
        let x_pos = (mem.read32(glyph_img_addr.wrapping_add(4)) as i32 >> 6).max(0) as u32;
        let y_pos = (mem.read32(glyph_img_addr.wrapping_add(8)) as i32 >> 6).max(0) as u32;
        let buf_w = u32::from(mem.read16(glyph_img_addr.wrapping_add(0x0C)));
        let buf_h = u32::from(mem.read16(glyph_img_addr.wrapping_add(0x0E)));
        let bpl = u32::from(mem.read16(glyph_img_addr.wrapping_add(0x10)));
        let buf_ptr = mem.read32(glyph_img_addr.wrapping_add(0x14));
        if buf_ptr == 0 || buf_w == 0 || buf_h == 0 {
            return 0;
        }

        let rows = procedural_glyph_8x8(char_code);
        let stride = if bpl > 0 { bpl } else { buf_w };
        for (gy, &bits) in rows.iter().enumerate() {
            let dy = y_pos + gy as u32;
            if dy >= buf_h {
                break;
            }
            for gx in 0..8u32 {
                let dx = x_pos + gx;
                if dx >= buf_w {
                    break;
                }
                let on = ((bits >> (7 - gx)) & 1) != 0;
                if !on {
                    continue;
                }
                match px_fmt {
                    // 4-bit grayscale (0=LE nibble, 1=BE nibble)
                    0 | 1 => {
                        let byte_off = dy * stride + (dx >> 1);
                        let addr = buf_ptr.wrapping_add(byte_off);
                        let cur = mem.peek8(addr);
                        let shift =
                            if (px_fmt == 0 && (dx & 1) == 0) || (px_fmt == 1 && (dx & 1) == 1) {
                                0
                            } else {
                                4
                            };
                        mem.write8(addr, cur | (0x0F << shift));
                    }
                    // 8-bit grayscale
                    2 => {
                        mem.write8(buf_ptr.wrapping_add(dy * stride + dx), 0xFF);
                    }
                    // 32-bit RGBA8888
                    _ => {
                        mem.write32(buf_ptr.wrapping_add(dy * stride + dx * 4), 0xFFFF_FFFF);
                    }
                }
            }
        }
        0
    }

    // ---- Local Loopback Network Helpers ----

    pub fn loopback_socket_open(&mut self) -> i32 {
        let fd = self.next_sock_fd;
        self.next_sock_fd = self.next_sock_fd.saturating_add(1);
        self.sockets.push(LoopbackSocket {
            fd,
            port: 0,
            connected: false,
            rx_queue: VecDeque::new(),
        });
        fd
    }

    pub fn loopback_socket_close(&mut self, fd: i32) -> i32 {
        if let Some(pos) = self.sockets.iter().position(|s| s.fd == fd) {
            self.sockets.remove(pos);
            0
        } else {
            -1
        }
    }

    pub fn loopback_send(&mut self, fd: i32, data_addr: u32, len: u32, mem: &PspMemory) -> i32 {
        let Some(sock) = self.sockets.iter_mut().find(|s| s.fd == fd) else {
            return -1;
        };
        let n = (len as usize).min(65_536);
        let mut buf = vec![0u8; n];
        if data_addr != 0 && n > 0 {
            mem.read_bytes(data_addr, &mut buf);
        }
        if sock.rx_queue.len() < 32 {
            sock.rx_queue.push_back(buf);
        }
        n as i32
    }

    pub fn loopback_recv(&mut self, fd: i32, dst_addr: u32, len: u32, mem: &mut PspMemory) -> i32 {
        let Some(sock) = self.sockets.iter_mut().find(|s| s.fd == fd) else {
            return -1;
        };
        let Some(pkt) = sock.rx_queue.pop_front() else {
            return 0;
        };
        let n = pkt.len().min(len as usize);
        if dst_addr != 0 && n > 0 {
            mem.write_bytes(dst_addr, &pkt[..n]);
        }
        n as i32
    }
}

/// Clean-room procedural 8×8 monochrome glyph generator (zero proprietary font tables).
pub fn procedural_glyph_8x8(code: u16) -> [u8; 8] {
    match code as u8 as char {
        ' ' => [0x00; 8],
        '0' => [0x3C, 0x66, 0x6E, 0x76, 0x66, 0x66, 0x3C, 0x00],
        '1' => [0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00],
        '2' => [0x3C, 0x66, 0x06, 0x1C, 0x30, 0x60, 0x7E, 0x00],
        '3' => [0x3C, 0x66, 0x06, 0x1C, 0x06, 0x66, 0x3C, 0x00],
        'A' | 'a' => [0x18, 0x3C, 0x66, 0x7E, 0x66, 0x66, 0x66, 0x00],
        'B' | 'b' => [0x7C, 0x66, 0x66, 0x7C, 0x66, 0x66, 0x7C, 0x00],
        'C' | 'c' => [0x3C, 0x66, 0x60, 0x60, 0x60, 0x66, 0x3C, 0x00],
        'P' | 'p' => [0x7C, 0x66, 0x66, 0x7C, 0x60, 0x60, 0x60, 0x00],
        'S' | 's' => [0x3C, 0x66, 0x60, 0x3C, 0x06, 0x66, 0x3C, 0x00],
        _ => {
            // Deterministic procedural box + interior hash strokes for any other codepoint.
            let h = (code.wrapping_mul(265) ^ (code >> 3)) as u8;
            [
                0x7E,
                0x42 | ((h & 0x0F) << 2),
                0x42 | (((h >> 2) & 0x0F) << 2),
                0x42 | (((h >> 4) & 0x0F) << 2),
                0x42 | ((h & 0x07) << 2),
                0x42,
                0x7E,
                0x00,
            ]
        }
    }
}
