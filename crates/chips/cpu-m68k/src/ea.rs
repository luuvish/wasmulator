// SPDX-License-Identifier: MIT
//! Motorola 68000 / MC68030 Effective Address (`EA`) decoding, memory access, and cycle timing.
//!
//! Supports all MC68000 addressing modes plus full MC68020/MC68030 extension-word modes:
//! - Brief format with scale factors (`*1`, `*2`, `*4`, `*8`)
//! - Full format with base/index suppression (`BS`/`IS`), 16/32-bit base displacements (`bd`),
//!   memory-indirect pre-indexed `([bd,An,Xn],od)` & post-indexed `([bd,An],Xn,od)`, and
//!   PC-relative equivalents `([bd,PC,Xn],od)` & `([bd,PC],Xn,od)`.

use crate::cpu::{CpuFault, CpuM68k};
use crate::decode::Size;
use crate::{BusM68k, M68kArch};

/// Resolved effective address target ready for read, write, or read-modify-write.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ResolvedEa {
    /// Data register direct (`Dn`).
    DataReg(usize),
    /// Address register direct (`An`).
    AddrReg(usize),
    /// Memory location at 32-bit effective address.
    /// - `predec`: true when resolved via `-(An)` (for 68000 low-word-first 32-bit write order).
    /// - `is_program`: true for PC-relative `(d16,PC)` / `(d8,PC,Xn)` (Program Space FC).
    /// - `postinc_long_reg`: on MC68000, `(An)+` `.L` increments `An` after high word succeeds.
    Memory {
        addr: u32,
        predec: bool,
        is_program: bool,
        postinc_long_reg: Option<u8>,
    },
    /// Immediate operand already fetched from the instruction stream.
    Immediate(u32),
}

/// Exact MC68000 Group 0 Address Error `(saved_pc, pre_cycles)` for a data EA read fault.
#[inline]
pub(crate) const fn ea_read_fault_ctx(
    pc_before_ea: u32,
    cycles_before_ea: u32,
    mode: u16,
    reg: u16,
    size: Size,
) -> (u32, u32) {
    let pc_delta = match mode & 7 {
        4 => match size {
            Size::Word => 4,
            _ => 2,
        },
        7 => match reg & 7 {
            0 => 4,
            1 => 6,
            _ => 2,
        },
        _ => 2,
    };
    let pre_cycles = cycles_before_ea + ea_cycles(mode, reg, Size::Word, false);
    (pc_before_ea.wrapping_add(pc_delta), pre_cycles)
}

/// Standard Motorola 68000 EA calculation cycles (excluding base instruction time).
///
/// For `MOVE` destination `-(An)`, pass `is_move_dst = true` because MC68000 omits
/// the extra 2 internal pre-decrement cycles on `MOVE` destinations.
#[inline]
pub const fn ea_cycles(mode: u16, reg: u16, size: Size, is_move_dst: bool) -> u32 {
    let long_extra = match size {
        Size::Long => 4,
        Size::Byte | Size::Word => 0,
    };
    match mode & 7 {
        0 | 1 => 0,
        2 | 3 => 4 + long_extra,
        4 => {
            if is_move_dst {
                4 + long_extra
            } else {
                6 + long_extra
            }
        }
        5 => 8 + long_extra,
        6 => 10 + long_extra,
        7 => match reg & 7 {
            0 => 8 + long_extra,
            1 => 12 + long_extra,
            2 => 8 + long_extra,
            3 => 10 + long_extra,
            4 => 4 + long_extra,
            _ => 0,
        },
        _ => 0,
    }
}

/// Address increment/decrement step for `(An)+` and `-(An)`.
///
/// On MC68000/MC68030, byte post-increment/pre-decrement on `A7` (stack pointer) steps by 2
/// to preserve word alignment on the stack.
#[inline]
pub const fn stack_aligned_step(reg: usize, size: Size) -> u32 {
    match size {
        Size::Byte => {
            if reg == 7 {
                2
            } else {
                1
            }
        }
        Size::Word => 2,
        Size::Long => 4,
    }
}

impl<A: M68kArch> CpuM68k<A> {
    /// Decode a Motorola 68000 Brief Extension Word (or scaled brief on MC68030).
    #[inline]
    pub(crate) fn compute_brief_indexed_ea(&self, base: u32, ext: u16) -> u32 {
        let idx_reg = ((ext >> 12) & 7) as usize;
        let idx_raw = if (ext & 0x8000) != 0 {
            self.a[idx_reg]
        } else {
            self.d[idx_reg]
        };
        let mut idx = if (ext & 0x0800) != 0 {
            idx_raw
        } else {
            ((idx_raw as i16) as i32) as u32
        };
        if A::IS_68030 {
            let scale = u32::from((ext >> 9) & 3);
            idx = idx.wrapping_shl(scale);
        }
        let disp = ((ext as i8) as i32) as u32;
        base.wrapping_add(disp).wrapping_add(idx)
    }

    /// Decode an indexed extension word (`mode == 6` or `mode == 7, reg == 3`), supporting
    /// both MC68000 brief format and full MC68020/MC68030 scaled / memory-indirect formats.
    pub(crate) fn resolve_indexed_ea<B: BusM68k>(
        &mut self,
        bus: &mut B,
        base: u32,
        ext: u16,
        is_pc_rel: bool,
    ) -> Result<u32, CpuFault> {
        if !A::IS_68030 || (ext & 0x0100) == 0 {
            return Ok(self.compute_brief_indexed_ea(base, ext));
        }

        // MC68020 / MC68030 Full Format Extension Word (bit 8 == 1).
        let bs = (ext & 0x0080) != 0; // Base Suppress
        let is = (ext & 0x0040) != 0; // Index Suppress
        let bd_size = (ext >> 4) & 3; // 01=null, 10=word, 11=long
        let iis = ext & 7;

        let base_val = if bs { 0 } else { base };
        let index_val = if is {
            0
        } else {
            let idx_reg = ((ext >> 12) & 7) as usize;
            let idx_raw = if (ext & 0x8000) != 0 {
                self.a[idx_reg]
            } else {
                self.d[idx_reg]
            };
            let idx_ext = if (ext & 0x0800) != 0 {
                idx_raw
            } else {
                ((idx_raw as i16) as i32) as u32
            };
            let scale = u32::from((ext >> 9) & 3);
            idx_ext.wrapping_shl(scale)
        };

        let bd = match bd_size {
            2 => (self.fetch_ext_word(bus)? as i16) as i32 as u32,
            3 => {
                let hi = self.fetch_ext_word(bus)?;
                let lo = self.fetch_ext_word(bus)?;
                (u32::from(hi) << 16) | u32::from(lo)
            }
            _ => 0,
        };

        // Determine outer displacement size from I/IS bits (low 2 bits for indirect modes).
        let fetch_od = |cpu: &mut Self, bus: &mut B, od_code: u16| -> Result<u32, CpuFault> {
            match od_code {
                2 => Ok((cpu.fetch_ext_word(bus)? as i16) as i32 as u32),
                3 => {
                    let hi = cpu.fetch_ext_word(bus)?;
                    let lo = cpu.fetch_ext_word(bus)?;
                    Ok((u32::from(hi) << 16) | u32::from(lo))
                }
                _ => Ok(0),
            }
        };

        if is {
            // Index suppressed: I/IS 0 = no indirect, 1..3 = memory indirect with null/word/long OD.
            let inner = base_val.wrapping_add(bd);
            match iis {
                0 => Ok(inner),
                1..=3 => {
                    let od = fetch_od(self, bus, iis)?;
                    let ptr = if is_pc_rel {
                        self.read_prog_indirect32(bus, inner)?
                    } else {
                        self.read_data32(bus, inner)?
                    };
                    Ok(ptr.wrapping_add(od))
                }
                _ => Ok(inner),
            }
        } else {
            // Index active:
            //   000: No indirect -> base + bd + index
            //   001..011: Pre-indexed indirect -> mem32[base + bd + index] + od
            //   101..111: Post-indexed indirect -> mem32[base + bd] + index + od
            match iis {
                0 => Ok(base_val.wrapping_add(bd).wrapping_add(index_val)),
                1..=3 => {
                    let od = fetch_od(self, bus, iis)?;
                    let ptr_addr = base_val.wrapping_add(bd).wrapping_add(index_val);
                    let ptr = if is_pc_rel {
                        self.read_prog_indirect32(bus, ptr_addr)?
                    } else {
                        self.read_data32(bus, ptr_addr)?
                    };
                    Ok(ptr.wrapping_add(od))
                }
                5..=7 => {
                    let od = fetch_od(self, bus, iis & 3)?;
                    let ptr_addr = base_val.wrapping_add(bd);
                    let ptr = if is_pc_rel {
                        self.read_prog_indirect32(bus, ptr_addr)?
                    } else {
                        self.read_data32(bus, ptr_addr)?
                    };
                    Ok(ptr.wrapping_add(index_val).wrapping_add(od))
                }
                _ => Ok(base_val.wrapping_add(bd).wrapping_add(index_val)),
            }
        }
    }

    /// Resolve an effective address for data access (fetching extension words and applying
    /// `(An)+` post-increment or `-(An)` pre-decrement).
    pub(crate) fn resolve_ea<B: BusM68k>(
        &mut self,
        bus: &mut B,
        mode: u16,
        reg: u16,
        size: Size,
    ) -> Result<ResolvedEa, CpuFault> {
        let r = (reg & 7) as usize;
        match mode & 7 {
            0 => Ok(ResolvedEa::DataReg(r)),
            1 => Ok(ResolvedEa::AddrReg(r)),
            2 => Ok(ResolvedEa::Memory {
                addr: self.a[r],
                predec: false,
                is_program: false,
                postinc_long_reg: None,
            }),
            3 => {
                let addr = self.a[r];
                let deferred = !A::IS_68030 && size == Size::Long;
                if !deferred {
                    self.a[r] = addr.wrapping_add(stack_aligned_step(r, size));
                }
                Ok(ResolvedEa::Memory {
                    addr,
                    predec: false,
                    is_program: false,
                    postinc_long_reg: if deferred { Some(r as u8) } else { None },
                })
            }
            4 => {
                let addr = self.a[r].wrapping_sub(stack_aligned_step(r, size));
                self.a[r] = addr;
                Ok(ResolvedEa::Memory {
                    addr,
                    predec: true,
                    is_program: false,
                    postinc_long_reg: None,
                })
            }
            5 => {
                let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                Ok(ResolvedEa::Memory {
                    addr: self.a[r].wrapping_add(disp),
                    predec: false,
                    is_program: false,
                    postinc_long_reg: None,
                })
            }
            6 => {
                let ext = self.fetch_ext_word(bus)?;
                let addr = self.resolve_indexed_ea(bus, self.a[r], ext, false)?;
                Ok(ResolvedEa::Memory {
                    addr,
                    predec: false,
                    is_program: false,
                    postinc_long_reg: None,
                })
            }
            _ => match r {
                0 => {
                    let addr = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                    Ok(ResolvedEa::Memory {
                        addr,
                        predec: false,
                        is_program: false,
                        postinc_long_reg: None,
                    })
                }
                1 => {
                    let hi = self.fetch_ext_word(bus)?;
                    let lo = self.fetch_ext_word(bus)?;
                    let addr = (u32::from(hi) << 16) | u32::from(lo);
                    Ok(ResolvedEa::Memory {
                        addr,
                        predec: false,
                        is_program: false,
                        postinc_long_reg: None,
                    })
                }
                2 => {
                    let base = self.pc.wrapping_add(2);
                    let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                    Ok(ResolvedEa::Memory {
                        addr: base.wrapping_add(disp),
                        predec: false,
                        is_program: true,
                        postinc_long_reg: None,
                    })
                }
                3 => {
                    let base = self.pc.wrapping_add(2);
                    let ext = self.fetch_ext_word(bus)?;
                    let addr = self.resolve_indexed_ea(bus, base, ext, true)?;
                    Ok(ResolvedEa::Memory {
                        addr,
                        predec: false,
                        is_program: true,
                        postinc_long_reg: None,
                    })
                }
                4 => {
                    let val = match size {
                        Size::Byte => u32::from(self.fetch_ext_word(bus)? & 0x00FF),
                        Size::Word => u32::from(self.fetch_ext_word(bus)?),
                        Size::Long => {
                            let hi = self.fetch_ext_word(bus)?;
                            let lo = self.fetch_ext_word(bus)?;
                            (u32::from(hi) << 16) | u32::from(lo)
                        }
                    };
                    Ok(ResolvedEa::Immediate(val))
                }
                _ => Ok(ResolvedEa::Immediate(0)),
            },
        }
    }

    /// Resolve a control-mode effective address (`LEA`, `PEA`, `MOVEM`, `BF*`, `PMMU`, `FPU`).
    ///
    /// Does NOT apply `(An)+` / `-(An)` side effects (callers handle those explicitly).
    pub(crate) fn resolve_control_ea<B: BusM68k>(
        &mut self,
        bus: &mut B,
        mode: u16,
        reg: u16,
    ) -> Result<u32, CpuFault> {
        let r = (reg & 7) as usize;
        match mode & 7 {
            2..=4 => Ok(self.a[r]),
            5 => {
                let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                Ok(self.a[r].wrapping_add(disp))
            }
            6 => {
                let ext = self.fetch_ext_word(bus)?;
                self.resolve_indexed_ea(bus, self.a[r], ext, false)
            }
            7 => match r {
                0 => Ok((self.fetch_ext_word(bus)? as i16) as i32 as u32),
                1 => {
                    let hi = self.fetch_ext_word(bus)?;
                    let lo = self.fetch_ext_word(bus)?;
                    Ok((u32::from(hi) << 16) | u32::from(lo))
                }
                2 => {
                    let base = self.pc.wrapping_add(2);
                    let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                    Ok(base.wrapping_add(disp))
                }
                3 => {
                    let base = self.pc.wrapping_add(2);
                    let ext = self.fetch_ext_word(bus)?;
                    self.resolve_indexed_ea(bus, base, ext, true)
                }
                _ => Ok(0),
            },
            _ => Ok(0),
        }
    }

    /// Resolve a control-mode target address for `JMP`/`JSR`.
    ///
    /// On MC68000, avoids prefetching past the last extension word to preserve exact
    /// jump/call prefetch and cycle counts. On MC68030, supports full-format extension
    /// words (32-bit `bd`, memory-indirect `od`) cleanly.
    ///
    /// Returns `(target_addr, next_inst_pc)` where `next_inst_pc` is the return address for `JSR`.
    pub(crate) fn resolve_jump_ea<B: BusM68k>(
        &mut self,
        bus: &mut B,
        mode: u16,
        reg: u16,
    ) -> Result<(u32, u32), CpuFault> {
        let r = (reg & 7) as usize;
        if A::IS_68030 && (mode == 6 || (mode == 7 && r == 3)) && (self.irc & 0x0100) != 0 {
            let is_pc_rel = mode == 7;
            let base = if is_pc_rel {
                self.pc.wrapping_add(2)
            } else {
                self.a[r]
            };
            let ext = self.fetch_ext_word(bus)?;
            let target = self.resolve_indexed_ea(bus, base, ext, is_pc_rel)?;
            return Ok((target, self.pc.wrapping_add(2)));
        }
        match mode & 7 {
            2 => Ok((self.a[r], self.pc.wrapping_add(2))),
            5 => {
                let disp = (self.irc as i16) as i32 as u32;
                Ok((self.a[r].wrapping_add(disp), self.pc.wrapping_add(4)))
            }
            6 => {
                let ext = self.irc;
                Ok((
                    self.compute_brief_indexed_ea(self.a[r], ext),
                    self.pc.wrapping_add(4),
                ))
            }
            7 => match r {
                0 => {
                    let addr = (self.irc as i16) as i32 as u32;
                    Ok((addr, self.pc.wrapping_add(4)))
                }
                1 => {
                    let hi = self.irc;
                    let lo = self.read_prog16(bus, self.pc.wrapping_add(4))?;
                    let addr = (u32::from(hi) << 16) | u32::from(lo);
                    Ok((addr, self.pc.wrapping_add(6)))
                }
                2 => {
                    let base = self.pc.wrapping_add(2);
                    let disp = (self.irc as i16) as i32 as u32;
                    Ok((base.wrapping_add(disp), self.pc.wrapping_add(4)))
                }
                3 => {
                    let base = self.pc.wrapping_add(2);
                    let ext = self.irc;
                    Ok((
                        self.compute_brief_indexed_ea(base, ext),
                        self.pc.wrapping_add(4),
                    ))
                }
                _ => Ok((0, self.pc.wrapping_add(2))),
            },
            _ => Ok((0, self.pc.wrapping_add(2))),
        }
    }

    /// Resolve an effective address for arbitrary byte widths (e.g., 8-byte `.D`, 12-byte `.X`/`.P`,
    /// 8-byte PMMU `CRP`/`SRP`), handling `(An)+` and `-(An)` by `byte_len`.
    pub(crate) fn resolve_mem_ea_bytes<B: BusM68k>(
        &mut self,
        bus: &mut B,
        mode: u16,
        reg: u16,
        byte_len: u32,
    ) -> Result<u32, CpuFault> {
        let r = (reg & 7) as usize;
        match mode & 7 {
            2 => Ok(self.a[r]),
            3 => {
                let addr = self.a[r];
                let step = if byte_len == 1 && r == 7 { 2 } else { byte_len };
                self.a[r] = addr.wrapping_add(step);
                Ok(addr)
            }
            4 => {
                let step = if byte_len == 1 && r == 7 { 2 } else { byte_len };
                let addr = self.a[r].wrapping_sub(step);
                self.a[r] = addr;
                Ok(addr)
            }
            _ => self.resolve_control_ea(bus, mode, reg),
        }
    }

    /// Read a value of width `size` from a [`ResolvedEa`].
    #[inline]
    pub(crate) fn read_ea<B: BusM68k>(
        &mut self,
        bus: &mut B,
        ea: ResolvedEa,
        size: Size,
    ) -> Result<u32, CpuFault> {
        match ea {
            ResolvedEa::DataReg(r) => Ok(self.d[r] & size.mask()),
            ResolvedEa::AddrReg(r) => Ok(self.a[r] & size.mask()),
            ResolvedEa::Immediate(v) => Ok(v & size.mask()),
            ResolvedEa::Memory {
                addr,
                is_program,
                postinc_long_reg,
                ..
            } => match size {
                Size::Byte => Ok(u32::from(self.read_data8(bus, addr)?)),
                Size::Word => Ok(u32::from(
                    self.read_data16(bus, addr)
                        .map_err(|f| f.with_is_program(is_program))?,
                )),
                Size::Long => {
                    let hi = self
                        .read_data16(bus, addr)
                        .map_err(|f| f.with_is_program(is_program))?;
                    if let Some(r) = postinc_long_reg {
                        let idx = usize::from(r);
                        self.a[idx] = self.a[idx].wrapping_add(4);
                    }
                    let lo = self
                        .read_data16(bus, addr.wrapping_add(2))
                        .map_err(|f| f.with_is_program(is_program))?;
                    Ok((u32::from(hi) << 16) | u32::from(lo))
                }
            },
        }
    }

    /// Read from a [`ResolvedEa`] while annotating any MC68000 Group 0 Address Error
    /// with exact hardware `(saved_pc, pre_cycles)`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_ea_checked<B: BusM68k>(
        &mut self,
        bus: &mut B,
        ea: ResolvedEa,
        size: Size,
        pc_before_ea: u32,
        cycles_before_ea: u32,
        mode: u16,
        reg: u16,
    ) -> Result<u32, CpuFault> {
        let (saved_pc, pre_cycles) =
            ea_read_fault_ctx(pc_before_ea, cycles_before_ea, mode, reg, size);
        self.read_ea(bus, ea, size)
            .map_err(|f| f.with_addr_ctx(saved_pc, pre_cycles))
    }

    /// Write a value of width `size` to a [`ResolvedEa`].
    #[inline]
    pub(crate) fn write_ea<B: BusM68k>(
        &mut self,
        bus: &mut B,
        ea: ResolvedEa,
        size: Size,
        val: u32,
    ) -> Result<(), CpuFault> {
        match ea {
            ResolvedEa::DataReg(r) => {
                self.write_d(r, size, val);
                Ok(())
            }
            ResolvedEa::AddrReg(r) => {
                self.a[r] = match size {
                    Size::Word => ((val as i16) as i32) as u32,
                    _ => val,
                };
                Ok(())
            }
            ResolvedEa::Memory { addr, predec, .. } => match size {
                Size::Byte => self.write_data8(bus, addr, val as u8),
                Size::Word => self.write_data16(bus, addr, val as u16),
                Size::Long => {
                    if predec {
                        self.write_data32_predec(bus, addr, val)
                    } else {
                        self.write_data32(bus, addr, val)
                    }
                }
            },
            ResolvedEa::Immediate(_) => Ok(()),
        }
    }
}
