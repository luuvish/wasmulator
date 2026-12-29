// SPDX-License-Identifier: MIT
//! Motorola 68000 Effective Address (`EA`) decoding, memory access, and cycle timing.

use crate::cpu::{AddressError, CpuM68k};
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
    /// `predec` is true when resolved via `-(An)` (for 68000 low-word-first 32-bit write order).
    Memory { addr: u32, predec: bool },
    /// Immediate operand already fetched from the instruction stream.
    Immediate(u32),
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
/// On MC68000, byte post-increment/pre-decrement on `A7` (stack pointer) steps by 2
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
    /// Decode a Motorola 68000 Brief Extension Word (`d8(An, Xn)` / `d8(PC, Xn)`).
    #[inline]
    pub(crate) fn compute_indexed_ea(&self, base: u32, ext: u16) -> u32 {
        let idx_reg = ((ext >> 12) & 7) as usize;
        let idx_raw = if (ext & 0x8000) != 0 {
            self.a[idx_reg]
        } else {
            self.d[idx_reg]
        };
        let idx = if (ext & 0x0800) != 0 {
            idx_raw
        } else {
            ((idx_raw as i16) as i32) as u32
        };
        let disp = ((ext as i8) as i32) as u32;
        base.wrapping_add(disp).wrapping_add(idx)
    }

    /// Resolve an effective address for data access (fetching extension words and applying
    /// `(An)+` post-increment or `-(An)` pre-decrement).
    pub(crate) fn resolve_ea<B: BusM68k>(
        &mut self,
        bus: &mut B,
        mode: u16,
        reg: u16,
        size: Size,
    ) -> Result<ResolvedEa, AddressError> {
        let r = (reg & 7) as usize;
        match mode & 7 {
            0 => Ok(ResolvedEa::DataReg(r)),
            1 => Ok(ResolvedEa::AddrReg(r)),
            2 => Ok(ResolvedEa::Memory {
                addr: self.a[r],
                predec: false,
            }),
            3 => {
                let addr = self.a[r];
                self.a[r] = addr.wrapping_add(stack_aligned_step(r, size));
                Ok(ResolvedEa::Memory {
                    addr,
                    predec: false,
                })
            }
            4 => {
                let addr = self.a[r].wrapping_sub(stack_aligned_step(r, size));
                self.a[r] = addr;
                Ok(ResolvedEa::Memory { addr, predec: true })
            }
            5 => {
                let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                Ok(ResolvedEa::Memory {
                    addr: self.a[r].wrapping_add(disp),
                    predec: false,
                })
            }
            6 => {
                let ext = self.fetch_ext_word(bus)?;
                let addr = self.compute_indexed_ea(self.a[r], ext);
                Ok(ResolvedEa::Memory {
                    addr,
                    predec: false,
                })
            }
            _ => match r {
                0 => {
                    let addr = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                    Ok(ResolvedEa::Memory {
                        addr,
                        predec: false,
                    })
                }
                1 => {
                    let hi = self.fetch_ext_word(bus)?;
                    let lo = self.fetch_ext_word(bus)?;
                    let addr = (u32::from(hi) << 16) | u32::from(lo);
                    Ok(ResolvedEa::Memory {
                        addr,
                        predec: false,
                    })
                }
                2 => {
                    let base = self.pc.wrapping_add(2);
                    let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                    Ok(ResolvedEa::Memory {
                        addr: base.wrapping_add(disp),
                        predec: false,
                    })
                }
                3 => {
                    let base = self.pc.wrapping_add(2);
                    let ext = self.fetch_ext_word(bus)?;
                    let addr = self.compute_indexed_ea(base, ext);
                    Ok(ResolvedEa::Memory {
                        addr,
                        predec: false,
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

    /// Resolve a control-mode effective address (`LEA`, `PEA`, `MOVEM`).
    ///
    /// Does NOT apply `(An)+` / `-(An)` side effects (callers for `MOVEM` handle those explicitly).
    pub(crate) fn resolve_control_ea<B: BusM68k>(
        &mut self,
        bus: &mut B,
        mode: u16,
        reg: u16,
    ) -> Result<u32, AddressError> {
        let r = (reg & 7) as usize;
        match mode & 7 {
            2..=4 => Ok(self.a[r]),
            5 => {
                let disp = (self.fetch_ext_word(bus)? as i16) as i32 as u32;
                Ok(self.a[r].wrapping_add(disp))
            }
            6 => {
                let ext = self.fetch_ext_word(bus)?;
                Ok(self.compute_indexed_ea(self.a[r], ext))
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
                    Ok(self.compute_indexed_ea(base, ext))
                }
                _ => Ok(0),
            },
            _ => Ok(0),
        }
    }

    /// Resolve a control-mode target address for `JMP`/`JSR` **without** prefetching past the
    /// last extension word (preserving exact MC68000 jump/call prefetch & cycle counts).
    ///
    /// Returns `(target_addr, next_inst_pc)` where `next_inst_pc` is the return address for `JSR`.
    pub(crate) fn resolve_jump_ea<B: BusM68k>(
        &mut self,
        bus: &mut B,
        mode: u16,
        reg: u16,
    ) -> Result<(u32, u32), AddressError> {
        let r = (reg & 7) as usize;
        match mode & 7 {
            2 => Ok((self.a[r], self.pc.wrapping_add(2))),
            5 => {
                let disp = (self.irc as i16) as i32 as u32;
                Ok((self.a[r].wrapping_add(disp), self.pc.wrapping_add(4)))
            }
            6 => {
                let ext = self.irc;
                Ok((
                    self.compute_indexed_ea(self.a[r], ext),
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
                    Ok((self.compute_indexed_ea(base, ext), self.pc.wrapping_add(4)))
                }
                _ => Ok((0, self.pc.wrapping_add(2))),
            },
            _ => Ok((0, self.pc.wrapping_add(2))),
        }
    }

    /// Read a value of width `size` from a [`ResolvedEa`].
    #[inline]
    pub(crate) fn read_ea<B: BusM68k>(
        &mut self,
        bus: &mut B,
        ea: ResolvedEa,
        size: Size,
    ) -> Result<u32, AddressError> {
        match ea {
            ResolvedEa::DataReg(r) => Ok(self.d[r] & size.mask()),
            ResolvedEa::AddrReg(r) => Ok(self.a[r] & size.mask()),
            ResolvedEa::Immediate(v) => Ok(v & size.mask()),
            ResolvedEa::Memory { addr, .. } => match size {
                Size::Byte => Ok(u32::from(self.read_data8(bus, addr))),
                Size::Word => Ok(u32::from(self.read_data16(bus, addr)?)),
                Size::Long => self.read_data32(bus, addr),
            },
        }
    }

    /// Write a value of width `size` to a [`ResolvedEa`].
    #[inline]
    pub(crate) fn write_ea<B: BusM68k>(
        &mut self,
        bus: &mut B,
        ea: ResolvedEa,
        size: Size,
        val: u32,
    ) -> Result<(), AddressError> {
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
            ResolvedEa::Memory { addr, predec } => match size {
                Size::Byte => {
                    self.write_data8(bus, addr, val as u8);
                    Ok(())
                }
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
