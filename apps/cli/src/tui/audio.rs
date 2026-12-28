// SPDX-License-Identifier: MIT
//! Feature-gated live native audio backend for `wasmulator tui`.
//!
//! When built with `--features tui-audio`, opens an Apache-2.0 `cpal` stereo output stream
//! backed by a bounded ring buffer with DRC fill-ratio feedback.
//! When built without `tui-audio` (the default for headless CI), compiles cleanly with zero
//! OS audio dependencies.

use wasmulator_core_api::{AudioSink, CANONICAL_SAMPLE_RATE_HZ};

/// Live or muted TUI audio sink.
pub struct TuiAudioOutput {
    muted: bool,
    sample_rate_hz: u32,
    #[cfg(feature = "tui-audio")]
    ring: std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<f32>>>,
    #[cfg(feature = "tui-audio")]
    capacity_samples: usize,
    #[cfg(feature = "tui-audio")]
    _stream: Option<cpal::Stream>,
}

impl TuiAudioOutput {
    /// Creates a TUI audio output. Attempts to open `cpal` when `enable_live` is true and
    /// `tui-audio` feature is compiled in; falls back gracefully to silent mode on error.
    pub fn new(enable_live: bool) -> (Self, String) {
        #[cfg(feature = "tui-audio")]
        {
            if enable_live {
                match Self::open_cpal_stream() {
                    Ok(out) => {
                        let rate = out.sample_rate_hz;
                        return (out, format!("cpal live ({rate} Hz)"));
                    }
                    Err(msg) => {
                        return (Self::silent(true), format!("audio fallback (muted): {msg}"));
                    }
                }
            }
            (Self::silent(true), String::from("muted"))
        }

        #[cfg(not(feature = "tui-audio"))]
        {
            let note = if enable_live {
                String::from("muted (rebuild with --features tui-audio for live cpal audio)")
            } else {
                String::from("muted")
            };
            (Self::silent(true), note)
        }
    }

    pub fn silent(muted: bool) -> Self {
        Self {
            muted,
            sample_rate_hz: CANONICAL_SAMPLE_RATE_HZ,
            #[cfg(feature = "tui-audio")]
            ring: std::sync::Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
            #[cfg(feature = "tui-audio")]
            capacity_samples: 4096 * 2,
            #[cfg(feature = "tui-audio")]
            _stream: None,
        }
    }

    pub const fn is_muted(&self) -> bool {
        self.muted
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
    }

    pub fn toggle_mute(&mut self) -> bool {
        self.muted = !self.muted;
        self.muted
    }

    pub fn has_live_backend(&self) -> bool {
        #[cfg(feature = "tui-audio")]
        {
            self._stream.is_some()
        }
        #[cfg(not(feature = "tui-audio"))]
        {
            false
        }
    }

    #[cfg(feature = "tui-audio")]
    fn open_cpal_stream() -> Result<Self, String> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
        use std::collections::VecDeque;
        use std::sync::{Arc, Mutex};

        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| String::from("no default output audio device"))?;
        let supported = device
            .default_output_config()
            .map_err(|e| format!("failed to query default output config: {e}"))?;
        let sample_rate_hz = supported.sample_rate().0;
        let channels = supported.channels() as usize;
        let capacity_samples = 4096 * 2;
        let ring = Arc::new(Mutex::new(VecDeque::<f32>::with_capacity(capacity_samples)));
        let ring_cb = Arc::clone(&ring);

        let err_fn = |_err: cpal::StreamError| {};
        let config: cpal::StreamConfig = supported.into();
        let stream = device
            .build_output_stream(
                &config,
                move |data: &mut [f32], _| {
                    let mut guard = match ring_cb.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    for frame in data.chunks_mut(channels.max(1)) {
                        let l = guard.pop_front().unwrap_or(0.0);
                        let r = guard.pop_front().unwrap_or(l);
                        if channels == 1 {
                            frame[0] = (l + r) * 0.5;
                        } else {
                            frame[0] = l;
                            frame[1] = r;
                            for extra in frame.iter_mut().skip(2) {
                                *extra = 0.0;
                            }
                        }
                    }
                },
                err_fn,
                None,
            )
            .map_err(|e| format!("failed to build cpal output stream: {e}"))?;
        stream
            .play()
            .map_err(|e| format!("failed to start cpal stream: {e}"))?;

        Ok(Self {
            muted: false,
            sample_rate_hz,
            ring,
            capacity_samples,
            _stream: Some(stream),
        })
    }
}

impl AudioSink for TuiAudioOutput {
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    fn push_stereo_f32(&mut self, samples: &[f32]) {
        if self.muted {
            return;
        }
        #[cfg(feature = "tui-audio")]
        {
            if self._stream.is_some() {
                if let Ok(mut guard) = self.ring.lock() {
                    let aligned = samples.len() & !1;
                    for &s in &samples[..aligned] {
                        if guard.len() >= self.capacity_samples {
                            guard.pop_front();
                        }
                        guard.push_back(s);
                    }
                }
            }
        }
        #[cfg(not(feature = "tui-audio"))]
        {
            let _ = samples;
        }
    }

    fn buffer_fill_ratio(&self) -> f32 {
        #[cfg(feature = "tui-audio")]
        {
            if self._stream.is_some() {
                if let Ok(guard) = self.ring.lock() {
                    return (guard.len() as f32 / self.capacity_samples.max(1) as f32)
                        .clamp(0.0, 1.0);
                }
            }
            0.5
        }
        #[cfg(not(feature = "tui-audio"))]
        {
            0.5
        }
    }
}
