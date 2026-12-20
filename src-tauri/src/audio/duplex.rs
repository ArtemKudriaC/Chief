//! Session-scoped full-duplex voice AEC (`VoiceProcessingIO`) + barge-in coordination.
//! Wraps hardware AEC output/input and `BargeInGate` (duck -> restore / duck -> cut + 500ms pre-roll)
//! with strict teardown on `Idle` / timeout so idle CPU stays ~0% and Bluetooth headsets leave HFP.

pub use super::barge_in::{BargeInAction, BargeInGate, TtsTail};
pub use super::vpio::{DuplexBus, VpioUnit, VPIO_OUTPUT_RATE};
