//! Zero-dependency 11-stage 7-band Broadcast Music Processor (C ABI cdylib).

pub mod biquad;
pub mod limiter;
pub mod params;
pub mod processor;

use std::mem::size_of;
use std::slice;

use params::{DspMetrics, DspParams};
use processor::BroadcastProcessor;

/// Opaque handle returned to C/Python callers.
pub struct DspHandle {
    inner: BroadcastProcessor,
}

/// Return `sizeof(DspParams)` in bytes so Python/C callers can assert exact ABI parity at load time.
#[no_mangle]
pub extern "C" fn dsp_params_size() -> u32 {
    size_of::<DspParams>() as u32
}

/// Return `sizeof(DspMetrics)` in bytes so Python/C callers can assert exact ABI parity at load time.
#[no_mangle]
pub extern "C" fn dsp_metrics_size() -> u32 {
    size_of::<DspMetrics>() as u32
}

/// Create a new broadcast processor instance for the given sample rate (Hz).
/// Passing `params == null` initializes the default Studio Punch (Focused) configuration.
#[no_mangle]
pub unsafe extern "C" fn dsp_new(sample_rate: u32, params: *const DspParams) -> *mut DspHandle {
    let cfg = if params.is_null() {
        DspParams::default()
    } else {
        *params
    };
    let handle = Box::new(DspHandle {
        inner: BroadcastProcessor::new(sample_rate, cfg),
    });
    Box::into_raw(handle)
}

/// Free a previously created processor handle. Safe to call with null.
#[no_mangle]
pub unsafe extern "C" fn dsp_free(handle: *mut DspHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Smoothly update DSP parameters on an active processor (zero audio dropouts).
#[no_mangle]
pub unsafe extern "C" fn dsp_update_params(handle: *mut DspHandle, params: *const DspParams) {
    if handle.is_null() || params.is_null() {
        return;
    }
    (*handle).inner.update_params(*params);
}

/// Reset all filter, AGC, stereo, glue, and limiter internal states to silence.
#[no_mangle]
pub unsafe extern "C" fn dsp_reset(handle: *mut DspHandle) {
    if handle.is_null() {
        return;
    }
    (*handle).inner.reset();
}

/// Return processing latency in stereo sample frames.
#[no_mangle]
pub unsafe extern "C" fn dsp_latency_samples(handle: *const DspHandle) -> u32 {
    if handle.is_null() {
        return 0;
    }
    (*handle).inner.latency_samples() as u32
}

/// Process `num_frames` of interleaved stereo `f32` samples (`2 * num_frames` floats) in-place.
#[no_mangle]
pub unsafe extern "C" fn dsp_process_interleaved_f32(
    handle: *mut DspHandle,
    samples: *mut f32,
    num_frames: usize,
) {
    if handle.is_null() || samples.is_null() || num_frames == 0 {
        return;
    }
    let slice = slice::from_raw_parts_mut(samples, num_frames * 2);
    (*handle).inner.process_interleaved_f32(slice);
}

/// Snapshot current real-time telemetry (RMS, true peak, AGC gain, 7-band GR, glue GR, stereo gains, limiter GR).
#[no_mangle]
pub unsafe extern "C" fn dsp_get_metrics(handle: *const DspHandle, out: *mut DspMetrics) {
    if handle.is_null() || out.is_null() {
        return;
    }
    *out = (*handle).inner.metrics();
}

/// Return the default parameter struct (useful for verifying C-ABI struct layout).
#[no_mangle]
pub unsafe extern "C" fn dsp_default_params(out: *mut DspParams) {
    if !out.is_null() {
        *out = DspParams::default();
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;
    use std::time::Instant;

    use crate::biquad::{Crossover7Band, CROSSOVER_FREQS_HZ, NUM_BANDS};
    use crate::limiter::{
        FinalLimiterClipper, FinalStageControls, Oversampler2xClipper, Oversampler4xClipper,
        OVERSAMPLER_2X_DELAY, OVERSAMPLER_4X_DELAY,
    };
    use crate::params::DspParams;
    use crate::processor::BroadcastProcessor;

    #[test]
    fn test_7band_lr4_crossover_flat_magnitude_sum() {
        let fs = 44100.0;
        let test_freqs = [
            25.0, 40.0, 60.0, 90.0, 150.0, 240.0, 400.0, 700.0, 1200.0, 2100.0, 3500.0, 6000.0,
            9000.0, 14000.0, 18000.0,
        ];
        for &fc in &test_freqs {
            let mut xo = Crossover7Band::new(fs);
            let warmup = 44100;
            let measure = 22050;
            let mut in_sq = 0.0_f64;
            let mut out_sq = 0.0_f64;

            for n in 0..(warmup + measure) {
                let x = (2.0 * PI * fc * (n as f64) / fs).sin();
                let bands = xo.split(x, x);
                let mut sum = 0.0_f64;
                for b in 0..NUM_BANDS {
                    sum += bands[b].0;
                }
                if n >= warmup {
                    in_sq += x * x;
                    out_sq += sum * sum;
                }
            }
            let gain_db = 10.0 * (out_sq / in_sq).log10();
            assert!(
                gain_db.abs() < 0.01,
                "7-band LR4 crossover sum deviated at {fc} Hz: {gain_db:+.5} dB (crossovers={CROSSOVER_FREQS_HZ:?})"
            );
        }
    }

    #[test]
    fn test_strict_true_peak_ceiling_under_heavy_drive() {
        let fs = 48000;
        let mut p = DspParams::default();
        p.final_drive_db = 6.0;
        p.power_pct = 100.0;
        p.range_pct = 100.0;
        p.deep_bass_db = 8.0;
        p.mid_bass_db = 6.0;
        p.glue_density_pct = 90.0;
        p.clip_vs_limit_pct = 100.0;
        p.output_ceiling_dbtp = -1.0;

        let mut proc = BroadcastProcessor::new(fs, p);
        let ceiling_lin = 10.0_f64.powf(-1.0 / 20.0) as f32;

        let frames = fs as usize * 2;
        let mut buf = vec![0.0_f32; frames * 2];
        for i in 0..frames {
            let t = i as f64 / fs as f64;
            let burst = if (i % 12000) < 200 { 2.5 } else { 0.8 };
            let l = burst
                * ((2.0 * PI * 55.0 * t).sin()
                    + 0.7 * (2.0 * PI * 440.0 * t).sin()
                    + 0.5 * (2.0 * PI * 5200.0 * t).sin());
            let r = burst
                * ((2.0 * PI * 65.0 * t).sin()
                    + 0.7 * (2.0 * PI * 660.0 * t).sin()
                    + 0.5 * (2.0 * PI * 8500.0 * t).sin());
            buf[i * 2] = l as f32;
            buf[i * 2 + 1] = r as f32;
        }

        proc.process_interleaved_f32(&mut buf);

        let max_sample = buf.iter().fold(0.0_f32, |acc, &v| {
            assert!(v.is_finite(), "Output contained NaN or Inf");
            acc.max(v.abs())
        });
        assert!(
            max_sample <= ceiling_lin + 1e-4,
            "Sample peak {max_sample} exceeded ceiling {ceiling_lin}"
        );
        let m = proc.metrics();
        assert!(
            m.output_true_peak_dbtp <= -0.95,
            "True peak {} dBTP exceeded -1.0 dBTP target",
            m.output_true_peak_dbtp
        );
    }

    #[test]
    fn test_agc_gate_freezes_during_fadeout_and_silence() {
        let fs = 44100;
        let mut p = DspParams::default();
        p.range_pct = 90.0;
        p.agc_max_range_db = 12.0;
        p.agc_freeze_db = -42.0;
        p.agc_gate_slow_db = -30.0;

        let mut proc = BroadcastProcessor::new(fs, p);

        let mut active = vec![0.0_f32; fs as usize * 3];
        for i in 0..(fs as usize * 3 / 2) {
            let v = (0.178 * (2.0 * PI * 1000.0 * i as f64 / fs as f64).sin()) as f32;
            active[i * 2] = v;
            active[i * 2 + 1] = v;
        }
        proc.process_interleaved_f32(&mut active);
        let gain_before_silence = proc.metrics().agc_gain_db;

        let mut quiet = vec![0.0_f32; fs as usize * 4];
        for i in 0..(fs as usize * 2) {
            let v = (0.00056 * (2.0 * PI * 800.0 * i as f64 / fs as f64).sin()) as f32;
            quiet[i * 2] = v;
            quiet[i * 2 + 1] = v;
        }
        proc.process_interleaved_f32(&mut quiet);
        let gain_after_silence = proc.metrics().agc_gain_db;

        assert!(
            gain_after_silence <= gain_before_silence + 0.5,
            "AGC pumped up during below-gate silence: before={gain_before_silence:.2} dB, after={gain_after_silence:.2} dB"
        );
    }

    #[test]
    fn test_agc_sidechain_hpf_ignores_sub_bass_ducking() {
        let fs = 44100;
        let mut p_flat = DspParams::default();
        p_flat.agc_max_range_db = 12.0;
        p_flat.range_pct = 100.0;
        p_flat.agc_speed_pct = 80.0;
        p_flat.agc_sidechain_hpf_hz = 20.0;

        let mut p_hpf = p_flat;
        p_hpf.agc_sidechain_hpf_hz = 220.0;

        // Loud 45 Hz sub-bass + quiet 1 kHz vocal tone
        let frames = fs as usize * 2;
        let mut buf1 = vec![0.0_f32; frames * 2];
        for i in 0..frames {
            let t = i as f64 / fs as f64;
            let v = (0.55 * (2.0 * PI * 45.0 * t).sin() + 0.08 * (2.0 * PI * 1000.0 * t).sin()) as f32;
            buf1[i * 2] = v;
            buf1[i * 2 + 1] = v;
        }
        let mut buf2 = buf1.clone();

        let mut proc_flat = BroadcastProcessor::new(fs, p_flat);
        let mut proc_hpf = BroadcastProcessor::new(fs, p_hpf);
        proc_flat.process_interleaved_f32(&mut buf1);
        proc_hpf.process_interleaved_f32(&mut buf2);

        // With 220 Hz sidechain HPF, the loud 45 Hz sub does NOT duck the AGC nearly as hard
        assert!(
            proc_hpf.metrics().agc_gain_db > proc_flat.metrics().agc_gain_db + 3.0,
            "Sidechain HPF failed to ignore 45 Hz sub: flat={:.2} dB, hpf={:.2} dB",
            proc_flat.metrics().agc_gain_db,
            proc_hpf.metrics().agc_gain_db
        );
    }

    #[test]
    fn test_multiband_stereo_widens_highs_while_tightening_low_mids() {
        let fs = 44100;
        let frames = fs as usize * 2;

        // Signal with identical moderate S/M ratio (0.45) at BOTH 250 Hz (Band 3 Low-Mid)
        // and 5 kHz (Band 6 Brilliance)
        let mut buf = vec![0.0_f32; frames * 2];
        for i in 0..frames {
            let t = i as f64 / fs as f64;
            let m250 = 0.12 * (2.0 * PI * 250.0 * t).sin();
            let s250 = 0.06 * (2.0 * PI * 253.0 * t).sin(); // ratio = 0.50 (wider than Low-Mid target)
            let m5k = 0.08 * (2.0 * PI * 5000.0 * t).sin();
            let s5k = 0.012 * (2.0 * PI * 5020.0 * t).sin(); // ratio = 0.15 (narrower than Brilliance target)
            buf[i * 2] = (m250 + s250 + m5k + s5k) as f32;
            buf[i * 2 + 1] = (m250 - s250 + m5k - s5k) as f32;
        }

        let mut p = DspParams::default();
        p.stereo_width_enabled = 1;
        p.stereo_width_pct = 0.0;
        p.stereo_band_trim_pct = [-35.0, 0.0, 0.0, 35.0]; // tighten Low-Mid, open Highs
        p.stereo_max_boost_db = 8.0;
        p.stereo_max_atten_db = 8.0;

        let mut proc = BroadcastProcessor::new(fs, p);
        proc.process_interleaved_f32(&mut buf);
        let m = proc.metrics();

        // Band 3 (index 0 in stereo_band_gain_db) attenuated (tightened < 0 dB) while Band 6 (index 3) boosted (> 0 dB)!
        assert!(
            m.stereo_band_gain_db[0] < -1.0,
            "Expected Low-Mid stereo tightening < -1 dB, got {:+.2} dB",
            m.stereo_band_gain_db[0]
        );
        assert!(
            m.stereo_band_gain_db[3] > 1.5,
            "Expected Brilliance stereo widening > +1.5 dB, got {:+.2} dB",
            m.stereo_band_gain_db[3]
        );
    }

    #[test]
    fn test_wb2_glue_stage_engages_smoothly() {
        let fs = 44100;
        let frames = fs as usize * 2;
        let mut buf = vec![0.0_f32; frames * 2];
        for i in 0..frames {
            let t = i as f64 / fs as f64;
            let v = (0.35 * (2.0 * PI * 440.0 * t).sin() + 0.20 * (2.0 * PI * 1800.0 * t).sin()) as f32;
            buf[i * 2] = v;
            buf[i * 2 + 1] = v;
        }
        let mut p = DspParams::default();
        p.glue_density_pct = 85.0;
        let mut proc = BroadcastProcessor::new(fs, p);
        proc.process_interleaved_f32(&mut buf);
        let glue_gr = proc.metrics().glue_gr_db;
        assert!(
            glue_gr < -0.5,
            "Expected WB2 glue compression GR < -0.5 dB, got {glue_gr:+.2} dB"
        );
    }

    #[test]
    fn test_split_clip_vs_limit_zero_clipping_at_zero_balance() {
        let fs = 48000.0_f64;
        let ceiling = 10.0_f64.powf(-1.0 / 20.0);
        let ctrl_pure_lim = FinalStageControls::compute(fs, 3.0, ceiling, 0.4, 0.6, 0.0, 0.0);
        assert!(!ctrl_pure_lim.clip_enabled);

        let mut stage = FinalLimiterClipper::new(fs);
        for n in 0..12000 {
            let x = 0.9 * (2.0 * PI * 440.0 * n as f64 / fs).sin();
            let (yl, _) = stage.process(x, x, &ctrl_pure_lim);
            assert!(yl.abs() <= ceiling + 1e-4);
        }
        assert!(
            stage.clip_samples_window < 0.01,
            "Expected 0% clip activity when clip_vs_limit == 0%, got {}",
            stage.clip_samples_window
        );
    }

    #[test]
    fn test_bypass_passes_signal_cleanly_and_no_nans_on_bad_inputs() {
        let fs = 44100;
        let mut p = DspParams::default();
        p.enabled = 0;
        let mut proc = BroadcastProcessor::new(fs, p);

        let mut buf = vec![0.25_f32, -0.5_f32, f32::NAN, f32::INFINITY, 0.1, -0.1];
        proc.process_interleaved_f32(&mut buf);

        assert!((buf[0] - 0.25).abs() < 1e-5);
        assert!((buf[1] + 0.5).abs() < 1e-5);
        assert!(buf.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_realtime_cpu_budget_48khz_stereo() {
        let fs = 48000;
        let mut proc = BroadcastProcessor::new(fs, DspParams::default());
        let frames = fs as usize * 10;
        let mut buf = vec![0.15_f32; frames * 2];
        for i in 0..frames {
            let v = (0.2 * ((i as f64) * 0.05).sin()) as f32;
            buf[i * 2] = v;
            buf[i * 2 + 1] = -v;
        }

        let start = Instant::now();
        proc.process_interleaved_f32(&mut buf);
        let elapsed = start.elapsed().as_secs_f64();
        let realtime_ratio = elapsed / 10.0;
        eprintln!(
            "Broadcast engine processed 10.0s @ 48kHz stereo in {:.3}s ({:.2}% single-core CPU)",
            elapsed,
            realtime_ratio * 100.0
        );
        assert!(
            realtime_ratio < 0.8,
            "Processing too slow: {:.1}% of real-time",
            realtime_ratio * 100.0
        );
    }

    #[test]
    fn test_bass_clipper_zero_notch_around_130_150hz_when_not_clipping() {
        let fs = 44100;
        let mut p = DspParams::default();
        p.agc_enabled = 0;
        p.range_pct = 0.0;
        p.power_pct = 0.0;
        p.deep_bass_db = 0.0;
        p.mid_bass_db = 0.0;
        p.presence_db = 0.0;
        p.highs_db = 0.0;
        p.bass_warmth_pct = 0.0;
        p.wb1_density_pct = 0.0;
        p.glue_density_pct = 0.0;
        p.transient_restore_pct = 0.0;
        p.final_treble_db = 0.0;
        p.stereo_width_enabled = 0;
        p.bass_mono_enabled = 0;
        p.final_drive_db = 2.0;
        p.bass_clip_pct = 85.0;
        p.band_trim_db = [0.0; NUM_BANDS];

        let measure_freq = |hz: f64| -> f64 {
            let mut proc = BroadcastProcessor::new(fs, p);
            let warmup = fs as usize;
            let meas = fs as usize / 2;
            let mut buf = vec![0.0_f32; (warmup + meas) * 2];
            for i in 0..(warmup + meas) {
                let v = (0.05 * (2.0 * PI * hz * i as f64 / fs as f64).sin()) as f32;
                buf[i * 2] = v;
                buf[i * 2 + 1] = v;
            }
            proc.process_interleaved_f32(&mut buf);
            let mut sum_sq = 0.0_f64;
            for i in warmup..(warmup + meas) {
                let v = buf[i * 2] as f64;
                sum_sq += v * v;
            }
            10.0 * (sum_sq / meas as f64).log10()
        };

        let ref_db = measure_freq(400.0);
        for &hz in &[80.0, 120.0, 130.0, 140.0, 150.0, 160.0, 200.0] {
            let db = measure_freq(hz);
            let delta = db - ref_db;
            assert!(
                delta.abs() < 0.35,
                "Unexpected bass clipper notch/bump at {hz} Hz: {delta:+.3} dB"
            );
        }
    }

    #[test]
    fn test_final_clipper_flat_high_frequency_response() {
        for &(fs, test_freqs) in &[
            (44100.0_f64, &[1000.0_f64, 15000.0, 18000.0, 19000.0][..]),
            (48000.0_f64, &[1000.0_f64, 15000.0, 18000.0, 19000.0, 20000.0][..]),
        ] {
            let ceiling = 10.0_f64.powf(-1.0 / 20.0);
            let ctrl = FinalStageControls::compute(fs, 2.0, ceiling, 0.4, 0.7, 0.55, 0.50);
            assert!(ctrl.clip_enabled);

            let measure_hf = |hz: f64| -> f64 {
                let mut stage = FinalLimiterClipper::new(fs);
                let warmup = 4096;
                let meas = 8192;
                let mut in_sq = 0.0_f64;
                let mut out_sq = 0.0_f64;
                for n in 0..(warmup + meas) {
                    let x = 0.1 * (2.0 * PI * hz * n as f64 / fs).sin();
                    let (yl, _) = stage.process(x, x, &ctrl);
                    if n >= warmup {
                        in_sq += (x * ctrl.drive_lin).powi(2);
                        out_sq += yl * yl;
                    }
                }
                10.0 * (out_sq / in_sq).log10()
            };

            let ref_db = measure_hf(1000.0);
            for &hz in test_freqs {
                let delta = measure_hf(hz) - ref_db;
                assert!(
                    delta.abs() < 0.25,
                    "Final clipper rolled off HF at {hz} Hz (fs={fs}): {delta:+.3} dB"
                );
            }
        }
    }

    #[test]
    fn test_lookahead_limiter_smooth_ramp_no_gain_step() {
        let fs = 48000.0_f64;
        let ceiling = 10.0_f64.powf(-1.0 / 20.0);
        let ctrl = FinalStageControls::compute(fs, -3.0, ceiling, 0.5, 0.7, 0.0, 0.0);
        assert!(!ctrl.clip_enabled);

        let mut stage = FinalLimiterClipper::new(fs);
        let mut prev_gr = 1.0_f64;
        let mut max_step = 0.0_f64;
        let mut max_out = 0.0_f64;

        for n in 0..24000 {
            let amp = if (9600..10200).contains(&n) { 4.0 } else { 0.1 };
            let x = amp * (2.0 * PI * 440.0 * n as f64 / fs).sin();
            let (yl, yr) = stage.process(x, x, &ctrl);
            let gr = stage.last_gr_lin;
            let step = (gr - prev_gr).abs();
            if step > max_step {
                max_step = step;
            }
            prev_gr = gr;
            max_out = max_out.max(yl.abs().max(yr.abs()));
        }

        assert!(
            max_step < 0.015,
            "Limiter stepped gain abruptly instead of ramping smoothly: max_step={max_step:.5}"
        );
        assert!(
            max_out <= ceiling + 1e-4,
            "Limiter overshot ceiling: max_out={max_out:.4} > ceiling={ceiling:.4}"
        );
    }

    #[test]
    fn test_agc_bypass_holds_zero_db_gain() {
        let fs = 44100;
        let mut p = DspParams::default();
        p.agc_enabled = 0;
        p.range_pct = 90.0;
        let mut proc = BroadcastProcessor::new(fs, p);

        let mut buf = vec![0.0_f32; fs as usize * 4];
        for i in 0..(fs as usize * 2) {
            let v = (0.0316 * (2.0 * PI * 440.0 * i as f64 / fs as f64).sin()) as f32;
            buf[i * 2] = v;
            buf[i * 2 + 1] = v;
        }
        proc.process_interleaved_f32(&mut buf);
        let agc_db = proc.metrics().agc_gain_db;
        assert!(
            agc_db.abs() < 0.01,
            "Expected 0.0 dB AGC gain when agc_enabled=0, got {agc_db:+.3} dB"
        );
    }

    #[test]
    fn test_agc_max_range_limit_strictly_caps_boost() {
        let fs = 44100;
        let mut p = DspParams::default();
        p.agc_enabled = 1;
        p.range_pct = 100.0;
        p.agc_max_range_db = 3.0;
        p.agc_speed_pct = 85.0;
        p.agc_gate_slow_db = -40.0;
        let mut proc = BroadcastProcessor::new(fs, p);

        let mut buf = vec![0.0_f32; fs as usize * 8];
        for i in 0..(fs as usize * 4) {
            let v = (0.016 * (2.0 * PI * 440.0 * i as f64 / fs as f64).sin()) as f32;
            buf[i * 2] = v;
            buf[i * 2 + 1] = v;
        }
        proc.process_interleaved_f32(&mut buf);
        let agc_db = proc.metrics().agc_gain_db;
        assert!(
            agc_db > 1.5 && agc_db <= 3.05,
            "Expected AGC gain capped at <= +3.0 dB, got {agc_db:+.3} dB"
        );
    }

    #[test]
    fn test_mono_bass_independent_cutoff_and_off_toggle() {
        let fs = 44100;
        let frames = fs as usize;
        let make_sig = |hz: f64| -> Vec<f32> {
            let mut b = vec![0.0_f32; frames * 2];
            for i in 0..frames {
                let s = (0.12 * (2.0 * PI * hz * i as f64 / fs as f64).sin()) as f32;
                b[i * 2] = s;
                b[i * 2 + 1] = -s;
            }
            b
        };
        let side_rms = |buf: &[f32]| -> f64 {
            let start = frames / 2;
            let mut sq = 0.0_f64;
            for i in start..frames {
                let s = 0.5 * (buf[i * 2] as f64 - buf[i * 2 + 1] as f64);
                sq += s * s;
            }
            (sq / (frames - start) as f64).sqrt()
        };

        let mut p_on = DspParams::default();
        p_on.range_pct = 0.0;
        p_on.power_pct = 0.0;
        p_on.stereo_width_enabled = 0;
        p_on.bass_mono_enabled = 1;
        p_on.bass_mono_freq_hz = 180.0;

        let mut p_off = p_on;
        p_off.bass_mono_enabled = 0;

        let mut b90_on = make_sig(90.0);
        let mut b90_off = make_sig(90.0);
        let mut b600_on = make_sig(600.0);
        let mut b600_off = make_sig(600.0);

        BroadcastProcessor::new(fs, p_on).process_interleaved_f32(&mut b90_on);
        BroadcastProcessor::new(fs, p_off).process_interleaved_f32(&mut b90_off);
        BroadcastProcessor::new(fs, p_on).process_interleaved_f32(&mut b600_on);
        BroadcastProcessor::new(fs, p_off).process_interleaved_f32(&mut b600_off);

        assert!(side_rms(&b90_on) < side_rms(&b90_off) * 0.12);
        assert!(side_rms(&b600_on) > side_rms(&b600_off) * 0.90);
    }

    #[test]
    fn test_oversampler_4x_exact_integer_group_delay() {
        let mut os = Oversampler4xClipper::new();
        let mut peak_idx = 0usize;
        let mut peak_val = 0.0_f64;
        let mut out = Vec::with_capacity(96);
        for n in 0..96 {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let (yl, _, _) = os.process_clip(x, x, 10.0, 9.0, 1.0, false);
            out.push(yl);
            if yl.abs() > peak_val {
                peak_val = yl.abs();
                peak_idx = n;
            }
        }
        assert_eq!(
            peak_idx, OVERSAMPLER_4X_DELAY,
            "Oversampler4x impulse peak landed at {peak_idx} instead of exact integer {OVERSAMPLER_4X_DELAY}"
        );
        // Ideal band-limited impulse through a 0.97-Nyquist anti-aliasing half-band FIR has peak ~0.969
        assert!(
            peak_val > 0.95 && peak_val <= 1.01,
            "Oversampler4x impulse peak amplitude was {peak_val:.5}"
        );

        let mut os2 = Oversampler2xClipper::new();
        let mut p2_idx = 0usize;
        let mut p2_val = 0.0_f64;
        for n in 0..32 {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let (yl, _, _) = os2.process_clip(x, x, 10.0, 9.0, 1.0, false);
            if yl.abs() > p2_val {
                p2_val = yl.abs();
                p2_idx = n;
            }
        }
        assert_eq!(
            p2_idx, OVERSAMPLER_2X_DELAY,
            "Oversampler2x impulse peak landed at {p2_idx} instead of exact integer {OVERSAMPLER_2X_DELAY}"
        );
    }

    #[test]
    fn test_smpte_two_tone_imd_60hz_7khz_stays_ultra_clean_at_plus_6db_drive() {
        // Standard 4:1 two-tone IMD test: 60 Hz + 7 kHz at -6 dBFS combined peak, measured over
        // last 2 s of 6 s @ 48 kHz. Summed sideband energy at 7 kHz ± {60, 120, 180, 240} Hz re 7 kHz.
        let fs = 48000_usize;
        let total_frames = fs * 6;
        let meas_frames = fs * 2;
        let start = total_frames - meas_frames;

        let measure_imd_db = |label: &str, p: DspParams| -> f64 {
            let mut proc = BroadcastProcessor::new(fs as u32, p);
            let mut buf = vec![0.0_f32; total_frames * 2];
            // 4:1 amplitude ratio scaled to -6 dBFS combined peak (~0.5012)
            let a_60 = 0.40095;
            let a_7k = 0.10024;
            for i in 0..total_frames {
                let t = i as f64 / fs as f64;
                let v = (a_60 * (2.0 * PI * 60.0 * t).sin() + a_7k * (2.0 * PI * 7000.0 * t).sin())
                    as f32;
                buf[i * 2] = v;
                buf[i * 2 + 1] = v;
            }
            proc.process_interleaved_f32(&mut buf);
            let m = proc.metrics();

            let bin_pwr = |freq_hz: f64| -> f64 {
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                let w = 2.0 * PI * freq_hz / fs as f64;
                for i in 0..meas_frames {
                    let s = buf[(start + i) * 2] as f64;
                    let ang = w * i as f64;
                    re += s * ang.cos();
                    im -= s * ang.sin();
                }
                re * re + im * im
            };

            let p_carrier = bin_pwr(7000.0).max(1e-24);
            let mut p_sidebands = 0.0_f64;
            let mut sbs = [0.0_f64; 4];
            for (k, &df) in [60.0, 120.0, 180.0, 240.0].iter().enumerate() {
                let ps = bin_pwr(7000.0 - df) + bin_pwr(7000.0 + df);
                sbs[k] = 10.0 * (ps / p_carrier).max(1e-20).log10();
                p_sidebands += ps;
            }
            let tot = 10.0 * (p_sidebands / p_carrier).max(1e-20).log10();
            eprintln!(
                "{label:24} | TOT={tot:+6.1} | ±60={:+5.1} ±120={:+5.1} ±180={:+5.1} ±240={:+5.1} | limGR={:+5.2} clip={:4.1}% wb1={:+5.2} wb2={:+5.2}",
                sbs[0], sbs[1], sbs[2], sbs[3], m.final_limiter_gr_db, m.clip_activity_pct, m.wb1_gr_db, m.glue_gr_db
            );
            tot
        };

        let mut p_drive6 = DspParams::default();
        p_drive6.final_drive_db = 6.0;
        let imd_drive6 = measure_imd_db("+6dB default", p_drive6);

        let mut p_noclip = p_drive6;
        p_noclip.clip_vs_limit_pct = 0.0;
        let imd_noclip = measure_imd_db("+6dB clip=0", p_noclip);

        let mut p_clip100 = DspParams::default();
        p_clip100.final_drive_db = 6.0;
        p_clip100.clip_vs_limit_pct = 100.0;
        let imd_clip100 = measure_imd_db("+6dB clip=100", p_clip100);

        eprintln!(
            "SMPTE 60Hz+7kHz IMD: +6dB={imd_drive6:+.1} dB, +6dB/clip=0={imd_noclip:+.1} dB, +6dB/clip=100={imd_clip100:+.1} dB"
        );
        assert!(
            imd_drive6 < -70.0,
            "Expected +6 dB drive IMD < -70 dB, got {imd_drive6:+.1} dB"
        );
        assert!(
            imd_noclip < -70.0,
            "Expected +6 dB pure-limiter IMD < -70 dB, got {imd_noclip:+.1} dB"
        );
        assert!(
            imd_clip100 < -70.0,
            "Expected +6 dB & clip=100% IMD < -70 dB, got {imd_clip100:+.1} dB"
        );
    }

    #[test]
    fn test_noise_gate_preserves_quiet_band7_air_down_to_minus_62dbfs() {
        let fs = 48000;
        let mut p_ng = DspParams::default();
        p_ng.noise_gate_depth_db = 12.0;
        p_ng.noise_gate_thresh_db = -74.0; // Band 7 gates at -80 dBFS
        p_ng.agc_enabled = 0;
        p_ng.wb1_density_pct = 0.0;
        p_ng.glue_density_pct = 0.0;
        p_ng.transient_restore_pct = 0.0;

        let mut p_no_ng = p_ng;
        p_no_ng.noise_gate_depth_db = 0.0;

        // Quiet -62 dBFS 12 kHz cymbal/air tail (previously gated by -56 dBFS threshold in v2!)
        let frames = fs as usize;
        let amp = 10.0_f64.powf(-62.0 / 20.0) * std::f64::consts::SQRT_2;
        let mut b1 = vec![0.0_f32; frames * 2];
        for i in 0..frames {
            let v = (amp * (2.0 * PI * 12000.0 * i as f64 / fs as f64).sin()) as f32;
            b1[i * 2] = v;
            b1[i * 2 + 1] = v;
        }
        let mut b2 = b1.clone();
        BroadcastProcessor::new(fs, p_ng).process_interleaved_f32(&mut b1);
        BroadcastProcessor::new(fs, p_no_ng).process_interleaved_f32(&mut b2);

        let rms = |b: &[f32]| -> f64 {
            let s = frames / 2;
            let sq: f64 = b[s * 2..].iter().map(|&x| (x as f64) * (x as f64)).sum();
            (sq / ((frames - s) * 2) as f64).sqrt()
        };
        let delta_db = 20.0 * (rms(&b1) / rms(&b2).max(1e-12)).log10();
        assert!(
            delta_db.abs() < 0.25,
            "Quiet -62 dBFS 12 kHz air was unexpectedly gated: {delta_db:+.2} dB"
        );
    }

    #[test]
    fn test_wb1_glue_and_two_band_agc_and_transient_restorer() {
        let fs = 48000;
        let frames = fs as usize * 3;
        // Brickwalled low-crest pulsed signal (steady bed + sharp periodic drum hits)
        let mut buf = vec![0.0_f32; frames * 2];
        for i in 0..frames {
            let t = i as f64 / fs as f64;
            let phase = t % 0.4;
            let env = if phase < 0.015 { 0.45 } else { 0.20 };
            let v = (env
                * (0.65 * (2.0 * PI * 70.0 * t).sin()
                    + 0.45 * (2.0 * PI * 900.0 * t).sin()
                    + 0.25 * (2.0 * PI * 5000.0 * t).sin())) as f32;
            buf[i * 2] = v;
            buf[i * 2 + 1] = v;
        }

        let mut p = DspParams::default();
        p.transient_restore_pct = 80.0;
        p.wb1_density_pct = 75.0;
        p.agc_bass_coupling_pct = 30.0;
        p.agc_max_range_db = 10.0;
        let mut proc = BroadcastProcessor::new(fs, p);
        proc.process_interleaved_f32(&mut buf);
        let m = proc.metrics();

        assert!(
            m.transient_boost_db > 0.3,
            "Expected transient restorer boost > 0.3 dB on pulsed hits, got {:+.2} dB",
            m.transient_boost_db
        );
        assert!(
            m.wb1_gr_db < -0.5,
            "Expected WB1 pre-multiband glue GR < -0.5 dB, got {:+.2} dB",
            m.wb1_gr_db
        );
        assert!(m.agc_bass_gain_db.is_finite());
    }

    #[test]
    fn test_post_clipper_treble_trim_shapes_highs_without_ceiling_overshoot() {
        let fs = 48000;
        let frames = fs as usize;
        let make_10k = |amp: f64| -> Vec<f32> {
            let mut b = vec![0.0_f32; frames * 2];
            for i in 0..frames {
                let v = (amp * (2.0 * PI * 10000.0 * i as f64 / fs as f64).sin()) as f32;
                b[i * 2] = v;
                b[i * 2 + 1] = v;
            }
            b
        };

        let mut p_cut = DspParams::default();
        p_cut.final_treble_db = -4.0;
        let mut p_boost = DspParams::default();
        p_boost.final_treble_db = 4.0;
        p_boost.final_drive_db = 4.0;

        let mut b_cut = make_10k(0.25);
        let mut b_boost = make_10k(0.25);
        let mut proc_cut = BroadcastProcessor::new(fs, p_cut);
        let mut proc_boost = BroadcastProcessor::new(fs, p_boost);
        proc_cut.process_interleaved_f32(&mut b_cut);
        proc_boost.process_interleaved_f32(&mut b_boost);

        let rms = |b: &[f32]| -> f64 {
            let s = frames / 2;
            let sq: f64 = b[s * 2..].iter().map(|&x| (x as f64) * (x as f64)).sum();
            (sq / ((frames - s) * 2) as f64).sqrt()
        };
        assert!(rms(&b_cut) < rms(&b_boost) * 0.72);
        assert!(
            proc_boost.metrics().output_true_peak_dbtp <= -0.95,
            "Positive final_treble_db overshot -1.0 dBTP ceiling: {:.2}",
            proc_boost.metrics().output_true_peak_dbtp
        );
    }

    #[test]
    fn test_v31_midband_imd_highs_dip_and_ccif_18khz() {
        let fs = 48000_usize;

        // 1. 300 Hz + 1.8 kHz (4:1 @ -6 dBFS) at +6 dB drive & 100% clip balance
        let total = fs * 6;
        let meas = fs * 2;
        let start = total - meas;
        let mut p = DspParams::default();
        p.final_drive_db = 6.0;
        p.clip_vs_limit_pct = 100.0;
        let mut buf = vec![0.0_f32; total * 2];
        for i in 0..total {
            let t = i as f64 / fs as f64;
            let v = (0.40095 * (2.0 * PI * 300.0 * t).sin()
                + 0.10024 * (2.0 * PI * 1800.0 * t).sin()) as f32;
            buf[i * 2] = v;
            buf[i * 2 + 1] = v;
        }
        BroadcastProcessor::new(fs as u32, p).process_interleaved_f32(&mut buf);
        let bin_pwr = |data: &[f32], s0: usize, n: usize, hz: f64| -> f64 {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            let w = 2.0 * PI * hz / fs as f64;
            for i in 0..n {
                let s = data[(s0 + i) * 2] as f64;
                let ang = w * i as f64;
                re += s * ang.cos();
                im -= s * ang.sin();
            }
            re * re + im * im
        };
        let p_1800 = bin_pwr(&buf, start, meas, 1800.0).max(1e-24);
        let mut sb_mid = 0.0_f64;
        for &df in &[300.0, 600.0, 900.0, 1200.0] {
            sb_mid += bin_pwr(&buf, start, meas, 1800.0 - df)
                + bin_pwr(&buf, start, meas, 1800.0 + df);
        }
        let mid_imd_db = 10.0 * (sb_mid / p_1800).max(1e-20).log10();

        // 2. Highs dip: steady 7 kHz while -4 dBFS 60 Hz burst switches on/off at +6 dB drive
        let mut p_dip = DspParams::default();
        p_dip.final_drive_db = 6.0;
        let n_dip = fs * 8;
        let mut b_dip = vec![0.0_f32; n_dip * 2];
        let b_amp = 10.0_f64.powf(-4.0 / 20.0);
        for i in 0..n_dip {
            let t = i as f64 / fs as f64;
            let burst = if (t % 2.0) >= 1.0 {
                b_amp * (2.0 * PI * 60.0 * t).sin()
            } else {
                0.0
            };
            let v = (burst + 0.08 * (2.0 * PI * 7000.0 * t).sin()) as f32;
            b_dip[i * 2] = v;
            b_dip[i * 2 + 1] = v;
        }
        BroadcastProcessor::new(fs as u32, p_dip).process_interleaved_f32(&mut b_dip);
        let p_off = bin_pwr(&b_dip, (4.3 * fs as f64) as usize, (0.6 * fs as f64) as usize, 7000.0);
        let p_on = bin_pwr(&b_dip, (5.3 * fs as f64) as usize, (0.6 * fs as f64) as usize, 7000.0);
        let highs_dip_db = 10.0 * (p_off / p_on.max(1e-24)).log10();

        // 3. CCIF 19 + 20 kHz -> 18 kHz product
        let n_ccif = fs * 4;
        let mut b_ccif = vec![0.0_f32; n_ccif * 2];
        for i in 0..n_ccif {
            let t = i as f64 / fs as f64;
            let v = (0.15 * (2.0 * PI * 19000.0 * t).sin()
                + 0.15 * (2.0 * PI * 20000.0 * t).sin()) as f32;
            b_ccif[i * 2] = v;
            b_ccif[i * 2 + 1] = v;
        }
        BroadcastProcessor::new(fs as u32, DspParams::default()).process_interleaved_f32(&mut b_ccif);
        let p_19k = bin_pwr(&b_ccif, fs * 2, fs * 2, 19000.0).max(1e-24);
        let p_18k = bin_pwr(&b_ccif, fs * 2, fs * 2, 18000.0);
        let ccif_18k_db = 10.0 * (p_18k / p_19k).max(1e-20).log10();

        eprintln!(
            "Mid-band/HF metrics: 300+1.8k IMD(+6/100)={mid_imd_db:+.1} dB | HighsDip(+6)={highs_dip_db:.2} dB | CCIF 18k={ccif_18k_db:+.1} dB"
        );
        assert!(
            mid_imd_db < -50.0,
            "Expected 300+1.8k IMD < -50 dB at +6dB/100% clip (was -17.6 dB in v2, -29.8 dB in v3), got {mid_imd_db:+.1} dB"
        );
        assert!(
            highs_dip_db.abs() < 0.8,
            "Expected bass-induced highs dip < 0.8 dB at +6dB drive (was 4.8 dB in v3), got {highs_dip_db:.2} dB"
        );
        assert!(
            ccif_18k_db < -70.0,
            "Expected CCIF 18 kHz product < -70 dB (was -40.6 dB in v3), got {ccif_18k_db:+.1} dB"
        );
    }

    #[test]
    fn test_v32_monotonic_drive_intraband_imd_burst_dip_and_bass_impact_punch() {
        let fs = 48000_usize;

        // 1. Final drive monotonicity (0..+6 dB) on broadband pseudo-pink noise at clip=48% & clip=100%
        let n_pink = fs * 5;
        let mut pink = vec![0.0_f32; n_pink * 2];
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5, mut b6) = (0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..n_pink {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let w = ((seed >> 11) as f64) * (2.0 / ((1u64 << 53) as f64)) - 1.0;
            // Paul Kellet pink filter
            b0 = 0.99886 * b0 + w * 0.0555179;
            b1 = 0.99332 * b1 + w * 0.0750759;
            b2 = 0.96900 * b2 + w * 0.1538520;
            b3 = 0.86650 * b3 + w * 0.3104856;
            b4 = 0.55000 * b4 + w * 0.5329522;
            b5 = -0.7616 * b5 - w * 0.0168980;
            let p = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362) * 0.032;
            b6 = w * 0.115926;
            pink[i * 2] = p as f32;
            pink[i * 2 + 1] = p as f32;
        }
        for &clip_pct in &[48.0_f32, 100.0_f32] {
            let mut prev_rms_db = -99.0_f64;
            for &drv in &[0.0_f32, 2.0, 4.0, 5.0, 6.0] {
                let mut p = DspParams::default();
                p.final_drive_db = drv;
                p.clip_vs_limit_pct = clip_pct;
                let mut buf = pink.clone();
                let mut proc = BroadcastProcessor::new(fs as u32, p);
                proc.process_interleaved_f32(&mut buf);
                let tail = &buf[(fs * 2 * 2)..];
                let sq: f64 = tail.iter().map(|&x| (x as f64) * (x as f64)).sum();
                let rms_db = 10.0 * (sq / tail.len() as f64).max(1e-18).log10();
                assert!(
                    rms_db >= prev_rms_db - 0.05,
                    "Final drive turned down at clip={clip_pct}% drive=+{drv} dB: {rms_db:.2} < {prev_rms_db:.2} dBFS"
                );
                assert!(
                    proc.metrics().output_true_peak_dbtp <= -0.95,
                    "True peak exceeded -1.0 dBTP at clip={clip_pct}% drive=+{drv}: {:.2}",
                    proc.metrics().output_true_peak_dbtp
                );
                prev_rms_db = rms_db;
            }
        }

        // 2. Intra-band two-tone IMD (1 + 2.4 kHz and 300 + 800 Hz at +6 dB / clip=100% & default)
        let bin_pwr = |data: &[f32], s0: usize, n: usize, hz: f64| -> f64 {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            let w = 2.0 * PI * hz / fs as f64;
            for i in 0..n {
                let s = data[(s0 + i) * 2] as f64;
                let ang = w * i as f64;
                re += s * ang.cos();
                im -= s * ang.sin();
            }
            re * re + im * im
        };
        let measure_pair = |f1: f64, f2: f64, clip_pct: f32| -> f64 {
            let total = fs * 6;
            let meas = fs * 2;
            let start = total - meas;
            let mut p = DspParams::default();
            p.final_drive_db = 6.0;
            p.clip_vs_limit_pct = clip_pct;
            let mut buf = vec![0.0_f32; total * 2];
            for i in 0..total {
                let t = i as f64 / fs as f64;
                let v = (0.40095 * (2.0 * PI * f1 * t).sin()
                    + 0.10024 * (2.0 * PI * f2 * t).sin()) as f32;
                buf[i * 2] = v;
                buf[i * 2 + 1] = v;
            }
            BroadcastProcessor::new(fs as u32, p).process_interleaved_f32(&mut buf);
            let p2 = bin_pwr(&buf, start, meas, f2).max(1e-24);
            let mut sb = 0.0_f64;
            for k in 1..=4 {
                for &hz in &[f2 - (k as f64) * f1, f2 + (k as f64) * f1] {
                    if hz > 20.0 && hz < (fs as f64) * 0.48 && (hz - f1).abs() > 10.0 && (hz - f2).abs() > 10.0 {
                        sb += bin_pwr(&buf, start, meas, hz);
                    }
                }
            }
            10.0 * (sb / p2).max(1e-20).log10()
        };
        let imd_1_24 = measure_pair(1000.0, 2400.0, 100.0);
        let imd_300_800_def = measure_pair(300.0, 800.0, 48.0);
        let imd_300_800_100 = measure_pair(300.0, 800.0, 100.0);
        assert!(imd_1_24 < -65.0, "1 + 2.4 kHz (+6/100) IMD too high: {imd_1_24:+.1} dB");
        assert!(imd_300_800_def < -65.0, "300 + 800 Hz (+6/default) IMD too high: {imd_300_800_def:+.1} dB");
        assert!(imd_300_800_100 < -65.0, "300 + 800 Hz (+6/100) IMD too high: {imd_300_800_100:+.1} dB");

        // 3. Fast 250 ms -4 dBFS 60 Hz burst under steady -20 dBFS 7 kHz tone (full chain, +6 dB drive)
        let n_dip = fs * 6;
        let mut b_dip = vec![0.0_f32; n_dip * 2];
        let a60 = 10.0_f64.powf(-4.0 / 20.0);
        let a7k = 10.0_f64.powf(-20.0 / 20.0);
        for i in 0..n_dip {
            let t = i as f64 / fs as f64;
            let burst = if (t % 0.5) >= 0.25 { a60 * (2.0 * PI * 60.0 * t).sin() } else { 0.0 };
            let v = (burst + a7k * (2.0 * PI * 7000.0 * t).sin()) as f32;
            b_dip[i * 2] = v;
            b_dip[i * 2 + 1] = v;
        }
        let mut p_dip = DspParams::default();
        p_dip.final_drive_db = 6.0;
        BroadcastProcessor::new(fs as u32, p_dip).process_interleaved_f32(&mut b_dip);
        let win = fs / 40; // 25 ms windows
        let mut min_db = 999.0_f64;
        let mut max_db = -999.0_f64;
        let mut idx = fs * 2;
        while idx + win <= fs * 5 + fs / 2 {
            let p7 = bin_pwr(&b_dip, idx, win, 7000.0).max(1e-24);
            let db = 10.0 * p7.log10();
            min_db = min_db.min(db);
            max_db = max_db.max(db);
            idx += win;
        }
        let burst_swing_db = max_db - min_db;
        assert!(
            burst_swing_db < 0.9,
            "250 ms 60 Hz burst dipped steady 7 kHz too much at +6 dB: {burst_swing_db:.2} dB"
        );

        // 4. Bass Impact (40-100 Hz) & Bass Punch (75-185 Hz) boost kick transients cleanly
        let n_k = fs * 3;
        let mut kick_src = vec![0.0_f32; n_k * 2];
        for i in 0..n_k {
            let t = i as f64 / fs as f64;
            let env = (-((t % 0.5) / 0.035)).exp();
            let v = (0.22 * env * ((2.0 * PI * 60.0 * t).sin() + 0.7 * (2.0 * PI * 115.0 * t).sin())) as f32;
            kick_src[i * 2] = v;
            kick_src[i * 2 + 1] = v;
        }
        let mut p_base = DspParams::default();
        p_base.agc_enabled = 0;
        p_base.power_pct = 0.0;
        p_base.range_pct = 0.0;
        p_base.wb1_density_pct = 0.0;
        p_base.glue_density_pct = 0.0;
        p_base.transient_restore_pct = 0.0;
        p_base.final_drive_db = -3.0;
        p_base.bass_impact_pct = 0.0;
        p_base.bass_punch_pct = 0.0;
        let mut p_imp = p_base;
        p_imp.bass_impact_pct = 100.0;
        let mut p_pun = p_base;
        p_pun.bass_punch_pct = 100.0;

        let mut b_base = kick_src.clone();
        let mut b_imp = kick_src.clone();
        let mut b_pun = kick_src;
        BroadcastProcessor::new(fs as u32, p_base).process_interleaved_f32(&mut b_base);
        BroadcastProcessor::new(fs as u32, p_imp).process_interleaved_f32(&mut b_imp);
        BroadcastProcessor::new(fs as u32, p_pun).process_interleaved_f32(&mut b_pun);

        let rms_tail = |b: &[f32]| -> f64 {
            let sl = &b[fs * 2..];
            (sl.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / sl.len() as f64).sqrt()
        };
        let imp_gain_db = 20.0 * (rms_tail(&b_imp) / rms_tail(&b_base)).log10();
        let pun_gain_db = 20.0 * (rms_tail(&b_pun) / rms_tail(&b_base)).log10();
        eprintln!(
            "Final-stage metrics: 1+2.4k={imd_1_24:+.1} dB | 300+800(def/100)={imd_300_800_def:+.1}/{imd_300_800_100:+.1} dB | 250msDip(+6)={burst_swing_db:.2} dB | Impact={imp_gain_db:+.2} dB Punch={pun_gain_db:+.2} dB"
        );
        assert!(imp_gain_db > 1.0, "Bass impact failed to boost kick transients: {imp_gain_db:+.2} dB");
        assert!(pun_gain_db > 0.8, "Bass punch failed to boost kick transients: {pun_gain_db:+.2} dB");
    }
}
