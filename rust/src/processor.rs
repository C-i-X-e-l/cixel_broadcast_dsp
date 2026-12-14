//! 11-stage 7-band Broadcast Music Processor engine.
//!
//! Signal chain:
//! 1. Input trim + 25 Hz 2nd-order Butterworth subsonic HPF
//! 2. 4-stage allpass phase rotator (waveform symmetrizer, toggleable)
//! 3. Independent Mono Bass (phase-coherent LR4 split, 40-300 Hz configurable)
//! 4. Pre-AGC 3-band Dynamic Transient Restorer (crest-aware upward expansion for hot masters)
//! 5. Two-band dual-threshold gated Wideband AGC (perceptual sidechain EQ + bass coupling + persistence)
//! 6. 4-zone musical tone shaper (Deep Bass, Mid Bass, Presence, Highs) + Bass Harmonic Warmth
//! 7. WB1 Pre-multiband wideband progressive glue compressor (perceptual sidechain)
//! 8. Phase-aligned 7-band LR4 multiband engine:
//!    - per-band configurable downward noise gate (true noise-floor thresholds: -72..-80 dBFS)
//!    - per-band RMS compressor with progressive nonlinear release + kick transient punch
//!    - inter-band gain coupling
//!    - TRUE multiband adaptive target-width stereo imaging (Bands 3..7, boost & attenuation)
//!    - per-band fast peak limiters + dedicated HF de-esser / brilliance limiter (Bands 6..7)
//! 9. Post-multiband wideband glue / density compressor (WB2) with perceptual sidechain
//! 10. 4-band priority-protected distortion-controlled final peak stage (200/900/2800 Hz LR4 +
//!     ceiling-tied harmonic bass clipper + sustained-RMS IMD governors + 2x/4x half-band clippers
//!     + independent 4-band S-curve lookahead limiters + broadband-only 4x safety clipper)
//! 11. Post-clipper treble trim shelf -> S-curve 5 ms lookahead 4x true-peak ceiling limiter

use crate::biquad::{
    BiquadCoeffs, Crossover3Band, Crossover7Band, PhaseRotator, SidechainWeightFilter,
    StereoBiquad, StereoLr4Split, NUM_BANDS,
};
use crate::limiter::{FinalLimiterClipper, FinalStageControls};
use crate::params::{DspMetrics, DspParams};

/// Control-rate decimation for slow AGC / multiband / stereo / transient gain computers (~0.08 ms @ 48 kHz).
const CTRL_DECIM: u32 = 4;

/// Number of stereo-managed upper bands (Bands 3..7 -> indices 2..7).
const NUM_STEREO_BANDS: usize = 5;

#[inline(always)]
fn db_to_lin(db: f64) -> f64 {
    10.0_f64.powf(db / 20.0)
}

#[inline(always)]
fn lin_to_db(lin: f64) -> f64 {
    20.0 * lin.max(1e-12).log10()
}

#[inline(always)]
fn one_pole_coeff(fs: f64, tau_sec: f64) -> f64 {
    (-1.0 / (fs * tau_sec.max(1e-5))).exp()
}

/// Per-band nominal target levels (dBFS after -18 dBFS wideband AGC).
const BAND_BASE_TARGET_DB: [f64; NUM_BANDS] = [
    -23.5, // Band 1: < 60 Hz (sub foundation)
    -21.0, // Band 2: 60 - 150 Hz (kick/bass punch)
    -22.5, // Band 3: 150 - 400 Hz (warmth, controlled mud)
    -22.0, // Band 4: 400 - 1200 Hz (core vocal body)
    -23.0, // Band 5: 1200 - 3500 Hz (vocal presence)
    -25.5, // Band 6: 3500 - 9000 Hz (crisp detail)
    -29.5, // Band 7: > 9000 Hz (shimmering air)
];

/// Natural per-band base attack times (seconds).
const BAND_BASE_ATTACK_S: [f64; NUM_BANDS] = [0.032, 0.022, 0.015, 0.010, 0.007, 0.0045, 0.003];

/// Natural per-band base release times (seconds).
const BAND_BASE_RELEASE_S: [f64; NUM_BANDS] = [0.340, 0.250, 0.190, 0.150, 0.120, 0.095, 0.080];

/// Per-band RMS detector averaging windows (seconds).
const BAND_RMS_WINDOW_S: [f64; NUM_BANDS] = [0.038, 0.026, 0.018, 0.013, 0.009, 0.007, 0.006];

/// Per-band noise gate threshold offsets relative to `noise_gate_thresh_db` (default -74 dBFS -> -74..-80 dBFS).
const BAND_NG_REL_DB: [f64; NUM_BANDS] = [0.0, 2.0, 2.0, 2.0, 0.0, -2.0, -6.0];

/// Per-band fast peak limiter thresholds relative to nominal target (dB above target).
const BAND_PEAK_LIM_HEADROOM_DB: [f64; NUM_BANDS] = [5.5, 5.5, 5.0, 4.5, 4.5, 4.0, 4.0];

/// Natural target S/M stereo width ratios for Bands 3..7 (tighter low-mids & vocal core, airier highs).
const STEREO_BASE_TARGET_RATIO: [f64; NUM_STEREO_BANDS] = [
    0.30, // Band 3: 150 - 400 Hz (Low-Mid, kept focused)
    0.36, // Band 4: 400 - 1200 Hz (Core Vocal, centered stability)
    0.48, // Band 5: 1.2 - 3.5 kHz (Presence, balanced spread)
    0.56, // Band 6: 3.5 - 9 kHz (Brilliance, open stereo)
    0.62, // Band 7: > 9 kHz (Air, lush shimmer)
];

/// Per-band stereo controller attack/release smoothing windows (seconds).
const STEREO_BAND_TAU_S: [f64; NUM_STEREO_BANDS] = [0.220, 0.180, 0.150, 0.120, 0.100];

/// Precomputed per-block derived scalars (refreshed every 64 samples).
#[derive(Clone, Copy, Debug)]
struct DerivedControls {
    in_gain_lin: f64,
    coupling_norm: f64,
    prog_rel_norm: f64,
    noise_gate_depth_db: f64,
    noise_gate_base_db: f64,
    bass_warmth_norm: f64,
    bass_impact_norm: f64,
    bass_punch_norm: f64,
    transient_restore_norm: f64,

    // Stage 5: Two-band dual-threshold AGC
    agc_max_boost_db: f64,
    agc_max_cut_db: f64,
    agc_strength: f64,
    agc_bass_coupling: f64,
    agc_att_in: f64,
    agc_att_out: f64,
    agc_rel_in: f64,
    agc_rel_out: f64,
    agc_rel_slow_gate: f64,
    agc_relax_c: f64,
    agc_persist_ticks: u64,

    // Stage 7: Pre-multiband WB1 progressive glue
    wb1_norm: f64,
    wb1_slope: f64,
    wb1_thresh_db: f64,
    wb1_max_cut_db: f64,
    wb1_att_c: f64,
    wb1_rel_c_base: f64,
    wb1_rel_c_fast: f64,
    wb1_makeup_lin: f64,

    // Stage 8: Multiband dynamics
    mb_slope: f64,
    mb_up_limit: f64,
    mb_max_cut_db: f64,
    mb_att_c: [f64; NUM_BANDS],
    mb_rel_c_base: [f64; NUM_BANDS],
    mb_rel_c_fast: [f64; NUM_BANDS],
    mb_target_db: [f64; NUM_BANDS],
    mb_lim_thresh_lin: [f64; NUM_BANDS],
    makeup_lin: f64,

    // Stage 8b: Multiband adaptive target-width stereo (Bands 3..7)
    stereo_enabled: bool,
    stereo_target_ratio: [f64; NUM_STEREO_BANDS],
    stereo_min_gain: f64,
    stereo_max_gain: f64,

    // Stage 9: Post-multiband wideband glue / density (WB2)
    glue_norm: f64,
    glue_slope: f64,
    glue_thresh_db: f64,
    glue_max_cut_db: f64,
    glue_att_c: f64,
    glue_rel_c_base: f64,
    glue_rel_c_fast: f64,
    glue_makeup_lin: f64,

    // Stages 10 & 11: Split-band distortion-controlled final clipper + ceiling-tied bass clipper + 5 ms TP limiter
    final_ctrl: FinalStageControls,
}

impl DerivedControls {
    fn compute(fs: f64, p: &DspParams) -> Self {
        let ctrl_fs = fs / CTRL_DECIM as f64;
        let range_norm = (p.range_pct as f64 / 100.0).clamp(0.0, 1.0);
        let power_norm = (p.power_pct as f64 / 100.0).clamp(0.0, 1.0);
        let speed_norm = (p.speed_pct as f64 / 100.0).clamp(0.0, 1.0);
        let agc_speed_norm = (p.agc_speed_pct as f64 / 100.0).clamp(0.0, 1.0);
        let width_macro = (p.stereo_width_pct as f64 / 100.0).clamp(-0.5, 1.0);
        let coupling_norm = (p.band_coupling_pct as f64 / 100.0).clamp(0.0, 1.0);
        let bass_clip_norm = (p.bass_clip_pct as f64 / 100.0).clamp(0.0, 1.0);
        let clip_softness = (p.clipper_softness_pct as f64 / 100.0).clamp(0.0, 1.0);
        let prog_rel_norm = (p.progressive_release_pct as f64 / 100.0).clamp(0.0, 1.0);
        let glue_norm = (p.glue_density_pct as f64 / 100.0).clamp(0.0, 1.0);
        let kick_punch_norm = (p.kick_punch_pct as f64 / 100.0).clamp(0.0, 1.0);
        let bass_warmth_norm = (p.bass_warmth_pct as f64 / 100.0).clamp(0.0, 1.0);
        let bass_impact_norm = (p.bass_impact_pct as f64 / 100.0).clamp(0.0, 1.0);
        let bass_punch_norm = (p.bass_punch_pct as f64 / 100.0).clamp(0.0, 1.0);
        let hf_limit_db = (p.hf_limit_db as f64).clamp(0.0, 12.0);
        let clip_vs_limit_norm = (p.clip_vs_limit_pct as f64 / 100.0).clamp(0.0, 1.0);
        let transient_restore_norm = (p.transient_restore_pct as f64 / 100.0).clamp(0.0, 1.0);
        let agc_bass_coupling = (p.agc_bass_coupling_pct as f64 / 100.0).clamp(0.0, 1.0);
        let wb1_norm = (p.wb1_density_pct as f64 / 100.0).clamp(0.0, 1.0);
        let deep_bass_db = p.deep_bass_db as f64;
        let mid_bass_db = p.mid_bass_db as f64;
        let ceiling_lin = db_to_lin(p.output_ceiling_dbtp as f64);

        // Stage 5: Two-band AGC timings & cap (independent of multiband Range so AGC always has full ±24 dB headroom)
        let agc_speed_mult = 2.0 * (0.20_f64).powf(agc_speed_norm);
        let agc_limit_db = (p.agc_max_range_db as f64).clamp(0.0, 24.0);
        let agc_persist_ticks = ((p.agc_gate_persist_ms as f64 * 0.001) * ctrl_fs).round() as u64;

        // Stage 7: Pre-multiband WB1 progressive glue compressor
        let wb1_ratio = 1.4 + 4.6 * wb1_norm;
        let wb1_slope = 1.0 - 1.0 / wb1_ratio;
        let wb1_thresh_db = -15.0 - 6.0 * wb1_norm;
        let wb1_max_cut_db = -6.0 * wb1_norm;
        let wb1_rel_s = 0.210 * (1.35 - 0.70 * speed_norm);
        let wb1_makeup_lin = db_to_lin(1.0 * wb1_norm);

        // Stage 8: 7-band multiband timings, kick punch, HF de-esser, and expert per-band scales
        let mb_ratio = 1.0 + 13.0 * power_norm.powf(1.6);
        let mb_slope = 1.0 - 1.0 / mb_ratio;
        let mb_max_boost_db = 12.0 * range_norm;
        let mb_up_limit = mb_max_boost_db * (0.35 + 0.65 * power_norm);
        let mb_max_cut_db = -18.0 * (0.25 + 0.75 * range_norm);
        let mb_time_scale = 2.4 * (0.145_f64).powf(speed_norm);

        let mut mb_att_c = [0.0_f64; NUM_BANDS];
        let mut mb_rel_c_base = [0.0_f64; NUM_BANDS];
        let mut mb_rel_c_fast = [0.0_f64; NUM_BANDS];
        let mut mb_target_db = [0.0_f64; NUM_BANDS];
        let mut mb_lim_thresh_lin = [1.0_f64; NUM_BANDS];

        for b in 0..NUM_BANDS {
            let punch_att_add = match b {
                0 => 0.018 * kick_punch_norm,
                1 => 0.022 * kick_punch_norm,
                _ => 0.0,
            };
            let att_s = (BAND_BASE_ATTACK_S[b] * mb_time_scale + punch_att_add)
                * p.band_attack_scale[b] as f64;
            let rel_s = BAND_BASE_RELEASE_S[b] * mb_time_scale * p.band_release_scale[b] as f64;
            mb_att_c[b] = one_pole_coeff(ctrl_fs, att_s);
            mb_rel_c_base[b] = one_pole_coeff(ctrl_fs, rel_s);
            mb_rel_c_fast[b] = one_pole_coeff(ctrl_fs, rel_s / (1.0 + 2.6 * prog_rel_norm));

            let bass_band_offset = match b {
                0 => deep_bass_db * 0.40,
                1 => mid_bass_db * 0.40,
                _ => 0.0,
            };
            let target_db = BAND_BASE_TARGET_DB[b]
                + p.band_trim_db[b] as f64
                + p.band_thresh_offset_db[b] as f64
                + bass_band_offset;
            mb_target_db[b] = target_db;

            let hf_tighten = match b {
                5 => -0.65 * hf_limit_db,
                6 => -0.50 * hf_limit_db,
                _ => 0.0,
            };
            let lim_thresh_db = BAND_BASE_TARGET_DB[b]
                + p.band_trim_db[b] as f64
                + BAND_PEAK_LIM_HEADROOM_DB[b]
                + p.band_lim_offset_db[b] as f64
                + hf_tighten
                + (1.0 - power_norm) * 4.0;
            mb_lim_thresh_lin[b] = db_to_lin(lim_thresh_db);
        }

        // Stage 8b: Multiband adaptive target-width stereo targets for Bands 3..7
        let zone_map: [usize; NUM_STEREO_BANDS] = [0, 1, 2, 3, 3];
        let mut stereo_target_ratio = [0.4_f64; NUM_STEREO_BANDS];
        for sb in 0..NUM_STEREO_BANDS {
            let zone_trim = (p.stereo_band_trim_pct[zone_map[sb]] as f64 / 100.0).clamp(-0.5, 0.5);
            let scale = (1.0 + 0.65 * width_macro + 0.85 * zone_trim).clamp(0.15, 2.2);
            stereo_target_ratio[sb] = (STEREO_BASE_TARGET_RATIO[sb] * scale).clamp(0.05, 0.95);
        }
        let stereo_min_gain = db_to_lin(-(p.stereo_max_atten_db as f64).clamp(0.0, 12.0));
        let stereo_max_gain = db_to_lin((p.stereo_max_boost_db as f64).clamp(0.0, 12.0));

        // Stage 9: Post-multiband wideband glue / density compressor (WB2)
        let glue_ratio = 1.5 + 6.5 * glue_norm;
        let glue_slope = 1.0 - 1.0 / glue_ratio;
        let glue_thresh_db = -10.0 - 6.0 * glue_norm;
        let glue_max_cut_db = -6.0 * glue_norm;
        let glue_rel_s = 0.160 * (1.4 - 0.8 * speed_norm);
        let glue_makeup_lin = db_to_lin(1.5 * glue_norm);

        Self {
            in_gain_lin: db_to_lin(p.input_gain_db as f64),
            coupling_norm,
            prog_rel_norm,
            noise_gate_depth_db: (p.noise_gate_depth_db as f64).clamp(0.0, 24.0),
            noise_gate_base_db: (p.noise_gate_thresh_db as f64).clamp(-90.0, -45.0),
            bass_warmth_norm,
            bass_impact_norm,
            bass_punch_norm,
            transient_restore_norm,
            agc_max_boost_db: agc_limit_db,
            agc_max_cut_db: -agc_limit_db,
            agc_strength: 0.15 + 0.80 * power_norm,
            agc_bass_coupling,
            agc_att_in: one_pole_coeff(ctrl_fs, 2.2 * agc_speed_mult),
            agc_att_out: one_pole_coeff(ctrl_fs, 0.32 * agc_speed_mult),
            agc_rel_in: one_pole_coeff(ctrl_fs, 4.5 * agc_speed_mult),
            agc_rel_out: one_pole_coeff(ctrl_fs, 1.05 * agc_speed_mult),
            agc_rel_slow_gate: one_pole_coeff(ctrl_fs, 7.5 * agc_speed_mult),
            agc_relax_c: one_pole_coeff(ctrl_fs, 25.0),
            agc_persist_ticks,
            wb1_norm,
            wb1_slope,
            wb1_thresh_db,
            wb1_max_cut_db,
            wb1_att_c: one_pole_coeff(ctrl_fs, 0.014),
            wb1_rel_c_base: one_pole_coeff(ctrl_fs, wb1_rel_s),
            wb1_rel_c_fast: one_pole_coeff(ctrl_fs, wb1_rel_s / (1.0 + 2.4 * prog_rel_norm)),
            wb1_makeup_lin,
            mb_slope,
            mb_up_limit,
            mb_max_cut_db,
            mb_att_c,
            mb_rel_c_base,
            mb_rel_c_fast,
            mb_target_db,
            mb_lim_thresh_lin,
            makeup_lin: db_to_lin(0.8 + 2.0 * power_norm),
            stereo_enabled: p.stereo_width_enabled != 0,
            stereo_target_ratio,
            stereo_min_gain,
            stereo_max_gain,
            glue_norm,
            glue_slope,
            glue_thresh_db,
            glue_max_cut_db,
            glue_att_c: one_pole_coeff(ctrl_fs, 0.008),
            glue_rel_c_base: one_pole_coeff(ctrl_fs, glue_rel_s),
            glue_rel_c_fast: one_pole_coeff(ctrl_fs, glue_rel_s / (1.0 + 2.5 * prog_rel_norm)),
            glue_makeup_lin,
            final_ctrl: FinalStageControls::compute(
                fs,
                p.final_drive_db as f64,
                ceiling_lin,
                clip_softness,
                speed_norm,
                clip_vs_limit_norm,
                bass_clip_norm,
            ),
        }
    }
}

/// Stage 4: Pre-AGC 3-band crest-aware dynamic transient restorer (source restoration).
#[derive(Clone, Copy, Debug)]
struct TransientBandState {
    fast_sq: f64,
    med_sq: f64,
    long_rms_sq: f64,
    peak_env: f64,
    boost_db: f64,
    gain_lin: f64,
    fast_c: f64,
    med_c: f64,
    long_c: f64,
    peak_rel_c: f64,
    att_c: f64,
    rel_c: f64,
}

impl TransientBandState {
    fn new(fs: f64, fast_s: f64, med_s: f64, rel_s: f64) -> Self {
        let ctrl_fs = fs / CTRL_DECIM as f64;
        Self {
            fast_sq: 1e-8,
            med_sq: 1e-8,
            long_rms_sq: 1e-6,
            peak_env: 1e-3,
            boost_db: 0.0,
            gain_lin: 1.0,
            fast_c: one_pole_coeff(fs, fast_s),
            med_c: one_pole_coeff(fs, med_s),
            long_c: one_pole_coeff(fs, 0.400),
            peak_rel_c: one_pole_coeff(fs, 0.400),
            att_c: one_pole_coeff(ctrl_fs, 0.0015),
            rel_c: one_pole_coeff(ctrl_fs, rel_s),
        }
    }

    fn reset(&mut self) {
        self.fast_sq = 1e-8;
        self.med_sq = 1e-8;
        self.long_rms_sq = 1e-6;
        self.peak_env = 1e-3;
        self.boost_db = 0.0;
        self.gain_lin = 1.0;
    }
}

/// Dynamic low-end transient enhancer (used for Bass Impact 40-100 Hz and Bass Punch 75-185 Hz).
/// Strictly transient-driven (`fast > slow` energy ratio): 0.0 dB on steady tones, punchy bloom on drum hits.
#[derive(Clone, Copy, Debug)]
struct BassTransientUnit {
    hpf: StereoBiquad,
    lpf: StereoBiquad,
    fast_sq: f64,
    slow_sq: f64,
    env: f64,
    fast_c: f64,
    slow_c: f64,
    att_c: f64,
    rel_c: f64,
}

impl BassTransientUnit {
    fn new(fs: f64, lo_hz: f64, hi_hz: f64, fast_s: f64, slow_s: f64, att_s: f64, rel_s: f64) -> Self {
        Self {
            hpf: StereoBiquad::new(BiquadCoeffs::butterworth_hp(fs, lo_hz)),
            lpf: StereoBiquad::new(BiquadCoeffs::butterworth_lp(fs, hi_hz)),
            fast_sq: 1e-7,
            slow_sq: 1e-7,
            env: 0.0,
            fast_c: one_pole_coeff(fs, fast_s),
            slow_c: one_pole_coeff(fs, slow_s),
            att_c: one_pole_coeff(fs, att_s),
            rel_c: one_pole_coeff(fs, rel_s),
        }
    }

    fn reset(&mut self) {
        self.hpf.reset();
        self.lpf.reset();
        self.fast_sq = 1e-7;
        self.slow_sq = 1e-7;
        self.env = 0.0;
    }

    #[inline(always)]
    fn process(&mut self, l: f64, r: f64, amount: f64, saturate_boost: bool) -> (f64, f64) {
        let (bl, br) = self.hpf.process(l, r);
        let (bl, br) = self.lpf.process(bl, br);
        let pwr = 0.5 * (bl * bl + br * br);
        self.fast_sq = self.fast_c * self.fast_sq + (1.0 - self.fast_c) * pwr;
        self.slow_sq = self.slow_c * self.slow_sq + (1.0 - self.slow_c) * pwr;

        let target = if self.slow_sq > 1e-9 && self.fast_sq > self.slow_sq * 1.15 {
            ((self.fast_sq / self.slow_sq).sqrt() - 1.07).clamp(0.0, 2.2)
        } else {
            0.0
        };
        let c = if target > self.env { self.att_c } else { self.rel_c };
        self.env = c * self.env + (1.0 - c) * target;

        let gain = self.env * amount;
        if gain <= 1e-5 {
            return (0.0, 0.0);
        }
        if saturate_boost {
            let sl = bl * gain;
            let sr = br * gain;
            (
                sl / (1.0 + 0.65 * sl * sl).sqrt(),
                sr / (1.0 + 0.65 * sr * sr).sqrt(),
            )
        } else {
            (bl * gain, br * gain)
        }
    }
}

/// Per-band dynamics state.
#[derive(Clone, Copy, Debug)]
struct BandState {
    rms_sq: f64,
    comp_gain_db: f64,
    gate_gain_db: f64,
    comp_gain_lin: f64,
    lim_gain: f64,
    lim_pwr1: f64,
    lim_pwr2: f64,
    lim_pwr_coeff: f64,
    lim_use_rms: bool,
    rms_coeff: f64,
    lim_att_coeff: f64,
    lim_rel_coeff: f64,
}

impl BandState {
    fn new(fs: f64, band_idx: usize) -> Self {
        let lim_att_s = 0.0004 + 0.00025 * (6 - band_idx) as f64;
        let lim_rel_s = 0.030 + 0.008 * (6 - band_idx) as f64;
        // 2-pole cascaded 2.2 ms RMS-equivalent detector on Bands 6 & 7 (3.5-20 kHz):
        // flattens 1 kHz beat ripple (CCIF 19+20 kHz IMD < -90 dB) without pinning on random noise spikes!
        let lim_use_rms = band_idx >= 5;
        Self {
            rms_sq: 0.0,
            comp_gain_db: 0.0,
            gate_gain_db: 0.0,
            comp_gain_lin: 1.0,
            lim_gain: 1.0,
            lim_pwr1: 0.0,
            lim_pwr2: 0.0,
            lim_pwr_coeff: one_pole_coeff(fs, 0.0022),
            lim_use_rms,
            rms_coeff: one_pole_coeff(fs, BAND_RMS_WINDOW_S[band_idx]),
            lim_att_coeff: one_pole_coeff(fs, lim_att_s),
            lim_rel_coeff: one_pole_coeff(fs, lim_rel_s),
        }
    }

    fn reset(&mut self) {
        self.rms_sq = 0.0;
        self.comp_gain_db = 0.0;
        self.gate_gain_db = 0.0;
        self.comp_gain_lin = 1.0;
        self.lim_gain = 1.0;
        self.lim_pwr1 = 0.0;
        self.lim_pwr2 = 0.0;
    }
}

/// Per-band adaptive target-width stereo imaging state (Bands 3..7).
#[derive(Clone, Copy, Debug)]
struct StereoBandState {
    mid_rms_sq: f64,
    side_rms_sq: f64,
    side_gain: f64,
    rms_coeff: f64,
    gain_coeff: f64,
}

impl StereoBandState {
    fn new(fs: f64, sb_idx: usize) -> Self {
        let tau = STEREO_BAND_TAU_S[sb_idx];
        let ctrl_fs = fs / CTRL_DECIM as f64;
        Self {
            mid_rms_sq: 1e-7,
            side_rms_sq: 1e-8,
            side_gain: 1.0,
            rms_coeff: one_pole_coeff(fs, tau * 0.55),
            gain_coeff: one_pole_coeff(ctrl_fs, tau),
        }
    }

    fn reset(&mut self) {
        self.mid_rms_sq = 1e-7;
        self.side_rms_sq = 1e-8;
        self.side_gain = 1.0;
    }
}

/// Complete stateful 11-stage 7-band Broadcast Music Processor.
pub struct BroadcastProcessor {
    sample_rate: f64,
    target_params: DspParams,
    smooth_params: DspParams,
    derived: DerivedControls,
    bypass_mix: f64,
    param_slew_coeff: f64,
    block_counter: u32,

    // Cached EQ refresh fingerprints
    last_eq_sig: [f64; 5],
    last_bass_mono_hz: f64,
    last_sc_hpf_hz: f64,

    // Stage 1: Subsonic HPF (25 Hz)
    subsonic_hpf: StereoBiquad,

    // Stage 2: 4-stage Allpass Phase Rotator
    phase_rotator: PhaseRotator,

    // Stage 3: Independent Mono Bass (configurable LR4 cutoff)
    mono_bass_split: StereoLr4Split,
    bass_mono_mix: f64,

    // Stage 4: Pre-AGC 3-band Dynamic Transient Restorer
    tr_split: Crossover3Band,
    tr_bands: [TransientBandState; 3],
    tr_peak_boost_db: f64,
    tr_meter_decay: f64,

    // Stage 5: Two-Band Dual-Threshold Gated Wideband AGC + Perceptual Sidechain
    agc_split: StereoLr4Split,
    agc_sc_filter: SidechainWeightFilter,
    agc_rms_sq: f64,
    agc_rms_coeff: f64,
    agc_fast_sq: f64,
    agc_fast_coeff: f64,
    agc_bass_rms_sq: f64,
    agc_bass_rms_coeff: f64,
    agc_gain_db: f64,
    agc_gain_lin: f64,
    agc_bass_gain_db: f64,
    agc_bass_gain_lin: f64,
    agc_freeze_open: bool,
    agc_slow_gate_active: bool,
    agc_gate_hold_ticks: u64,
    agc_silence_ticks: u64,

    // Stage 6: 4-Zone Tone Shaper EQ + Bass Impact/Punch + Psychoacoustic Bass Harmonic Warmth
    eq_deep_bass: StereoBiquad,
    eq_mid_bass: StereoBiquad,
    eq_presence: StereoBiquad,
    eq_highs: StereoBiquad,
    bass_impact_unit: BassTransientUnit,
    bass_punch_unit: BassTransientUnit,
    warmth_in_lpf: StereoBiquad,
    warmth_out_hpf: StereoBiquad,
    warmth_out_lpf: StereoBiquad,

    // Stage 7: Pre-multiband WB1 wideband progressive glue compressor
    wb1_sc_filter: SidechainWeightFilter,
    wb1_rms_sq: f64,
    wb1_rms_coeff: f64,
    wb1_gain_db: f64,
    wb1_gain_lin: f64,

    // Stage 8: Phase-aligned 7-band LR4 crossover, dynamics, and multiband stereo (Bands 3..7)
    crossover: Crossover7Band,
    bands: [BandState; NUM_BANDS],
    stereo_bands: [StereoBandState; NUM_STEREO_BANDS],

    // Stage 9: Post-multiband wideband glue / density compressor (WB2) with perceptual sidechain
    glue_sc_filter: SidechainWeightFilter,
    glue_rms_sq: f64,
    glue_rms_coeff: f64,
    glue_gain_db: f64,
    glue_gain_lin: f64,

    // Stages 10 & 11: Split-band distortion-controlled clipper + bass clipper + post-clip treble + 5 ms TP limiter
    final_stage: FinalLimiterClipper,

    // Telemetry state
    meter_in_rms_sq: f64,
    meter_out_rms_sq: f64,
    meter_coeff: f64,
}

impl BroadcastProcessor {
    pub fn new(sample_rate: u32, params: DspParams) -> Self {
        let fs = (sample_rate as f64).clamp(8000.0, 192000.0);
        let p = params.sanitized();
        let derived = DerivedControls::compute(fs, &p);

        let mut bands = [BandState::new(fs, 0); NUM_BANDS];
        for (i, b) in bands.iter_mut().enumerate() {
            *b = BandState::new(fs, i);
        }
        let mut stereo_bands = [StereoBandState::new(fs, 0); NUM_STEREO_BANDS];
        for (i, sb) in stereo_bands.iter_mut().enumerate() {
            *sb = StereoBandState::new(fs, i);
        }

        let mut final_stage = FinalLimiterClipper::new(fs);
        final_stage.update_treble_trim(fs, p.final_treble_db as f64);

        let mut proc = Self {
            sample_rate: fs,
            target_params: p,
            smooth_params: p,
            derived,
            bypass_mix: if p.enabled != 0 { 1.0 } else { 0.0 },
            param_slew_coeff: one_pole_coeff(fs, 0.025),
            block_counter: 0,
            last_eq_sig: [f64::NAN; 5],
            last_bass_mono_hz: p.bass_mono_freq_hz as f64,
            last_sc_hpf_hz: p.agc_sidechain_hpf_hz as f64,
            subsonic_hpf: StereoBiquad::new(BiquadCoeffs::butterworth_hp(fs, 25.0)),
            phase_rotator: PhaseRotator::new(fs),
            mono_bass_split: StereoLr4Split::new(fs, p.bass_mono_freq_hz as f64),
            bass_mono_mix: if p.bass_mono_enabled != 0 { 1.0 } else { 0.0 },
            tr_split: Crossover3Band::new(fs, 160.0, 2500.0),
            tr_bands: [
                TransientBandState::new(fs, 0.0045, 0.085, 0.055),
                TransientBandState::new(fs, 0.0030, 0.070, 0.045),
                TransientBandState::new(fs, 0.0022, 0.055, 0.035),
            ],
            tr_peak_boost_db: 0.0,
            tr_meter_decay: one_pole_coeff(fs / CTRL_DECIM as f64, 0.600),
            agc_split: StereoLr4Split::new(fs, 180.0),
            agc_sc_filter: SidechainWeightFilter::new(
                fs,
                p.agc_sidechain_hpf_hz as f64,
                3200.0,
                -3.5,
            ),
            agc_rms_sq: 1e-4,
            agc_rms_coeff: one_pole_coeff(fs, 0.045),
            agc_fast_sq: 1e-4,
            agc_fast_coeff: one_pole_coeff(fs, 0.008),
            agc_bass_rms_sq: 1e-4,
            agc_bass_rms_coeff: one_pole_coeff(fs, 0.055),
            agc_gain_db: 0.0,
            agc_gain_lin: 1.0,
            agc_bass_gain_db: 0.0,
            agc_bass_gain_lin: 1.0,
            agc_freeze_open: false,
            agc_slow_gate_active: false,
            agc_gate_hold_ticks: 0,
            agc_silence_ticks: 0,
            eq_deep_bass: StereoBiquad::new(BiquadCoeffs::IDENTITY),
            eq_mid_bass: StereoBiquad::new(BiquadCoeffs::IDENTITY),
            eq_presence: StereoBiquad::new(BiquadCoeffs::IDENTITY),
            eq_highs: StereoBiquad::new(BiquadCoeffs::IDENTITY),
            bass_impact_unit: BassTransientUnit::new(fs, 36.0, 105.0, 0.004, 0.115, 0.003, 0.055),
            bass_punch_unit: BassTransientUnit::new(fs, 75.0, 185.0, 0.0025, 0.085, 0.002, 0.042),
            warmth_in_lpf: StereoBiquad::new(BiquadCoeffs::butterworth_lp(fs, 95.0)),
            warmth_out_hpf: StereoBiquad::new(BiquadCoeffs::butterworth_hp(fs, 95.0)),
            warmth_out_lpf: StereoBiquad::new(BiquadCoeffs::butterworth_lp(fs, 260.0)),
            // 220 Hz 4th-order sidechain HPF keeps WB1/WB2 focused on vocals & mids so deep bass
            // bursts and bass-warmth overtones (120-180 Hz) never pump highs or vocal presence!
            wb1_sc_filter: SidechainWeightFilter::new(fs, 220.0, 5000.0, -3.0),
            wb1_rms_sq: 1e-4,
            wb1_rms_coeff: one_pole_coeff(fs, 0.028),
            wb1_gain_db: 0.0,
            wb1_gain_lin: 1.0,
            crossover: Crossover7Band::new(fs),
            bands,
            stereo_bands,
            glue_sc_filter: SidechainWeightFilter::new(fs, 220.0, 5500.0, -3.0),
            glue_rms_sq: 1e-4,
            glue_rms_coeff: one_pole_coeff(fs, 0.022),
            glue_gain_db: 0.0,
            glue_gain_lin: 1.0,
            final_stage,
            meter_in_rms_sq: 0.0,
            meter_out_rms_sq: 0.0,
            meter_coeff: one_pole_coeff(fs, 0.200),
        };
        proc.refresh_tone_eq(
            p.deep_bass_db as f64,
            p.mid_bass_db as f64,
            p.bass_shape_pct as f64,
            p.presence_db as f64,
            p.highs_db as f64,
        );
        proc
    }

    pub fn update_params(&mut self, params: DspParams) {
        self.target_params = params.sanitized();
    }

    pub fn reset(&mut self) {
        self.subsonic_hpf.reset();
        self.phase_rotator.reset();
        self.mono_bass_split.reset();
        self.tr_split.reset();
        for tb in &mut self.tr_bands {
            tb.reset();
        }
        self.tr_peak_boost_db = 0.0;
        self.agc_split.reset();
        self.agc_sc_filter.reset();
        self.agc_rms_sq = 1e-4;
        self.agc_fast_sq = 1e-4;
        self.agc_bass_rms_sq = 1e-4;
        self.agc_gain_db = 0.0;
        self.agc_gain_lin = 1.0;
        self.agc_bass_gain_db = 0.0;
        self.agc_bass_gain_lin = 1.0;
        self.agc_freeze_open = false;
        self.agc_slow_gate_active = false;
        self.agc_gate_hold_ticks = 0;
        self.agc_silence_ticks = 0;
        self.eq_deep_bass.reset();
        self.eq_mid_bass.reset();
        self.eq_presence.reset();
        self.eq_highs.reset();
        self.bass_impact_unit.reset();
        self.bass_punch_unit.reset();
        self.warmth_in_lpf.reset();
        self.warmth_out_hpf.reset();
        self.warmth_out_lpf.reset();
        self.wb1_sc_filter.reset();
        self.wb1_rms_sq = 1e-4;
        self.wb1_gain_db = 0.0;
        self.wb1_gain_lin = 1.0;
        self.crossover.reset();
        for b in &mut self.bands {
            b.reset();
        }
        for sb in &mut self.stereo_bands {
            sb.reset();
        }
        self.glue_sc_filter.reset();
        self.glue_rms_sq = 1e-4;
        self.glue_gain_db = 0.0;
        self.glue_gain_lin = 1.0;
        self.final_stage.reset();
        self.meter_in_rms_sq = 0.0;
        self.meter_out_rms_sq = 0.0;
    }

    pub fn latency_samples(&self) -> usize {
        self.final_stage.latency_samples()
    }

    pub fn metrics(&self) -> DspMetrics {
        let mut band_gain_db = [0.0_f32; NUM_BANDS];
        for (i, b) in self.bands.iter().enumerate() {
            band_gain_db[i] = b.comp_gain_db as f32;
        }
        let mut stereo_band_gain_db = [0.0_f32; NUM_STEREO_BANDS];
        for (i, sb) in self.stereo_bands.iter().enumerate() {
            stereo_band_gain_db[i] = lin_to_db(sb.side_gain) as f32;
        }
        DspMetrics {
            input_rms_db: lin_to_db(self.meter_in_rms_sq.sqrt()) as f32,
            output_rms_db: lin_to_db(self.meter_out_rms_sq.sqrt()) as f32,
            output_true_peak_dbtp: lin_to_db(self.final_stage.last_true_peak_lin) as f32,
            agc_gain_db: self.agc_gain_db as f32,
            band_gain_db,
            final_limiter_gr_db: lin_to_db(self.final_stage.last_gr_lin.max(1e-6)) as f32,
            clip_activity_pct: self.final_stage.clip_samples_window as f32,
            glue_gr_db: self.glue_gain_db as f32,
            stereo_band_gain_db,
            wb1_gr_db: self.wb1_gain_db as f32,
            agc_bass_gain_db: self.agc_bass_gain_db as f32,
            transient_boost_db: self.tr_peak_boost_db as f32,
        }
    }

    fn refresh_tone_eq(
        &mut self,
        deep_bass_db: f64,
        mid_bass_db: f64,
        bass_shape_pct: f64,
        presence_db: f64,
        highs_db: f64,
    ) {
        let sig = [deep_bass_db, mid_bass_db, bass_shape_pct, presence_db, highs_db];
        let changed = sig
            .iter()
            .zip(self.last_eq_sig.iter())
            .any(|(a, b)| !b.is_finite() || (a - b).abs() > 0.02);
        if !changed {
            return;
        }
        self.last_eq_sig = sig;

        let shape = (bass_shape_pct / 100.0).clamp(0.0, 1.0);
        let deep_hz = 34.0 + 12.0 * shape;
        self.eq_deep_bass.set_coeffs(BiquadCoeffs::low_shelf(
            self.sample_rate,
            deep_hz,
            0.70,
            deep_bass_db * 0.60,
        ));

        let mid_hz = 65.0 + 40.0 * shape;
        let mid_q = 0.80 + 0.40 * shape;
        self.eq_mid_bass.set_coeffs(BiquadCoeffs::peaking_eq(
            self.sample_rate,
            mid_hz,
            mid_q,
            mid_bass_db * 0.60,
        ));

        self.eq_presence.set_coeffs(BiquadCoeffs::peaking_eq(
            self.sample_rate,
            2400.0,
            0.75,
            presence_db,
        ));

        self.eq_highs.set_coeffs(BiquadCoeffs::high_shelf(
            self.sample_rate,
            8500.0,
            0.70,
            highs_db,
        ));
    }

    #[inline(always)]
    fn slew_block_controls(&mut self) {
        let block_slew = self.param_slew_coeff.powi(64);
        let a = block_slew as f32;
        let b = 1.0 - a;
        let t = self.target_params;
        let s = &mut self.smooth_params;

        s.enabled = t.enabled;
        s.phase_rotator_enabled = t.phase_rotator_enabled;
        s.agc_enabled = t.agc_enabled;
        s.bass_mono_enabled = t.bass_mono_enabled;
        s.stereo_width_enabled = t.stereo_width_enabled;
        s.input_gain_db = a * s.input_gain_db + b * t.input_gain_db;
        s.final_drive_db = a * s.final_drive_db + b * t.final_drive_db;
        s.range_pct = a * s.range_pct + b * t.range_pct;
        s.power_pct = a * s.power_pct + b * t.power_pct;
        s.speed_pct = a * s.speed_pct + b * t.speed_pct;
        s.deep_bass_db = a * s.deep_bass_db + b * t.deep_bass_db;
        s.bass_shape_pct = a * s.bass_shape_pct + b * t.bass_shape_pct;
        s.stereo_width_pct = a * s.stereo_width_pct + b * t.stereo_width_pct;
        s.bass_mono_freq_hz = a * s.bass_mono_freq_hz + b * t.bass_mono_freq_hz;
        s.output_ceiling_dbtp = a * s.output_ceiling_dbtp + b * t.output_ceiling_dbtp;
        s.agc_freeze_db = a * s.agc_freeze_db + b * t.agc_freeze_db;
        s.agc_max_range_db = a * s.agc_max_range_db + b * t.agc_max_range_db;
        s.band_coupling_pct = a * s.band_coupling_pct + b * t.band_coupling_pct;
        s.bass_clip_pct = a * s.bass_clip_pct + b * t.bass_clip_pct;
        s.clipper_softness_pct = a * s.clipper_softness_pct + b * t.clipper_softness_pct;
        s.mid_bass_db = a * s.mid_bass_db + b * t.mid_bass_db;
        s.presence_db = a * s.presence_db + b * t.presence_db;
        s.highs_db = a * s.highs_db + b * t.highs_db;
        s.agc_gate_slow_db = a * s.agc_gate_slow_db + b * t.agc_gate_slow_db;
        s.agc_gate_persist_ms = a * s.agc_gate_persist_ms + b * t.agc_gate_persist_ms;
        s.agc_speed_pct = a * s.agc_speed_pct + b * t.agc_speed_pct;
        s.agc_sidechain_hpf_hz = a * s.agc_sidechain_hpf_hz + b * t.agc_sidechain_hpf_hz;
        s.progressive_release_pct = a * s.progressive_release_pct + b * t.progressive_release_pct;
        s.glue_density_pct = a * s.glue_density_pct + b * t.glue_density_pct;
        s.noise_gate_depth_db = a * s.noise_gate_depth_db + b * t.noise_gate_depth_db;
        s.kick_punch_pct = a * s.kick_punch_pct + b * t.kick_punch_pct;
        s.bass_warmth_pct = a * s.bass_warmth_pct + b * t.bass_warmth_pct;
        s.hf_limit_db = a * s.hf_limit_db + b * t.hf_limit_db;
        s.clip_vs_limit_pct = a * s.clip_vs_limit_pct + b * t.clip_vs_limit_pct;
        s.stereo_max_boost_db = a * s.stereo_max_boost_db + b * t.stereo_max_boost_db;
        s.stereo_max_atten_db = a * s.stereo_max_atten_db + b * t.stereo_max_atten_db;
        for i in 0..4 {
            s.stereo_band_trim_pct[i] =
                a * s.stereo_band_trim_pct[i] + b * t.stereo_band_trim_pct[i];
        }
        for i in 0..NUM_BANDS {
            s.band_trim_db[i] = a * s.band_trim_db[i] + b * t.band_trim_db[i];
            s.band_attack_scale[i] = a * s.band_attack_scale[i] + b * t.band_attack_scale[i];
            s.band_release_scale[i] = a * s.band_release_scale[i] + b * t.band_release_scale[i];
            s.band_thresh_offset_db[i] =
                a * s.band_thresh_offset_db[i] + b * t.band_thresh_offset_db[i];
            s.band_lim_offset_db[i] = a * s.band_lim_offset_db[i] + b * t.band_lim_offset_db[i];
        }
        s.transient_restore_pct = a * s.transient_restore_pct + b * t.transient_restore_pct;
        s.agc_bass_coupling_pct = a * s.agc_bass_coupling_pct + b * t.agc_bass_coupling_pct;
        s.wb1_density_pct = a * s.wb1_density_pct + b * t.wb1_density_pct;
        s.noise_gate_thresh_db = a * s.noise_gate_thresh_db + b * t.noise_gate_thresh_db;
        s.final_treble_db = a * s.final_treble_db + b * t.final_treble_db;
        s.bass_impact_pct = a * s.bass_impact_pct + b * t.bass_impact_pct;
        s.bass_punch_pct = a * s.bass_punch_pct + b * t.bass_punch_pct;

        let snap = *s;
        self.derived = DerivedControls::compute(self.sample_rate, &snap);
        self.refresh_tone_eq(
            snap.deep_bass_db as f64,
            snap.mid_bass_db as f64,
            snap.bass_shape_pct as f64,
            snap.presence_db as f64,
            snap.highs_db as f64,
        );
        self.final_stage
            .update_treble_trim(self.sample_rate, snap.final_treble_db as f64);

        let bass_mono_hz = snap.bass_mono_freq_hz as f64;
        if (bass_mono_hz - self.last_bass_mono_hz).abs() >= 0.5 {
            self.last_bass_mono_hz = bass_mono_hz;
            self.mono_bass_split.set_freq(self.sample_rate, bass_mono_hz);
        }
        let sc_hz = snap.agc_sidechain_hpf_hz as f64;
        if (sc_hz - self.last_sc_hpf_hz).abs() >= 0.5 {
            self.last_sc_hpf_hz = sc_hz;
            self.agc_sc_filter.set_hpf(self.sample_rate, sc_hz);
        }
    }

    /// Stage 4: Update 3-band crest-aware dynamic transient restorer gains (control rate).
    #[inline(always)]
    fn update_transient_restorer(&mut self) {
        let amt = self.derived.transient_restore_norm;
        let mut max_b = 0.0_f64;
        for tb in &mut self.tr_bands {
            let fast_db = lin_to_db(tb.fast_sq.sqrt());
            let med_db = lin_to_db(tb.med_sq.sqrt());
            let long_rms = tb.long_rms_sq.sqrt().max(1e-6);
            let crest_db = lin_to_db(tb.peak_env / long_rms).clamp(3.0, 24.0);

            let desired_boost = if med_db < -48.0 || amt < 0.005 {
                0.0
            } else {
                // Brickwalled low-crest masters (~6 dB) receive full restoration; dynamic masters (~14+ dB) stay subtle
                let squash_factor = ((13.5 - crest_db) / 7.5).clamp(0.25, 1.0);
                let spike_db = (fast_db - med_db - 0.5).clamp(0.0, 6.0);
                (spike_db * 0.72 * amt * squash_factor).clamp(0.0, 4.5)
            };
            let c = if desired_boost > tb.boost_db {
                tb.att_c
            } else {
                tb.rel_c
            };
            tb.boost_db = c * tb.boost_db + (1.0 - c) * desired_boost;
            tb.gain_lin = db_to_lin(tb.boost_db);
            if tb.boost_db > max_b {
                max_b = tb.boost_db;
            }
        }
        self.tr_peak_boost_db = (self.tr_peak_boost_db * self.tr_meter_decay).max(max_b);
    }

    /// Stage 5: Two-Band Dual-Threshold Gated Wideband AGC with Bass Coupling & Smooth 0 dB Bypass.
    #[inline(always)]
    fn update_agc_control(&mut self) {
        if self.smooth_params.agc_enabled == 0 {
            let bypass_c = one_pole_coeff(self.sample_rate / CTRL_DECIM as f64, 0.030);
            self.agc_gain_db *= bypass_c;
            self.agc_bass_gain_db *= bypass_c;
            if self.agc_gain_db.abs() < 1e-4 {
                self.agc_gain_db = 0.0;
            }
            if self.agc_bass_gain_db.abs() < 1e-4 {
                self.agc_bass_gain_db = 0.0;
            }
            self.agc_gain_lin = db_to_lin(self.agc_gain_db);
            self.agc_bass_gain_lin = db_to_lin(self.agc_bass_gain_db);
            return;
        }

        let d = &self.derived;
        let agc_in_db = lin_to_db(self.agc_rms_sq.sqrt());
        let fast_db = lin_to_db(self.agc_fast_sq.sqrt());
        let bass_in_db = lin_to_db(self.agc_bass_rms_sq.sqrt());

        let freeze_db = self.smooth_params.agc_freeze_db as f64;
        let freeze_open_db = freeze_db + 2.5;
        let slow_gate_db = self.smooth_params.agc_gate_slow_db as f64;

        // Hard freeze gate (fast-closing on fade-outs & silence)
        if self.agc_freeze_open {
            if fast_db < freeze_db {
                self.agc_freeze_open = false;
            }
        } else if fast_db > freeze_open_db && agc_in_db > freeze_db {
            self.agc_freeze_open = true;
        }

        // Intermediate slow-gate with persistence timer
        if fast_db >= slow_gate_db {
            self.agc_gate_hold_ticks = d.agc_persist_ticks;
            self.agc_slow_gate_active = false;
        } else if self.agc_gate_hold_ticks > 0 {
            self.agc_gate_hold_ticks -= 1;
            self.agc_slow_gate_active = false;
        } else {
            self.agc_slow_gate_active = true;
        }

        let agc_target_db = -18.0;
        let agc_bass_target_db = -21.0;
        let ctrl_fs = self.sample_rate / CTRL_DECIM as f64;

        if self.agc_freeze_open {
            self.agc_silence_ticks = 0;
            let raw_err_db = (agc_target_db - agc_in_db) * d.agc_strength;
            let desired_gain_db = raw_err_db.clamp(d.agc_max_cut_db, d.agc_max_boost_db);

            // Fade-out decay hold: if fast envelope drops > 3.5 dB below slow RMS, hold upward lift
            if fast_db < agc_in_db - 3.5 && desired_gain_db > self.agc_gain_db {
                return;
            }

            let post_level_err = ((agc_in_db + self.agc_gain_db) - agc_target_db).abs();
            let in_window = post_level_err < 2.5;
            let c = if desired_gain_db < self.agc_gain_db {
                if in_window {
                    d.agc_att_in
                } else {
                    d.agc_att_out
                }
            } else if self.agc_slow_gate_active {
                d.agc_rel_slow_gate
            } else if in_window {
                d.agc_rel_in
            } else {
                d.agc_rel_out
            };

            self.agc_gain_db = c * self.agc_gain_db + (1.0 - c) * desired_gain_db;
            self.agc_gain_lin = db_to_lin(self.agc_gain_db);

            // Two-band Bass AGC with adjustable bass coupling (1.0 = classic wideband, 0.0 = independent)
            let cpl = d.agc_bass_coupling;
            let desired_bass_db = if cpl > 0.995 || bass_in_db < freeze_db - 4.0 {
                // Full coupling OR no meaningful sub/bass content present -> follow master cleanly
                self.agc_gain_db
            } else {
                let indep = ((agc_bass_target_db - bass_in_db) * d.agc_strength)
                    .clamp(d.agc_max_cut_db, d.agc_max_boost_db);
                let blended = cpl * self.agc_gain_db + (1.0 - cpl) * indep;
                let max_delta = (1.0 - cpl) * 6.0;
                blended
                    .clamp(self.agc_gain_db - max_delta, self.agc_gain_db + max_delta)
                    .clamp(d.agc_max_cut_db, d.agc_max_boost_db)
            };
            let cb = if desired_bass_db < self.agc_bass_gain_db {
                d.agc_att_out
            } else if self.agc_slow_gate_active {
                d.agc_rel_slow_gate
            } else {
                d.agc_rel_in
            };
            self.agc_bass_gain_db = cb * self.agc_bass_gain_db + (1.0 - cb) * desired_bass_db;
            self.agc_bass_gain_lin = db_to_lin(self.agc_bass_gain_db);
        } else {
            // Below freeze threshold: hold strictly frozen; after 3 s silence gently relax boost toward 0 dB
            self.agc_silence_ticks = self.agc_silence_ticks.saturating_add(1);
            if self.agc_silence_ticks > (ctrl_fs * 3.0) as u64 {
                if self.agc_gain_db > 0.0 {
                    self.agc_gain_db *= d.agc_relax_c;
                    self.agc_gain_lin = db_to_lin(self.agc_gain_db);
                }
                if self.agc_bass_gain_db > 0.0 {
                    self.agc_bass_gain_db *= d.agc_relax_c;
                    self.agc_bass_gain_lin = db_to_lin(self.agc_bass_gain_db);
                }
            }
        }
    }

    /// Stage 7: Pre-Multiband Wideband Progressive Glue Compressor (WB1).
    #[inline(always)]
    fn update_wb1_control(&mut self) {
        let d = &self.derived;
        if d.wb1_norm < 0.005 {
            self.wb1_gain_db *= d.wb1_rel_c_fast;
            if self.wb1_gain_db.abs() < 1e-4 {
                self.wb1_gain_db = 0.0;
            }
            self.wb1_gain_lin = db_to_lin(self.wb1_gain_db);
            return;
        }
        let level_db = lin_to_db(self.wb1_rms_sq.sqrt());
        let desired_gr = if level_db > d.wb1_thresh_db {
            ((d.wb1_thresh_db - level_db) * d.wb1_slope).clamp(d.wb1_max_cut_db, 0.0)
        } else {
            0.0
        };
        let c = if desired_gr < self.wb1_gain_db {
            d.wb1_att_c
        } else {
            let depth = (-self.wb1_gain_db / 5.0).clamp(0.0, 1.0) * d.prog_rel_norm;
            d.wb1_rel_c_base * (1.0 - depth) + d.wb1_rel_c_fast * depth
        };
        self.wb1_gain_db = c * self.wb1_gain_db + (1.0 - c) * desired_gr;
        self.wb1_gain_lin = db_to_lin(self.wb1_gain_db) * d.wb1_makeup_lin;
    }

    /// Stage 8: 7-band coupled compressor (with progressive release & true noise-floor gate)
    /// + Bands 3..7 adaptive target-width stereo controller (control rate = fs / 4).
    #[inline(always)]
    fn update_multiband_and_stereo_control(&mut self) {
        let d = &self.derived;
        let mut raw_comp_gain_db = [0.0_f64; NUM_BANDS];
        let mut gate_atten_db = [0.0_f64; NUM_BANDS];

        for b in 0..NUM_BANDS {
            let st = &self.bands[b];
            let level_db = lin_to_db(st.rms_sq.sqrt());
            let exp_thresh = d.noise_gate_base_db + BAND_NG_REL_DB[b];
            if level_db < exp_thresh {
                raw_comp_gain_db[b] = st.comp_gain_db.min(0.0);
                let below = (exp_thresh - level_db).min(24.0);
                gate_atten_db[b] = -(below * 0.65).min(d.noise_gate_depth_db);
            } else {
                let delta_db = d.mb_target_db[b] - level_db;
                raw_comp_gain_db[b] =
                    (delta_db * d.mb_slope).clamp(d.mb_max_cut_db, d.mb_up_limit);
            }
        }

        // Inter-band coupling links ONLY compressor gains (silent noise-gated bands stay decoupled).
        // Compute upper-band mean (Bands 3..7) separately from bass (Bands 1..2) so heavy sub/kick
        // bursts never drag down top-end air via global mean pull!
        let mut coupled = raw_comp_gain_db;
        if d.coupling_norm > 0.001 {
            let bass_mean = 0.5 * (coupled[0] + coupled[1]);
            let upper_mean = coupled[2..NUM_BANDS].iter().sum::<f64>() / (NUM_BANDS - 2) as f64;
            let mean_pull = 0.22 * d.coupling_norm;
            coupled[0] += (bass_mean - coupled[0]) * mean_pull;
            coupled[1] += (bass_mean - coupled[1]) * mean_pull;
            for g in &mut coupled[2..NUM_BANDS] {
                *g += (upper_mean - *g) * mean_pull;
            }
            let max_step = 14.0 - 11.5 * d.coupling_norm;
            // Only couple downward gently between Band 2 (kick) and Band 3 (low-mid) while letting
            // upper bands stay immune to heavy bass GR
            for b in 1..NUM_BANDS {
                let step = if b == 2 { max_step.max(6.0) } else { max_step };
                let diff = coupled[b] - coupled[b - 1];
                if diff > step {
                    let excess = (diff - step) * 0.5;
                    if b == 2 {
                        coupled[b - 1] += excess;
                    } else {
                        coupled[b] -= excess;
                        coupled[b - 1] += excess;
                    }
                } else if diff < -step {
                    let excess = (-step - diff) * 0.5;
                    coupled[b] += excess;
                    coupled[b - 1] -= excess;
                }
            }
            for b in (1..NUM_BANDS).rev() {
                let step = if b == 2 { max_step.max(6.0) } else { max_step };
                let diff = coupled[b] - coupled[b - 1];
                if diff > step {
                    let excess = (diff - step) * 0.5;
                    if b == 2 {
                        coupled[b - 1] += excess;
                    } else {
                        coupled[b] -= excess;
                        coupled[b - 1] += excess;
                    }
                } else if diff < -step {
                    let excess = (-step - diff) * 0.5;
                    coupled[b] += excess;
                    coupled[b - 1] -= excess;
                }
            }
        }

        for b in 0..NUM_BANDS {
            let st = &mut self.bands[b];
            let target_g = coupled[b];
            let c = if target_g < st.comp_gain_db {
                d.mb_att_c[b]
            } else {
                let depth = (-st.comp_gain_db / 10.0).clamp(0.0, 1.0) * d.prog_rel_norm;
                d.mb_rel_c_base[b] * (1.0 - depth) + d.mb_rel_c_fast[b] * depth
            };
            st.comp_gain_db = c * st.comp_gain_db + (1.0 - c) * target_g;

            let gc = if gate_atten_db[b] < st.gate_gain_db {
                d.mb_rel_c_base[b]
            } else {
                d.mb_att_c[b]
            };
            st.gate_gain_db = gc * st.gate_gain_db + (1.0 - gc) * gate_atten_db[b];
            st.comp_gain_lin = db_to_lin(st.comp_gain_db + st.gate_gain_db);
        }

        // Stage 8b: Multiband Adaptive Target-Width Stereo Imaging (Bands 3..7)
        for sb in 0..NUM_STEREO_BANDS {
            let st = &mut self.stereo_bands[sb];
            let target_s_gain = if d.stereo_enabled {
                let m_rms = st.mid_rms_sq.sqrt();
                let s_rms = st.side_rms_sq.sqrt();
                if m_rms < 1e-5 {
                    1.0
                } else {
                    let cur_ratio = s_rms / (m_rms + 1e-9);
                    if cur_ratio < 0.015 {
                        1.0
                    } else {
                        let desired = d.stereo_target_ratio[sb] / cur_ratio;
                        let blended = 1.0 + 0.65 * (desired - 1.0);
                        blended.clamp(d.stereo_min_gain, d.stereo_max_gain)
                    }
                }
            } else {
                1.0
            };
            st.side_gain = st.gain_coeff * st.side_gain + (1.0 - st.gain_coeff) * target_s_gain;
        }
    }

    /// Stage 9: Post-Multiband Wideband Glue / Density Compressor (WB2) with Progressive Release.
    #[inline(always)]
    fn update_glue_control(&mut self) {
        let d = &self.derived;
        if d.glue_norm < 0.005 {
            self.glue_gain_db *= d.glue_rel_c_fast;
            if self.glue_gain_db.abs() < 1e-4 {
                self.glue_gain_db = 0.0;
            }
            self.glue_gain_lin = db_to_lin(self.glue_gain_db);
            return;
        }
        let level_db = lin_to_db(self.glue_rms_sq.sqrt());
        let desired_gr = if level_db > d.glue_thresh_db {
            ((d.glue_thresh_db - level_db) * d.glue_slope).clamp(d.glue_max_cut_db, 0.0)
        } else {
            0.0
        };
        let c = if desired_gr < self.glue_gain_db {
            d.glue_att_c
        } else {
            let depth = (-self.glue_gain_db / 5.0).clamp(0.0, 1.0) * d.prog_rel_norm;
            d.glue_rel_c_base * (1.0 - depth) + d.glue_rel_c_fast * depth
        };
        self.glue_gain_db = c * self.glue_gain_db + (1.0 - c) * desired_gr;
        self.glue_gain_lin = db_to_lin(self.glue_gain_db) * d.glue_makeup_lin;
    }

    /// Process a buffer of interleaved stereo f32 samples in-place (`[L0, R0, L1, R1, ...]`).
    pub fn process_interleaved_f32(&mut self, buf: &mut [f32]) {
        let frames = buf.len() / 2;
        for f in 0..frames {
            let idx = f * 2;
            let raw_l = buf[idx] as f64;
            let raw_r = buf[idx + 1] as f64;
            let in_l = if raw_l.is_finite() { raw_l } else { 0.0 };
            let in_r = if raw_r.is_finite() { raw_r } else { 0.0 };

            let (out_l, out_r) = self.process_frame(in_l, in_r);
            buf[idx] = out_l as f32;
            buf[idx + 1] = out_r as f32;
        }
    }

    #[inline(always)]
    fn process_frame(&mut self, raw_l: f64, raw_r: f64) -> (f64, f64) {
        let ctr = self.block_counter;
        self.block_counter = ctr.wrapping_add(1);

        if ctr & 63 == 0 {
            self.slew_block_controls();
        }
        let target_mix = if self.target_params.enabled != 0 {
            1.0
        } else {
            0.0
        };
        self.bypass_mix =
            self.param_slew_coeff * self.bypass_mix + (1.0 - self.param_slew_coeff) * target_mix;

        let in_pwr = 0.5 * (raw_l * raw_l + raw_r * raw_r);
        self.meter_in_rms_sq =
            self.meter_coeff * self.meter_in_rms_sq + (1.0 - self.meter_coeff) * in_pwr;

        if self.bypass_mix < 1e-5 {
            self.meter_out_rms_sq = self.meter_in_rms_sq;
            return (raw_l, raw_r);
        }

        let ctrl_tick = (ctr & (CTRL_DECIM - 1)) == 0;
        let phase_rot_on = self.smooth_params.phase_rotator_enabled != 0;

        // =====================================================================
        // STAGE 1: Input trim + 25 Hz Subsonic HPF
        // =====================================================================
        let (mut l, mut r) = self
            .subsonic_hpf
            .process(raw_l * self.derived.in_gain_lin, raw_r * self.derived.in_gain_lin);

        // =====================================================================
        // STAGE 2: 4-Stage Allpass Phase Rotator (toggleable)
        // =====================================================================
        let (rot_l, rot_r) = self.phase_rotator.process(l, r);
        if phase_rot_on {
            l = rot_l;
            r = rot_r;
        }

        // =====================================================================
        // STAGE 3: Independent Mono Bass (40-300 Hz LR4 crossover)
        // =====================================================================
        let target_mono_mix = if self.target_params.bass_mono_enabled != 0 {
            1.0
        } else {
            0.0
        };
        self.bass_mono_mix = self.param_slew_coeff * self.bass_mono_mix
            + (1.0 - self.param_slew_coeff) * target_mono_mix;

        if self.bass_mono_mix > 1e-4 {
            let (low, high) = self.mono_bass_split.split(l, r);
            let low_m = 0.5 * (low.0 + low.1);
            let low_s = 0.5 * (low.0 - low.1) * (1.0 - self.bass_mono_mix);
            l = (low_m + low_s) + high.0;
            r = (low_m - low_s) + high.1;
        }

        // =====================================================================
        // STAGE 4: Pre-AGC 3-Band Dynamic Transient Restorer (Source Restoration)
        // =====================================================================
        if self.derived.transient_restore_norm > 0.005 {
            let tr_sig = self.tr_split.split(l, r);
            for b in 0..3 {
                let (bl, br) = tr_sig[b];
                let pwr = 0.5 * (bl * bl + br * br);
                let pk = bl.abs().max(br.abs());
                let tb = &mut self.tr_bands[b];
                tb.fast_sq = tb.fast_c * tb.fast_sq + (1.0 - tb.fast_c) * pwr;
                tb.med_sq = tb.med_c * tb.med_sq + (1.0 - tb.med_c) * pwr;
                tb.long_rms_sq = tb.long_c * tb.long_rms_sq + (1.0 - tb.long_c) * pwr;
                tb.peak_env = (tb.peak_env * tb.peak_rel_c).max(pk);
            }
            if ctrl_tick {
                self.update_transient_restorer();
            }
            l = tr_sig[0].0 * self.tr_bands[0].gain_lin
                + tr_sig[1].0 * self.tr_bands[1].gain_lin
                + tr_sig[2].0 * self.tr_bands[2].gain_lin;
            r = tr_sig[0].1 * self.tr_bands[0].gain_lin
                + tr_sig[1].1 * self.tr_bands[1].gain_lin
                + tr_sig[2].1 * self.tr_bands[2].gain_lin;
        } else if ctrl_tick {
            self.tr_peak_boost_db *= 0.96;
        }

        // =====================================================================
        // STAGE 5: Two-Band Dual-Threshold Gated Wideband AGC + Perceptual Sidechain
        // =====================================================================
        let (sc_l, sc_r) = self.agc_sc_filter.process(l, r);
        let agc_pwr = 0.5 * (sc_l * sc_l + sc_r * sc_r);
        self.agc_rms_sq =
            self.agc_rms_coeff * self.agc_rms_sq + (1.0 - self.agc_rms_coeff) * agc_pwr;
        self.agc_fast_sq =
            self.agc_fast_coeff * self.agc_fast_sq + (1.0 - self.agc_fast_coeff) * agc_pwr;

        let ((agc_lo_l, agc_lo_r), (agc_hi_l, agc_hi_r)) = self.agc_split.split(l, r);
        let agc_bass_pwr = 0.5 * (agc_lo_l * agc_lo_l + agc_lo_r * agc_lo_r);
        self.agc_bass_rms_sq = self.agc_bass_rms_coeff * self.agc_bass_rms_sq
            + (1.0 - self.agc_bass_rms_coeff) * agc_bass_pwr;

        if ctrl_tick {
            self.update_agc_control();
        }
        l = agc_lo_l * self.agc_bass_gain_lin + agc_hi_l * self.agc_gain_lin;
        r = agc_lo_r * self.agc_bass_gain_lin + agc_hi_r * self.agc_gain_lin;

        // =====================================================================
        // STAGE 6: 4-Zone Musical Tone Shaper + Bass Impact/Punch + Harmonic Warmth
        // =====================================================================
        (l, r) = self.eq_deep_bass.process(l, r);
        (l, r) = self.eq_mid_bass.process(l, r);
        (l, r) = self.eq_presence.process(l, r);
        (l, r) = self.eq_highs.process(l, r);

        let impact = self.derived.bass_impact_norm;
        if impact > 0.005 {
            let (il, ir) = self.bass_impact_unit.process(l, r, 0.45 * impact, false);
            l += il;
            r += ir;
        }
        let punch = self.derived.bass_punch_norm;
        if punch > 0.005 {
            let (pl, pr) = self.bass_punch_unit.process(l, r, 0.52 * punch, true);
            l += pl;
            r += pr;
        }

        let warmth = self.derived.bass_warmth_norm;
        if warmth > 0.005 {
            let (sub_l, sub_r) = self.warmth_in_lpf.process(l, r);
            let gen = |x: f64| -> f64 {
                let xc = (x * 2.2).clamp(-1.0, 1.0);
                0.55 * (xc * xc) + 0.45 * (xc * xc * xc)
            };
            let (h_l, h_r) = self.warmth_out_hpf.process(gen(sub_l), gen(sub_r));
            let (h_l, h_r) = self.warmth_out_lpf.process(h_l, h_r);
            let amt = 0.22 * warmth;
            l += h_l * amt;
            r += h_r * amt;
        }

        // =====================================================================
        // STAGE 7: Pre-Multiband Wideband Progressive Glue Compressor (WB1)
        // =====================================================================
        let (w1_l, w1_r) = self.wb1_sc_filter.process(l, r);
        let w1_pwr = 0.5 * (w1_l * w1_l + w1_r * w1_r);
        self.wb1_rms_sq =
            self.wb1_rms_coeff * self.wb1_rms_sq + (1.0 - self.wb1_rms_coeff) * w1_pwr;
        if ctrl_tick {
            self.update_wb1_control();
        }
        l *= self.wb1_gain_lin;
        r *= self.wb1_gain_lin;

        // =====================================================================
        // STAGE 8: Phase-Aligned 7-Band LR4 Multiband Dynamics + Multiband Stereo
        // =====================================================================
        let band_sig = self.crossover.split(l, r);
        for b in 0..NUM_BANDS {
            let (bl, br) = band_sig[b];
            let pwr = 0.5 * (bl * bl + br * br);
            let st = &mut self.bands[b];
            st.rms_sq = st.rms_coeff * st.rms_sq + (1.0 - st.rms_coeff) * pwr;

            if b >= 2 {
                let sb = &mut self.stereo_bands[b - 2];
                let mid = 0.5 * (bl + br);
                let side = 0.5 * (bl - br);
                sb.mid_rms_sq =
                    sb.rms_coeff * sb.mid_rms_sq + (1.0 - sb.rms_coeff) * (mid * mid);
                sb.side_rms_sq =
                    sb.rms_coeff * sb.side_rms_sq + (1.0 - sb.rms_coeff) * (side * side);
            }
        }
        if ctrl_tick {
            self.update_multiband_and_stereo_control();
        }

        let mut sum_l = 0.0_f64;
        let mut sum_r = 0.0_f64;
        let makeup_lin = self.derived.makeup_lin;

        for b in 0..NUM_BANDS {
            let st = &mut self.bands[b];
            let mut bl = band_sig[b].0 * st.comp_gain_lin;
            let mut br = band_sig[b].1 * st.comp_gain_lin;

            if b >= 2 {
                let sg = self.stereo_bands[b - 2].side_gain;
                if (sg - 1.0).abs() > 1e-4 {
                    let m = 0.5 * (bl + br);
                    let s = 0.5 * (bl - br) * sg;
                    bl = m + s;
                    br = m - s;
                }
            }

            let lim_thresh_lin = self.derived.mb_lim_thresh_lin[b];
            let b_peak = bl.abs().max(br.abs());
            let det_peak = if st.lim_use_rms {
                let p = 0.5 * (bl * bl + br * br);
                st.lim_pwr1 = st.lim_pwr_coeff * st.lim_pwr1 + (1.0 - st.lim_pwr_coeff) * p;
                st.lim_pwr2 =
                    st.lim_pwr_coeff * st.lim_pwr2 + (1.0 - st.lim_pwr_coeff) * st.lim_pwr1;
                (3.5 * st.lim_pwr2).sqrt()
            } else {
                b_peak
            };
            let desired_lim = if det_peak > lim_thresh_lin && det_peak > 1e-12 {
                lim_thresh_lin / det_peak
            } else {
                1.0
            };
            let lc = if desired_lim < st.lim_gain {
                st.lim_att_coeff
            } else {
                st.lim_rel_coeff
            };
            st.lim_gain = lc * st.lim_gain + (1.0 - lc) * desired_lim;

            let post = st.lim_gain * makeup_lin;
            sum_l += bl * post;
            sum_r += br * post;
        }

        // =====================================================================
        // STAGE 9: Post-Multiband Wideband Glue / Density Compressor (WB2)
        // =====================================================================
        let (gsc_l, gsc_r) = self.glue_sc_filter.process(sum_l, sum_r);
        let glue_pwr = 0.5 * (gsc_l * gsc_l + gsc_r * gsc_r);
        self.glue_rms_sq =
            self.glue_rms_coeff * self.glue_rms_sq + (1.0 - self.glue_rms_coeff) * glue_pwr;
        if ctrl_tick {
            self.update_glue_control();
        }
        sum_l *= self.glue_gain_lin;
        sum_r *= self.glue_gain_lin;

        // =====================================================================
        // STAGES 10 & 11: Split-Band Final Peak Control + Ceiling-Tied Bass Clipper
        //                 + Post-Clipper Treble Trim + 5 ms S-Curve 4x True-Peak Ceiling
        // =====================================================================
        let (wet_l, wet_r) = self.final_stage.process(sum_l, sum_r, &self.derived.final_ctrl);

        let mix = self.bypass_mix;
        let out_l = if mix > 0.9999 {
            wet_l
        } else {
            raw_l * (1.0 - mix) + wet_l * mix
        };
        let out_r = if mix > 0.9999 {
            wet_r
        } else {
            raw_r * (1.0 - mix) + wet_r * mix
        };

        let out_pwr = 0.5 * (out_l * out_l + out_r * out_r);
        self.meter_out_rms_sq =
            self.meter_coeff * self.meter_out_rms_sq + (1.0 - self.meter_coeff) * out_pwr;
        (out_l, out_r)
    }
}
