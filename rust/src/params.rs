//! C-ABI parameter and telemetry structures for cixel_broadcast_dsp.
//!
//! ABI discipline: field ordering must mirror `_CDspParams` / `_CDspMetrics` in Python,
//! verified at load time via `dsp_params_size()` and `dsp_metrics_size()`.

use crate::biquad::NUM_BANDS;

/// Live DSP parameter block shared over the C ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DspParams {
    // --- Core toggles and primary controls ---
    /// 0 = smooth bypass, 1 = active processing.
    pub enabled: u32,
    /// 0 = off, 1 = enable 4-stage broadcast allpass phase rotator.
    pub phase_rotator_enabled: u32,
    /// 0 = hold wideband AGC at 0 dB, 1 = enable gated dual-threshold wideband AGC.
    pub agc_enabled: u32,
    /// 0 = off, 1 = sum low frequencies below `bass_mono_freq_hz` strictly to mono.
    pub bass_mono_enabled: u32,
    /// 0 = bypass M/S stereo imaging (1.0x side), 1 = enable multiband adaptive stereo stage.
    pub stereo_width_enabled: u32,
    /// Input trim before processing (-12.0 .. +12.0 dB).
    pub input_gain_db: f32,
    /// Master loudness vs. clarity drive (-6.0 .. +6.0 dB).
    pub final_drive_db: f32,
    /// Multiband (+ coupled AGC) gain window (0.0 .. 100.0 %).
    pub range_pct: f32,
    /// Effective compression ratio and spectral density (0.0 .. 100.0 %).
    pub power_pct: f32,
    /// Attack/release responsiveness of multiband compressors & limiters (0.0 .. 100.0 %).
    pub speed_pct: f32,
    /// Deep bass enhancement (-6.0 .. +9.0 dB, ~38 Hz wide shelf/bell + Band 1 weight).
    pub deep_bass_db: f32,
    /// Low-end contour sweep (0.0 = deeper sub focus, 100.0 = tighter mid-bass focus).
    pub bass_shape_pct: f32,
    /// Master multiband stereo width macro (-50.0 = tighter, 0.0 = balanced, +100.0 = wider).
    pub stereo_width_pct: f32,
    /// Maximum frequency (Hz) summed to mono when `bass_mono_enabled == 1` (40.0 .. 300.0 Hz).
    pub bass_mono_freq_hz: f32,
    /// Strict ITU-R BS.1770 true-peak output ceiling (-6.0 .. -0.1 dBTP).
    pub output_ceiling_dbtp: f32,
    /// Wideband AGC hard-freeze threshold (-60.0 .. -25.0 dBFS).
    pub agc_freeze_db: f32,
    /// Hard maximum gain range limit for wideband AGC (0.0 .. 18.0 dB).
    pub agc_max_range_db: f32,
    /// Adjacent-band gain coupling strength (0.0 .. 100.0 %).
    pub band_coupling_pct: f32,
    /// Harmonic-filtered bass clipper intensity (0.0 .. 100.0 %).
    pub bass_clip_pct: f32,
    /// Final clipper knee softness (0.0 = crisp broadcast clip, 100.0 = warm soft saturation).
    pub clipper_softness_pct: f32,
    /// Per-band spectral output trim offsets (-6.0 .. +6.0 dB) for bands 1..7.
    pub band_trim_db: [f32; NUM_BANDS],

    // --- Tone, gating, multiband dynamics, stereo imaging, and per-band expert arrays ---
    /// Mid-bass / kick punch enhancement (-6.0 .. +9.0 dB, ~82 Hz bell + Band 2 weight).
    pub mid_bass_db: f32,
    /// Broad vocal presence contour (-6.0 .. +6.0 dB, ~2.4 kHz bell).
    pub presence_db: f32,
    /// High-frequency air shelf (-6.0 .. +6.0 dB, ~8.5 kHz shelf).
    pub highs_db: f32,
    /// Wideband AGC intermediate slow-gate threshold (-50.0 .. -15.0 dBFS).
    pub agc_gate_slow_db: f32,
    /// Dual-threshold gate persistence / hold timer (50.0 .. 1500.0 ms).
    pub agc_gate_persist_ms: f32,
    /// Dedicated wideband AGC speed (0.0 = very slow/velvety, 100.0 = brisk).
    pub agc_speed_pct: f32,
    /// AGC sidechain high-pass cutoff (20.0 .. 300.0 Hz) so sub-bass doesn't duck vocals.
    pub agc_sidechain_hpf_hz: f32,
    /// Program-dependent nonlinear progressive release (0.0 .. 100.0 %).
    pub progressive_release_pct: f32,
    /// Post-multiband wideband glue/density compressor WB2 intensity (0.0 .. 100.0 %).
    pub glue_density_pct: f32,
    /// Multiband downward noise gate depth (0.0 .. 24.0 dB).
    pub noise_gate_depth_db: f32,
    /// Dynamic kick/bass transient punch (0.0 .. 100.0 %).
    pub kick_punch_pct: f32,
    /// Psychoacoustic even/odd bass harmonic warmth (0.0 .. 100.0 %).
    pub bass_warmth_pct: f32,
    /// Dedicated high-frequency de-esser / brilliance limiter intensity (0.0 .. 12.0 dB).
    pub hf_limit_db: f32,
    /// Final clipper vs. lookahead limiter balance (0.0 = pure limiter, 50.0 = balanced, 100.0 = heavy clip).
    pub clip_vs_limit_pct: f32,
    /// Per-zone multiband stereo target trims (-50.0 .. +50.0 %): [Low-Mid, Core Mid, Presence, Highs/Air].
    pub stereo_band_trim_pct: [f32; 4],
    /// Maximum adaptive stereo widening boost per band (0.0 .. 12.0 dB).
    pub stereo_max_boost_db: f32,
    /// Maximum adaptive stereo narrowing attenuation per band (0.0 .. 12.0 dB).
    pub stereo_max_atten_db: f32,
    /// Expert per-band attack time multipliers (0.25 .. 4.0, default 1.0).
    pub band_attack_scale: [f32; NUM_BANDS],
    /// Expert per-band release time multipliers (0.25 .. 4.0, default 1.0).
    pub band_release_scale: [f32; NUM_BANDS],
    /// Expert per-band compressor target threshold offsets (-6.0 .. +6.0 dB, default 0.0).
    pub band_thresh_offset_db: [f32; NUM_BANDS],
    /// Expert per-band peak limiter threshold offsets (-6.0 .. +6.0 dB, default 0.0).
    pub band_lim_offset_db: [f32; NUM_BANDS],

    // --- Source restoration, 2-band AGC coupling, pre-multiband glue, noise-gate floor, treble trim ---
    /// Pre-AGC multiband transient restorer for brickwalled masters (0.0 .. 100.0 %).
    pub transient_restore_pct: f32,
    /// Two-band AGC bass coupling (100.0 = classic wideband, 0.0 = fully independent bass AGC).
    pub agc_bass_coupling_pct: f32,
    /// Pre-multiband wideband progressive glue compressor WB1 intensity (0.0 .. 100.0 %).
    pub wb1_density_pct: f32,
    /// Multiband downward noise gate base threshold (-90.0 .. -45.0 dBFS, default -74.0).
    pub noise_gate_thresh_db: f32,
    /// Post-clipper brilliance / treble trim shelf (-6.0 .. +6.0 dB, ahead of final ceiling).
    pub final_treble_db: f32,

    // --- Dynamic bass impact and bass punch ---
    /// Dynamic deep-bass transient impact (40-100 Hz thump on bass strikes, 0.0 .. 100.0 %).
    pub bass_impact_pct: f32,
    /// Dynamic upper-bass transient punch (75-185 Hz snap on drum hits, 0.0 .. 100.0 %).
    pub bass_punch_pct: f32,
}

impl Default for DspParams {
    /// Studio Punch (Focused) baseline — punchy deep/mid bass, mono bass < 140 Hz,
    /// focused multiband stereo, gentle 6 dB AGC cap, and smooth bright highs.
    fn default() -> Self {
        Self {
            enabled: 1,
            phase_rotator_enabled: 0,
            agc_enabled: 1,
            bass_mono_enabled: 1,
            stereo_width_enabled: 1,
            input_gain_db: 0.0,
            final_drive_db: 1.5,
            range_pct: 67.0,
            power_pct: 80.0,
            speed_pct: 42.0,
            deep_bass_db: 2.8,
            bass_shape_pct: 46.0,
            stereo_width_pct: -12.0,
            bass_mono_freq_hz: 140.0,
            output_ceiling_dbtp: -1.0,
            agc_freeze_db: -42.0,
            agc_max_range_db: 12.0,
            band_coupling_pct: 68.0,
            bass_clip_pct: 50.0,
            clipper_softness_pct: 48.0,
            band_trim_db: [1.0, 0.9, -0.3, 0.3, 0.8, 0.5, 0.4],
            // Tone, gating, dynamics, and stereo defaults for Studio Punch
            mid_bass_db: 1.6,
            presence_db: 0.7,
            highs_db: 0.6,
            agc_gate_slow_db: -30.0,
            agc_gate_persist_ms: 450.0,
            agc_speed_pct: 30.0,
            agc_sidechain_hpf_hz: 120.0,
            progressive_release_pct: 85.0,
            glue_density_pct: 50.0,
            noise_gate_depth_db: 9.0,
            kick_punch_pct: 40.0,
            bass_warmth_pct: 25.0,
            hf_limit_db: 4.0,
            clip_vs_limit_pct: 48.0,
            stereo_band_trim_pct: [-18.0, -14.0, -4.0, 4.0],
            stereo_max_boost_db: 5.0,
            stereo_max_atten_db: 6.0,
            band_attack_scale: [1.0; NUM_BANDS],
            band_release_scale: [1.0; NUM_BANDS],
            band_thresh_offset_db: [0.0; NUM_BANDS],
            band_lim_offset_db: [0.0; NUM_BANDS],
            // Source restoration, 2-band AGC, pre-multiband glue, gate floor, and treble trim defaults
            transient_restore_pct: 20.0,
            agc_bass_coupling_pct: 65.0,
            wb1_density_pct: 45.0,
            noise_gate_thresh_db: -74.0,
            final_treble_db: -0.5,
            // Dynamic bass impact and punch defaults
            bass_impact_pct: 30.0,
            bass_punch_pct: 0.0,
        }
    }
}

impl DspParams {
    /// Clamp every field to safe numerical bounds so malformed inputs cannot destabilize DSP state.
    pub fn sanitized(mut self) -> Self {
        self.enabled = if self.enabled != 0 { 1 } else { 0 };
        self.phase_rotator_enabled = if self.phase_rotator_enabled != 0 { 1 } else { 0 };
        self.agc_enabled = if self.agc_enabled != 0 { 1 } else { 0 };
        self.bass_mono_enabled = if self.bass_mono_enabled != 0 { 1 } else { 0 };
        self.stereo_width_enabled = if self.stereo_width_enabled != 0 { 1 } else { 0 };
        self.input_gain_db = sanitize(self.input_gain_db, 0.0, -12.0, 12.0);
        self.final_drive_db = sanitize(self.final_drive_db, 0.0, -6.0, 6.0);
        self.range_pct = sanitize(self.range_pct, 60.0, 0.0, 100.0);
        self.power_pct = sanitize(self.power_pct, 65.0, 0.0, 100.0);
        self.speed_pct = sanitize(self.speed_pct, 55.0, 0.0, 100.0);
        self.deep_bass_db = sanitize(self.deep_bass_db, 0.0, -6.0, 9.0);
        self.bass_shape_pct = sanitize(self.bass_shape_pct, 50.0, 0.0, 100.0);
        self.stereo_width_pct = sanitize(self.stereo_width_pct, 15.0, -50.0, 100.0);
        self.bass_mono_freq_hz = sanitize(self.bass_mono_freq_hz, 120.0, 40.0, 300.0);
        self.output_ceiling_dbtp = sanitize(self.output_ceiling_dbtp, -1.0, -6.0, -0.1);
        self.agc_freeze_db = sanitize(self.agc_freeze_db, -42.0, -60.0, -25.0);
        self.agc_max_range_db = sanitize(self.agc_max_range_db, 12.0, 0.0, 24.0);
        self.band_coupling_pct = sanitize(self.band_coupling_pct, 65.0, 0.0, 100.0);
        self.bass_clip_pct = sanitize(self.bass_clip_pct, 50.0, 0.0, 100.0);
        self.clipper_softness_pct = sanitize(self.clipper_softness_pct, 40.0, 0.0, 100.0);
        for t in &mut self.band_trim_db {
            *t = sanitize(*t, 0.0, -6.0, 6.0);
        }

        self.mid_bass_db = sanitize(self.mid_bass_db, 0.0, -6.0, 9.0);
        self.presence_db = sanitize(self.presence_db, 0.0, -6.0, 6.0);
        self.highs_db = sanitize(self.highs_db, 0.0, -6.0, 6.0);
        self.agc_gate_slow_db = sanitize(self.agc_gate_slow_db, -30.0, -50.0, -15.0);
        // Ensure slow-gate always sits at least 2 dB above freeze threshold
        if self.agc_gate_slow_db < self.agc_freeze_db + 2.0 {
            self.agc_gate_slow_db = (self.agc_freeze_db + 2.0).min(-15.0);
        }
        self.agc_gate_persist_ms = sanitize(self.agc_gate_persist_ms, 400.0, 50.0, 1500.0);
        self.agc_speed_pct = sanitize(self.agc_speed_pct, 35.0, 0.0, 100.0);
        self.agc_sidechain_hpf_hz = sanitize(self.agc_sidechain_hpf_hz, 120.0, 20.0, 300.0);
        self.progressive_release_pct = sanitize(self.progressive_release_pct, 75.0, 0.0, 100.0);
        self.glue_density_pct = sanitize(self.glue_density_pct, 45.0, 0.0, 100.0);
        self.noise_gate_depth_db = sanitize(self.noise_gate_depth_db, 8.0, 0.0, 24.0);
        self.kick_punch_pct = sanitize(self.kick_punch_pct, 35.0, 0.0, 100.0);
        self.bass_warmth_pct = sanitize(self.bass_warmth_pct, 20.0, 0.0, 100.0);
        self.hf_limit_db = sanitize(self.hf_limit_db, 3.0, 0.0, 12.0);
        self.clip_vs_limit_pct = sanitize(self.clip_vs_limit_pct, 50.0, 0.0, 100.0);
        for st in &mut self.stereo_band_trim_pct {
            *st = sanitize(*st, 0.0, -50.0, 50.0);
        }
        self.stereo_max_boost_db = sanitize(self.stereo_max_boost_db, 6.0, 0.0, 12.0);
        self.stereo_max_atten_db = sanitize(self.stereo_max_atten_db, 6.0, 0.0, 12.0);
        for i in 0..NUM_BANDS {
            self.band_attack_scale[i] = sanitize(self.band_attack_scale[i], 1.0, 0.25, 4.0);
            self.band_release_scale[i] = sanitize(self.band_release_scale[i], 1.0, 0.25, 4.0);
            self.band_thresh_offset_db[i] = sanitize(self.band_thresh_offset_db[i], 0.0, -6.0, 6.0);
            self.band_lim_offset_db[i] = sanitize(self.band_lim_offset_db[i], 0.0, -6.0, 6.0);
        }
        self.transient_restore_pct = sanitize(self.transient_restore_pct, 20.0, 0.0, 100.0);
        self.agc_bass_coupling_pct = sanitize(self.agc_bass_coupling_pct, 65.0, 0.0, 100.0);
        self.wb1_density_pct = sanitize(self.wb1_density_pct, 45.0, 0.0, 100.0);
        self.noise_gate_thresh_db = sanitize(self.noise_gate_thresh_db, -74.0, -90.0, -45.0);
        self.final_treble_db = sanitize(self.final_treble_db, 0.0, -6.0, 6.0);
        self.bass_impact_pct = sanitize(self.bass_impact_pct, 0.0, 0.0, 100.0);
        self.bass_punch_pct = sanitize(self.bass_punch_pct, 0.0, 0.0, 100.0);
        self
    }
}

#[inline]
fn sanitize(val: f32, default: f32, min: f32, max: f32) -> f32 {
    if val.is_finite() {
        val.clamp(min, max)
    } else {
        default
    }
}

/// Live telemetry snapshot exposed over the C ABI for metering and offline auditioning.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DspMetrics {
    pub input_rms_db: f32,
    pub output_rms_db: f32,
    pub output_true_peak_dbtp: f32,
    pub agc_gain_db: f32,
    pub band_gain_db: [f32; NUM_BANDS],
    pub final_limiter_gr_db: f32,
    pub clip_activity_pct: f32,
    pub glue_gr_db: f32,
    pub stereo_band_gain_db: [f32; 5],
    // Pre-multiband glue, bass AGC, and transient restorer telemetry
    pub wb1_gr_db: f32,
    pub agc_bass_gain_db: f32,
    pub transient_boost_db: f32,
}
