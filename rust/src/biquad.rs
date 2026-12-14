//! Double-precision biquad filters, phase rotator, and phase-aligned 7-band LR4 crossover.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Number of multiband frequency bands.
pub const NUM_BANDS: usize = 7;

/// Default 7-band broadcast crossover frequencies (Hz).
pub const CROSSOVER_FREQS_HZ: [f64; 6] = [60.0, 150.0, 400.0, 1200.0, 3500.0, 9000.0];

/// Flush tiny subnormal values to zero to prevent CPU spikes during silence.
#[inline(always)]
fn flush_denormal(x: f64) -> f64 {
    if x.abs() < 1e-24 {
        0.0
    } else {
        x
    }
}

/// Shared biquad coefficients (normalized so a0 == 1.0).
#[derive(Clone, Copy, Debug)]
pub struct BiquadCoeffs {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl BiquadCoeffs {
    pub const IDENTITY: Self = Self {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };

    #[inline]
    fn clamp_freq(fs: f64, fc: f64) -> f64 {
        fc.clamp(5.0, fs * 0.46)
    }

    /// 2nd-order Butterworth low-pass filter (Q = 1/sqrt(2)).
    pub fn butterworth_lp(fs: f64, fc: f64) -> Self {
        let fc = Self::clamp_freq(fs, fc);
        let w0 = 2.0 * PI * fc / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * FRAC_1_SQRT_2);

        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: ((1.0 - cos_w0) * 0.5) * inv_a0,
            b1: (1.0 - cos_w0) * inv_a0,
            b2: ((1.0 - cos_w0) * 0.5) * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
        }
    }

    /// 2nd-order Butterworth high-pass filter (Q = 1/sqrt(2)).
    pub fn butterworth_hp(fs: f64, fc: f64) -> Self {
        let fc = Self::clamp_freq(fs, fc);
        let w0 = 2.0 * PI * fc / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * FRAC_1_SQRT_2);

        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: ((1.0 + cos_w0) * 0.5) * inv_a0,
            b1: (-(1.0 + cos_w0)) * inv_a0,
            b2: ((1.0 + cos_w0) * 0.5) * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
        }
    }

    /// 1st-order allpass filter for broadcast phase rotation.
    pub fn allpass_1st(fs: f64, fc: f64) -> Self {
        let fc = Self::clamp_freq(fs, fc);
        let t = (PI * fc / fs).tan();
        let c = (t - 1.0) / (t + 1.0);
        Self {
            b0: c,
            b1: 1.0,
            b2: 0.0,
            a1: c,
            a2: 0.0,
        }
    }

    /// 2nd-order allpass filter (Q = 1/sqrt(2) matches LR4 LP4 + HP4 sum exactly).
    pub fn allpass_2nd(fs: f64, fc: f64, q: f64) -> Self {
        let fc = Self::clamp_freq(fs, fc);
        let w0 = 2.0 * PI * fc / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q.max(0.1));

        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: (1.0 - alpha) * inv_a0,
            b1: (-2.0 * cos_w0) * inv_a0,
            b2: (1.0 + alpha) * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
        }
    }

    /// RBJ Audio EQ Cookbook peaking filter.
    pub fn peaking_eq(fs: f64, fc: f64, q: f64, gain_db: f64) -> Self {
        if gain_db.abs() < 1e-4 {
            return Self::IDENTITY;
        }
        let fc = Self::clamp_freq(fs, fc);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q.max(0.15));

        let a0 = 1.0 + alpha / a;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: (1.0 + alpha * a) * inv_a0,
            b1: (-2.0 * cos_w0) * inv_a0,
            b2: (1.0 - alpha * a) * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha / a) * inv_a0,
        }
    }

    /// RBJ Audio EQ Cookbook low-shelf filter.
    pub fn low_shelf(fs: f64, fc: f64, slope: f64, gain_db: f64) -> Self {
        if gain_db.abs() < 1e-4 {
            return Self::IDENTITY;
        }
        let fc = Self::clamp_freq(fs, fc);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let s = slope.clamp(0.2, 2.0);
        let alpha = (sin_w0 * 0.5) * ((a + 1.0 / a) * (1.0 / s - 1.0) + 2.0).max(0.01).sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: (a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) * inv_a0,
            b1: (2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)) * inv_a0,
            b2: (a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) * inv_a0,
            a1: (-2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)) * inv_a0,
            a2: ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0,
        }
    }

    /// RBJ Audio EQ Cookbook high-shelf filter.
    pub fn high_shelf(fs: f64, fc: f64, slope: f64, gain_db: f64) -> Self {
        if gain_db.abs() < 1e-4 {
            return Self::IDENTITY;
        }
        let fc = Self::clamp_freq(fs, fc);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let s = slope.clamp(0.2, 2.0);
        let alpha = (sin_w0 * 0.5) * ((a + 1.0 / a) * (1.0 / s - 1.0) + 2.0).max(0.01).sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: (a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) * inv_a0,
            b1: (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)) * inv_a0,
            b2: (a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) * inv_a0,
            a1: (2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)) * inv_a0,
            a2: ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha) * inv_a0,
        }
    }
}

/// Stereo Direct Form II Transposed biquad filter with f64 internal state.
#[derive(Clone, Copy, Debug)]
pub struct StereoBiquad {
    c: BiquadCoeffs,
    zl1: f64,
    zl2: f64,
    zr1: f64,
    zr2: f64,
}

impl StereoBiquad {
    pub fn new(c: BiquadCoeffs) -> Self {
        Self {
            c,
            zl1: 0.0,
            zl2: 0.0,
            zr1: 0.0,
            zr2: 0.0,
        }
    }

    pub fn set_coeffs(&mut self, c: BiquadCoeffs) {
        self.c = c;
    }

    pub fn reset(&mut self) {
        self.zl1 = 0.0;
        self.zl2 = 0.0;
        self.zr1 = 0.0;
        self.zr2 = 0.0;
    }

    #[inline(always)]
    pub fn process(&mut self, l: f64, r: f64) -> (f64, f64) {
        let c = self.c;
        let yl = c.b0 * l + self.zl1;
        self.zl1 = flush_denormal(c.b1 * l - c.a1 * yl + self.zl2);
        self.zl2 = flush_denormal(c.b2 * l - c.a2 * yl);

        let yr = c.b0 * r + self.zr1;
        self.zr1 = flush_denormal(c.b1 * r - c.a1 * yr + self.zr2);
        self.zr2 = flush_denormal(c.b2 * r - c.a2 * yr);

        (yl, yr)
    }
}

/// Linkwitz-Riley 4th-order (24 dB/oct) stereo crossover pair.
///
/// The unweighted sum `LP4 + HP4` equals an exact 2nd-order allpass (`Q = 1/sqrt(2)`).
#[derive(Clone, Copy, Debug)]
pub struct StereoLr4Split {
    lp1: StereoBiquad,
    lp2: StereoBiquad,
    hp1: StereoBiquad,
    hp2: StereoBiquad,
}

impl StereoLr4Split {
    pub fn new(fs: f64, fc: f64) -> Self {
        let lp = BiquadCoeffs::butterworth_lp(fs, fc);
        let hp = BiquadCoeffs::butterworth_hp(fs, fc);
        Self {
            lp1: StereoBiquad::new(lp),
            lp2: StereoBiquad::new(lp),
            hp1: StereoBiquad::new(hp),
            hp2: StereoBiquad::new(hp),
        }
    }

    /// Update crossover cutoff frequency live without resetting filter delay state.
    pub fn set_freq(&mut self, fs: f64, fc: f64) {
        let lp = BiquadCoeffs::butterworth_lp(fs, fc);
        let hp = BiquadCoeffs::butterworth_hp(fs, fc);
        self.lp1.set_coeffs(lp);
        self.lp2.set_coeffs(lp);
        self.hp1.set_coeffs(hp);
        self.hp2.set_coeffs(hp);
    }

    pub fn reset(&mut self) {
        self.lp1.reset();
        self.lp2.reset();
        self.hp1.reset();
        self.hp2.reset();
    }

    #[inline(always)]
    pub fn split(&mut self, l: f64, r: f64) -> ((f64, f64), (f64, f64)) {
        let low = self.lp1.process(l, r);
        let low = self.lp2.process(low.0, low.1);
        let high = self.hp1.process(l, r);
        let high = self.hp2.process(high.0, high.1);
        (low, high)
    }
}

/// Linkwitz-Riley 4th-order low-pass filter only (used for harmonic-filtered bass clipper).
#[derive(Clone, Copy, Debug)]
pub struct StereoLr4Lowpass {
    lp1: StereoBiquad,
    lp2: StereoBiquad,
}

impl StereoLr4Lowpass {
    pub fn new(fs: f64, fc: f64) -> Self {
        let lp = BiquadCoeffs::butterworth_lp(fs, fc);
        Self {
            lp1: StereoBiquad::new(lp),
            lp2: StereoBiquad::new(lp),
        }
    }

    pub fn reset(&mut self) {
        self.lp1.reset();
        self.lp2.reset();
    }

    #[inline(always)]
    pub fn process(&mut self, l: f64, r: f64) -> (f64, f64) {
        let s1 = self.lp1.process(l, r);
        self.lp2.process(s1.0, s1.1)
    }
}

/// 4-stage cascaded 1st-order allpass phase rotator (broadcast waveform symmetrizer).
#[derive(Clone, Copy, Debug)]
pub struct PhaseRotator {
    stages: [StereoBiquad; 4],
}

impl PhaseRotator {
    pub fn new(fs: f64) -> Self {
        let freqs = [160.0, 320.0, 640.0, 1280.0];
        Self {
            stages: [
                StereoBiquad::new(BiquadCoeffs::allpass_1st(fs, freqs[0])),
                StereoBiquad::new(BiquadCoeffs::allpass_1st(fs, freqs[1])),
                StereoBiquad::new(BiquadCoeffs::allpass_1st(fs, freqs[2])),
                StereoBiquad::new(BiquadCoeffs::allpass_1st(fs, freqs[3])),
            ],
        }
    }

    pub fn reset(&mut self) {
        for s in &mut self.stages {
            s.reset();
        }
    }

    #[inline(always)]
    pub fn process(&mut self, mut l: f64, mut r: f64) -> (f64, f64) {
        for s in &mut self.stages {
            (l, r) = s.process(l, r);
        }
        (l, r)
    }
}

/// Phase-aligned 7-band Linkwitz-Riley 4th-order binary-tree crossover.
///
/// Splits stereo audio into 7 bands at `[60, 150, 400, 1200, 3500, 9000]` Hz.
/// All 7 bands share the exact same allpass phase response so their unity-gain sum
/// has flat 0.000 dB magnitude across the entire audio spectrum.
#[derive(Clone, Copy, Debug)]
pub struct Crossover7Band {
    // Root split at f3 (1200 Hz)
    split_f3: StereoLr4Split,

    // Cross-branch phase alignment
    low_ap_f4: StereoBiquad,
    low_ap_f5: StereoBiquad,
    high_ap_f1: StereoBiquad,
    high_ap_f0: StereoBiquad,
    high_ap_f2: StereoBiquad,

    // Low subtree: split at f1 (150 Hz) -> SubLow (<150) & LowMid (150..1200)
    split_f1: StereoLr4Split,
    sub_ap_f2: StereoBiquad,
    lowmid_ap_f0: StereoBiquad,
    split_f0: StereoLr4Split, // 60 Hz -> Band 0, Band 1
    split_f2: StereoLr4Split, // 400 Hz -> Band 2, Band 3

    // High subtree: split at f4 (3500 Hz) -> Band 4 & TopGroup (>3500)
    split_f4: StereoLr4Split,
    band4_ap_f5: StereoBiquad,
    split_f5: StereoLr4Split, // 9000 Hz -> Band 5, Band 6
}

impl Crossover7Band {
    pub fn new(fs: f64) -> Self {
        let [f0, f1, f2, f3, f4, f5] = CROSSOVER_FREQS_HZ;
        let ap = |f: f64| StereoBiquad::new(BiquadCoeffs::allpass_2nd(fs, f, FRAC_1_SQRT_2));

        Self {
            split_f3: StereoLr4Split::new(fs, f3),
            low_ap_f4: ap(f4),
            low_ap_f5: ap(f5),
            high_ap_f1: ap(f1),
            high_ap_f0: ap(f0),
            high_ap_f2: ap(f2),
            split_f1: StereoLr4Split::new(fs, f1),
            sub_ap_f2: ap(f2),
            lowmid_ap_f0: ap(f0),
            split_f0: StereoLr4Split::new(fs, f0),
            split_f2: StereoLr4Split::new(fs, f2),
            split_f4: StereoLr4Split::new(fs, f4),
            band4_ap_f5: ap(f5),
            split_f5: StereoLr4Split::new(fs, f5),
        }
    }

    pub fn reset(&mut self) {
        self.split_f3.reset();
        self.low_ap_f4.reset();
        self.low_ap_f5.reset();
        self.high_ap_f1.reset();
        self.high_ap_f0.reset();
        self.high_ap_f2.reset();
        self.split_f1.reset();
        self.sub_ap_f2.reset();
        self.lowmid_ap_f0.reset();
        self.split_f0.reset();
        self.split_f2.reset();
        self.split_f4.reset();
        self.band4_ap_f5.reset();
        self.split_f5.reset();
    }

    #[inline(always)]
    pub fn split(&mut self, l: f64, r: f64) -> [(f64, f64); NUM_BANDS] {
        let (low_g, high_g) = self.split_f3.split(l, r);

        // Align low branch with high-branch splits (f4, f5)
        let low_a = self.low_ap_f4.process(low_g.0, low_g.1);
        let low_a = self.low_ap_f5.process(low_a.0, low_a.1);

        // Align high branch with low-branch splits (f1, f0, f2)
        let high_a = self.high_ap_f1.process(high_g.0, high_g.1);
        let high_a = self.high_ap_f0.process(high_a.0, high_a.1);
        let high_a = self.high_ap_f2.process(high_a.0, high_a.1);

        // Split low branch -> bands 0..3
        let (sub_low, low_mid) = self.split_f1.split(low_a.0, low_a.1);
        let sub_low_a = self.sub_ap_f2.process(sub_low.0, sub_low.1);
        let (b0, b1) = self.split_f0.split(sub_low_a.0, sub_low_a.1);

        let low_mid_a = self.lowmid_ap_f0.process(low_mid.0, low_mid.1);
        let (b2, b3) = self.split_f2.split(low_mid_a.0, low_mid_a.1);

        // Split high branch -> bands 4..6
        let (b4_raw, top_g) = self.split_f4.split(high_a.0, high_a.1);
        let b4 = self.band4_ap_f5.process(b4_raw.0, b4_raw.1);
        let (b5, b6) = self.split_f5.split(top_g.0, top_g.1);

        [b0, b1, b2, b3, b4, b5, b6]
    }
}

/// Phase-aligned 3-band Linkwitz-Riley 4th-order crossover (Low / Mid / High).
///
/// `low + mid + high` equals `input * AP2(f_low) * AP2(f_high)` with 0.000 dB flat magnitude.
#[derive(Clone, Copy, Debug)]
pub struct Crossover3Band {
    split_low: StereoLr4Split,
    low_ap_high: StereoBiquad,
    split_high: StereoLr4Split,
}

impl Crossover3Band {
    pub fn new(fs: f64, f_low: f64, f_high: f64) -> Self {
        Self {
            split_low: StereoLr4Split::new(fs, f_low),
            low_ap_high: StereoBiquad::new(BiquadCoeffs::allpass_2nd(fs, f_high, FRAC_1_SQRT_2)),
            split_high: StereoLr4Split::new(fs, f_high),
        }
    }

    pub fn reset(&mut self) {
        self.split_low.reset();
        self.low_ap_high.reset();
        self.split_high.reset();
    }

    #[inline(always)]
    pub fn split(&mut self, l: f64, r: f64) -> [(f64, f64); 3] {
        let (low_raw, upper) = self.split_low.split(l, r);
        let low = self.low_ap_high.process(low_raw.0, low_raw.1);
        let (mid, high) = self.split_high.split(upper.0, upper.1);
        [low, mid, high]
    }
}

/// Phase-aligned 4-band Linkwitz-Riley 4th-order binary-tree crossover (Low / Low-Mid / High-Mid / High).
///
/// `b0 + b1 + b2 + b3` equals `input * AP2(f_mid) * AP2(f_low) * AP2(f_high)` with exact 0.000 dB flat sum.
#[derive(Clone, Copy, Debug)]
pub struct Crossover4Band {
    split_mid: StereoLr4Split,
    low_ap_high: StereoBiquad,
    high_ap_low: StereoBiquad,
    split_low: StereoLr4Split,
    split_high: StereoLr4Split,
}

impl Crossover4Band {
    pub fn new(fs: f64, f_low: f64, f_mid: f64, f_high: f64) -> Self {
        Self {
            split_mid: StereoLr4Split::new(fs, f_mid),
            low_ap_high: StereoBiquad::new(BiquadCoeffs::allpass_2nd(fs, f_high, FRAC_1_SQRT_2)),
            high_ap_low: StereoBiquad::new(BiquadCoeffs::allpass_2nd(fs, f_low, FRAC_1_SQRT_2)),
            split_low: StereoLr4Split::new(fs, f_low),
            split_high: StereoLr4Split::new(fs, f_high),
        }
    }

    pub fn reset(&mut self) {
        self.split_mid.reset();
        self.low_ap_high.reset();
        self.high_ap_low.reset();
        self.split_low.reset();
        self.split_high.reset();
    }

    #[inline(always)]
    pub fn split(&mut self, l: f64, r: f64) -> [(f64, f64); 4] {
        let (low_half, high_half) = self.split_mid.split(l, r);
        let low_aligned = self.low_ap_high.process(low_half.0, low_half.1);
        let high_aligned = self.high_ap_low.process(high_half.0, high_half.1);
        let (b0, b1) = self.split_low.split(low_aligned.0, low_aligned.1);
        let (b2, b3) = self.split_high.split(high_aligned.0, high_aligned.1);
        [b0, b1, b2, b3]
    }
}

/// Perceptually weighted sidechain contour (4th-order configurable HPF + gentle HF roll-off)
/// so wideband AGC, WB1, and WB2 track vocal/midrange loudness cleanly with zero 60 Hz ripple.
#[derive(Clone, Copy, Debug)]
pub struct SidechainWeightFilter {
    hpf1: StereoBiquad,
    hpf2: StereoBiquad,
    hf_tilt: StereoBiquad,
}

impl SidechainWeightFilter {
    pub fn new(fs: f64, hpf_hz: f64, hf_shelf_hz: f64, hf_shelf_db: f64) -> Self {
        let hp = BiquadCoeffs::butterworth_hp(fs, hpf_hz);
        Self {
            hpf1: StereoBiquad::new(hp),
            hpf2: StereoBiquad::new(hp),
            hf_tilt: StereoBiquad::new(BiquadCoeffs::high_shelf(fs, hf_shelf_hz, 0.7, hf_shelf_db)),
        }
    }

    pub fn set_hpf(&mut self, fs: f64, hpf_hz: f64) {
        let hp = BiquadCoeffs::butterworth_hp(fs, hpf_hz);
        self.hpf1.set_coeffs(hp);
        self.hpf2.set_coeffs(hp);
    }

    pub fn reset(&mut self) {
        self.hpf1.reset();
        self.hpf2.reset();
        self.hf_tilt.reset();
    }

    #[inline(always)]
    pub fn process(&mut self, l: f64, r: f64) -> (f64, f64) {
        let (l1, r1) = self.hpf1.process(l, r);
        let (l2, r2) = self.hpf2.process(l1, r1);
        self.hf_tilt.process(l2, r2)
    }
}
