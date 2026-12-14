# cixel_broadcast_dsp

A real-time, **11-stage 7-band broadcast music processor** overlay for **Music Assistant (`2.10.16`)**, built on a zero-dependency compiled Rust DSP core (`~6.2%` single-core CPU at 48 kHz stereo) with native Music Assistant UI controls, live parameter morphing, and an on-disk JSON preset library.

---

## Architecture & 11-Stage Signal Chain

The processor runs **post-crossfade** on the continuous stream (once per source/queue feed, fanning out phase-locked to synced devices) so crossfade detectors analyze untouched track tails while outgoing fade-outs and incoming tracks are glued seamlessly together without clicks or volume jumps.

1. **Input Trim + 25 Hz Subsonic Filter** — 2nd-order Butterworth high-pass filter strips DC offset and infrasonic rumble.
2. **4-Stage Allpass Phase Rotator** — makes asymmetrical vocal and horn waveforms symmetrical for 1–3 dB of cleaner loudness headroom without altering tone (toggleable).
3. **Independent Mono Bass (`40–300 Hz`)** — phase-aligned 4th-order Linkwitz-Riley crossover collapses low frequencies strictly to mono for tight, even whole-home bass, completely independent of stereo width.
4. **Pre-Leveler 3-Band Dynamic Transient Restorer** — dynamic upward expander (`160 Hz / 2.5 kHz` phase-aligned split) that restores drum snap and liveliness to heavily compressed modern masters while leaving dynamic recordings and silence untouched.
5. **Two-Band Dual-Threshold Gated Wideband Automatic Gain Control** — slow volume leveling across Bass (`< 180 Hz`) and Mid/High (`> 180 Hz`) with adjustable bass coupling, 4th-order detector bass roll-off + gentle treble roll-off, slow-gate zone (protects acoustic intros & crossfade fade-outs), hard silence freeze, hold timer, `±dB` max range cap, and smooth `0 dB` live bypass.
6. **4-Zone Musical Tone Shaper + Bass Impact, Punch & Harmonic Warmth** — `Deep Bass`, `Mid Bass / Punch`, `Presence`, and `Highs / Air` contours plus transient-driven **Bass Impact** (`40–100 Hz` deep kick thump), **Bass Punch** (`75–185 Hz` crisp upper-bass snap), and subtle band-limited `95–260 Hz` warm bass overtones so low end stays tangible on smaller speakers.
7. **Pre-Multiband Wideband Progressive Glue** — smooths incoming mix dynamics with a perceptually weighted detector (`220 Hz` bass roll-off) and program-dependent release ahead of the 7-band split.
8. **Phase-Aligned 7-Band Linkwitz-Riley (`24 dB/oct`, 64-bit internal precision) Multiband Engine** (`60 / 150 / 400 / 1200 / 3500 / 9000 Hz`, `< ±0.01 dB` flat sum):
   - Decoupled per-band downward noise gate at true noise-floor thresholds (`-72` to `-80 dB` below full scale by default so quiet intros & fade tails keep full top air)
   - Per-band RMS compressor with **progressive nonlinear release**, **kick compressor attack delay**, and **bass-isolated inter-band gain coupling**
   - **Multiband adaptive target-width stereo imaging (Bands 3–7)** with per-zone width trims and bounded max widening & max narrowing
   - Per-band fast peak limiters + **dedicated high-frequency de-esser / brilliance limiter** (Bands 6–7 with 2-pole `2.2 ms` RMS-equivalent detector preventing high-frequency intermodulation without dulling top-octave air)
9. **Post-Multiband Wideband Glue / Density Compressor** — perceptually weighted progressive-release glue (ignoring sub-bass below `220 Hz` in its detector) binding all 7 bands into one cohesive mix before peak control.
10. **4-Band Priority-Protected Distortion-Controlled Final Peak Stage** — phase-aligned 4-band Linkwitz-Riley split (`200 Hz / 900 Hz / 2.8 kHz`) with pre-armed High/Vocal priority headroom protection (prevents heavy bass bursts from dipping highs, `< 0.7 dB` full-chain swing even on `-4 dBFS` 250 ms `60 Hz` bursts), **drive-invariant broadband headroom scaling** (strictly monotonic loudness from `0` to `+6 dB` Final drive), **sustained-RMS intra-band intermodulation governors** (keeping even same-band two-tone tests `< -65 dB` at `+6 dB` drive and `100%` clipper balance), a **ceiling-tied harmonic-filtered bass clipper** (`340 Hz` low-pass + matched allpass), **phase-aligned 2×/4× half-band split-band clippers** with distortion-canceling error filters (exact 55-sample integer alignment, `< 0.15 dB` rolloff through 19–20 kHz), **independent 4-band smooth lookahead peak limiters**, and a **broadband-only 4× safety clipper** — keeping both cross-band (`60 Hz + 7 kHz` `< -100 dB`) and intra-band (`300 + 800 Hz`, `1 + 2.4 kHz` `< -65 dB`) intermodulation distortion ultra-clean.
11. **Post-Clipper Treble Trim + 5 ms Smooth Lookahead 4× True-Peak Limiter** — gentle `6.5 kHz` brilliance shelf followed by a cascaded double-boxcar $C^1$ smooth true-peak safety limiter enforcing a strict `-1.0 dBTP` ceiling with zero splatter and zero inter-sample overs.

---

## Controls & Presets in Music Assistant

- **Global Tuning & Preset Library:** `Settings → System → Stream Server → Broadcast Processor`
  - **Signal-Flow Grouped UI:** Controls are organized into clean labeled sections (*Master & Input*, *Wideband Automatic Gain Control*, *Tone & Bass Sculpting*, *7-Band Multiband Dynamics*, *Stereo Imaging & Mono Bass*, *Final Drive & Output Ceiling*, plus *7-Band Spectral Output Trims* and *Preset Library & JSON Import / Export* in Advanced). Everyday primary controls stay concise and safe; toggling **Show advanced settings** expands deeper controls directly inside each section, and sub-toggles (`Enable automatic gain control`, `Mono bass`, `Enable stereo width`) automatically gate their child controls.
- **Per-Player Override:** `Settings → Players → <Player> → Audio → Broadcast processor` (`Use global settings`, `Off (Bypass)`, or pin any saved preset).

### Built-in Presets
| Preset | Character |
|---|---|
| **Studio Punch (Focused)** *(Default)* | Always-present punchy deep & mid bass, mono bass `< 140 Hz`, focused multiband stereo, `±12 dB` automatic gain range (up to `24 dB`), smooth bright highs |
| **Modern Radio (Dense)** | Crisp, dense, forward-presence modern radio sound (`-1.0 dBTP`) |
| **Classic FM (Balanced)** | Warm hit-radio polish with extra dynamic breathing room |
| **Punchy CHR / High Energy** | Maximum density, fast progressive release, tight kick & bass punch |
| **Warm Lounge / Smooth** | Slow velvety AGC, deep analog warmth, soft limiting only |
| **Transparent Leveler** | Minimal coloration; gated wideband leveling + pure S-curve true-peak limiter |
| **Late Night (Low Volume)** | High range + gentle loudness contour for clear quiet-hour listening |

---

## Docker Usage (Composable Layer)

```bash
# Stack on top of cixel_level_crossfade (default):
docker build -f docker/Dockerfile -t cixel-broadcast-dsp:2.10.16 .

# Or stack directly on vanilla Music Assistant:
docker build -f docker/Dockerfile \
  --build-arg BASE_IMAGE=ghcr.io/music-assistant/server:2.10.16 \
  -t cixel-broadcast-dsp:2.10.16 .
```

---

## Offline Auditioning & Metering CLI

```bash
python tools/audition.py track.wav --preset studio_punch -o out_studio_punch.wav
python tools/audition.py track.wav --all-presets
python tools/audition.py track.wav --preset studio_punch --compare-ref reference.wav
```

---

## Development & Tests

```bash
cd rust && cargo test --release -- --nocapture && cd ..
pytest -v
```
