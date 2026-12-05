/**
 * Tactile retro Web Audio synthesizer (muted by default).
 * Produces subtle UI ticks, wax-seal thuds, and alert tones without audio files.
 */

const STORAGE_KEY = 'mgmoe_sfx_enabled';
let audioCtx = null;

export function isSoundEnabled() {
  try {
    return localStorage.getItem(STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

export function setSoundEnabled(enabled) {
  try {
    localStorage.setItem(STORAGE_KEY, enabled ? '1' : '0');
  } catch {
    // ignore storage restrictions
  }
  if (enabled) playClick();
}

function getCtx() {
  if (!isSoundEnabled() || typeof window === 'undefined') return null;
  const Ctor = window.AudioContext || window.webkitAudioContext;
  if (!Ctor) return null;
  if (!audioCtx) audioCtx = new Ctor();
  if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
  return audioCtx;
}

function tone(freq, durationMs, type = 'triangle', gainPeak = 0.045, slideTo = null) {
  const ctx = getCtx();
  if (!ctx) return;
  const now = ctx.currentTime;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freq, now);
  if (slideTo) {
    osc.frequency.exponentialRampToValueAtTime(slideTo, now + durationMs / 1000);
  }
  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.exponentialRampToValueAtTime(gainPeak, now + 0.008);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + durationMs / 1000);
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start(now);
  osc.stop(now + durationMs / 1000 + 0.01);
}

/** Crisp retro key/button tick. */
export function playClick() {
  tone(920, 38, 'square', 0.025, 640);
}

/** Tactile wax-seal stamp thud. */
export function playSeal() {
  tone(220, 140, 'triangle', 0.07, 95);
}

/** Gentle hollow alert tone. */
export function playAlert() {
  tone(310, 180, 'sawtooth', 0.035, 190);
}
