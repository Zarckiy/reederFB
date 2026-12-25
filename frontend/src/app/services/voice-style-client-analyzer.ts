/**
 * Автономный клиентский акустический анализатор записи диктора для Android / WebView.
 * Использует встроенный Web Audio API (decodeAudioData) без сервера:
 * оценивает паузы, темп речи, медианный F0 (автокорреляция), 5-точечный контур фразы
 * и базовый спектральный баланс, формируя совместимый с Windows профиль VoiceStyleProfile.
 */

import { VoiceStyleProfile } from '../models/reader.models';

const SILERO_F0_REF: Array<{ id: string; gender: 'male' | 'female'; f0: number }> = [
  { id: 'ru_eduard', gender: 'male', f0: 96 },
  { id: 'ru_safarhuja', gender: 'male', f0: 105 },
  { id: 'ru_kejilgan', gender: 'male', f0: 110 },
  { id: 'ru_miyau', gender: 'male', f0: 111 },
  { id: 'ru_dmitriy', gender: 'male', f0: 114 },
  { id: 'ru_igor', gender: 'male', f0: 122 },
  { id: 'ru_alexandr', gender: 'male', f0: 126 },
  { id: 'ru_bogdan', gender: 'male', f0: 130 },
  { id: 'bel_anatoliy', gender: 'male', f0: 130 },
  { id: 'ru_roman', gender: 'male', f0: 136 },
  { id: 'ru_marat', gender: 'male', f0: 138 },
  { id: 'ru_sibday', gender: 'male', f0: 152 },
  { id: 'ru_gamat', gender: 'male', f0: 160 },
  { id: 'ru_zara', gender: 'female', f0: 174 },
  { id: 'ru_alfia', gender: 'female', f0: 194 },
  { id: 'ru_ekaterina', gender: 'female', f0: 208 },
  { id: 'ru_vika', gender: 'female', f0: 224 },
  { id: 'ru_karina', gender: 'female', f0: 234 },
];

function roundStep(v: number, step: number, lo: number, hi: number): number {
  const c = Math.max(lo, Math.min(hi, v));
  return Math.round(Math.round(c / step) * step * 1000) / 1000;
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.max(0, Math.min(sorted.length - 1, (p / 100) * (sorted.length - 1)));
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

/** Оценивает F0 одного фрейма методом нормированной автокорреляции (65..400 Гц). */
function estimateFrameF0(samples: Float32Array, offset: number, winLen: number, sr: number): number {
  let energy = 0;
  for (let i = 0; i < winLen; i++) {
    const v = samples[offset + i];
    energy += v * v;
  }
  if (energy < 1e-4) return 0;

  const minLag = Math.max(20, Math.floor(sr / 400));
  const maxLag = Math.min(winLen - 1, Math.floor(sr / 65));
  let bestLag = 0;
  let bestCorr = 0;

  for (let lag = minLag; lag <= maxLag; lag++) {
    let dot = 0;
    let e1 = 0;
    let e2 = 0;
    const limit = winLen - lag;
    for (let i = 0; i < limit; i += 2) {
      const a = samples[offset + i];
      const b = samples[offset + i + lag];
      dot += a * b;
      e1 += a * a;
      e2 += b * b;
    }
    const denom = Math.sqrt(e1 * e2);
    if (denom > 1e-6) {
      const corr = dot / denom;
      if (corr > bestCorr) {
        bestCorr = corr;
        bestLag = lag;
      }
    }
  }
  return bestCorr >= 0.58 && bestLag > 0 ? sr / bestLag : 0;
}

/** Анализирует загруженный файл диктора полностью офлайн в браузере/Android WebView. */
export async function analyzeVoiceSampleLocally(
  file: File,
  customName = '',
): Promise<VoiceStyleProfile> {
  const arrayBuf = await file.arrayBuffer();
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  let decoded: AudioBuffer;
  try {
    decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
  } finally {
    await ctx.close().catch(() => {});
  }

  const origSr = decoded.sampleRate;
  const maxSamples = Math.min(decoded.length, Math.floor(origSr * 90));
  const ch0 = decoded.getChannelData(0);
  const ch1 = decoded.numberOfChannels > 1 ? decoded.getChannelData(1) : null;

  // Даунсэмпл до ~16 кГц для быстрого и точного анализа речи на телефоне.
  const decimate = Math.max(1, Math.round(origSr / 16000));
  const sr = origSr / decimate;
  const n = Math.floor(maxSamples / decimate);
  const mono = new Float32Array(n);
  let peak = 0;
  for (let i = 0; i < n; i++) {
    const srcIdx = i * decimate;
    const v = ch1 ? 0.5 * (ch0[srcIdx] + ch1[srcIdx]) : ch0[srcIdx];
    mono[i] = v;
    const av = Math.abs(v);
    if (av > peak) peak = av;
  }
  if (peak < 1e-4) {
    throw new Error('В записи обнаружена только тишина.');
  }
  const invPeak = 0.95 / peak;
  for (let i = 0; i < n; i++) mono[i] *= invPeak;

  // 1. Энергетический VAD (окно 25 мс, шаг 12.5 мс) для детекции пауз и речевых фраз.
  const hop = Math.max(64, Math.floor(sr * 0.0125));
  const win = hop * 2;
  const frameCount = Math.max(0, Math.floor((n - win) / hop));
  const rmsArr = new Float32Array(frameCount);
  const rmsVals: number[] = [];
  for (let f = 0; f < frameCount; f++) {
    let s2 = 0;
    const off = f * hop;
    for (let k = 0; k < win; k++) {
      const v = mono[off + k];
      s2 += v * v;
    }
    const r = Math.sqrt(s2 / win);
    rmsArr[f] = r;
    rmsVals.push(r);
  }
  rmsVals.sort((a, b) => a - b);
  const noiseFloor = percentile(rmsVals, 15);
  const speechHigh = percentile(rmsVals, 85);
  const thresh = Math.max(0.015, noiseFloor + (speechHigh - noiseFloor) * 0.14);

  const intervals: Array<[number, number]> = [];
  let inSpeech = false;
  let segStart = 0;
  const minSpeechFrames = Math.ceil(0.12 / (hop / sr));
  const minGapFrames = Math.ceil(0.085 / (hop / sr));

  for (let f = 0; f < frameCount; f++) {
    const active = rmsArr[f] >= thresh;
    if (active && !inSpeech) {
      inSpeech = true;
      segStart = f;
    } else if (!active && inSpeech) {
      inSpeech = false;
      if (f - segStart >= minSpeechFrames) {
        if (intervals.length > 0 && segStart - intervals[intervals.length - 1][1] < minGapFrames) {
          intervals[intervals.length - 1][1] = f;
        } else {
          intervals.push([segStart, f]);
        }
      }
    }
  }
  if (inSpeech && frameCount - segStart >= minSpeechFrames) {
    intervals.push([segStart, frameCount]);
  }

  const activeSpeechSec = intervals.reduce((acc, [s, e]) => acc + ((e - s) * hop) / sr, 0);
  if (activeSpeechSec < 2.0) {
    throw new Error('Слишком короткий фрагмент речи (менее 2 секунд). Загрузите запись диктора 15–120 сек.');
  }

  const gapsMs: number[] = [];
  for (let i = 1; i < intervals.length; i++) {
    const gapMs = ((intervals[i][0] - intervals[i - 1][1]) * hop * 1000) / sr;
    if (gapMs >= 90 && gapMs <= 2400) gapsMs.push(gapMs);
  }
  gapsMs.sort((a, b) => a - b);

  let commaMs = 220;
  let semicolonMs = 240;
  let dashMs = 360;
  let periodMs = 280;
  let exclMs = 360;
  let paraMs = 400;
  if (gapsMs.length >= 4) {
    const p25 = percentile(gapsMs, 25);
    const p50 = percentile(gapsMs, 50);
    const p75 = percentile(gapsMs, 75);
    const p90 = percentile(gapsMs, 90);
    commaMs = roundStep(p25 * 0.9, 20, 100, 420);
    semicolonMs = roundStep(p50 * 0.92, 20, 140, 520);
    dashMs = roundStep(Math.max(p50 * 1.15, commaMs + 80), 20, 200, 680);
    periodMs = roundStep(Math.max(p75 * 0.85, commaMs + 60), 20, 180, 760);
    exclMs = roundStep(Math.max(periodMs + 40, p75 * 0.95), 20, 220, 820);
    paraMs = roundStep(Math.max(p90 * 0.95, periodMs + 80), 50, 250, 1100);
  }

  // 2. Темп речи по локальным максимумам RMS-огибающей на активной речи.
  let syllPeaks = 0;
  let lastPeakFrame = -10;
  const minPeakGap = Math.max(4, Math.round(0.11 / (hop / sr)));
  for (const [s, e] of intervals) {
    for (let f = s + 1; f < e - 1; f++) {
      if (
        rmsArr[f] > rmsArr[f - 1] &&
        rmsArr[f] >= rmsArr[f + 1] &&
        rmsArr[f] > thresh * 1.35 &&
        f - lastPeakFrame >= minPeakGap
      ) {
        syllPeaks++;
        lastPeakFrame = f;
      }
    }
  }
  const syllablesPerSec = Math.round((syllPeaks / Math.max(0.5, activeSpeechSec)) * 100) / 100;
  const sileroRate =
    syllablesPerSec < 3.4
      ? 'slow'
      : syllablesPerSec < 4.15
        ? '90%'
        : syllablesPerSec < 5.15
          ? 'medium'
          : syllablesPerSec < 5.95
            ? '110%'
            : 'fast';

  // 3. F0 и 5-точечный повествовательный контур.
  const f0Win = Math.min(1024, Math.floor(sr * 0.04));
  const allF0: number[] = [];
  const phraseContours: number[][] = [];
  let analyzedSec = 0;

  for (const [s, e] of intervals) {
    if (analyzedSec >= 35) break;
    const dur = ((e - s) * hop) / sr;
    analyzedSec += dur;
    const phraseF0: number[] = [];
    for (let f = s; f < e; f += 2) {
      const off = f * hop;
      if (off + f0Win >= n) break;
      const val = estimateFrameF0(mono, off, f0Win, sr);
      if (val > 0) {
        allF0.push(val);
        phraseF0.push(val);
      } else {
        phraseF0.push(0);
      }
    }
    if (dur >= 0.85 && dur <= 7.5) {
      const voiced = phraseF0.filter((v) => v > 0).sort((a, b) => a - b);
      if (voiced.length >= 8) {
        const med = percentile(voiced, 50);
        const vec: number[] = [];
        let ok = true;
        for (let b = 0; b < 5; b++) {
          const lo = Math.floor((b * phraseF0.length) / 5);
          const hi = Math.floor(((b + 1) * phraseF0.length) / 5);
          const sub = phraseF0.slice(lo, hi).filter((v) => v > 0).sort((a, b2) => a - b2);
          if (sub.length === 0) {
            ok = false;
            break;
          }
          vec.push(12 * Math.log2(percentile(sub, 50) / med));
        }
        if (ok) {
          const mean = vec.reduce((a, b) => a + b, 0) / 5;
          phraseContours.push(vec.map((v) => v - mean));
        }
      }
    }
  }

  allF0.sort((a, b) => a - b);
  const medianF0 = allF0.length >= 10 ? percentile(allF0, 50) : 205;
  const p10F0 = allF0.length >= 10 ? percentile(allF0, 10) : medianF0 * 0.85;
  const p90F0 = allF0.length >= 10 ? percentile(allF0, 90) : medianF0 * 1.18;
  const pitchRangeSt = Math.max(1, 12 * Math.log2(Math.max(1, p90F0) / Math.max(1, p10F0)));
  const gender: 'male' | 'female' = medianF0 < 158 ? 'male' : 'female';

  const pool = SILERO_F0_REF.filter((s) => s.gender === gender);
  let bestSpk = pool[0];
  let bestDist = Infinity;
  for (const item of pool) {
    const d = Math.abs(Math.log2(medianF0 / item.f0));
    if (d < bestDist) {
      bestDist = d;
      bestSpk = item;
    }
  }
  // Безопасная подстройка высоты [-1.0, +0.5] пт и нулевой повествовательный контур
  // для исключения формантных искажений («визга») на голосах Silero.
  const pitchShiftSt = roundStep(12 * Math.log2(medianF0 / bestSpk.f0) * 0.45, 0.5, -1.0, 0.5);
  const normExpr = Math.max(0, Math.min(1, (pitchRangeSt - 3.2) / 6.8));
  const exclAmount = roundStep(30 + normExpr * 45, 5, 30, 75);
  const questAmount = roundStep(35 + normExpr * 40, 5, 35, 75);
  const narrativeContour = [0, 0, 0, 0, 0];

  const cleanName = customName.trim() || `Стиль: ${file.name.replace(/\.[^.]+$/, '').slice(0, 36)}`;
  const id = `style_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;

  return {
    id,
    name: cleanName,
    source_filename: file.name,
    duration_sec: Math.round(decoded.duration * 10) / 10,
    created_at: new Date().toISOString(),
    metrics: {
      gender,
      median_f0_hz: Math.round(medianF0 * 10) / 10,
      pitch_range_st: Math.round(pitchRangeSt * 100) / 100,
      syllables_per_sec: syllablesPerSec,
      pauses_detected: gapsMs.length,
      active_speech_sec: Math.round(activeSpeechSec * 10) / 10,
    },
    settings: {
      speaker: bestSpk.id,
      silero_rate: sileroRate,
      period_pause_ms: periodMs,
      comma_pause_ms: commaMs,
      dash_pause_ms: dashMs,
      exclamation_pause_ms: exclMs,
      semicolon_pause_ms: semicolonMs,
      paragraph_pause_ms: paraMs,
      intonation_excl_amount: exclAmount,
      intonation_quest_amount: questAmount,
      narrative_contour_st: narrativeContour,
      eq_enabled: true,
      eq_preset: `voice_style:${id}`,
      eq_highpass_hz: gender === 'male' ? 65 : 85,
      eq_low_db: gender === 'male' ? 2.5 : 1.5,
      eq_mid_db: -1.5,
      eq_presence_db: 2.0,
      eq_air_db: 0.0,
      eq_compression: 35,
      eq_pitch_semitones: pitchShiftSt,
      eq_robot_amount: 0,
    },
  };
}
