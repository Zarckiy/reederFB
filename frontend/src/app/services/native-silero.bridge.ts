/**
 * Типизированный мост Capacitor к нативному Android-плагину SileroReaderPlugin.
 *
 * На Android воспроизведение книги и синтез Silero v5 (v5_cis_base_nostress.jit)
 * выполняются внутри нативного Foreground Service (mediaPlayback + MediaSession + WakeLock),
 * благодаря чему чтение книги не прерывается при выключенном экране и управляется
 * прямо с экрана блокировки или кнопок гарнитуры.
 */

import { Capacitor, registerPlugin } from '@capacitor/core';
import {
  OnnxVoiceItem,
  PersonalSurnameEntry,
  PunctuationPausesPayload,
  SurnamePreviewInfo,
  VoiceDspPayload,
} from '../models/reader.models';

export interface NativeStartPlaybackOptions {
  bookTitle: string;
  chapterTitle: string;
  paragraphs: string[];
  startIndex: number;
  speaker: string;
  rate: number;
  pauseMs: number;
  pauses: PunctuationPausesPayload;
  dictionary: Record<string, string>;
  dsp: VoiceDspPayload;
  /** Признак короткой пробной озвучки (проверка фамилии/голоса) — не сбрасывает позицию книги. */
  isSample?: boolean;
  /** Сбрасывать ли флаги паузы/отмены перед началом главы (true для первой главы серии). */
  resetFlags?: boolean;
}

export interface NativeExportChapterOptions {
  bookTitle: string;
  chapterTitle: string;
  chapterIndex: number;
  paragraphs: string[];
  speaker: string;
  pauseMs: number;
  pauses: PunctuationPausesPayload;
  dictionary: Record<string, string>;
  dsp: VoiceDspPayload;
  /** Признак короткой пробной озвучки (проверка фамилии/голоса) — не сбрасывает позицию книги. */
  isSample?: boolean;
  /** Сбрасывать ли флаги паузы/отмены перед началом главы (true для первой главы серии). */
  resetFlags?: boolean;
}

/** Описание одной главы для сборки единого M4B-файла на Android. */
export interface NativeExportM4bChapter {
  title: string;
  paragraphs: string[];
}

/** Параметры нативного экспорта книги или главы в M4B (AAC + оглавление глав + обложка) на Android. */
export interface NativeExportM4bOptions {
  bookTitle: string;
  author: string;
  coverDataUrl?: string | null;
  chapters: NativeExportM4bChapter[];
  speaker: string;
  pauseMs: number;
  pauses: PunctuationPausesPayload;
  dictionary: Record<string, string>;
  dsp: VoiceDspPayload;
  bitrateKbps?: number;
}

export interface NativeSileroReaderPlugin {
  /** Запускает фоновую озвучку книги через Android Foreground Service (работает при выключенном экране). */
  startPlayback(options: NativeStartPlaybackOptions): Promise<{ ok: boolean }>;
  /** Ставит фоновое воспроизведение на паузу. */
  pausePlayback(): Promise<{ ok: boolean }>;
  /** Возобновляет фоновое воспроизведение с текущего абзаца. */
  resumePlayback(): Promise<{ ok: boolean }>;
  /** Полностью останавливает сервис воспроизведения и освобождает WakeLock. */
  stopPlayback(): Promise<{ ok: boolean }>;
  /** Переходит к указанному индексу абзаца в активном списке воспроизведения. */
  seekParagraph(options: { index: number }): Promise<{ ok: boolean }>;
  /** Обновляет параметры голоса, скорости, пауз и DSP-эквалайзера на лету для следующих абзацев. */
  updateVoiceConfig(options: {
    speaker: string;
    rate: number;
    pauseMs: number;
    pauses: PunctuationPausesPayload;
    dsp: VoiceDspPayload;
  }): Promise<{ ok: boolean }>;
  /** Устанавливает нативный таймер сна (по минутам или до конца главы), работающий при выключенном экране. */
  setSleepTimer(options: { minutes: number; stopAfterParagraph: number }): Promise<{ ok: boolean }>;
  /** Экспортирует главу в WAV-файл в папку Music/reederFB на устройстве Android. */
  exportChapterWav(options: NativeExportChapterOptions): Promise<{ ok: boolean; cancelled?: boolean; path: string; duration: number }>;
  /** Экспортирует книгу или главу в единый M4B-файл (AAC + главы + обложка) через MediaCodec/MediaMuxer. */
  exportBookM4b(
    options: NativeExportM4bOptions,
  ): Promise<{ ok: boolean; cancelled?: boolean; path: string; duration: number; chapterCount: number }>;
  /** Ставит нативный экспорт (WAV / M4B) на паузу. */
  pauseExport(): Promise<{ ok: boolean }>;
  /** Возобновляет приостановленный нативный экспорт. */
  resumeExport(): Promise<{ ok: boolean }>;
  /** Отменяет текущий нативный экспорт. */
  cancelExport(): Promise<{ ok: boolean }>;
  /** Загружает персональный словарь фамилий пользователя из filesDir/models/user_surnames.tsv. */
  getUserSurnames(): Promise<{ entries: PersonalSurnameEntry[]; count: number }>;
  /** Сохраняет персональный словарь фамилий в filesDir/models/user_surnames.tsv и мгновенно применяет его в TTS. */
  saveUserSurnames(options: { entries: PersonalSurnameEntry[] }): Promise<{
    ok: boolean;
    entries: PersonalSurnameEntry[];
    count: number;
  }>;
  /** Возвращает актуальные ударения Silero (с учётом персонального и базового слоёв) для списка слов сканера. */
  previewBookNames(options: {
    words: string[];
    dictionary?: Record<string, string>;
  }): Promise<{ items: Record<string, SurnamePreviewInfo> }>;
  /** Возвращает каталог лицензионно проверенных CC0 и пользовательских ONNX-голосов. */
  listOnnxVoices(): Promise<{ items: OnnxVoiceItem[] }>;
  /** Скачивает CC0 ONNX-голос из официального каталога в память приложения. */
  installOnnxVoice(options: { voiceId: string }): Promise<{ ok: boolean; items: OnnxVoiceItem[] }>;
  /** Импортирует локальную пару .onnx + .onnx.json с устройства. */
  importOnnxVoice(options: {
    onnxBase64: string;
    configJson: string;
    name: string;
    gender: 'male' | 'female';
  }): Promise<{ ok: boolean; items: OnnxVoiceItem[] }>;
  /** Удаляет установленный ONNX-голос с устройства. */
  deleteOnnxVoice(options: { voiceId: string }): Promise<{ ok: boolean; items: OnnxVoiceItem[] }>;
  /** Подписка на события прогресса (смена читаемого абзаца, состояние Play/Pause, остаток таймера сна). */
  addListener(
    eventName: 'playbackState',
    listenerFunc: (state: {
      playing: boolean;
      currentIndex: number;
      sleepRemainingSec?: number;
      error?: string;
      isSample?: boolean;
    }) => void,
  ): Promise<{ remove: () => Promise<void> }>;
  /** Подписка на прогресс нативного экспорта M4B на Android. */
  addListener(
    eventName: 'exportProgress',
    listenerFunc: (state: { done: number; total: number; currentChapter: string }) => void,
  ): Promise<{ remove: () => Promise<void> }>;
}

/**
 * Определяет, запущено ли приложение внутри нативной Android-оболочки Capacitor.
 */
export function isAndroidNative(): boolean {
  return Capacitor.isNativePlatform() && Capacitor.getPlatform() === 'android';
}

export const SileroReaderNative = registerPlugin<NativeSileroReaderPlugin>('SileroReader');
