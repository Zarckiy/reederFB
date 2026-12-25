/**
 * Единый фасад доступа к данным и синтезу речи для Windows (FastAPI) и Android (Capacitor Native).
 *
 * Изолированные компоненты Angular 22 работают только с этим сервисом, не зная деталей
 * платформы: на Windows вызывается локальный FastAPI-сервер на RTX 4070/CPU, а на Android —
 * локальный IndexedDB + нативный Java Foreground Service с Silero v5 JIT.
 */

import { Injectable, inject } from '@angular/core';
import {
  AsrVerifyMode,
  AudioDramaScript,
  DEFAULT_EQ_PRESETS,
  DEFAULT_LLM_DIRECTOR_CONFIG,
  DEFAULT_READER_SETTINGS,
  DEFAULT_SILERO_SPEAKERS,
  EqPresetOption,
  ExportAudioFormat,
  ExportJobStatus,
  ExportQualityProfile,
  LibraryBookMeta,
  LlmAnnotateJobStatus,
  LlmDirectorConfig,
  OnnxVoiceItem,
  ParagraphBlockType,
  ParsedBookData,
  PersonalSurnameEntry,
  PunctuationPausesPayload,
  ReaderSettings,
  SpeakDramaSegmentPayload,
  SpeakerOption,
  StudioEngineStatus,
  StudioVoiceItem,
  SurnamePreviewInfo,
  VoiceDspPayload,
  VoiceStyleProfile,
} from '../models/reader.models';
import { parseBookFileLocally } from './fb2-client-parser';
import { LocalBookStoreService } from './local-book-store.service';
import { SileroReaderNative, isAndroidNative } from './native-silero.bridge';
import { analyzeVoiceSampleLocally } from './voice-style-client-analyzer';

const LS_SETTINGS_KEY = 'reederfb_settings_v1';
const LS_DICT_KEY = 'reederfb_dictionary_v1';
const LS_USER_SURNAMES_KEY = 'reederfb_user_surnames_v1';
const LS_VOICE_STYLES_KEY = 'reederfb_voice_styles_v1';

export interface BootstrapPayload {
  platform: 'android' | 'windows';
  deviceLabel: string;
  speakers: SpeakerOption[];
  onnxVoices: OnnxVoiceItem[];
  studioVoices: StudioVoiceItem[];
  studioStatus: StudioEngineStatus | null;
  eqPresets: EqPresetOption[];
  settings: ReaderSettings;
  dictionary: Record<string, string>;
  personalSurnames: PersonalSurnameEntry[];
  voiceStyles: VoiceStyleProfile[];
  library: LibraryBookMeta[];
}

@Injectable({ providedIn: 'root' })
export class ReaderApiService {
  private readonly localStore = inject(LocalBookStoreService);

  /** Признак нативного Android-режима (работа с выключенным экраном через Foreground Service). */
  readonly isAndroid = isAndroidNative();

  /** Базовый URL Windows-бэкенда (при dev-сервере Angular 4200 — 127.0.0.1:8790, в проде — относительный). */
  private get apiBase(): string {
    if (typeof window !== 'undefined' && window.location.port === '4200') {
      return 'http://127.0.0.1:8790';
    }
    return '';
  }

  /**
   * Загружает стартовое состояние приложения (настройки, голоса, пресеты EQ, библиотеку книг).
   */
  async bootstrap(): Promise<BootstrapPayload> {
    if (this.isAndroid) {
      const savedSettings = this.loadLocalSettings();
      const savedDict = await this.loadLocalDictionary();
      const personalSurnames = await this.loadPersonalSurnames();
      const voiceStyles = this.loadLocalVoiceStyles();
      const onnxVoices = await this.listOnnxVoicesAndroid();
      const library = await this.localStore.listLibrary();
      return {
        platform: 'android',
        deviceLabel: 'Android • Silero v5 + ONNX (MIT, офлайн)',
        speakers: this.mergeSpeakersWithOnnx(DEFAULT_SILERO_SPEAKERS, onnxVoices),
        onnxVoices,
        studioVoices: [],
        studioStatus: null,
        eqPresets: DEFAULT_EQ_PRESETS,
        settings: savedSettings,
        dictionary: savedDict,
        personalSurnames,
        voiceStyles,
        library,
      };
    }

    const res = await fetch(`${this.apiBase}/api/bootstrap`);
    if (!res.ok) {
      throw new Error('Локальный сервер Windows (порт 8790) не отвечает.');
    }
    const data = await res.json();
    const onnxVoices: OnnxVoiceItem[] = Array.isArray(data.onnx_voices) ? data.onnx_voices : [];
    return {
      platform: 'windows',
      deviceLabel: `${data.engine?.device || 'Windows'} • Silero v5 + ONNX (MIT)`,
      speakers: data.speakers || this.mergeSpeakersWithOnnx(DEFAULT_SILERO_SPEAKERS, onnxVoices),
      onnxVoices,
      studioVoices: Array.isArray(data.studio_voices) ? data.studio_voices : [],
      studioStatus: data.studio_status || null,
      eqPresets: data.eq_presets || DEFAULT_EQ_PRESETS,
      settings: { ...DEFAULT_READER_SETTINGS, ...(data.settings || {}) },
      dictionary: data.dictionary || {},
      personalSurnames: Array.isArray(data.personal_surnames) ? data.personal_surnames : [],
      voiceStyles: Array.isArray(data.voice_styles) ? data.voice_styles : [],
      library: data.library || [],
    };
  }

  /**
   * Загружает и разбирает файл книги (.fb2, .fb2.zip, .txt).
   */
  async uploadBook(file: File): Promise<{ book: LibraryBookMeta; library: LibraryBookMeta[] }> {
    if (this.isAndroid) {
      const parsed = await parseBookFileLocally(file);
      await this.localStore.saveBook(parsed);
      const library = await this.localStore.listLibrary();
      const book = library.find((b) => b.id === parsed.id) || library[0];
      return { book, library };
    }

    const form = new FormData();
    form.append('file', file);
    const res = await fetch(`${this.apiBase}/api/books/upload`, { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Ошибка загрузки книги.');
    return { book: data.book, library: data.library };
  }

  /**
   * Возвращает полную структуру книги (главы, абзацы, закладки, позицию).
   */
  async getBook(bookId: string): Promise<ParsedBookData> {
    if (this.isAndroid) {
      const found = await this.localStore.getBook(bookId);
      if (!found) throw new Error('Книга не найдена в локальном хранилище.');
      return found;
    }

    const res = await fetch(`${this.apiBase}/api/books/${encodeURIComponent(bookId)}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Не удалось открыть книгу.');
    return data as ParsedBookData;
  }

  /**
   * Сохраняет текущую позицию чтения, закладки и индивидуальный голос книги.
   */
  async saveProgress(
    bookId: string,
    currentParagraph: number,
    bookmarks?: number[],
    voiceSpeaker?: string,
    voiceRate?: string,
  ): Promise<void> {
    if (this.isAndroid) {
      await this.localStore.updateProgress(bookId, currentParagraph, bookmarks, voiceSpeaker, voiceRate);
      return;
    }

    await fetch(`${this.apiBase}/api/books/${encodeURIComponent(bookId)}/progress`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        current_paragraph: currentParagraph,
        bookmarks,
        voice_speaker: voiceSpeaker,
        voice_rate: voiceRate,
      }),
    });
  }

  /**
   * Удаляет книгу из библиотеки.
   */
  async deleteBook(bookId: string): Promise<LibraryBookMeta[]> {
    if (this.isAndroid) {
      await this.localStore.deleteBook(bookId);
      return this.localStore.listLibrary();
    }

    const res = await fetch(`${this.apiBase}/api/books/${encodeURIComponent(bookId)}`, { method: 'DELETE' });
    const data = await res.json();
    return data.library || [];
  }

  /**
   * Сохраняет настройки голоса, эквалайзера и читалки.
   */
  async saveSettings(settings: ReaderSettings): Promise<void> {
    if (this.isAndroid) {
      localStorage.setItem(LS_SETTINGS_KEY, JSON.stringify(settings));
      const rateMap: Record<string, number> = { slow: 0.85, '90%': 0.9, medium: 1.0, '110%': 1.1, fast: 1.2 };
      await SileroReaderNative.updateVoiceConfig({
        speaker: settings.speaker,
        rate: rateMap[settings.silero_rate] ?? 1.0,
        pauseMs: settings.paragraph_pause_ms,
        pauses: this.extractPauses(settings),
        dsp: this.extractDsp(settings),
      }).catch(() => {});
      return;
    }

    await fetch(`${this.apiBase}/api/settings`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(settings),
    });
  }

  /**
   * Сохраняет пользовательский словарь произношения.
   */
  async saveDictionary(entries: Record<string, string>): Promise<Record<string, string>> {
    if (this.isAndroid) {
      localStorage.setItem(LS_DICT_KEY, JSON.stringify(entries));
      return entries;
    }

    const res = await fetch(`${this.apiBase}/api/dictionary`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ entries }),
    });
    const data = await res.json();
    return data.dictionary || entries;
  }

  /**
   * Загружает персональный список фамилий пользователя (Android filesDir или Windows data/user_surnames.tsv).
   */
  async loadPersonalSurnames(): Promise<PersonalSurnameEntry[]> {
    if (this.isAndroid) {
      try {
        const res = await SileroReaderNative.getUserSurnames();
        const entries = Array.isArray(res?.entries) ? res.entries : [];
        localStorage.setItem(LS_USER_SURNAMES_KEY, JSON.stringify(entries));
        return entries;
      } catch {
        try {
          const cached = localStorage.getItem(LS_USER_SURNAMES_KEY);
          if (cached) return JSON.parse(cached) as PersonalSurnameEntry[];
        } catch {
          // Игнорируем повреждённый кэш localStorage.
        }
        return [];
      }
    }

    const res = await fetch(`${this.apiBase}/api/surnames`);
    if (!res.ok) return [];
    const data = await res.json();
    return Array.isArray(data.entries) ? data.entries : [];
  }

  /**
   * Сохраняет персональный список фамилий и мгновенно применяет его в движке озвучки.
   */
  async savePersonalSurnames(entries: PersonalSurnameEntry[]): Promise<PersonalSurnameEntry[]> {
    if (this.isAndroid) {
      localStorage.setItem(LS_USER_SURNAMES_KEY, JSON.stringify(entries));
      const res = await SileroReaderNative.saveUserSurnames({ entries });
      const saved = Array.isArray(res?.entries) ? res.entries : entries;
      localStorage.setItem(LS_USER_SURNAMES_KEY, JSON.stringify(saved));
      return saved;
    }

    const res = await fetch(`${this.apiBase}/api/surnames`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ entries }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Не удалось сохранить персональный словарь фамилий.');
    return Array.isArray(data.entries) ? data.entries : entries;
  }

  /**
   * Запрашивает у локального акцентуатора актуальные ударения для списка слов из сканера книги.
   */
  async previewScannedNames(
    words: string[],
    dictionary?: Record<string, string>,
  ): Promise<Record<string, SurnamePreviewInfo>> {
    if (words.length === 0) return {};

    if (this.isAndroid) {
      try {
        const res = await SileroReaderNative.previewBookNames({ words, dictionary });
        return res?.items || {};
      } catch {
        return {};
      }
    }

    try {
      const res = await fetch(`${this.apiBase}/api/surnames/preview-batch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ words }),
      });
      if (!res.ok) return {};
      const data = await res.json();
      return (data?.items as Record<string, SurnamePreviewInfo>) || {};
    } catch {
      return {};
    }
  }

  /**
   * Загружает сохранённый сценарий раздела «Аудиоспектакль» для выбранной книги.
   */
  async getDramaScript(bookId: string): Promise<AudioDramaScript | null> {
    if (this.isAndroid) {
      return this.localStore.getDramaScript(bookId);
    }
    try {
      const res = await fetch(`${this.apiBase}/api/books/${encodeURIComponent(bookId)}/drama`);
      if (!res.ok) return null;
      const data = await res.json();
      return (data?.script as AudioDramaScript) || null;
    } catch {
      return null;
    }
  }

  /**
   * Сохраняет сценарий аудиоспектакля (Android IndexedDB или Windows data/drama_scripts/).
   */
  async saveDramaScript(script: AudioDramaScript): Promise<AudioDramaScript> {
    if (this.isAndroid) {
      await this.localStore.saveDramaScript(script);
      return script;
    }
    const res = await fetch(`${this.apiBase}/api/books/${encodeURIComponent(script.book_id)}/drama`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(script),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || 'Не удалось сохранить сценарий аудиоспектакля.');
    }
    const data = await res.json();
    return (data?.script as AudioDramaScript) || script;
  }

  /**
   * Удаляет сохранённый сценарий аудиоспектакля для книги.
   */
  async deleteDramaScript(bookId: string): Promise<void> {
    if (this.isAndroid) {
      await this.localStore.deleteDramaScript(bookId);
      return;
    }
    await fetch(`${this.apiBase}/api/books/${encodeURIComponent(bookId)}/drama`, { method: 'DELETE' });
  }

  /** Загружает сохранённую конфигурацию ИИ-режиссёра (Windows). */
  async getLlmDirectorConfig(): Promise<LlmDirectorConfig> {
    if (this.isAndroid) return { ...DEFAULT_LLM_DIRECTOR_CONFIG };
    try {
      const res = await fetch(`${this.apiBase}/api/llm-director/config`);
      if (!res.ok) return { ...DEFAULT_LLM_DIRECTOR_CONFIG };
      const data = await res.json();
      return { ...DEFAULT_LLM_DIRECTOR_CONFIG, ...(data?.config || {}) };
    } catch {
      return { ...DEFAULT_LLM_DIRECTOR_CONFIG };
    }
  }

  /** Сохраняет настройки подключения к OpenAI-совместимому серверу LLM (Windows). */
  async saveLlmDirectorConfig(cfg: LlmDirectorConfig): Promise<LlmDirectorConfig> {
    if (this.isAndroid) return cfg;
    const res = await fetch(`${this.apiBase}/api/llm-director/config`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(cfg),
    });
    const data = await res.json().catch(() => ({}));
    return { ...cfg, ...(data?.config || {}) };
  }

  /** Проверяет доступность сервера LLM и возвращает список моделей. */
  async testLlmDirector(
    cfg: LlmDirectorConfig,
  ): Promise<{ ok: boolean; models: string[]; message: string }> {
    const res = await fetch(`${this.apiBase}/api/llm-director/test`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(cfg),
    });
    const data = await res.json().catch(() => ({}));
    return {
      ok: Boolean(data?.ok),
      models: Array.isArray(data?.models) ? data.models : [],
      message: String(data?.message || 'Нет ответа от сервера.'),
    };
  }

  /** Запускает фоновую LLM-разметку ролей и эмоций главы или всей книги (Windows). */
  async startLlmAnnotate(
    bookId: string,
    chapterIndex: number | null,
    config: LlmDirectorConfig,
  ): Promise<string> {
    const res = await fetch(
      `${this.apiBase}/api/books/${encodeURIComponent(bookId)}/drama/llm-annotate`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ chapter_index: chapterIndex, config }),
      },
    );
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Ошибка запуска LLM-разметки (HTTP ${res.status})`);
    }
    return String(data.job_id);
  }

  /** Опрашивает статус фоновой задачи LLM-разметки (Windows). */
  async getLlmJobStatus(jobId: string): Promise<LlmAnnotateJobStatus> {
    const res = await fetch(`${this.apiBase}/api/llm-director/job/${encodeURIComponent(jobId)}`);
    if (!res.ok) throw new Error('Не удалось получить статус LLM-разметки.');
    return res.json();
  }

  /**
   * Синтезирует один абзац на Windows-сервере (одним голосом или по ролям) и возвращает Blob WAV.
   */
  async speakParagraphWindows(
    text: string,
    settings: ReaderSettings,
    dramaSegments?: SpeakDramaSegmentPayload[] | null,
    speakerSwitchPauseMs = 140,
    blockType: ParagraphBlockType = 'prose',
    stanzaEnd = false,
  ): Promise<Blob> {
    const res = await fetch(`${this.apiBase}/api/tts/speak`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text,
        speaker: settings.speaker,
        silero_rate: settings.silero_rate,
        silero_pitch: settings.silero_pitch,
        sample_rate: settings.sample_rate,
        auto_stress: settings.auto_stress,
        convert_numbers: settings.convert_numbers,
        period_pause_ms: settings.period_pause_ms,
        comma_pause_ms: settings.comma_pause_ms,
        dash_pause_ms: settings.dash_pause_ms,
        exclamation_pause_ms: settings.exclamation_pause_ms,
        semicolon_pause_ms: settings.semicolon_pause_ms,
        intonation_excl_amount: settings.intonation_excl_amount,
        intonation_quest_amount: settings.intonation_quest_amount,
        narrative_contour_st: this.normalizeContour(settings.narrative_contour_st),
        dsp: this.extractDsp(settings),
        drama_segments: dramaSegments && dramaSegments.length > 0 ? dramaSegments : null,
        speaker_switch_pause_ms: speakerSwitchPauseMs,
        block_type: blockType,
        stanza_end: stanzaEnd,
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Ошибка синтеза HTTP ${res.status}`);
    }
    return res.blob();
  }

  /**
   * Запускает экспорт одной главы или всей книги в M4B или WAV (с поддержкой аудиоспектакля, CosyVoice3 и ASR).
   */
  async startExportWindows(
    bookId: string,
    chapterIndex: number | null,
    settings: ReaderSettings,
    useDrama = false,
    exportFormat: ExportAudioFormat = 'm4b',
    qualityProfile: ExportQualityProfile = 'fast',
    asrVerifyMode: AsrVerifyMode = 'fast',
  ): Promise<string> {
    const res = await fetch(`${this.apiBase}/api/books/${encodeURIComponent(bookId)}/export`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        chapter_index: chapterIndex,
        speaker: settings.speaker,
        silero_rate: settings.silero_rate,
        silero_pitch: settings.silero_pitch,
        sample_rate: settings.sample_rate,
        paragraph_pause_ms: settings.paragraph_pause_ms,
        period_pause_ms: settings.period_pause_ms,
        comma_pause_ms: settings.comma_pause_ms,
        dash_pause_ms: settings.dash_pause_ms,
        exclamation_pause_ms: settings.exclamation_pause_ms,
        semicolon_pause_ms: settings.semicolon_pause_ms,
        intonation_excl_amount: settings.intonation_excl_amount,
        intonation_quest_amount: settings.intonation_quest_amount,
        narrative_contour_st: this.normalizeContour(settings.narrative_contour_st),
        auto_stress: settings.auto_stress,
        convert_numbers: settings.convert_numbers,
        use_drama: useDrama,
        export_format: exportFormat,
        quality_profile: qualityProfile,
        asr_verify_mode: asrVerifyMode,
        dsp: this.extractDsp(settings),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Ошибка запуска экспорта.');
    return data.job_id;
  }

  /** Загружает пользовательский 5–15 сек эталон голоса для CosyVoice 3.0 (Windows). */
  async uploadStudioVoice(
    file: File,
    name: string,
    gender: 'female' | 'male',
    promptText = '',
  ): Promise<{ items: StudioVoiceItem[]; speakers: SpeakerOption[] }> {
    const form = new FormData();
    form.append('file', file);
    form.append('name', name);
    form.append('gender', gender);
    form.append('prompt_text', promptText);
    const res = await fetch(`${this.apiBase}/api/studio-voices/upload`, { method: 'POST', body: form });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Ошибка загрузки эталона (HTTP ${res.status})`);
    return {
      items: Array.isArray(data.items) ? data.items : [],
      speakers: Array.isArray(data.speakers) ? data.speakers : DEFAULT_SILERO_SPEAKERS,
    };
  }

  /** Удаляет пользовательский студийный эталон голоса (Windows). */
  async deleteStudioVoice(
    voiceId: string,
  ): Promise<{ items: StudioVoiceItem[]; speakers: SpeakerOption[] }> {
    const res = await fetch(`${this.apiBase}/api/studio-voices/${encodeURIComponent(voiceId)}`, {
      method: 'DELETE',
    });
    const data = await res.json().catch(() => ({}));
    return {
      items: Array.isArray(data.items) ? data.items : [],
      speakers: Array.isArray(data.speakers) ? data.speakers : DEFAULT_SILERO_SPEAKERS,
    };
  }

  /** Освобождает VRAM от студийного CosyVoice 3.0 и RAM от GigaAM-v3-CTC. */
  async unloadStudioTts(): Promise<StudioEngineStatus | null> {
    if (this.isAndroid) return null;
    const res = await fetch(`${this.apiBase}/api/studio-tts/unload`, { method: 'POST' });
    const data = await res.json().catch(() => ({}));
    return (data?.status as StudioEngineStatus) || null;
  }

  /**
   * Опрашивает статус фонового экспорта аудиокниги на Windows.
   */
  async getExportStatusWindows(jobId: string): Promise<ExportJobStatus> {
    const res = await fetch(`${this.apiBase}/api/export/${encodeURIComponent(jobId)}`);
    if (!res.ok) throw new Error('Не удалось получить статус экспорта.');
    return res.json();
  }

  /** Ставит активный экспорт на паузу (Windows). */
  async pauseExportWindows(jobId: string): Promise<{ ok: boolean; status: string }> {
    const res = await fetch(`${this.apiBase}/api/export/${encodeURIComponent(jobId)}/pause`, {
      method: 'POST',
    });
    if (!res.ok) throw new Error('Не удалось поставить экспорт на паузу.');
    return res.json();
  }

  /** Возобновляет приостановленный экспорт (Windows). */
  async resumeExportWindows(jobId: string): Promise<{ ok: boolean; status: string }> {
    const res = await fetch(`${this.apiBase}/api/export/${encodeURIComponent(jobId)}/resume`, {
      method: 'POST',
    });
    if (!res.ok) throw new Error('Не удалось возобновить экспорт.');
    return res.json();
  }

  /** Отменяет активный или приостановленный экспорт (Windows). */
  async cancelExportWindows(jobId: string): Promise<{ ok: boolean; status: string }> {
    const res = await fetch(`${this.apiBase}/api/export/${encodeURIComponent(jobId)}/cancel`, {
      method: 'POST',
    });
    if (!res.ok) throw new Error('Не удалось отменить экспорт.');
    return res.json();
  }

  /**
   * Открывает папку экспортированных аудиокниг в Проводнике Windows.
   */
  async openAudiobooksFolder(): Promise<void> {
    if (this.isAndroid) return;
    await fetch(`${this.apiBase}/api/audiobooks/open-folder`, { method: 'POST' });
  }

  /** Скачивает проверенный CC0 ONNX-голос из официального каталога (Windows или Android). */
  async installOnnxVoice(
    voiceId: string,
  ): Promise<{ items: OnnxVoiceItem[]; speakers: SpeakerOption[] }> {
    if (this.isAndroid) {
      const res = await SileroReaderNative.installOnnxVoice({ voiceId });
      const items = Array.isArray(res?.items) ? res.items : [];
      return { items, speakers: this.mergeSpeakersWithOnnx(DEFAULT_SILERO_SPEAKERS, items) };
    }
    const res = await fetch(`${this.apiBase}/api/onnx-voices/install`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ voice_id: voiceId }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Ошибка скачивания ONNX-голоса (HTTP ${res.status})`);
    const items: OnnxVoiceItem[] = Array.isArray(data.items) ? data.items : [];
    const speakers: SpeakerOption[] = Array.isArray(data.speakers)
      ? data.speakers
      : this.mergeSpeakersWithOnnx(DEFAULT_SILERO_SPEAKERS, items);
    return { items, speakers };
  }

  /** Импортирует локальную пару файлов .onnx + .onnx.json пользовательского VITS-голоса. */
  async importOnnxVoice(
    onnxFile: File,
    configFile: File,
    name: string,
    gender: 'male' | 'female',
  ): Promise<{ items: OnnxVoiceItem[]; speakers: SpeakerOption[] }> {
    if (this.isAndroid) {
      const configJson = await configFile.text();
      const onnxBase64 = await this.fileToBase64(onnxFile);
      const res = await SileroReaderNative.importOnnxVoice({
        onnxBase64,
        configJson,
        name,
        gender,
      });
      const items = Array.isArray(res?.items) ? res.items : [];
      return { items, speakers: this.mergeSpeakersWithOnnx(DEFAULT_SILERO_SPEAKERS, items) };
    }

    const form = new FormData();
    form.append('onnx_file', onnxFile);
    form.append('config_file', configFile);
    form.append('name', name);
    form.append('gender', gender);
    const res = await fetch(`${this.apiBase}/api/onnx-voices/import`, { method: 'POST', body: form });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Ошибка импорта ONNX-голоса (HTTP ${res.status})`);
    const items: OnnxVoiceItem[] = Array.isArray(data.items) ? data.items : [];
    const speakers: SpeakerOption[] = Array.isArray(data.speakers)
      ? data.speakers
      : this.mergeSpeakersWithOnnx(DEFAULT_SILERO_SPEAKERS, items);
    return { items, speakers };
  }

  /** Удаляет установленный ONNX-голос (Windows или Android). */
  async deleteOnnxVoice(
    voiceId: string,
  ): Promise<{ items: OnnxVoiceItem[]; speakers: SpeakerOption[] }> {
    if (this.isAndroid) {
      const res = await SileroReaderNative.deleteOnnxVoice({ voiceId });
      const items = Array.isArray(res?.items) ? res.items : [];
      return { items, speakers: this.mergeSpeakersWithOnnx(DEFAULT_SILERO_SPEAKERS, items) };
    }
    const res = await fetch(`${this.apiBase}/api/onnx-voices/${encodeURIComponent(voiceId)}`, {
      method: 'DELETE',
    });
    const data = await res.json().catch(() => ({}));
    const items: OnnxVoiceItem[] = Array.isArray(data.items) ? data.items : [];
    const speakers: SpeakerOption[] = Array.isArray(data.speakers)
      ? data.speakers
      : this.mergeSpeakersWithOnnx(DEFAULT_SILERO_SPEAKERS, items);
    return { items, speakers };
  }

  private async listOnnxVoicesAndroid(): Promise<OnnxVoiceItem[]> {
    try {
      const res = await SileroReaderNative.listOnnxVoices();
      return Array.isArray(res?.items) ? res.items : [];
    } catch {
      return [];
    }
  }

  private mergeSpeakersWithOnnx(base: SpeakerOption[], onnxItems: OnnxVoiceItem[]): SpeakerOption[] {
    const installedOnnx: SpeakerOption[] = onnxItems
      .filter((v) => v.installed)
      .map((v) => ({
        id: v.speaker_id,
        gender: v.gender,
        name: v.name,
        hint: v.hint,
      }));
    const existingIds = new Set(base.map((s) => s.id));
    return [...base, ...installedOnnx.filter((s) => !existingIds.has(s.id))];
  }

  private fileToBase64(file: File): Promise<string> {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const str = String(reader.result || '');
        const comma = str.indexOf(',');
        resolve(comma >= 0 ? str.slice(comma + 1) : str);
      };
      reader.onerror = () => reject(new Error('Не удалось прочитать файл .onnx'));
      reader.readAsDataURL(file);
    });
  }

  /**
   * Анализирует аудиозапись диктора и сохраняет профиль манеры чтения (Windows FastAPI или Android WebAudio).
   */
  async analyzeVoiceStyle(
    file: File,
    styleName: string,
  ): Promise<{ profile: VoiceStyleProfile; items: VoiceStyleProfile[] }> {
    if (this.isAndroid) {
      const profile = await analyzeVoiceSampleLocally(file, styleName);
      const list = [profile, ...this.loadLocalVoiceStyles().filter((p) => p.id !== profile.id)];
      this.saveLocalVoiceStyles(list);
      return { profile, items: list };
    }

    const form = new FormData();
    form.append('file', file);
    form.append('name', styleName);
    const res = await fetch(`${this.apiBase}/api/voice-styles/analyze`, { method: 'POST', body: form });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Ошибка анализа записи (HTTP ${res.status})`);
    }
    return {
      profile: data.profile as VoiceStyleProfile,
      items: Array.isArray(data.items) ? (data.items as VoiceStyleProfile[]) : [data.profile],
    };
  }

  /**
   * Сохраняет импортированный из JSON-файла профиль диктора (удобно переносить с ПК на Android).
   */
  importVoiceStyleLocally(profile: VoiceStyleProfile): VoiceStyleProfile[] {
    const list = [profile, ...this.loadLocalVoiceStyles().filter((p) => p.id !== profile.id)];
    this.saveLocalVoiceStyles(list);
    return list;
  }

  /**
   * Удаляет сохранённый профиль манеры диктора.
   */
  async deleteVoiceStyle(styleId: string): Promise<VoiceStyleProfile[]> {
    if (this.isAndroid) {
      const next = this.loadLocalVoiceStyles().filter((p) => p.id !== styleId);
      this.saveLocalVoiceStyles(next);
      return next;
    }

    const res = await fetch(`${this.apiBase}/api/voice-styles/${encodeURIComponent(styleId)}`, {
      method: 'DELETE',
    });
    const data = await res.json().catch(() => ({}));
    return Array.isArray(data.items) ? (data.items as VoiceStyleProfile[]) : [];
  }

  /**
   * Извлекает настройки задержек на знаках препинания из общих настроек читалки.
   */
  extractPauses(settings: ReaderSettings): PunctuationPausesPayload {
    return {
      period_pause_ms: settings.period_pause_ms,
      comma_pause_ms: settings.comma_pause_ms,
      dash_pause_ms: settings.dash_pause_ms,
      exclamation_pause_ms: settings.exclamation_pause_ms,
      semicolon_pause_ms: settings.semicolon_pause_ms,
      intonation_excl_amount: settings.intonation_excl_amount,
      intonation_quest_amount: settings.intonation_quest_amount,
      narrative_contour_st: this.normalizeContour(settings.narrative_contour_st),
    };
  }

  private normalizeContour(raw: number[] | undefined): number[] {
    if (!Array.isArray(raw) || raw.length !== 5) return [0, 0, 0, 0, 0];
    return raw.map((v) => {
      const num = Number(v);
      return Number.isFinite(num) ? Math.max(-1.8, Math.min(1.8, num)) : 0;
    });
  }

  private loadLocalVoiceStyles(): VoiceStyleProfile[] {
    try {
      const raw = localStorage.getItem(LS_VOICE_STYLES_KEY);
      if (raw) {
        const arr = JSON.parse(raw);
        if (Array.isArray(arr)) return arr as VoiceStyleProfile[];
      }
    } catch {
      // Возвращаем пустой список при повреждении localStorage.
    }
    return [];
  }

  private saveLocalVoiceStyles(items: VoiceStyleProfile[]): void {
    try {
      localStorage.setItem(LS_VOICE_STYLES_KEY, JSON.stringify(items));
    } catch {
      // Игнорируем переполнение хранилища.
    }
  }

  /**
   * Извлекает объект параметров DSP-эквалайзера из общих настроек читалки.
   */
  extractDsp(settings: ReaderSettings): VoiceDspPayload {
    return {
      enabled: settings.eq_enabled,
      highpass_hz: settings.eq_highpass_hz,
      low_db: settings.eq_low_db,
      mid_db: settings.eq_mid_db,
      presence_db: settings.eq_presence_db,
      air_db: settings.eq_air_db,
      compression: settings.eq_compression,
      pitch_semitones: settings.eq_pitch_semitones,
      robot_amount: settings.eq_robot_amount,
    };
  }

  private loadLocalSettings(): ReaderSettings {
    try {
      const raw = localStorage.getItem(LS_SETTINGS_KEY);
      if (raw) return { ...DEFAULT_READER_SETTINGS, ...JSON.parse(raw) };
    } catch {
      // Возвращаем настройки по умолчанию при ошибке чтения localStorage.
    }
    return { ...DEFAULT_READER_SETTINGS };
  }

  private async loadLocalDictionary(): Promise<Record<string, string>> {
    // Загружаем общий словарь замен, синхронизированный из data/dictionary.json при сборке APK.
    let sharedDict: Record<string, string> = {
      АМК: 'а эм ка',
      АСУ: 'а эс у',
      ИБП: 'и бэ пэ',
      'т.д.': 'так далее',
      'т.е.': 'то есть',
    };
    try {
      const res = await fetch('shared-dictionary.json');
      if (res.ok) {
        const parsed = await res.json();
        if (parsed && typeof parsed === 'object') {
          sharedDict = parsed as Record<string, string>;
        }
      }
    } catch {
      // Если файл общего словаря недоступен, используем встроенные базовые сокращения.
    }

    try {
      const raw = localStorage.getItem(LS_DICT_KEY);
      if (raw) {
        const localOverrides = JSON.parse(raw) as Record<string, string>;
        return { ...sharedDict, ...localOverrides };
      }
    } catch {
      // Игнорируем повреждённые данные в localStorage.
    }
    return sharedDict;
  }
}
