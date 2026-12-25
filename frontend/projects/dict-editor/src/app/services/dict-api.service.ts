/**
 * Сервис взаимодействия с сервером редактора словаря (порт 8791) и
 * встроенный аудиоплеер для мгновенного прослушивания слов и фраз через Silero v5.
 */

import { Injectable, signal } from '@angular/core';
import {
  BookScanResponse,
  EditorInfoResponse,
  HomographItem,
  HomographsListResponse,
  PhraseAnalyzeResponse,
  PronunciationDictResponse,
  ScannerLibraryBook,
  StressEntryDetailResponse,
  StressFilterMode,
  StressListResponse,
  StressWordItem,
  SurnameCaseMode,
  SurnameDeclension,
  SurnameItem,
  SurnamesListResponse,
} from '../models/dict.models';

@Injectable({ providedIn: 'root' })
export class DictApiService {
  /** Идентификатор элемента, который сейчас синтезируется или воспроизводится. */
  readonly speakingKey = signal<string | null>(null);

  private audioEl: HTMLAudioElement | null = null;
  private currentUrl: string | null = null;
  private abortController: AbortController | null = null;

  /** В dev-режиме (порт 4201) обращаемся напрямую к FastAPI на 8791, в проде — относительный путь. */
  private get apiBase(): string {
    if (typeof window !== 'undefined' && (window.location.port === '4201' || window.location.port === '4200')) {
      return 'http://127.0.0.1:8791';
    }
    return '';
  }

  /** Получает информацию о движке Silero, дикторах и синхронизации Windows ↔ Android. */
  async getInfo(): Promise<EditorInfoResponse> {
    const res = await fetch(`${this.apiBase}/api/info`);
    if (!res.ok) throw new Error('Сервер редактора словаря (порт 8791) не отвечает.');
    return res.json();
  }

  /** Принудительно синхронизирует общие словари в ресурсы Android. */
  async syncDictionaries(): Promise<{ ok: boolean; stress_stats: EditorInfoResponse['stress_stats'] }> {
    const res = await fetch(`${this.apiBase}/api/sync`, { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Ошибка синхронизации словарей.');
    return data;
  }

  /** Выполняет поиск и постраничную загрузку записей ru_stress_dict.tsv. */
  async listStressDict(
    query: string,
    filter: StressFilterMode,
    exact: boolean,
    page: number,
    pageSize = 60,
  ): Promise<StressListResponse> {
    const params = new URLSearchParams({
      q: query,
      filter,
      exact: String(exact),
      page: String(page),
      page_size: String(pageSize),
    });
    const res = await fetch(`${this.apiBase}/api/stress-dict?${params.toString()}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Не удалось загрузить словарь ударений.');
    return data;
  }

  /** Загружает карточку слова вместе с эталонным предсказанием нейросети silero-stress. */
  async getStressEntry(word: string): Promise<StressEntryDetailResponse> {
    const res = await fetch(`${this.apiBase}/api/stress-dict/entry/${encodeURIComponent(word)}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Не удалось загрузить карточку слова.');
    return data;
  }

  /** Запрашивает живой расчёт всех видов транскрипции для выбранных позиций ударения, «ё» и «э». */
  async previewStressEntry(
    word: string,
    stressPos: number,
    yoPos: number,
    ehPositions: number[] = [],
  ): Promise<StressWordItem> {
    const res = await fetch(`${this.apiBase}/api/stress-dict/preview`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ word, stress_pos: stressPos, yo_pos: yoPos, eh_positions: ehPositions }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Ошибка предпросмотра транскрипции.');
    return data;
  }

  /** Сохраняет или добавляет слово в общий словарь (Windows + Android). */
  async upsertStressEntry(
    word: string,
    stressPos: number,
    yoPos: number,
    ehPositions: number[] = [],
  ): Promise<{ ok: boolean; created: boolean; entry: StressWordItem; stats: EditorInfoResponse['stress_stats'] }> {
    const res = await fetch(`${this.apiBase}/api/stress-dict/entry`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ word, stress_pos: stressPos, yo_pos: yoPos, eh_positions: ehPositions }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Ошибка сохранения слова.');
    return data;
  }

  /** Удаляет слово из общего словаря (Windows + Android). */
  async deleteStressEntry(
    word: string,
  ): Promise<{ ok: boolean; deleted: string; stats: EditorInfoResponse['stress_stats'] }> {
    const res = await fetch(`${this.apiBase}/api/stress-dict/entry/${encodeURIComponent(word)}`, {
      method: 'DELETE',
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Ошибка удаления слова.');
    return data;
  }

  /** Разбирает произвольную фразу: показывает транскрипцию и какие слова взяты из общего словаря. */
  async analyzePhrase(text: string, convertNumbers = true): Promise<PhraseAnalyzeResponse> {
    const res = await fetch(`${this.apiBase}/api/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, convert_numbers: convertNumbers }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Ошибка анализа фразы.');
    return data;
  }

  /** Загружает общий словарь текстовых замен и аббревиатур (data/dictionary.json). */
  async getPronunciationDict(): Promise<PronunciationDictResponse> {
    const res = await fetch(`${this.apiBase}/api/pronunciation-dict`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Не удалось загрузить словарь замен.');
    return data;
  }

  /** Сохраняет общий словарь текстовых замен (Windows + Android). */
  async savePronunciationDict(entries: Record<string, string>): Promise<{ ok: boolean; count: number }> {
    const res = await fetch(`${this.apiBase}/api/pronunciation-dict`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ entries }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Ошибка сохранения словаря замен.');
    return data;
  }

  /** Загружает общий контекстный словарь омографов (ru_homographs.json). */
  async listHomographs(): Promise<HomographsListResponse> {
    const res = await fetch(`${this.apiBase}/api/homographs`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Не удалось загрузить словарь омографов.');
    return data;
  }

  /** Сохраняет или добавляет омограф с контекстными правилами (Windows + Android). */
  async saveHomograph(
    item: HomographItem,
  ): Promise<{ ok: boolean; created: boolean; item: HomographItem; stats: HomographsListResponse['stats'] }> {
    const res = await fetch(`${this.apiBase}/api/homographs`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(item),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Ошибка сохранения омографа.');
    return data;
  }

  /** Удаляет омограф из общего словаря (Windows + Android). */
  async deleteHomograph(word: string): Promise<{ ok: boolean; stats: HomographsListResponse['stats'] }> {
    const res = await fetch(`${this.apiBase}/api/homographs/${encodeURIComponent(word)}`, {
      method: 'DELETE',
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Ошибка удаления омографа.');
    return data;
  }

  /** Загружает список имён и фамилий из общего ru_surnames.tsv. */
  async listSurnames(query = ''): Promise<SurnamesListResponse> {
    const params = new URLSearchParams({ q: query });
    const res = await fetch(`${this.apiBase}/api/surnames?${params.toString()}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Не удалось загрузить словарь фамилий.');
    return data;
  }

  /** Предпросмотр всех сгенерированных падежных форм фамилии/имени. */
  async previewSurname(payload: {
    lemma: string;
    stress_pos: number;
    yo_pos: number;
    eh_positions?: number[];
    declension: SurnameDeclension;
    case_mode: SurnameCaseMode;
  }): Promise<SurnameItem> {
    const res = await fetch(`${this.apiBase}/api/surnames/preview`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Ошибка предпросмотра склонений.');
    return data;
  }

  /** Сохраняет фамилию/имя в общий словарь (Windows + Android). */
  async saveSurname(payload: {
    lemma: string;
    stress_pos: number;
    yo_pos: number;
    eh_positions?: number[];
    declension: SurnameDeclension;
    case_mode: SurnameCaseMode;
  }): Promise<{ ok: boolean; created: boolean; item: SurnameItem; stats: SurnamesListResponse['stats'] }> {
    const res = await fetch(`${this.apiBase}/api/surnames`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Ошибка сохранения фамилии.');
    return data;
  }

  /** Удаляет фамилию/имя из общего словаря (Windows + Android). */
  async deleteSurname(lemma: string): Promise<{ ok: boolean; stats: SurnamesListResponse['stats'] }> {
    const res = await fetch(`${this.apiBase}/api/surnames/${encodeURIComponent(lemma)}`, {
      method: 'DELETE',
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Ошибка удаления фамилии.');
    return data;
  }

  /** Получает список книг, уже загруженных в библиотеку reederFB. */
  async listScannerLibrary(): Promise<{ books: ScannerLibraryBook[] }> {
    const res = await fetch(`${this.apiBase}/api/scanner/library`);
    if (!res.ok) throw new Error('Не удалось загрузить список книг библиотеки.');
    return res.json();
  }

  /** Сканирует книгу из библиотеки reederFB на имена и фамилии. */
  async scanLibraryBook(bookId: string, minCount = 2): Promise<BookScanResponse> {
    const res = await fetch(
      `${this.apiBase}/api/scanner/book/${encodeURIComponent(bookId)}?min_count=${minCount}`,
      { method: 'POST' },
    );
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Ошибка сканирования книги.');
    return data;
  }

  /** Загружает и сканирует файл книги (.fb2, .fb2.zip, .txt) на имена и фамилии. */
  async scanUploadedBook(file: File, minCount = 2): Promise<BookScanResponse> {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch(`${this.apiBase}/api/scanner/upload?min_count=${minCount}`, {
      method: 'POST',
      body: form,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Ошибка разбора книги.');
    return data;
  }

  /** Останавливает текущее воспроизведение звука. */
  stopAudio(): void {
    this.abortController?.abort();
    this.abortController = null;
    if (this.audioEl) {
      this.audioEl.pause();
      this.audioEl.currentTime = 0;
    }
    if (this.currentUrl) {
      URL.revokeObjectURL(this.currentUrl);
      this.currentUrl = null;
    }
    this.speakingKey.set(null);
  }

  /** Синтезирует слово или фразу через Silero v5 и сразу воспроизводит звук. */
  async speak(options: {
    key: string;
    text: string;
    speaker: string;
    rate: string;
    direct: boolean;
  }): Promise<void> {
    this.stopAudio();
    this.speakingKey.set(options.key);
    const controller = new AbortController();
    this.abortController = controller;

    try {
      const res = await fetch(`${this.apiBase}/api/speak`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          text: options.text,
          speaker: options.speaker,
          silero_rate: options.rate,
          silero_pitch: 'medium',
          sample_rate: 48000,
          direct: options.direct,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: 'Ошибка синтеза речи.' }));
        throw new Error(err.detail || 'Ошибка синтеза речи.');
      }

      const blob = await res.blob();
      if (controller.signal.aborted) return;

      const url = URL.createObjectURL(blob);
      this.currentUrl = url;
      if (!this.audioEl) {
        this.audioEl = new Audio();
      }
      this.audioEl.src = url;
      this.audioEl.onended = () => {
        if (this.speakingKey() === options.key) {
          this.speakingKey.set(null);
        }
      };
      this.audioEl.onerror = () => {
        if (this.speakingKey() === options.key) {
          this.speakingKey.set(null);
        }
      };
      await this.audioEl.play();
    } catch (err) {
      if ((err as Error).name === 'AbortError') return;
      this.speakingKey.set(null);
      throw err;
    }
  }
}
