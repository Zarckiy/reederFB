/**
 * Корневой компонент-оркестратор приложения reederFB (Angular 22).
 * Связывает изолированные компоненты (Библиотека, Читалка, Плеер, Эквалайзер, Фамилии, Экспорт)
 * и управляет конвейером воспроизведения с предзагрузкой (Windows) или
 * нативным Android Foreground Service (работа с выключенным экраном).
 */

import { Component, OnDestroy, OnInit, computed, inject, signal } from '@angular/core';
import {
  AudioDramaPanelComponent,
  DramaPreviewRequest,
} from './components/audio-drama-panel/audio-drama-panel.component';
import { LlmRunRequest } from './components/llm-director-card/llm-director-card.component';
import { BookReaderComponent } from './components/book-reader/book-reader.component';
import { BookSurnamesPanelComponent } from './components/book-surnames-panel/book-surnames-panel.component';
import { EqualizerPanelComponent } from './components/equalizer-panel/equalizer-panel.component';
import { OnnxImportPayload } from './components/onnx-voices-card/onnx-voices-card.component';
import { StudioVoiceUploadPayload } from './components/studio-voices-card/studio-voices-card.component';
import { ExportPanelComponent } from './components/export-panel/export-panel.component';
import { LibraryPanelComponent } from './components/library-panel/library-panel.component';
import { PlayerBarComponent } from './components/player-bar/player-bar.component';
import {
  AudioDramaScript,
  BookParagraph,
  DEFAULT_EQ_PRESETS,
  DEFAULT_LLM_DIRECTOR_CONFIG,
  DEFAULT_READER_SETTINGS,
  DEFAULT_SILERO_SPEAKERS,
  EqPresetOption,
  ExportJobStatus,
  ExportRequestPayload,
  LibraryBookMeta,
  LlmAnnotateJobStatus,
  LlmDirectorConfig,
  OnnxVoiceItem,
  ParagraphBlockType,
  ParsedBookData,
  PersonalSurnameEntry,
  ReaderSettings,
  SleepTimerMode,
  SpeakerOption,
  StudioEngineStatus,
  StudioVoiceItem,
  SurnamePreviewInfo,
  VoiceStyleProfile,
} from './models/reader.models';
import {
  buildTaggedParagraphForAndroid,
  reassignParagraphRole,
  resolveDramaSegmentsForWindows,
  scanBookForAudioDrama,
} from './services/audio-drama-scanner';
import { SileroReaderNative } from './services/native-silero.bridge';
import { ReaderApiService } from './services/reader-api.service';

type ActiveTab = 'library' | 'reader' | 'drama' | 'equalizer' | 'surnames' | 'export';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [
    LibraryPanelComponent,
    BookReaderComponent,
    AudioDramaPanelComponent,
    PlayerBarComponent,
    EqualizerPanelComponent,
    BookSurnamesPanelComponent,
    ExportPanelComponent,
  ],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App implements OnInit, OnDestroy {
  readonly api = inject(ReaderApiService);

  readonly activeTab = signal<ActiveTab>('library');
  readonly deviceLabel = signal<string>('Инициализация...');
  readonly statusMessage = signal<string>('');
  readonly errorBanner = signal<string | null>(null);

  readonly speakers = signal<SpeakerOption[]>(DEFAULT_SILERO_SPEAKERS);
  readonly onnxVoices = signal<OnnxVoiceItem[]>([]);
  readonly onnxBusyId = signal<string | null>(null);
  readonly studioVoices = signal<StudioVoiceItem[]>([]);
  readonly studioStatus = signal<StudioEngineStatus | null>(null);
  readonly studioBusy = signal<boolean>(false);
  readonly eqPresets = signal<EqPresetOption[]>(DEFAULT_EQ_PRESETS);
  readonly settings = signal<ReaderSettings>({ ...DEFAULT_READER_SETTINGS });
  readonly dictionary = signal<Record<string, string>>({});
  readonly personalSurnames = signal<PersonalSurnameEntry[]>([]);
  readonly voiceStyles = signal<VoiceStyleProfile[]>([]);
  readonly voiceStyleAnalyzing = signal<boolean>(false);
  readonly library = signal<LibraryBookMeta[]>([]);

  readonly activeBook = signal<ParsedBookData | null>(null);
  readonly dramaScript = signal<AudioDramaScript | null>(null);
  readonly dramaScanning = signal<boolean>(false);
  readonly isDramaActive = computed(() => Boolean(this.dramaScript()?.enabled));
  readonly llmConfig = signal<LlmDirectorConfig>({ ...DEFAULT_LLM_DIRECTOR_CONFIG });
  readonly llmJob = signal<LlmAnnotateJobStatus | null>(null);
  readonly llmTesting = signal<boolean>(false);
  readonly llmTestMessage = signal<string>('');
  readonly llmTestOk = signal<boolean>(false);
  readonly llmModels = signal<string[]>([]);
  readonly currentParagraph = signal<number>(0);
  readonly isPlaying = signal<boolean>(false);
  readonly exportJob = signal<ExportJobStatus | null>(null);
  readonly sleepMode = signal<SleepTimerMode>('off');
  readonly sleepRemainingSec = signal<number>(0);

  // Ресурсы веб-воспроизведения (Windows) с предзагрузкой следующего абзаца и таймером сна.
  private audioEl: HTMLAudioElement | null = null;
  private sampleAudioEl: HTMLAudioElement | null = null;
  private playToken = 0;
  private prefetchCache = new Map<number, Promise<string>>();
  private objectUrls: string[] = [];
  private exportPollTimer: ReturnType<typeof setInterval> | null = null;
  private llmPollTimer: ReturnType<typeof setInterval> | null = null;
  private sleepInterval: ReturnType<typeof setInterval> | null = null;
  private sleepDeadlineMs = 0;
  private sleepStopAfterParagraph = -1;
  private nativeSubRemove: (() => Promise<void>) | null = null;
  private androidExportPaused = false;
  private androidExportCancelled = false;

  async ngOnInit(): Promise<void> {
    if (typeof Audio !== 'undefined') {
      this.audioEl = new Audio();
      this.sampleAudioEl = new Audio();
    }

    // Подписываемся на события нативного Android Foreground Service (смена абзаца в фоне).
    if (this.api.isAndroid) {
      try {
        const sub = await SileroReaderNative.addListener('playbackState', (ev) => {
          if (ev.error) {
            this.errorBanner.set(ev.error);
          }
          // Пробная озвучка (проверка фамилии или эквалайзера) не должна сбрасывать текущую позицию книги.
          if (ev.isSample) {
            return;
          }
          this.isPlaying.set(Boolean(ev.playing));
          if (typeof ev.sleepRemainingSec === 'number') {
            this.sleepRemainingSec.set(ev.sleepRemainingSec);
            if (!ev.playing && ev.sleepRemainingSec === 0 && this.sleepMode() !== 'off') {
              this.sleepMode.set('off');
            }
          }
          if (typeof ev.currentIndex === 'number' && ev.currentIndex >= 0) {
            this.currentParagraph.set(ev.currentIndex);
            const b = this.activeBook();
            if (b) {
              this.api.saveProgress(b.id, ev.currentIndex).catch(() => {});
              this.syncLibraryProgress(b.id, ev.currentIndex);
            }
          }
        });
        this.nativeSubRemove = sub.remove;
      } catch {
        // Игнорируем в браузерном режиме без нативного плагина.
      }
    }

    try {
      const boot = await this.api.bootstrap();
      this.deviceLabel.set(boot.deviceLabel);
      this.speakers.set(boot.speakers);
      this.onnxVoices.set(boot.onnxVoices);
      this.studioVoices.set(boot.studioVoices);
      this.studioStatus.set(boot.studioStatus);
      this.eqPresets.set(boot.eqPresets);
      this.settings.set(boot.settings);
      this.dictionary.set(boot.dictionary);
      this.personalSurnames.set(boot.personalSurnames);
      this.voiceStyles.set(boot.voiceStyles);
      this.library.set(boot.library);

      if (!this.api.isAndroid) {
        const llmCfg = await this.api.getLlmDirectorConfig();
        this.llmConfig.set(llmCfg);
      }

      // Если в библиотеке уже есть книги, открываем последнюю для быстрого продолжения.
      if (boot.library.length > 0) {
        await this.openBook(boot.library[0].id, false);
      }
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  ngOnDestroy(): void {
    this.stopPlayback();
    if (this.exportPollTimer) clearInterval(this.exportPollTimer);
    if (this.llmPollTimer) clearInterval(this.llmPollTimer);
    if (this.sleepInterval) clearInterval(this.sleepInterval);
    this.nativeSubRemove?.().catch(() => {});
  }

  /** Загружает новый файл книги (.fb2, .fb2.zip, .txt) и сразу открывает читалку. */
  async onBookUploaded(file: File): Promise<void> {
    this.errorBanner.set(null);
    this.statusMessage.set('Разбор книги...');
    try {
      const res = await this.api.uploadBook(file);
      this.library.set(res.library);
      await this.openBook(res.book.id, true);
      this.statusMessage.set(`Открыта: ${res.book.title}`);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
      this.statusMessage.set('');
    }
  }

  /** Открывает выбранную книгу из библиотеки, восстанавливая позицию и её индивидуальный голос. */
  async openBook(bookId: string, switchToReader = true): Promise<void> {
    this.stopPlayback();
    try {
      const full = await this.api.getBook(bookId);
      this.activeBook.set(full);
      this.currentParagraph.set(full.current_paragraph || 0);

      // Загружаем сохранённый сценарий раздела «Аудиоспектакль» для этой книги (если он создавался).
      const savedDrama = await this.api.getDramaScript(bookId).catch(() => null);
      this.dramaScript.set(savedDrama);

      // Если для книги ранее выбирали отдельный голос/темп — автоматически применяем их.
      if (full.voice_speaker || full.voice_rate) {
        const patch: Partial<ReaderSettings> = {};
        if (full.voice_speaker) patch.speaker = full.voice_speaker;
        if (full.voice_rate) patch.silero_rate = full.voice_rate;
        this.settings.update((s) => ({ ...s, ...patch }));
      }

      if (switchToReader) {
        this.activeTab.set('reader');
      }
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  /** Удаляет книгу из библиотеки. */
  async onBookDeleted(bookId: string): Promise<void> {
    if (this.activeBook()?.id === bookId) {
      this.stopPlayback();
      this.activeBook.set(null);
      this.dramaScript.set(null);
    }
    const updated = await this.api.deleteBook(bookId);
    this.library.set(updated);
  }

  /** Переход к указанному абзацу (при активном воспроизведении сразу начинает читать с него). */
  async onParagraphSelected(index: number): Promise<void> {
    const book = this.activeBook();
    if (!book) return;
    const clamped = Math.max(0, Math.min(index, book.paragraphs.length - 1));
    this.currentParagraph.set(clamped);
    await this.api.saveProgress(book.id, clamped);
    this.syncLibraryProgress(book.id, clamped);

    if (this.isPlaying()) {
      if (this.api.isAndroid) {
        await SileroReaderNative.seekParagraph({ index: clamped }).catch(() => {});
      } else {
        this.startWindowsPlaybackFrom(clamped);
      }
    }
  }

  /** Добавляет или удаляет закладку на указанном абзаце. */
  async onBookmarkToggled(index: number): Promise<void> {
    const book = this.activeBook();
    if (!book) return;
    const exists = book.bookmarks.includes(index);
    const nextBookmarks = exists
      ? book.bookmarks.filter((b) => b !== index)
      : [...book.bookmarks, index].sort((a, b) => a - b);

    this.activeBook.set({ ...book, bookmarks: nextBookmarks });
    await this.api.saveProgress(book.id, this.currentParagraph(), nextBookmarks);
  }

  /** Изменяет размер шрифта в читалке с сохранением в настройки. */
  onFontSizeChanged(nextSize: number): void {
    const clamped = Math.max(13, Math.min(30, nextSize));
    this.onSettingsPatched({ font_size_px: clamped });
  }

  /** Обновляет настройки голоса/эквалайзера, сохраняет индивидуальный голос книги и сбрасывает кэш. */
  async onSettingsPatched(partial: Partial<ReaderSettings>): Promise<void> {
    const updated: ReaderSettings = { ...this.settings(), ...partial };
    this.settings.set(updated);
    this.clearPrefetchCache();
    await this.api.saveSettings(updated).catch(() => {});

    // Запоминаем голос и темп отдельно для текущей открытой книги.
    const book = this.activeBook();
    if (book && (partial.speaker !== undefined || partial.silero_rate !== undefined)) {
      await this.api
        .saveProgress(book.id, this.currentParagraph(), undefined, updated.speaker, updated.silero_rate)
        .catch(() => {});
    }
  }

  /** Скачивает проверенный CC0 ONNX-голос и добавляет его во все списки дикторов. */
  async onOnnxInstall(voiceId: string): Promise<void> {
    this.errorBanner.set(null);
    this.onnxBusyId.set(voiceId);
    this.statusMessage.set(`Скачивание ONNX-голоса ${voiceId} (~63 МБ)...`);
    try {
      const res = await this.api.installOnnxVoice(voiceId);
      this.onnxVoices.set(res.items);
      this.speakers.set(res.speakers);
      this.statusMessage.set(`Голос ${voiceId} установлен и доступен в списке дикторов`);
    } catch (err) {
      this.errorBanner.set((err as Error).message || 'Не удалось скачать ONNX-голос.');
      this.statusMessage.set('');
    } finally {
      this.onnxBusyId.set(null);
    }
  }

  /** Импортирует локальную пару файлов .onnx + .onnx.json пользовательского голоса. */
  async onOnnxImport(payload: OnnxImportPayload): Promise<void> {
    this.errorBanner.set(null);
    this.onnxBusyId.set('__import__');
    this.statusMessage.set(`Импорт ONNX-голоса «${payload.name}»...`);
    try {
      const res = await this.api.importOnnxVoice(
        payload.onnxFile,
        payload.configFile,
        payload.name,
        payload.gender,
      );
      this.onnxVoices.set(res.items);
      this.speakers.set(res.speakers);
      this.statusMessage.set(`Голос «${payload.name}» импортирован`);
    } catch (err) {
      this.errorBanner.set((err as Error).message || 'Ошибка импорта ONNX-голоса.');
      this.statusMessage.set('');
    } finally {
      this.onnxBusyId.set(null);
    }
  }

  /** Загружает 5–15 сек голосовой эталон для CosyVoice 3.0 и обновляет список дикторов. */
  async onStudioVoiceUploaded(payload: StudioVoiceUploadPayload): Promise<void> {
    this.errorBanner.set(null);
    this.studioBusy.set(true);
    this.statusMessage.set(`Загрузка эталона «${payload.name}» и авто-распознавание...`);
    try {
      const res = await this.api.uploadStudioVoice(
        payload.file,
        payload.name,
        payload.gender,
        payload.promptText,
      );
      this.studioVoices.set(res.items);
      this.speakers.set(res.speakers);
      this.statusMessage.set(`Студийный голос «${payload.name}» добавлен`);
    } catch (err) {
      this.errorBanner.set((err as Error).message || 'Не удалось добавить студийный голос.');
      this.statusMessage.set('');
    } finally {
      this.studioBusy.set(false);
    }
  }

  /** Удаляет пользовательский студийный эталон голоса. */
  async onStudioVoiceDeleted(voiceId: string): Promise<void> {
    const res = await this.api.deleteStudioVoice(voiceId);
    this.studioVoices.set(res.items);
    this.speakers.set(res.speakers);
    this.statusMessage.set('Студийный голос удалён');
  }

  /** Выгружает CosyVoice 3.0 из VRAM и GigaAM-v3-CTC из RAM. */
  async onStudioUnloadVram(): Promise<void> {
    const st = await this.api.unloadStudioTts();
    if (st) this.studioStatus.set(st);
    this.statusMessage.set('VRAM освобождена');
  }

  /** Озвучивает тестовую фразу конкретным ONNX-голосом без смены основного диктора. */
  async onOnnxPreview(speakerId: string): Promise<void> {
    const prevSpeaker = this.settings().speaker;
    const sample =
      'Зубы сводит от холода! Вы слышите чистый мужской голос ONNX? Марина Королёва посмотрела в его глаза.';
    if (prevSpeaker === speakerId) {
      await this.onSpeakSample(sample, 'Тест ONNX-голоса');
      return;
    }
    this.errorBanner.set(null);
    if (this.isPlaying()) {
      await this.pausePlayback();
    }
    if (this.api.isAndroid) {
      await SileroReaderNative.startPlayback({
        bookTitle: 'Тест ONNX-голоса',
        chapterTitle: speakerId,
        paragraphs: [sample],
        startIndex: 0,
        speaker: speakerId,
        rate: this.parseRateMultiplier(this.settings().silero_rate),
        pauseMs: 200,
        pauses: this.api.extractPauses(this.settings()),
        dictionary: this.dictionary(),
        dsp: this.api.extractDsp(this.settings()),
        isSample: true,
      }).catch((err) => this.errorBanner.set(String(err)));
      return;
    }
    this.statusMessage.set('Синтез тестовой фразы ONNX...');
    try {
      const blob = await this.api.speakParagraphWindows(sample, {
        ...this.settings(),
        speaker: speakerId,
      });
      const url = URL.createObjectURL(blob);
      const targetAudio = this.sampleAudioEl ?? this.audioEl;
      if (targetAudio) {
        targetAudio.pause();
        targetAudio.onended = () => URL.revokeObjectURL(url);
        targetAudio.onerror = () => URL.revokeObjectURL(url);
        targetAudio.src = url;
        await targetAudio.play();
      } else {
        URL.revokeObjectURL(url);
      }
      this.statusMessage.set('Тест ONNX-голоса воспроизведён');
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  /** Удаляет установленный ONNX-голос и при необходимости откатывает активного диктора на Silero. */
  async onOnnxDelete(voiceId: string): Promise<void> {
    this.errorBanner.set(null);
    this.onnxBusyId.set(voiceId);
    try {
      const res = await this.api.deleteOnnxVoice(voiceId);
      this.onnxVoices.set(res.items);
      this.speakers.set(res.speakers);
      if (this.settings().speaker === `onnx:${voiceId}`) {
        await this.onSettingsPatched({ speaker: 'ru_ekaterina' });
      }
      this.statusMessage.set(`Голос ${voiceId} удалён`);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    } finally {
      this.onnxBusyId.set(null);
    }
  }

  /** Анализирует загруженную запись диктора и сразу применяет извлечённый профиль манеры чтения. */
  async onVoiceStyleAnalyze(ev: { file: File; name: string; switchSpeaker: boolean }): Promise<void> {
    this.errorBanner.set(null);
    this.voiceStyleAnalyzing.set(true);
    this.statusMessage.set('Анализ записи диктора (паузы, F0, EQ)...');
    try {
      const res = await this.api.analyzeVoiceStyle(ev.file, ev.name);
      this.voiceStyles.set(res.items);
      await this.onVoiceStyleApply({ profile: res.profile, switchSpeaker: ev.switchSpeaker });
      this.statusMessage.set(`Профиль «${res.profile.name}» извлечён и применён`);
    } catch (err) {
      this.errorBanner.set((err as Error).message || 'Не удалось проанализировать запись диктора.');
      this.statusMessage.set('');
    } finally {
      this.voiceStyleAnalyzing.set(false);
    }
  }

  /** Применяет сохранённый профиль диктора (паузы, темп, контур F0, EQ и опционально голос Silero). */
  async onVoiceStyleApply(ev: { profile: VoiceStyleProfile; switchSpeaker: boolean }): Promise<void> {
    const patch: Partial<ReaderSettings> = { ...ev.profile.settings };
    if (!ev.switchSpeaker) {
      delete patch.speaker;
    }
    await this.onSettingsPatched(patch);
    this.statusMessage.set(`Применён стиль «${ev.profile.name}»`);
  }

  /** Импортирует JSON-профиль диктора (например, снятый на Windows для Android) и применяет его. */
  async onVoiceStyleImport(ev: { profile: VoiceStyleProfile; switchSpeaker: boolean }): Promise<void> {
    const items = this.api.importVoiceStyleLocally(ev.profile);
    this.voiceStyles.set(items);
    await this.onVoiceStyleApply(ev);
  }

  /** Удаляет профиль манеры диктора из сохранённого списка. */
  async onVoiceStyleDelete(styleId: string): Promise<void> {
    try {
      const items = await this.api.deleteVoiceStyle(styleId);
      this.voiceStyles.set(items);
      if (this.settings().eq_preset === `voice_style:${styleId}`) {
        await this.onSettingsPatched({
          eq_preset: 'custom',
          narrative_contour_st: [0, 0, 0, 0, 0],
        });
      }
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  /** Устанавливает или сбрасывает таймер сна (работает и на Windows, и в нативном Android-фоне). */
  async onSleepModeChanged(mode: SleepTimerMode): Promise<void> {
    this.sleepMode.set(mode);
    if (this.sleepInterval) {
      clearInterval(this.sleepInterval);
      this.sleepInterval = null;
    }

    let minutes = 0;
    let stopAfter = -1;

    if (mode === 'off') {
      this.sleepDeadlineMs = 0;
      this.sleepStopAfterParagraph = -1;
      this.sleepRemainingSec.set(0);
    } else if (mode === 'chapter') {
      const book = this.activeBook();
      const chIdx = book?.paragraphs[this.currentParagraph()]?.chapter_index ?? 0;
      stopAfter = book?.chapters[chIdx]?.end_paragraph ?? -1;
      this.sleepDeadlineMs = 0;
      this.sleepStopAfterParagraph = stopAfter;
      this.sleepRemainingSec.set(0);
    } else {
      minutes = Number(mode);
      this.sleepDeadlineMs = Date.now() + minutes * 60_000;
      this.sleepStopAfterParagraph = -1;
      this.sleepRemainingSec.set(minutes * 60);
      this.sleepInterval = setInterval(() => {
        const rem = Math.max(0, Math.ceil((this.sleepDeadlineMs - Date.now()) / 1000));
        this.sleepRemainingSec.set(rem);
        if (rem <= 0) {
          if (this.sleepInterval) clearInterval(this.sleepInterval);
          this.sleepInterval = null;
          this.sleepMode.set('off');
          if (!this.api.isAndroid && this.isPlaying()) {
            this.pausePlayback();
            this.statusMessage.set('Таймер сна: воспроизведение остановлено');
          }
        }
      }, 1000);
    }

    if (this.api.isAndroid) {
      await SileroReaderNative.setSleepTimer({ minutes, stopAfterParagraph: stopAfter }).catch(() => {});
    }
  }

  /** Сохраняет обновлённый словарь произношения. */
  async onDictionarySaved(entries: Record<string, string>): Promise<void> {
    const saved = await this.api.saveDictionary(entries);
    this.dictionary.set(saved);
    this.clearPrefetchCache();
    this.statusMessage.set('Словарь сохранён');
  }

  /** Пакетно запрашивает актуальные ударения движка для слов, найденных сканером книги. */
  readonly previewScannedWords = (words: string[]): Promise<Record<string, SurnamePreviewInfo>> =>
    this.api.previewScannedNames(words, this.dictionary());

  /** Сохраняет персональный список фамилий и мгновенно обновляет озвучку без пересборки APK. */
  async onPersonalSurnamesSaved(entries: PersonalSurnameEntry[]): Promise<void> {
    this.errorBanner.set(null);
    try {
      const saved = await this.api.savePersonalSurnames(entries);
      this.personalSurnames.set(saved);
      this.clearPrefetchCache();
      this.statusMessage.set(`Персональные фамилии сохранены (${saved.length})`);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  // ============================================================================
  // Логика нового раздела «Аудиоспектакль» (сканирование, переключение, роли)
  // ============================================================================

  /** Сканирует открытую книгу, расставляет голосовые метки ролей и сохраняет сценарий. */
  async onDramaScanRequested(autoEnable = false): Promise<void> {
    const book = this.activeBook();
    if (!book) return;
    this.errorBanner.set(null);
    this.dramaScanning.set(true);
    this.statusMessage.set('Сканирование книги для аудиоспектакля...');

    try {
      const prevEnabled = autoEnable || Boolean(this.dramaScript()?.enabled);
      const scanned = scanBookForAudioDrama(
        book,
        this.speakers(),
        this.settings().speaker,
        this.settings().silero_rate,
        prevEnabled,
      );
      const saved = await this.api.saveDramaScript(scanned);
      this.dramaScript.set(saved);
      this.clearPrefetchCache();

      const charsCount = saved.characters.length;
      const paraCount = Object.keys(saved.assignments).length;
      this.statusMessage.set(
        `Аудиоспектакль: найдено ${charsCount} ролей в ${paraCount} диалогах`,
      );

      if (this.isPlaying() && saved.enabled) {
        await this.restartPlaybackPreservingPosition();
      }
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    } finally {
      this.dramaScanning.set(false);
    }
  }

  /** Включает или выключает режим «Аудиоспектакль» отдельной кнопкой без потери позиции чтения. */
  async onDramaToggled(nextEnabled: boolean): Promise<void> {
    const book = this.activeBook();
    if (!book) return;
    const current = this.dramaScript();

    // Если сценарий ещё не создан и пользователь нажал «Включить» — сразу сканируем и включаем.
    if (!current) {
      if (nextEnabled) {
        await this.onDramaScanRequested(true);
      }
      return;
    }

    const updated: AudioDramaScript = {
      ...current,
      enabled: nextEnabled,
      updated_at: new Date().toISOString(),
    };
    this.dramaScript.set(updated);
    this.clearPrefetchCache();
    await this.api.saveDramaScript(updated).catch(() => {});
    this.statusMessage.set(
      nextEnabled ? 'Режим «Аудиоспектакль» включён' : 'Режим «Аудиоспектакль» выключен (один голос)',
    );

    if (this.isPlaying()) {
      await this.restartPlaybackPreservingPosition();
    }
  }

  /** Быстрое переключение режима аудиоспектакля из нижней панели плеера. */
  async onDramaQuickToggled(): Promise<void> {
    await this.onDramaToggled(!this.isDramaActive());
  }

  /** Сохраняет изменения ролей, голосов или ручных меток из вкладки «Спектакль». */
  async onDramaScriptUpdated(updated: AudioDramaScript): Promise<void> {
    this.dramaScript.set(updated);
    this.clearPrefetchCache();
    await this.api.saveDramaScript(updated).catch((err) => {
      this.errorBanner.set((err as Error).message);
    });
    if (this.isPlaying() && updated.enabled) {
      await this.restartPlaybackPreservingPosition();
    }
  }

  /** Удаляет сохранённый сценарий аудиоспектакля текущей книги. */
  async onDramaDeleted(): Promise<void> {
    const book = this.activeBook();
    if (!book) return;
    const wasEnabled = this.isDramaActive();
    this.dramaScript.set(null);
    this.clearPrefetchCache();
    await this.api.deleteDramaScript(book.id).catch(() => {});
    this.statusMessage.set('Сценарий аудиоспектакля сброшен');
    if (this.isPlaying() && wasEnabled) {
      await this.restartPlaybackPreservingPosition();
    }
  }

  /** Быстро переназначает роль одного абзаца по клику на цветной бейдж в читалке. */
  async onDramaParagraphRoleAssigned(ev: { paragraphIndex: number; characterId: string }): Promise<void> {
    const sc = this.dramaScript();
    if (!sc) return;
    const updated = reassignParagraphRole(sc, ev.paragraphIndex, ev.characterId);
    await this.onDramaScriptUpdated(updated);
  }

  /** Переход к выбранному абзацу в читалке прямо из редактора меток аудиоспектакля. */
  async onDramaJumpToParagraph(paragraphIndex: number): Promise<void> {
    this.activeTab.set('reader');
    await this.onParagraphSelected(paragraphIndex);
  }

  /** Сохраняет настройки подключения LLM-режиссёра на Windows. */
  async onLlmConfigSaved(cfg: LlmDirectorConfig): Promise<void> {
    this.llmConfig.set(cfg);
    await this.api.saveLlmDirectorConfig(cfg).catch(() => {});
  }

  /** Проверяет соединение с сервером LLM и подгружает список доступных моделей. */
  async onLlmTestRequested(cfg: LlmDirectorConfig): Promise<void> {
    this.llmTesting.set(true);
    this.llmTestMessage.set('');
    try {
      const res = await this.api.testLlmDirector(cfg);
      this.llmTestOk.set(res.ok);
      this.llmTestMessage.set(res.message);
      this.llmModels.set(res.models);
    } catch (err) {
      this.llmTestOk.set(false);
      this.llmTestMessage.set((err as Error).message || 'Ошибка проверки соединения.');
    } finally {
      this.llmTesting.set(false);
    }
  }

  /** Запускает фоновую LLM-разметку ролей и эмоций с опросом прогресса. */
  async onLlmAnnotateRequested(req: LlmRunRequest): Promise<void> {
    const book = this.activeBook();
    if (!book || this.api.isAndroid) return;
    this.errorBanner.set(null);
    this.llmConfig.set(req.config);

    // Если сценария ещё нет — сначала делаем мгновенное базовое офлайн-сканирование,
    // чтобы LLM получил уже разбитые реплики и имена персонажей (экономия токенов).
    if (!this.dramaScript()) {
      await this.onDramaScanRequested(true);
    }

    try {
      const jobId = await this.api.startLlmAnnotate(book.id, req.chapterIndex, req.config);
      if (this.llmPollTimer) clearInterval(this.llmPollTimer);

      const poll = async () => {
        try {
          const st = await this.api.getLlmJobStatus(jobId);
          this.llmJob.set(st);
          if (st.status === 'done') {
            if (this.llmPollTimer) {
              clearInterval(this.llmPollTimer);
              this.llmPollTimer = null;
            }
            if (st.script) {
              this.dramaScript.set(st.script);
              this.clearPrefetchCache();
            }
            this.statusMessage.set(
              `LLM-режиссёр: обновлено ${st.updated_segments} сегментов (пропущено ${st.skipped_prose} абз. прозы)`,
            );
          } else if (st.status === 'error') {
            if (this.llmPollTimer) {
              clearInterval(this.llmPollTimer);
              this.llmPollTimer = null;
            }
            if (st.error) this.errorBanner.set(st.error);
          }
        } catch {
          if (this.llmPollTimer) {
            clearInterval(this.llmPollTimer);
            this.llmPollTimer = null;
          }
        }
      };

      await poll();
      this.llmPollTimer = setInterval(poll, 800);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  /** Пробная озвучка реплики персонажа или многоголосого абзаца без потери позиции книги. */
  async onDramaPreviewRequested(req: DramaPreviewRequest): Promise<void> {
    if (req.segments.length === 0) return;
    this.errorBanner.set(null);

    if (this.isPlaying()) {
      await this.pausePlayback();
    }

    if (this.api.isAndroid) {
      const pauseMs = Math.max(0, Math.min(600, Math.round(req.speakerSwitchPauseMs || 140)));
      const tagged = req.segments
        .map((s, idx) => {
          const hasEmo = s.emotion && s.emotion !== 'neutral';
          const customPause = idx > 0 && pauseMs !== 140;
          if (hasEmo) {
            return `[[v:${s.speaker}:${customPause ? pauseMs : ''}:${s.emotion}]]${s.text}`;
          }
          return customPause ? `[[v:${s.speaker}:${pauseMs}]]${s.text}` : `[[v:${s.speaker}]]${s.text}`;
        })
        .join(' ');
      await SileroReaderNative.startPlayback({
        bookTitle: 'Аудиоспектакль',
        chapterTitle: req.label,
        paragraphs: [tagged],
        startIndex: 0,
        speaker: req.segments[0].speaker,
        rate: this.parseRateMultiplier(req.segments[0].silero_rate || this.settings().silero_rate),
        pauseMs: 200,
        pauses: this.api.extractPauses(this.settings()),
        dictionary: this.dictionary(),
        dsp: this.api.extractDsp(this.settings()),
        isSample: true,
      }).catch((err) => this.errorBanner.set(String(err)));
      return;
    }

    this.statusMessage.set(`Озвучка: ${req.label}...`);
    try {
      const combinedText = req.segments.map((s) => s.text).join(' ');
      const blob = await this.api.speakParagraphWindows(
        combinedText,
        this.settings(),
        req.segments,
        req.speakerSwitchPauseMs,
      );
      const url = URL.createObjectURL(blob);
      const targetAudio = this.sampleAudioEl ?? this.audioEl;
      if (targetAudio) {
        targetAudio.pause();
        targetAudio.onended = () => URL.revokeObjectURL(url);
        targetAudio.onerror = () => URL.revokeObjectURL(url);
        targetAudio.src = url;
        await targetAudio.play();
      } else {
        URL.revokeObjectURL(url);
      }
      this.statusMessage.set(`Прослушано: ${req.label}`);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  /** Перезапускает текущее воспроизведение с сохранённого абзаца после смены режима спектакля. */
  private async restartPlaybackPreservingPosition(): Promise<void> {
    const idx = this.currentParagraph();
    if (this.api.isAndroid) {
      await this.startAndroidPlaybackFrom(idx);
    } else {
      this.startWindowsPlaybackFrom(idx);
    }
  }

  /** Формирует массив абзацев для Android с метками типа блока [[b:type:mode]] и ролей [[v:speaker_id]]. */
  private buildAndroidParagraphs(book: ParsedBookData): string[] {
    const script = this.dramaScript();
    return book.paragraphs.map((p, idx) =>
      this.formatAndroidParagraph(p, book.paragraphs[idx + 1] ?? null, script),
    );
  }

  /** Кодирует один абзац для Android: добавляет префикс [[b:...]] для стихов/эпиграфов/цитат и [[v:...]] для спектакля. */
  private formatAndroidParagraph(
    p: BookParagraph,
    next: BookParagraph | null,
    script: AudioDramaScript | null,
  ): string {
    const body = script?.enabled
      ? buildTaggedParagraphForAndroid(p.text, script.assignments[String(p.index)], script)
      : p.text;
    const bt: ParagraphBlockType = p.block_type || (p.is_title ? 'title' : 'prose');
    if (bt === 'prose') {
      return body;
    }
    const nextBt: ParagraphBlockType = next ? next.block_type || (next.is_title ? 'title' : 'prose') : 'prose';
    const sameGroup = Boolean(p.group_id && next?.group_id && p.group_id === next.group_id);
    let mode = 'end';
    if (bt === 'poem') {
      if (sameGroup && nextBt === 'poem' && !p.stanza_end) {
        mode = 'cont';
      } else if (sameGroup && p.stanza_end) {
        mode = 'stanza';
      } else {
        mode = 'end';
      }
    } else if (bt === 'epigraph' || bt === 'cite') {
      mode = sameGroup && nextBt === bt ? 'cont' : 'end';
    }
    return `[[b:${bt}:${mode}]]${body}`;
  }

  /** Вычисляет художественную паузу после абзаца (синхронно с backend/intonation.py и Android). */
  private computeInterParagraphPauseMs(p: BookParagraph, next: BookParagraph | null): number {
    const base = Math.max(0, this.settings().paragraph_pause_ms);
    const bt: ParagraphBlockType = p.block_type || (p.is_title ? 'title' : 'prose');
    const nextBt: ParagraphBlockType = next ? next.block_type || (next.is_title ? 'title' : 'prose') : 'prose';
    const sameGroup = Boolean(p.group_id && next?.group_id && p.group_id === next.group_id);

    if (bt === 'title') {
      return Math.max(Math.round(base * 1.45), 560);
    }
    if (bt === 'poem') {
      if (sameGroup && nextBt === 'poem' && !p.stanza_end) {
        return Math.max(120, Math.min(210, Math.round(base * 0.45)));
      }
      if (sameGroup && p.stanza_end) {
        return Math.max(base + 160, 480);
      }
      return Math.max(Math.round(base * 1.5), 580);
    }
    if (bt === 'epigraph' || bt === 'cite') {
      if (sameGroup && nextBt === bt) {
        return Math.max(180, Math.round(base * 0.78));
      }
      return Math.max(Math.round(base * 1.5), 580);
    }
    return base;
  }

  /** Запускает нативный Android Foreground Service с указанного абзаца. */
  private async startAndroidPlaybackFrom(startIdx: number): Promise<void> {
    const book = this.activeBook();
    if (!book) return;
    const chIdx = book.paragraphs[startIdx]?.chapter_index ?? 0;
    const chTitle = book.chapters[chIdx]?.title || 'Чтение книги';
    const script = this.dramaScript();
    const defaultSpeaker = script?.enabled ? script.narrator_speaker : this.settings().speaker;
    const defaultRate = script?.enabled ? script.narrator_rate : this.settings().silero_rate;
    this.statusMessage.set(
      script?.enabled ? 'Фоновая озвучка Android (Аудиоспектакль)...' : 'Фоновая озвучка Android...',
    );
    try {
      await SileroReaderNative.startPlayback({
        bookTitle: book.title,
        chapterTitle: chTitle,
        paragraphs: this.buildAndroidParagraphs(book),
        startIndex: startIdx,
        speaker: defaultSpeaker,
        rate: this.parseRateMultiplier(defaultRate),
        pauseMs: this.settings().paragraph_pause_ms,
        pauses: this.api.extractPauses(this.settings()),
        dictionary: this.dictionary(),
        dsp: this.api.extractDsp(this.settings()),
      });
      this.isPlaying.set(true);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  /** Переключает воспроизведение / паузу для текущей книги. */
  async onTogglePlay(): Promise<void> {
    const book = this.activeBook();
    if (!book) return;

    if (this.isPlaying()) {
      await this.pausePlayback();
      return;
    }

    this.errorBanner.set(null);
    if (this.api.isAndroid) {
      // На Android делегируем озвучивание в Foreground Service (продолжит играть с выключенным экраном).
      await this.startAndroidPlaybackFrom(this.currentParagraph());
      return;
    }

    this.startWindowsPlaybackFrom(this.currentParagraph());
  }

  /** Шаг на предыдущий/следующий абзац или главу. */
  stepParagraph(delta: number): void {
    this.onParagraphSelected(this.currentParagraph() + delta);
  }

  stepChapter(delta: number): void {
    const book = this.activeBook();
    if (!book || book.chapters.length === 0) return;
    const curCh = book.paragraphs[this.currentParagraph()]?.chapter_index ?? 0;
    const targetCh = Math.max(0, Math.min(book.chapters.length - 1, curCh + delta));
    this.onParagraphSelected(book.chapters[targetCh].start_paragraph);
  }

  /** Пробная озвучка короткой фразы прямо из вкладки «Эквалайзер и эффекты». */
  async onTestVoice(): Promise<void> {
    const sample =
      'Внимание! Ты слышишь живую интонацию? Почему голос звучит так естественно? Невероятно?! Наступила тишина…';
    await this.onSpeakSample(sample, 'Тест интонации и голоса');
  }

  /** Озвучивает произвольный короткий пример (проверка голоса или ударения фамилии) без потери позиции книги. */
  async onSpeakSample(sample: string, chapterLabel = 'Проверка произношения'): Promise<void> {
    this.errorBanner.set(null);

    if (this.isPlaying()) {
      await this.pausePlayback();
    }

    if (this.api.isAndroid) {
      await SileroReaderNative.startPlayback({
        bookTitle: 'Проверка произношения',
        chapterTitle: chapterLabel,
        paragraphs: [sample],
        startIndex: 0,
        speaker: this.settings().speaker,
        rate: this.parseRateMultiplier(this.settings().silero_rate),
        pauseMs: 200,
        pauses: this.api.extractPauses(this.settings()),
        dictionary: this.dictionary(),
        dsp: this.api.extractDsp(this.settings()),
        isSample: true,
      }).catch((err) => this.errorBanner.set(String(err)));
      return;
    }

    this.statusMessage.set('Синтез тестовой фразы...');
    try {
      const blob = await this.api.speakParagraphWindows(sample, this.settings());
      const url = URL.createObjectURL(blob);
      const targetAudio = this.sampleAudioEl ?? this.audioEl;
      if (targetAudio) {
        targetAudio.pause();
        targetAudio.onended = () => URL.revokeObjectURL(url);
        targetAudio.onerror = () => URL.revokeObjectURL(url);
        targetAudio.src = url;
        await targetAudio.play();
      } else {
        URL.revokeObjectURL(url);
      }
      this.statusMessage.set('Пример воспроизведён');
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  /** Запускает экспорт выбранной главы или всей книги в M4B (с главами и обложкой) или WAV. */
  async onExportRequested(req: ExportRequestPayload): Promise<void> {
    const book = this.activeBook();
    if (!book) return;
    this.errorBanner.set(null);
    const { chapterIndex, format } = req;

    if (this.api.isAndroid) {
      this.androidExportPaused = false;
      this.androidExportCancelled = false;
      const targets =
        chapterIndex === null ? book.chapters : book.chapters.filter((c) => c.index === chapterIndex);
      const total = targets.reduce((acc, c) => acc + c.paragraph_count, 0);
      const script = this.dramaScript();
      const exportSpeaker = script?.enabled ? script.narrator_speaker : this.settings().speaker;
      const exportTitle = script?.enabled ? `${book.title} (Спектакль)` : book.title;
      let outDir = 'Music/reederFB';

      this.exportJob.set({
        job_id: 'android',
        status: 'running',
        done: 0,
        total,
        current_chapter: targets[0]?.title || '',
        output_dir: outDir,
        files: [],
        error: null,
      });

      if (format === 'm4b') {
        let progressRemove: (() => Promise<void>) | null = null;
        try {
          const sub = await SileroReaderNative.addListener('exportProgress', (ev) => {
            this.exportJob.update((j) =>
              j ? { ...j, done: ev.done, total: ev.total || total, current_chapter: ev.currentChapter } : j,
            );
          });
          progressRemove = sub.remove;

          const chaptersPayload = targets.map((ch) => {
            const slice = book.paragraphs.slice(ch.start_paragraph, ch.end_paragraph + 1);
            return {
              title: ch.title,
              paragraphs: slice.map((p, i) => this.formatAndroidParagraph(p, slice[i + 1] ?? null, script)),
            };
          });

          const res = await SileroReaderNative.exportBookM4b({
            bookTitle:
              chapterIndex !== null && targets.length === 1
                ? `${exportTitle} — ${targets[0].title}`
                : exportTitle,
            author: book.author || 'Неизвестный автор',
            coverDataUrl: book.cover_data_url,
            chapters: chaptersPayload,
            speaker: exportSpeaker,
            pauseMs: this.settings().paragraph_pause_ms,
            pauses: this.api.extractPauses(this.settings()),
            dictionary: this.dictionary(),
            dsp: this.api.extractDsp(this.settings()),
            bitrateKbps: 96,
          });
          if (res.cancelled || this.androidExportCancelled) {
            this.exportJob.update((j) =>
              j
                ? {
                    ...j,
                    status: 'cancelled',
                    status_detail: 'Экспорт отменён пользователем',
                  }
                : j,
            );
            return;
          }
          outDir = res.path.split('/').slice(0, -1).join('/') || outDir;
          this.exportJob.update((j) =>
            j
              ? {
                  ...j,
                  status: 'done',
                  done: total,
                  output_dir: outDir,
                  files: [
                    {
                      name: res.path.split('/').pop() || 'audiobook.m4b',
                      chapter_title: `Аудиокнига M4B (${res.chapterCount} гл.)`,
                      duration: res.duration,
                      full_path: res.path,
                    },
                  ],
                }
              : j,
          );
        } catch (err) {
          this.exportJob.update((j) => (j ? { ...j, status: 'error', error: String(err) } : j));
        } finally {
          await progressRemove?.().catch(() => {});
        }
        return;
      }

      // Экспорт WAV по главам на Android.
      const files: ExportJobStatus['files'] = [];
      let done = 0;
      try {
        for (let idx = 0; idx < targets.length; idx++) {
          const ch = targets[idx];
          while (this.androidExportPaused && !this.androidExportCancelled) {
            await new Promise((r) => setTimeout(r, 250));
          }
          if (this.androidExportCancelled) {
            this.exportJob.update((j) =>
              j ? { ...j, status: 'cancelled', status_detail: 'Экспорт отменён пользователем', files: [...files] } : j,
            );
            return;
          }
          this.exportJob.update((j) => (j ? { ...j, current_chapter: ch.title } : j));
          const slice = book.paragraphs.slice(ch.start_paragraph, ch.end_paragraph + 1);
          const chParas = slice.map((p, i) => this.formatAndroidParagraph(p, slice[i + 1] ?? null, script));
          const res = await SileroReaderNative.exportChapterWav({
            bookTitle: exportTitle,
            chapterTitle: ch.title,
            chapterIndex: ch.index,
            paragraphs: chParas,
            speaker: exportSpeaker,
            pauseMs: this.settings().paragraph_pause_ms,
            pauses: this.api.extractPauses(this.settings()),
            dictionary: this.dictionary(),
            dsp: this.api.extractDsp(this.settings()),
            resetFlags: idx === 0,
          });
          if (res.cancelled || this.androidExportCancelled) {
            this.exportJob.update((j) =>
              j ? { ...j, status: 'cancelled', status_detail: 'Экспорт отменён пользователем', files: [...files] } : j,
            );
            return;
          }
          done += ch.paragraph_count;
          outDir = res.path.split('/').slice(0, -1).join('/') || outDir;
          files.push({
            name: res.path.split('/').pop() || `chapter_${ch.index + 1}.wav`,
            chapter_title: ch.title,
            duration: res.duration,
            full_path: res.path,
          });
          this.exportJob.update((j) => (j ? { ...j, done, output_dir: outDir, files: [...files] } : j));
        }
        this.exportJob.update((j) => (j ? { ...j, status: 'done' } : j));
      } catch (err) {
        this.exportJob.update((j) => (j ? { ...j, status: 'error', error: String(err) } : j));
      }
      return;
    }

    try {
      const jobId = await this.api.startExportWindows(
        book.id,
        chapterIndex,
        this.settings(),
        this.isDramaActive(),
        format,
        req.qualityProfile || 'fast',
        req.asrVerifyMode || 'fast',
      );
      if (this.exportPollTimer) clearInterval(this.exportPollTimer);
      const poll = async () => {
        try {
          const st = await this.api.getExportStatusWindows(jobId);
          this.exportJob.set(st);
          const isFinal = st.status === 'done' || st.status === 'error' || st.status === 'cancelled';
          if (isFinal && this.exportPollTimer) {
            clearInterval(this.exportPollTimer);
            this.exportPollTimer = null;
          }
        } catch {
          if (this.exportPollTimer) {
            clearInterval(this.exportPollTimer);
            this.exportPollTimer = null;
          }
        }
      };
      await poll();
      this.exportPollTimer = setInterval(poll, 700);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  /** Ставит активный экспорт на паузу (Windows и Android). */
  async onExportPauseRequested(): Promise<void> {
    const job = this.exportJob();
    if (!job || job.status !== 'running') return;
    if (this.api.isAndroid) {
      this.androidExportPaused = true;
      await SileroReaderNative.pauseExport();
      this.exportJob.update((j) => (j ? { ...j, status: 'paused', status_detail: 'На паузе' } : j));
      return;
    }
    try {
      await this.api.pauseExportWindows(job.job_id);
      const st = await this.api.getExportStatusWindows(job.job_id);
      this.exportJob.set(st);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  /** Возобновляет приостановленный экспорт (Windows и Android). */
  async onExportResumeRequested(): Promise<void> {
    const job = this.exportJob();
    if (!job || job.status !== 'paused') return;
    if (this.api.isAndroid) {
      this.androidExportPaused = false;
      await SileroReaderNative.resumeExport();
      this.exportJob.update((j) => (j ? { ...j, status: 'running', status_detail: 'Возобновлено' } : j));
      return;
    }
    try {
      await this.api.resumeExportWindows(job.job_id);
      const st = await this.api.getExportStatusWindows(job.job_id);
      this.exportJob.set(st);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  /** Отменяет текущий или приостановленный экспорт (Windows и Android). */
  async onExportCancelRequested(): Promise<void> {
    const job = this.exportJob();
    if (!job || (job.status !== 'running' && job.status !== 'paused')) return;
    if (this.api.isAndroid) {
      this.androidExportCancelled = true;
      this.androidExportPaused = false;
      this.exportJob.update((j) =>
        j ? { ...j, status: 'cancelling', status_detail: 'Остановка экспорта...' } : j,
      );
      await SileroReaderNative.cancelExport();
      return;
    }
    try {
      this.exportJob.update((j) =>
        j ? { ...j, status: 'cancelling', status_detail: 'Отмена экспорта...' } : j,
      );
      await this.api.cancelExportWindows(job.job_id);
      const st = await this.api.getExportStatusWindows(job.job_id);
      this.exportJob.set(st);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  // ============================================================================
  // Внутренний конвейер бесшовного воспроизведения на Windows (с предзагрузкой)
  // ============================================================================

  private async startWindowsPlaybackFrom(startIndex: number): Promise<void> {
    const book = this.activeBook();
    if (!book || !this.audioEl) return;

    const token = ++this.playToken;
    this.isPlaying.set(true);
    this.registerWebMediaSession(book);

    for (let idx = startIndex; idx < book.paragraphs.length; idx++) {
      if (token !== this.playToken) return;

      this.currentParagraph.set(idx);
      this.api.saveProgress(book.id, idx).catch(() => {});
      this.syncLibraryProgress(book.id, idx);

      const paraText = book.paragraphs[idx].text;

      // Разделители сцен из одних символов («***», «* * *», «---», «...») без букв и цифр
      // НЕ отправляем на синтез и не останавливаем плеер — делаем короткую художественную паузу и идём дальше.
      if (!this.isSpeakableParagraph(paraText)) {
        const nextSpeakable = this.findNextSpeakableIndex(book, idx + 1);
        if (nextSpeakable >= 0) {
          this.ensurePrefetched(nextSpeakable, book.paragraphs[nextSpeakable].text);
        }
        this.statusMessage.set('Переход сцены...');
        const scenePauseMs = Math.max(450, Math.min(1200, Math.max(this.settings().paragraph_pause_ms, 250) * 2));
        await new Promise((r) => setTimeout(r, scenePauseMs));
        if (token !== this.playToken) return;
        continue;
      }

      // Предзагружаем ближайший следующий произносимый абзац параллельно с воспроизведением текущего.
      const nextSpeakable = this.findNextSpeakableIndex(book, idx + 1);
      if (nextSpeakable >= 0) {
        this.ensurePrefetched(nextSpeakable, book.paragraphs[nextSpeakable].text);
      }

      this.statusMessage.set('Озвучка Silero v5...');
      let audioUrl: string;
      try {
        audioUrl = await this.ensurePrefetched(idx, paraText);
      } catch (err) {
        const msg = (err as Error).message || '';
        // Если бэкенд отфильтровал декоративный фрагмент как пустой — не прерываем чтение книги.
        if (msg.includes('Пустой фрагмент')) {
          if (token !== this.playToken) return;
          const scenePauseMs = Math.max(400, this.settings().paragraph_pause_ms);
          await new Promise((r) => setTimeout(r, scenePauseMs));
          continue;
        }
        if (token === this.playToken) {
          this.errorBanner.set(msg);
          this.isPlaying.set(false);
          this.statusMessage.set('');
        }
        return;
      }

      if (token !== this.playToken) return;
      this.statusMessage.set('Воспроизведение');

      const finished = await this.playUrlAndWait(audioUrl, token);
      if (!finished || token !== this.playToken) return;

      // Проверяем режим таймера сна «до конца главы» после окончания текущего абзаца.
      if (this.sleepStopAfterParagraph >= 0 && idx >= this.sleepStopAfterParagraph) {
        this.sleepStopAfterParagraph = -1;
        this.sleepMode.set('off');
        this.isPlaying.set(false);
        this.statusMessage.set('Таймер сна: глава дочитана');
        return;
      }

      // Пауза между абзацами с учётом поэтического ритма (<poem>), строф и заголовков.
      const pauseMs = this.computeInterParagraphPauseMs(
        book.paragraphs[idx],
        book.paragraphs[idx + 1] ?? null,
      );
      if (pauseMs > 0) {
        await new Promise((r) => setTimeout(r, pauseMs));
      }
    }

    if (token === this.playToken) {
      this.isPlaying.set(false);
      this.statusMessage.set('Книга дочитана до конца');
    }
  }

  /** Проверяет, содержит ли абзац хотя бы одну букву или цифру для озвучивания (отсекает «***», «---», «...»). */
  private isSpeakableParagraph(text: string): boolean {
    return /[A-Za-zА-Яа-яЁё0-9]/.test(text || '');
  }

  /** Ищет индекс ближайшего произносимого абзаца начиная с fromIndex (или -1, если до конца таких нет). */
  private findNextSpeakableIndex(book: ParsedBookData, fromIndex: number): number {
    for (let i = fromIndex; i < book.paragraphs.length; i++) {
      if (this.isSpeakableParagraph(book.paragraphs[i].text)) {
        return i;
      }
    }
    return -1;
  }

  private ensurePrefetched(index: number, text: string): Promise<string> {
    const cached = this.prefetchCache.get(index);
    if (cached) return cached;

    const book = this.activeBook();
    const para = book?.paragraphs[index];
    const blockType: ParagraphBlockType = para?.block_type || (para?.is_title ? 'title' : 'prose');
    const stanzaEnd = Boolean(para?.stanza_end);

    const script = this.dramaScript();
    const dramaSegments = resolveDramaSegmentsForWindows(index, text, script);
    const switchPauseMs = script?.speaker_switch_pause_ms ?? 140;

    const promise = this.api
      .speakParagraphWindows(text, this.settings(), dramaSegments, switchPauseMs, blockType, stanzaEnd)
      .then((blob) => {
        const url = URL.createObjectURL(blob);
        this.objectUrls.push(url);
        return url;
      });
    this.prefetchCache.set(index, promise);

    // Ограничиваем размер кэша в памяти, чтобы не расходовать лишний RAM.
    if (this.prefetchCache.size > 8) {
      const oldestKey = this.prefetchCache.keys().next().value;
      if (oldestKey !== undefined) this.prefetchCache.delete(oldestKey);
    }
    return promise;
  }

  private playUrlAndWait(url: string, token: number): Promise<boolean> {
    return new Promise((resolve) => {
      const audio = this.audioEl;
      if (!audio) {
        resolve(false);
        return;
      }
      audio.onended = () => resolve(token === this.playToken);
      audio.onerror = () => resolve(false);
      audio.src = url;
      audio.play().catch(() => resolve(false));
    });
  }

  private async pausePlayback(): Promise<void> {
    this.playToken++;
    this.isPlaying.set(false);
    this.statusMessage.set('Пауза');
    if (this.api.isAndroid) {
      await SileroReaderNative.pausePlayback().catch(() => {});
    } else if (this.audioEl) {
      this.audioEl.pause();
    }
  }

  private stopPlayback(): void {
    this.playToken++;
    this.isPlaying.set(false);
    this.clearPrefetchCache();
    if (this.api.isAndroid) {
      SileroReaderNative.stopPlayback().catch(() => {});
    } else if (this.audioEl) {
      this.audioEl.pause();
      this.audioEl.src = '';
    }
  }

  private clearPrefetchCache(): void {
    this.prefetchCache.clear();
    const activeSrc = this.audioEl?.src || '';
    const kept: string[] = [];
    for (const url of this.objectUrls) {
      // Не отзываем blob-URL, который прямо сейчас воспроизводится в плеере.
      if (activeSrc && activeSrc === url) {
        kept.push(url);
      } else {
        URL.revokeObjectURL(url);
      }
    }
    this.objectUrls = kept;
  }

  private syncLibraryProgress(bookId: string, currentParagraph: number): void {
    this.library.update((list) =>
      list.map((b) => (b.id === bookId ? { ...b, current_paragraph: currentParagraph } : b)),
    );
  }

  private parseRateMultiplier(rate: string): number {
    if (rate === 'slow') return 0.85;
    if (rate === '90%') return 0.9;
    if (rate === '110%') return 1.1;
    if (rate === 'fast') return 1.2;
    return 1.0;
  }

  private registerWebMediaSession(book: ParsedBookData): void {
    if (typeof navigator === 'undefined' || !('mediaSession' in navigator)) return;
    navigator.mediaSession.metadata = new MediaMetadata({
      title: book.title,
      artist: book.author,
      album: 'reederFB (Silero v5 MIT)',
    });
    navigator.mediaSession.setActionHandler('play', () => {
      if (!this.isPlaying()) this.onTogglePlay();
    });
    navigator.mediaSession.setActionHandler('pause', () => {
      if (this.isPlaying()) this.pausePlayback();
    });
    navigator.mediaSession.setActionHandler('previoustrack', () => this.stepParagraph(-1));
    navigator.mediaSession.setActionHandler('nexttrack', () => this.stepParagraph(1));
  }
}
