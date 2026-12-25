/**
 * Корневой компонент-оркестратор отдельного приложения «Редактор общего словаря reederFB».
 * Координирует работу независимых компонентов (панель инструментов, список слов,
 * визуальный редактор слова, проверка фразы, редактор словаря замен).
 */

import { Component, OnInit, inject, signal } from '@angular/core';
import { BookScannerComponent } from './components/book-scanner/book-scanner.component';
import { HomographsEditorComponent } from './components/homographs-editor/homographs-editor.component';
import { PhraseTesterComponent } from './components/phrase-tester/phrase-tester.component';
import { ReplacementsEditorComponent } from './components/replacements-editor/replacements-editor.component';
import {
  SurnameDraftSeed,
  SurnamesEditorComponent,
} from './components/surnames-editor/surnames-editor.component';
import { ToolbarComponent } from './components/toolbar/toolbar.component';
import { WordEditorComponent } from './components/word-editor/word-editor.component';
import { WordListComponent } from './components/word-list/word-list.component';
import {
  BookScanResponse,
  EditorTab,
  EngineStatus,
  HomographItem,
  HomographsStats,
  NeuralSuggestion,
  PhraseAnalyzeResponse,
  PhraseTokenInfo,
  PronunciationDictItem,
  ScannedNameItem,
  ScannerLibraryBook,
  SpeakerOption,
  StressDictStats,
  StressFilterMode,
  StressWordItem,
  SurnameCaseMode,
  SurnameDeclension,
  SurnameItem,
  SurnamesStats,
} from './models/dict.models';
import { DictApiService } from './services/dict-api.service';

@Component({
  selector: 'de-root',
  standalone: true,
  imports: [
    ToolbarComponent,
    WordListComponent,
    WordEditorComponent,
    HomographsEditorComponent,
    SurnamesEditorComponent,
    BookScannerComponent,
    PhraseTesterComponent,
    ReplacementsEditorComponent,
  ],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App implements OnInit {
  readonly api = inject(DictApiService);

  readonly activeTab = signal<EditorTab>('stress');
  readonly engine = signal<EngineStatus | null>(null);
  readonly speakers = signal<SpeakerOption[]>([]);
  readonly selectedSpeaker = signal<string>('ru_ekaterina');
  readonly selectedRate = signal<string>('medium');
  readonly stats = signal<StressDictStats | null>(null);

  readonly toastMessage = signal<string | null>(null);
  readonly errorBanner = signal<string | null>(null);

  // Состояние списка слов общего словаря ударений.
  readonly query = signal<string>('');
  readonly filterMode = signal<StressFilterMode>('all');
  readonly exactMatch = signal<boolean>(false);
  readonly page = signal<number>(1);
  readonly pageSize = 60;
  readonly listLoading = signal<boolean>(false);
  readonly items = signal<StressWordItem[]>([]);
  readonly totalItems = signal<number>(0);

  // Состояние правой панели редактирования слова.
  readonly selectedEntry = signal<StressWordItem | null>(null);
  readonly isNewMode = signal<boolean>(false);
  readonly newWordSeed = signal<string>('');
  readonly existsInDict = signal<boolean>(false);
  readonly previewEntry = signal<StressWordItem | null>(null);
  readonly neuralSuggestion = signal<NeuralSuggestion | null>(null);
  readonly savingWord = signal<boolean>(false);

  // Состояние вкладки проверки фразы.
  readonly phraseAnalyzing = signal<boolean>(false);
  readonly phraseResult = signal<PhraseAnalyzeResponse | null>(null);

  // Состояние вкладки общего контекстного словаря омографов (ru_homographs.json).
  readonly homographs = signal<HomographItem[]>([]);
  readonly homographsStats = signal<HomographsStats | null>(null);
  readonly focusHomographWord = signal<string | null>(null);
  readonly savingHomograph = signal<boolean>(false);

  // Состояние вкладки общего словаря имён и фамилий (ru_surnames.tsv).
  readonly surnames = signal<SurnameItem[]>([]);
  readonly surnamesStats = signal<SurnamesStats | null>(null);
  readonly surnamePreview = signal<SurnameItem | null>(null);
  readonly surnameSeed = signal<SurnameDraftSeed | null>(null);
  readonly savingSurname = signal<boolean>(false);

  // Состояние вкладки автосканера персонажей книги.
  readonly scannerBooks = signal<ScannerLibraryBook[]>([]);
  readonly scanResult = signal<BookScanResponse | null>(null);
  readonly scanningBook = signal<boolean>(false);

  // Состояние вкладки общего словаря замен (data/dictionary.json).
  readonly pronEntries = signal<Record<string, string>>({});
  readonly pronItems = signal<PronunciationDictItem[]>([]);
  readonly savingPron = signal<boolean>(false);

  private searchTimer: ReturnType<typeof setTimeout> | null = null;
  private previewTimer: ReturnType<typeof setTimeout> | null = null;
  private toastTimer: ReturnType<typeof setTimeout> | null = null;

  async ngOnInit(): Promise<void> {
    try {
      const info = await this.api.getInfo();
      this.engine.set(info.engine);
      this.speakers.set(info.speakers);
      this.stats.set(info.stress_stats);
      this.homographsStats.set(info.homographs_stats);
      this.surnamesStats.set(info.surnames_stats);
      await Promise.all([
        this.loadStressList(),
        this.loadHomographs(),
        this.loadSurnames(),
        this.loadScannerLibrary(),
        this.loadPronunciationDict(),
      ]);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  onTabChange(tab: EditorTab): void {
    this.activeTab.set(tab);
    this.errorBanner.set(null);
    if (tab === 'replacements') {
      this.loadPronunciationDict().catch(() => {});
    } else if (tab === 'homographs') {
      this.loadHomographs().catch(() => {});
    } else if (tab === 'surnames') {
      this.loadSurnames().catch(() => {});
    } else if (tab === 'scanner') {
      this.loadScannerLibrary().catch(() => {});
    }
  }

  async onSyncDictionaries(): Promise<void> {
    this.errorBanner.set(null);
    try {
      const res = await this.api.syncDictionaries();
      this.stats.set(res.stress_stats);
      this.showToast('Общие словари синхронизированы для Windows и Android.');
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  onQueryChange(q: string): void {
    this.query.set(q);
    this.page.set(1);
    if (this.searchTimer) clearTimeout(this.searchTimer);
    this.searchTimer = setTimeout(() => {
      this.loadStressList().catch(() => {});
    }, 180);
  }

  onFilterChange(mode: StressFilterMode): void {
    this.filterMode.set(mode);
    this.page.set(1);
    this.loadStressList().catch(() => {});
  }

  onExactChange(exact: boolean): void {
    this.exactMatch.set(exact);
    this.page.set(1);
    this.loadStressList().catch(() => {});
  }

  onPageChange(nextPage: number): void {
    this.page.set(nextPage);
    this.loadStressList().catch(() => {});
  }

  async loadStressList(): Promise<void> {
    this.listLoading.set(true);
    this.errorBanner.set(null);
    try {
      const res = await this.api.listStressDict(
        this.query(),
        this.filterMode(),
        this.exactMatch(),
        this.page(),
        this.pageSize,
      );
      this.items.set(res.items);
      this.totalItems.set(res.total);
      this.stats.set(res.stats);

      // Если справа ещё ничего не открыто, выбираем первое слово из списка.
      if (!this.selectedEntry() && !this.isNewMode() && res.items.length > 0) {
        await this.selectWord(res.items[0]);
      }
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    } finally {
      this.listLoading.set(false);
    }
  }

  async selectWord(item: StressWordItem): Promise<void> {
    this.isNewMode.set(false);
    this.selectedEntry.set(item);
    this.previewEntry.set(item);
    this.existsInDict.set(true);
    this.errorBanner.set(null);

    try {
      const detail = await this.api.getStressEntry(item.word);
      this.existsInDict.set(detail.exists);
      this.neuralSuggestion.set(detail.neural_suggestion);
      if (detail.entry) {
        this.selectedEntry.set(detail.entry);
        this.previewEntry.set(detail.entry);
      }
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  startNewWord(seed: string): void {
    this.isNewMode.set(true);
    this.selectedEntry.set(null);
    this.existsInDict.set(false);
    this.neuralSuggestion.set(null);
    this.previewEntry.set(null);
    this.newWordSeed.set(seed.trim());
  }

  onDraftChanged(draft: { word: string; stressPos: number; yoPos: number; ehPositions: number[] }): void {
    if (this.previewTimer) clearTimeout(this.previewTimer);
    this.previewTimer = setTimeout(async () => {
      try {
        const pr = await this.api.previewStressEntry(draft.word, draft.stressPos, draft.yoPos, draft.ehPositions);
        this.previewEntry.set(pr);
        const detail = await this.api.getStressEntry(draft.word);
        this.existsInDict.set(detail.exists);
        this.neuralSuggestion.set(detail.neural_suggestion);
      } catch {
        // Ошибки промежуточного ввода не перебивают работу пользователя.
      }
    }, 90);
  }

  async onSaveWord(draft: { word: string; stressPos: number; yoPos: number; ehPositions: number[] }): Promise<void> {
    this.savingWord.set(true);
    this.errorBanner.set(null);
    try {
      const res = await this.api.upsertStressEntry(draft.word, draft.stressPos, draft.yoPos, draft.ehPositions);
      this.stats.set(res.stats);
      this.isNewMode.set(false);
      this.selectedEntry.set(res.entry);
      this.previewEntry.set(res.entry);
      this.existsInDict.set(true);
      await this.loadStressList();
      this.showToast(
        res.created
          ? `Слово «${res.entry.accented}» добавлено в общий словарь (Windows + Android).`
          : `Слово «${res.entry.accented}» обновлено в общем словаре (Windows + Android).`,
      );
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    } finally {
      this.savingWord.set(false);
    }
  }

  async onDeleteWord(word: string): Promise<void> {
    this.savingWord.set(true);
    this.errorBanner.set(null);
    try {
      const res = await this.api.deleteStressEntry(word);
      this.stats.set(res.stats);
      this.selectedEntry.set(null);
      this.previewEntry.set(null);
      this.existsInDict.set(false);
      await this.loadStressList();
      this.showToast(`Слово «${word}» удалено из общего словаря.`);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    } finally {
      this.savingWord.set(false);
    }
  }

  async onSpeak(key: string, text: string, direct = true): Promise<void> {
    this.errorBanner.set(null);
    try {
      await this.api.speak({
        key,
        text,
        speaker: this.selectedSpeaker(),
        rate: this.selectedRate(),
        direct,
      });
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  async onAnalyzePhrase(text: string): Promise<void> {
    this.phraseAnalyzing.set(true);
    this.errorBanner.set(null);
    try {
      const res = await this.api.analyzePhrase(text, true);
      this.phraseResult.set(res);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    } finally {
      this.phraseAnalyzing.set(false);
    }
  }

  async onEditTokenFromPhrase(token: PhraseTokenInfo): Promise<void> {
    if (token.in_surnames && token.surname_lemma) {
      const found = this.surnames().find((s) => s.lemma === token.surname_lemma);
      if (found) {
        this.surnameSeed.set({
          lemma: found.lemma,
          stressPos: found.stress_pos,
          yoPos: found.yo_pos,
          ehPositions: found.eh_positions ?? [],
          declension: found.declension,
          caseMode: found.case_mode,
        });
      }
      this.activeTab.set('surnames');
      await this.loadSurnames();
      return;
    }

    // Если слово является контекстным омографом — открываем его прямо на вкладке Омографы.
    if (token.in_homographs) {
      this.focusHomographWord.set(token.clean);
      this.activeTab.set('homographs');
      await this.loadHomographs();
      return;
    }

    this.activeTab.set('stress');
    this.query.set(token.clean);
    this.page.set(1);
    await this.loadStressList();

    const detail = await this.api.getStressEntry(token.clean);
    if (detail.exists && detail.entry) {
      await this.selectWord(detail.entry);
    } else {
      this.startNewWord(token.clean);
      this.neuralSuggestion.set(detail.neural_suggestion);
    }
  }

  async loadHomographs(): Promise<void> {
    try {
      const res = await this.api.listHomographs();
      this.homographs.set(res.items);
      this.homographsStats.set(res.stats);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  async onSaveHomograph(item: HomographItem): Promise<void> {
    this.savingHomograph.set(true);
    this.errorBanner.set(null);
    try {
      const res = await this.api.saveHomograph(item);
      this.homographsStats.set(res.stats);
      this.focusHomographWord.set(res.item.word);
      await this.loadHomographs();
      this.showToast(
        `Омограф «${res.item.word}» сохранён в общий словарь (Windows + Android).`,
      );
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    } finally {
      this.savingHomograph.set(false);
    }
  }

  async loadSurnames(): Promise<void> {
    try {
      const res = await this.api.listSurnames();
      this.surnames.set(res.items);
      this.surnamesStats.set(res.stats);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  async onPreviewSurname(payload: {
    lemma: string;
    stress_pos: number;
    yo_pos: number;
    eh_positions?: number[];
    declension: SurnameDeclension;
    case_mode: SurnameCaseMode;
  }): Promise<void> {
    try {
      const pr = await this.api.previewSurname(payload);
      this.surnamePreview.set(pr);
    } catch {
      // Промежуточные ошибки ввода не перебивают редактор.
    }
  }

  async onSaveSurname(payload: {
    lemma: string;
    stress_pos: number;
    yo_pos: number;
    eh_positions?: number[];
    declension: SurnameDeclension;
    case_mode: SurnameCaseMode;
  }): Promise<void> {
    this.savingSurname.set(true);
    this.errorBanner.set(null);
    try {
      const res = await this.api.saveSurname(payload);
      this.surnamesStats.set(res.stats);
      this.surnamePreview.set(res.item);
      this.surnameSeed.set({
        lemma: res.item.lemma,
        stressPos: res.item.stress_pos,
        yoPos: res.item.yo_pos,
        ehPositions: res.item.eh_positions ?? [],
        declension: res.item.declension,
        caseMode: res.item.case_mode,
      });
      await this.loadSurnames();
      // Обновляем статус в результатах сканера книги, если сканер уже запускался.
      const prevScan = this.scanResult();
      if (prevScan) {
        this.scanResult.set({
          ...prevScan,
          items: prevScan.items.map((it) =>
            it.lemma === res.item.lemma
              ? {
                  ...it,
                  in_surnames_dict: true,
                  current_silero: res.item.silero,
                  current_accented: res.item.accented,
                  current_phonetic_ru: res.item.phonetic_ru,
                }
              : it,
          ),
        });
      }
      this.showToast(
        `Фамилия «${res.item.accented}» (${res.item.forms_count} форм) сохранена для Windows и Android.`,
      );
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    } finally {
      this.savingSurname.set(false);
    }
  }

  async onDeleteSurname(lemma: string): Promise<void> {
    this.savingSurname.set(true);
    this.errorBanner.set(null);
    try {
      const res = await this.api.deleteSurname(lemma);
      this.surnamesStats.set(res.stats);
      this.surnamePreview.set(null);
      this.surnameSeed.set(null);
      await this.loadSurnames();
      this.showToast(`Фамилия «${lemma}» удалена из общего словаря.`);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    } finally {
      this.savingSurname.set(false);
    }
  }

  async loadScannerLibrary(): Promise<void> {
    try {
      const res = await this.api.listScannerLibrary();
      this.scannerBooks.set(res.books);
    } catch {
      // Библиотека может быть пустой.
    }
  }

  async onScanLibraryBook(req: { bookId: string; minCount: number }): Promise<void> {
    this.scanningBook.set(true);
    this.errorBanner.set(null);
    try {
      const res = await this.api.scanLibraryBook(req.bookId, req.minCount);
      this.scanResult.set(res);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    } finally {
      this.scanningBook.set(false);
    }
  }

  async onScanUploadedBook(req: { file: File; minCount: number }): Promise<void> {
    this.scanningBook.set(true);
    this.errorBanner.set(null);
    try {
      const res = await this.api.scanUploadedBook(req.file, req.minCount);
      this.scanResult.set(res);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    } finally {
      this.scanningBook.set(false);
    }
  }

  onEditScannedName(item: ScannedNameItem): void {
    this.surnameSeed.set({
      lemma: item.lemma,
      stressPos: item.suggested_stress_pos,
      yoPos: item.suggested_yo_pos,
      declension: item.declension,
      caseMode: item.case_mode,
    });
    this.activeTab.set('surnames');
  }

  async onDeleteHomograph(word: string): Promise<void> {
    this.savingHomograph.set(true);
    this.errorBanner.set(null);
    try {
      const res = await this.api.deleteHomograph(word);
      this.homographsStats.set(res.stats);
      this.focusHomographWord.set(null);
      await this.loadHomographs();
      this.showToast(`Омограф «${word}» удалён из общего словаря.`);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    } finally {
      this.savingHomograph.set(false);
    }
  }

  async loadPronunciationDict(): Promise<void> {
    try {
      const res = await this.api.getPronunciationDict();
      this.pronEntries.set(res.entries);
      this.pronItems.set(res.items);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    }
  }

  async onAddReplacement(pair: { source: string; replacement: string }): Promise<void> {
    this.savingPron.set(true);
    this.errorBanner.set(null);
    try {
      const updated = { ...this.pronEntries(), [pair.source]: pair.replacement };
      await this.api.savePronunciationDict(updated);
      await this.loadPronunciationDict();
      this.showToast(`Замена «${pair.source} → ${pair.replacement}» сохранена для Windows и Android.`);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    } finally {
      this.savingPron.set(false);
    }
  }

  async onDeleteReplacement(source: string): Promise<void> {
    this.savingPron.set(true);
    this.errorBanner.set(null);
    try {
      const updated = { ...this.pronEntries() };
      delete updated[source];
      await this.api.savePronunciationDict(updated);
      await this.loadPronunciationDict();
      this.showToast(`Замена «${source}» удалена.`);
    } catch (err) {
      this.errorBanner.set((err as Error).message);
    } finally {
      this.savingPron.set(false);
    }
  }

  private showToast(message: string): void {
    this.toastMessage.set(message);
    if (this.toastTimer) clearTimeout(this.toastTimer);
    this.toastTimer = setTimeout(() => this.toastMessage.set(null), 4000);
  }
}
