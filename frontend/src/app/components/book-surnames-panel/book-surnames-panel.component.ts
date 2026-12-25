/**
 * Изолированный standalone-компонент Angular 22 «Фамилии»:
 * 1. Автономный локальный сканер имён и фамилий персонажей текущей открытой книги
 *    (работает на 100% офлайн на Windows и Android без внешних сервисов).
 * 2. Редактор персонального словаря фамилий с кликабельными плитками ударения и «ё»,
 *    автосклонением, режимом омонимов (any / cap), прослушиванием голосом и Экспортом/Импортом .tsv.
 * 3. Адаптивный UX: на десктопе (> 900px) — две колонки «Список + Редактор»,
 *    на смартфонах (≤ 900px) — чистый двухэкранный режим «Список → Редактор» со свободной
 *    сенсорной прокруткой без обрезания и нагромождения.
 */

import { Component, computed, effect, input, output, signal, untracked } from '@angular/core';
import { FormsModule } from '@angular/forms';
import {
  ParsedBookData,
  PersonalSurnameEntry,
  ScannedBookName,
  SurnameCaseMode,
  SurnameDeclension,
  SurnamePreviewInfo,
} from '../../models/reader.models';
import {
  DECLENSION_LABELS,
  RUSSIAN_VOWELS,
  expandSurnameForms,
  extractStressAndYo,
  formatSileroWord,
  guessSurnameDeclension,
  parseSurnamesTsv,
  scanBookParagraphsLocally,
  serializeSurnamesTsv,
  sileroToAccented,
} from '../../services/book-names-scanner';

type SubView = 'scanner' | 'personal';

interface LetterTile {
  index: number;
  char: string;
  isVowel: boolean;
  isYoCandidate: boolean;
  isEhCandidate: boolean;
  isStressed: boolean;
  isYo: boolean;
  isEh: boolean;
}

@Component({
  selector: 'app-book-surnames-panel',
  standalone: true,
  imports: [FormsModule],
  template: `
    <div class="surnames-layout" [class.mobile-editing]="mobileEditorOpen()">
      <!-- Верхняя панель переключения подвкладок (скрывается на мобильном при открытом редакторе) -->
      <section class="card top-controls">
        <div class="controls-row">
          <div class="sub-tabs">
            <button
              type="button"
              class="sub-tab"
              [class.active]="subView() === 'scanner'"
              (click)="switchSubView('scanner')"
            >
              Сканер книги
              @if (scannedItems().length > 0) {
                <span class="pill">{{ scannedItems().length }}</span>
              }
            </button>
            <button
              type="button"
              class="sub-tab"
              [class.active]="subView() === 'personal'"
              (click)="switchSubView('personal')"
            >
              Мои фамилии
              <span class="pill">{{ personalSurnames().length }}</span>
            </button>
          </div>
        </div>

        <p class="muted storage-hint">
          @if (isAndroid()) {
            Локальный словарь (<code>user_surnames.tsv</code>) применяется мгновенно ко всем книгам без пересборки APK.
          } @else {
            Локальный словарь (<code>data/user_surnames.tsv</code>) имеет приоритет над базовым <code>models/ru_surnames.tsv</code>.
          }
        </p>

        @if (notice() && !mobileEditorOpen()) {
          <div class="notice-bar">{{ notice() }}</div>
        }
      </section>

      <div class="main-grid">
        <!-- Левая колонка (Экран 1 на мобильном): список найденных имён или сохранённых фамилий -->
        <section class="card list-card">
          @if (subView() === 'scanner') {
            <div class="list-header">
              <div class="card-title">
                @if (book(); as active) {
                  Персонажи «{{ active.title }}»
                } @else {
                  Сканер книги
                }
              </div>

              @if (book()) {
                <div class="scanner-toolbar">
                  <input
                    type="text"
                    placeholder="Поиск фамилии..."
                    [ngModel]="scannerSearch()"
                    (ngModelChange)="scannerSearch.set($event)"
                  />
                  <select
                    class="compact-select"
                    [ngModel]="minCount()"
                    (ngModelChange)="onMinCountChange(+$event)"
                    title="Минимальное число упоминаний имени в книге"
                  >
                    <option [ngValue]="1">≥ 1</option>
                    <option [ngValue]="2">≥ 2</option>
                    <option [ngValue]="3">≥ 3</option>
                    <option [ngValue]="5">≥ 5</option>
                  </select>
                  <button
                    type="button"
                    class="btn btn-primary btn-sm"
                    [disabled]="scanning()"
                    (click)="runScan()"
                  >
                    {{ scanning() ? '...' : 'Сканировать' }}
                  </button>
                </div>

                <label class="checkbox-row filter-row">
                  <input
                    type="checkbox"
                    [ngModel]="onlyNew()"
                    (ngModelChange)="onlyNew.set($event)"
                  />
                  <span>Только не добавленные в словарь</span>
                </label>
              }
            </div>

            @if (!book()) {
              <div class="empty-box">
                Откройте книгу во вкладке «Библиотека» — сканер найдёт фамилии и имена персонажей офлайн.
              </div>
            } @else if (scanning()) {
              <div class="empty-box">Анализ книги и проверка ударений…</div>
            } @else if (filteredScanned().length === 0) {
              <div class="empty-box">
                @if (scannedItems().length === 0) {
                  Нажмите «Сканировать», чтобы найти имена и фамилии персонажей.
                } @else {
                  Нет совпадений по фильтру. Попробуйте снизить порог упоминаний или снять флажок.
                }
              </div>
            } @else {
              <div class="items-scroll">
                @for (item of filteredScanned(); track item.lemma) {
                  <button
                    type="button"
                    class="name-row"
                    [class.selected]="draftLemma() === item.lemma"
                    (click)="selectScanned(item)"
                  >
                    <div class="name-row-top">
                      <span class="name-main">{{ item.display }}</span>
                      <span class="name-accent">{{ item.current_accented }}</span>
                      <span class="badge-group">
                        @if (item.in_personal) {
                          <span class="badge badge-user">Мой</span>
                        } @else if (item.in_base) {
                          <span class="badge badge-base">База</span>
                        } @else {
                          <span class="badge badge-auto">Авто</span>
                        }
                        <span class="badge badge-cnt">×{{ item.count }}</span>
                      </span>
                    </div>
                    @if (item.sample_context) {
                      <div class="name-context">{{ item.sample_context }}</div>
                    }
                  </button>
                }
              </div>
            }
          } @else {
            <!-- Подвкладка «Мои фамилии» -->
            <div class="list-header">
              <div class="personal-head">
                <div class="card-title">Мой словарь ({{ personalSurnames().length }})</div>
                <div class="io-actions">
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    [disabled]="personalSurnames().length === 0"
                    (click)="exportTsv()"
                  >
                    Экспорт .tsv
                  </button>
                  <label class="btn btn-secondary btn-sm import-label">
                    Импорт .tsv
                    <input type="file" accept=".tsv,.txt" (change)="onImportTsv($event)" hidden />
                  </label>
                </div>
              </div>

              <div class="scanner-toolbar">
                <input
                  type="text"
                  placeholder="Поиск или новая фамилия..."
                  [ngModel]="personalSearch()"
                  (ngModelChange)="personalSearch.set($event)"
                  (keyup.enter)="startNewManualSurname()"
                />
                <button type="button" class="btn btn-primary btn-sm" (click)="startNewManualSurname()">
                  + Добавить
                </button>
              </div>
            </div>

            @if (filteredPersonal().length === 0) {
              <div class="empty-box">
                @if (personalSurnames().length === 0) {
                  Список пуст. Отсканируйте книгу или введите фамилию выше и нажмите «+ Добавить».
                } @else {
                  Ничего не найдено. Нажмите «+ Добавить», чтобы создать запись «{{ personalSearch() }}».
                }
              </div>
            } @else {
              <div class="items-scroll">
                @for (entry of filteredPersonal(); track entry.lemma) {
                  <button
                    type="button"
                    class="name-row"
                    [class.selected]="draftLemma() === entry.lemma"
                    (click)="selectPersonal(entry)"
                  >
                    <div class="name-row-top">
                      <span class="name-main">{{ capitalize(entry.lemma) }}</span>
                      <span class="name-accent">{{ formatAccentedEntry(entry) }}</span>
                      <span class="badge-group">
                        <span class="badge badge-base">{{ declLabel(entry.declension) }}</span>
                        @if (entry.case_mode === 'cap') {
                          <span class="badge badge-cap">Загл.</span>
                        }
                      </span>
                    </div>
                  </button>
                }
              </div>
            }
          }
        </section>

        <!-- Правая колонка (Экран 2 на мобильном): редактор ударения, «ё», склонения и прослушивание -->
        <section class="card editor-card">
          <div class="mobile-editor-bar">
            <button type="button" class="btn btn-secondary btn-sm" (click)="closeMobileEditor()">
              ← К списку
            </button>
            <button
              type="button"
              class="btn btn-primary btn-sm"
              [disabled]="!draftLemma()"
              (click)="playDraftSample()"
            >
              ▶ Прослушать
            </button>
          </div>

          <div class="card-title desktop-only">Настройка ударения и склонения</div>

          @if (notice() && mobileEditorOpen()) {
            <div class="notice-bar">{{ notice() }}</div>
          }

          @if (!draftLemma()) {
            <div class="empty-box">
              Выберите фамилию из списка или добавьте новую, чтобы поставить ударение и проверить падежные формы.
            </div>
          } @else {
            <div class="editor-head">
              <div>
                <div class="editor-word">{{ draftAccentedDisplay() }}</div>
                <div class="muted">
                  Основа: <code>{{ draftLemma() }}</code> · Silero: <code>{{ draftSilero() }}</code>
                </div>
              </div>

              <button
                type="button"
                class="btn btn-secondary btn-sm desktop-only"
                (click)="playDraftSample()"
                title="Прослушать произношение в текущем голосе"
              >
                ▶ Прослушать
              </button>
            </div>

            @if (selectedContext()) {
              <div class="context-quote">{{ selectedContext() }}</div>
            }

            <!-- Кликабельные плитки букв -->
            <div class="tiles-section">
              <div class="muted">Клик по гласной — ударение. Под «е» можно выбрать «ё» или «э» (твёрдо):</div>
              <div class="letter-tiles">
                @for (tile of letterTiles(); track tile.index) {
                  <div class="tile-wrap">
                    <button
                      type="button"
                      class="letter-tile"
                      [class.vowel]="tile.isVowel"
                      [class.stressed]="tile.isStressed"
                      [class.eh-active]="tile.isEh && !tile.isStressed"
                      [disabled]="!tile.isVowel"
                      (click)="toggleStress(tile.index)"
                    >
                      {{ tile.isYo ? 'ё' : (tile.isEh ? 'э' : tile.char) }}
                      @if (tile.isStressed) {
                        <span class="stress-mark">́</span>
                      }
                    </button>
                    @if (tile.isYoCandidate || tile.isEhCandidate) {
                      <div class="e-toggles">
                        @if (tile.isYoCandidate) {
                          <button
                            type="button"
                            class="yo-toggle"
                            [class.active]="tile.isYo"
                            (click)="toggleYo(tile.index)"
                            title="Переключить «е» ↔ «ё»"
                          >
                            ё
                          </button>
                        }
                        @if (tile.isEhCandidate) {
                          <button
                            type="button"
                            class="eh-toggle"
                            [class.active]="tile.isEh"
                            (click)="toggleEh(tile.index)"
                            title="Переключить «е» ↔ «э» (твёрдый согласный)"
                          >
                            э
                          </button>
                        }
                      </div>
                    }
                  </div>
                }
              </div>
            </div>

            <!-- Склонение и режим регистра -->
            <div class="editor-options">
              <label class="field">
                <span>Тип автосклонения</span>
                <select
                  [ngModel]="draftDeclension()"
                  (ngModelChange)="draftDeclension.set($event)"
                >
                  @for (opt of declensionOptions; track opt.value) {
                    <option [ngValue]="opt.value">{{ opt.label }}</option>
                  }
                </select>
              </label>

              <label class="field">
                <span>Учёт регистра (омонимы)</span>
                <select
                  [ngModel]="draftCaseMode()"
                  (ngModelChange)="draftCaseMode.set($event)"
                >
                  <option value="any">Всегда (уникальная фамилия)</option>
                  <option value="cap">Только с заглавной (Волков / волков)</option>
                </select>
              </label>
            </div>

            <!-- Сгенерированные падежные формы -->
            <div class="forms-preview">
              <div class="muted">Падежные формы ({{ expandedDraftForms().length }}):</div>
              <div class="forms-chips">
                @for (f of expandedDraftForms(); track f.plain) {
                  <span class="form-chip">{{ f.accented }}</span>
                }
              </div>
            </div>

            <!-- Кнопки сохранения / удаления -->
            <div class="editor-actions">
              <button
                type="button"
                class="btn btn-primary save-btn"
                [disabled]="saving()"
                (click)="saveCurrentDraft()"
              >
                {{ saving() ? 'Сохранение...' : (isDraftInPersonal() ? 'Обновить в словаре' : 'Сохранить в словарь') }}
              </button>

              @if (isDraftInPersonal()) {
                <button
                  type="button"
                  class="btn btn-danger-ghost"
                  [disabled]="saving()"
                  (click)="deleteCurrentDraft()"
                >
                  Удалить
                </button>
              }
            </div>
          }
        </section>
      </div>
    </div>
  `,
  styles: [`
    .surnames-layout { display: flex; flex-direction: column; gap: 12px; height: 100%; }
    .top-controls { gap: 8px; flex-shrink: 0; }
    .controls-row, .sub-tabs, .io-actions, .scanner-toolbar, .editor-actions, .personal-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .controls-row, .personal-head { justify-content: space-between; }
    .sub-tabs, .scanner-toolbar { gap: 6px; }
    .sub-tab { background: #131826; color: var(--text-muted); border: 1px solid var(--border); border-radius: 8px; padding: 7px 12px; font-size: 13px; font-weight: 500; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; }
    .sub-tab.active { background: rgba(79, 124, 255, 0.16); color: #dce6ff; border-color: var(--accent); }
    .pill { background: rgba(255, 255, 255, 0.1); color: #e8ecf6; padding: 1px 6px; border-radius: 999px; font-size: 11px; }
    .import-label { display: inline-flex; align-items: center; cursor: pointer; }
    .storage-hint { margin: 0; line-height: 1.4; }
    .notice-bar { background: rgba(66, 201, 134, 0.14); border: 1px solid rgba(66, 201, 134, 0.45); color: #b8f5d4; border-radius: 7px; padding: 7px 10px; font-size: 12.5px; }
    .main-grid { display: grid; grid-template-columns: minmax(290px, 1.05fr) minmax(300px, 1fr); gap: 12px; flex: 1; min-height: 0; }
    .list-card, .editor-card { min-height: 0; overflow: hidden; }
    .editor-card { overflow-y: auto; }
    .mobile-editor-bar { display: none; align-items: center; justify-content: space-between; gap: 8px; padding-bottom: 6px; border-bottom: 1px solid var(--border); }
    .list-header, .tiles-section, .forms-preview { display: flex; flex-direction: column; gap: 8px; }
    .scanner-toolbar input[type="text"] { flex: 1; min-width: 110px; }
    .compact-select { width: auto; min-width: 72px; flex: 0 0 auto; }
    .filter-row { font-size: 12.5px; color: var(--text-muted); }
    .items-scroll { display: flex; flex-direction: column; gap: 6px; overflow-y: auto; flex: 1; min-height: 180px; max-height: 58vh; padding-right: 4px; }
    .name-row { text-align: left; background: #141824; border: 1px solid var(--border); border-radius: 8px; padding: 10px 11px; color: var(--text-main); cursor: pointer; display: flex; flex-direction: column; gap: 4px; font-family: inherit; }
    .name-row:hover { border-color: #465783; }
    .name-row.selected { border-color: var(--accent); background: rgba(79, 124, 255, 0.14); }
    .name-row-top { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .name-main { font-weight: 600; font-size: 14px; }
    .name-accent { font-family: var(--font-mono); font-size: 12.5px; color: #a9c4ff; }
    .badge-group { margin-left: auto; display: inline-flex; gap: 4px; align-items: center; }
    .badge { font-size: 10.5px; padding: 1px 6px; border-radius: 999px; border: 1px solid var(--border); white-space: nowrap; }
    .badge-user { background: rgba(66, 201, 134, 0.18); color: #8df0bc; border-color: rgba(66, 201, 134, 0.45); }
    .badge-base { background: rgba(79, 124, 255, 0.16); color: #afc8ff; border-color: rgba(79, 124, 255, 0.35); }
    .badge-auto { background: rgba(255, 255, 255, 0.06); color: var(--text-muted); }
    .badge-cap { background: rgba(240, 179, 66, 0.16); color: #ffd586; border-color: rgba(240, 179, 66, 0.4); }
    .badge-cnt { background: #10131c; color: var(--text-muted); }
    .name-context { font-size: 12px; color: var(--text-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .empty-box { padding: 18px 14px; border: 1px dashed var(--border); border-radius: 8px; color: var(--text-muted); font-size: 13px; line-height: 1.45; text-align: center; }
    .editor-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; flex-wrap: wrap; }
    .editor-word { font-size: 22px; font-weight: 700; color: #f2f6ff; letter-spacing: 0.3px; }
    .context-quote { background: #121622; border-left: 3px solid var(--accent); padding: 7px 10px; border-radius: 0 6px 6px 0; font-size: 12.5px; color: #c5d0ea; line-height: 1.4; }
    .letter-tiles, .forms-chips { display: flex; flex-wrap: wrap; gap: 8px; }
    .tile-wrap { display: flex; flex-direction: column; align-items: center; gap: 5px; }
    .letter-tile { position: relative; width: 42px; height: 44px; border-radius: 8px; border: 1px solid var(--border); background: #131723; color: #79839d; font-size: 18px; font-weight: 600; cursor: default; display: flex; align-items: center; justify-content: center; font-family: inherit; }
    .letter-tile.vowel { background: #1e263b; color: #eef3ff; border-color: #3f507a; cursor: pointer; }
    .letter-tile.vowel:hover { border-color: var(--accent); }
    .letter-tile.stressed { background: var(--accent); border-color: #88aaff; color: #fff; box-shadow: 0 0 0 2px rgba(79, 124, 255, 0.35); }
    .letter-tile.eh-active { background: #3b2d18; border-color: #e69d35; color: #ffd996; }
    .stress-mark { position: absolute; top: 1px; right: 4px; font-size: 14px; color: #fff; }
    .e-toggles { display: flex; gap: 4px; }
    .yo-toggle, .eh-toggle { width: 26px; height: 24px; border-radius: 6px; font-size: 12.5px; font-weight: 700; cursor: pointer; padding: 0; line-height: 1; flex-shrink: 0; }
    .yo-toggle { border: 1px solid rgba(90, 209, 154, 0.45); background: rgba(47, 125, 88, 0.16); color: #8be8be; }
    .eh-toggle { border: 1px solid rgba(243, 174, 78, 0.55); background: rgba(184, 111, 24, 0.18); color: #ffd58a; }
    .yo-toggle.active { background: #2f7d58; border-color: #5ad19a; color: #fff; }
    .eh-toggle.active { background: #c97a16; border-color: #ffd085; color: #fff; }
    .editor-options { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .form-chip { background: #121622; border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; font-size: 12.5px; color: #cfd9f2; }
    .editor-actions { margin-top: 4px; }

    /* Мобильная адаптация (≤ 900px): двухэкранный режим «Список → Редактор» и свободный скролл */
    @media (max-width: 900px) {
      .surnames-layout { height: auto; gap: 10px; padding-bottom: 16px; }
      .top-controls { padding: 10px; }
      .storage-hint, .desktop-only { display: none; }
      .main-grid { display: block; flex: none; }
      .list-card, .editor-card { overflow: visible; height: auto; padding: 12px; }
      .items-scroll { overflow: visible; max-height: none; min-height: 0; padding-right: 0; }
      .surnames-layout:not(.mobile-editing) .editor-card { display: none; }
      .surnames-layout.mobile-editing .top-controls,
      .surnames-layout.mobile-editing .list-card { display: none; }
      .surnames-layout.mobile-editing .mobile-editor-bar { display: flex; }
      .editor-options { grid-template-columns: 1fr; }
      .letter-tile { width: 44px; height: 46px; font-size: 19px; }
      .yo-toggle, .eh-toggle { width: 28px; height: 28px; font-size: 13.5px; }
      .editor-actions { flex-direction: column; align-items: stretch; }
      .save-btn { width: 100%; padding: 11px 14px; font-size: 14px; }
    }
  `],
})
export class BookSurnamesPanelComponent {
  readonly book = input<ParsedBookData | null>(null);
  readonly isAndroid = input<boolean>(false);
  readonly personalSurnames = input<PersonalSurnameEntry[]>([]);
  /** Асинхронный колбэк предпросмотра ударений у нативного Android-акцентуатора или Windows API. */
  readonly previewWordsFn = input<((words: string[]) => Promise<Record<string, SurnamePreviewInfo>>) | null>(null);

  readonly personalSurnamesSaved = output<PersonalSurnameEntry[]>();
  readonly speakSample = output<string>();

  readonly subView = signal<SubView>('scanner');
  readonly mobileEditorOpen = signal<boolean>(false);
  readonly minCount = signal<number>(2);
  readonly onlyNew = signal<boolean>(false);
  readonly scannerSearch = signal<string>('');
  readonly personalSearch = signal<string>('');
  readonly scanning = signal<boolean>(false);
  readonly saving = signal<boolean>(false);
  readonly notice = signal<string>('');

  readonly scannedItems = signal<ScannedBookName[]>([]);

  // Черновик редактируемой фамилии.
  readonly draftLemma = signal<string>('');
  readonly draftStressPos = signal<number>(-1);
  readonly draftYoPos = signal<number>(-1);
  readonly draftEhPositions = signal<number[]>([]);
  readonly draftDeclension = signal<SurnameDeclension>('ov');
  readonly draftCaseMode = signal<SurnameCaseMode>('any');
  readonly selectedContext = signal<string>('');

  private lastScannedBookId: string | null = null;

  readonly declensionOptions: Array<{ value: SurnameDeclension; label: string }> = [
    { value: 'ov', label: DECLENSION_LABELS.ov },
    { value: 'in', label: DECLENSION_LABELS.in },
    { value: 'skiy', label: DECLENSION_LABELS.skiy },
    { value: 'oy', label: DECLENSION_LABELS.oy },
    { value: 'masc', label: DECLENSION_LABELS.masc },
    { value: 'fem', label: DECLENSION_LABELS.fem },
    { value: 'none', label: DECLENSION_LABELS.none },
  ];

  readonly personalMap = computed(() => {
    const map = new Map<string, PersonalSurnameEntry>();
    for (const item of this.personalSurnames()) {
      map.set(item.lemma, item);
    }
    return map;
  });

  readonly filteredScanned = computed(() => {
    const q = this.scannerSearch().trim().toLowerCase();
    const hideKnown = this.onlyNew();
    const pMap = this.personalMap();

    return this.scannedItems()
      .map((item) => {
        const personal = pMap.get(item.lemma);
        if (personal) {
          const silero = formatSileroWord(
            personal.lemma,
            personal.stress_pos,
            personal.yo_pos,
            personal.eh_positions ?? [],
          );
          return {
            ...item,
            in_personal: true,
            current_silero: silero,
            current_accented: sileroToAccented(silero),
          };
        }
        return { ...item, in_personal: false };
      })
      .filter((item) => {
        if (hideKnown && (item.in_personal || item.in_base)) return false;
        if (!q) return true;
        return item.lemma.includes(q) || item.forms.some((f) => f.includes(q));
      });
  });

  readonly filteredPersonal = computed(() => {
    const q = this.personalSearch().trim().toLowerCase();
    const list = [...this.personalSurnames()].sort((a, b) => a.lemma.localeCompare(b.lemma, 'ru'));
    if (!q) return list;
    return list.filter((e) => e.lemma.includes(q));
  });

  readonly isDraftInPersonal = computed(() => {
    const lemma = this.draftLemma();
    return Boolean(lemma && this.personalMap().has(lemma));
  });

  readonly draftSilero = computed(() =>
    formatSileroWord(this.draftLemma(), this.draftStressPos(), this.draftYoPos(), this.draftEhPositions()),
  );

  readonly draftAccentedDisplay = computed(() => {
    const acc = sileroToAccented(this.draftSilero());
    return acc ? acc[0].toUpperCase() + acc.slice(1) : '';
  });

  readonly letterTiles = computed<LetterTile[]>(() => {
    const lemma = this.draftLemma();
    const sPos = this.draftStressPos();
    const yPos = this.draftYoPos();
    const ehSet = new Set(this.draftEhPositions());
    const tiles: LetterTile[] = [];
    for (let i = 0; i < lemma.length; i++) {
      const ch = lemma[i];
      const isYo = yPos === i || ch === 'ё';
      const isEh = ehSet.has(i);
      tiles.push({
        index: i,
        char: ch,
        isVowel: RUSSIAN_VOWELS.has(ch) || isYo || isEh,
        isYoCandidate: ch === 'е' || ch === 'ё',
        isEhCandidate: ch === 'е',
        isStressed: sPos === i,
        isYo,
        isEh,
      });
    }
    return tiles;
  });

  readonly expandedDraftForms = computed(() => {
    const lemma = this.draftLemma();
    if (!lemma) return [];
    return expandSurnameForms({
      lemma,
      stress_pos: this.draftStressPos(),
      yo_pos: this.draftYoPos(),
      declension: this.draftDeclension(),
      case_mode: this.draftCaseMode(),
      eh_positions: this.draftEhPositions(),
    });
  });

  constructor() {
    // Автоматически запускаем локальный сканер при смене открытой книги (без сброса ручных правок).
    effect(() => {
      const activeBook = this.book();
      const bookId = activeBook?.id ?? null;
      if (bookId && bookId !== this.lastScannedBookId) {
        this.lastScannedBookId = bookId;
        untracked(() => {
          void this.runScan();
        });
      } else if (!bookId) {
        this.lastScannedBookId = null;
        untracked(() => {
          this.scannedItems.set([]);
        });
      }
    });
  }

  /** Переключает подвкладку (Сканер / Мои фамилии) и закрывает мобильный экран редактора. */
  switchSubView(view: SubView): void {
    this.subView.set(view);
    this.mobileEditorOpen.set(false);
  }

  /** Закрывает полноэкранный редактор на мобильном устройстве и возвращает к списку. */
  closeMobileEditor(): void {
    this.mobileEditorOpen.set(false);
  }

  /** Выполняет локальное сканирование открытой книги и подтягивает актуальные ударения движка. */
  async runScan(): Promise<void> {
    const activeBook = this.book();
    if (!activeBook) return;

    this.scanning.set(true);
    this.notice.set('');
    try {
      const paragraphs = activeBook.paragraphs.map((p) => p.text);
      const found = scanBookParagraphsLocally(paragraphs, this.personalSurnames(), {
        minCount: this.minCount(),
        maxResults: 140,
      });

      const previewFn = this.previewWordsFn();
      if (previewFn && found.length > 0) {
        const previewMap = await previewFn(found.map((f) => f.lemma));
        for (const item of found) {
          const info = previewMap[item.lemma];
          if (info) {
            item.current_silero = info.silero || item.current_silero;
            item.current_accented = sileroToAccented(item.current_silero);
            item.in_base = Boolean(info.in_base);
            item.in_personal = Boolean(info.in_personal);
          }
        }
      }

      this.scannedItems.set(found);
      // На широком экране сразу подставляем первый элемент в правую колонку; на мобильном оставляем список.
      const isDesktop = typeof window === 'undefined' || window.innerWidth > 900;
      if (found.length > 0 && !this.draftLemma() && isDesktop) {
        this.selectScanned(found[0], false);
      }
    } finally {
      this.scanning.set(false);
    }
  }

  onMinCountChange(nextMin: number): void {
    this.minCount.set(nextMin);
    void this.runScan();
  }

  /** Открывает найденную в книге фамилию в редакторе ударений. */
  selectScanned(item: ScannedBookName, openMobile = true): void {
    this.notice.set('');
    this.selectedContext.set(item.sample_context || '');

    const existing = this.personalMap().get(item.lemma);
    if (existing) {
      this.draftLemma.set(existing.lemma);
      this.draftStressPos.set(existing.stress_pos);
      this.draftYoPos.set(existing.yo_pos);
      this.draftEhPositions.set([...(existing.eh_positions ?? [])]);
      this.draftDeclension.set(existing.declension);
      this.draftCaseMode.set(existing.case_mode);
    } else {
      const parsed = extractStressAndYo(item.current_silero, item.lemma);
      this.draftLemma.set(item.lemma);
      this.draftStressPos.set(parsed.stressPos);
      this.draftYoPos.set(parsed.yoPos);
      this.draftEhPositions.set(parsed.ehPositions);
      this.draftDeclension.set(item.suggested_declension);
      this.draftCaseMode.set(item.suggested_case_mode);
    }

    if (openMobile) {
      this.openMobileEditorView();
    }
  }

  /** Открывает запись из персонального списка в редакторе. */
  selectPersonal(entry: PersonalSurnameEntry, openMobile = true): void {
    this.notice.set('');
    this.selectedContext.set('');
    this.draftLemma.set(entry.lemma);
    this.draftStressPos.set(entry.stress_pos);
    this.draftYoPos.set(entry.yo_pos);
    this.draftEhPositions.set([...(entry.eh_positions ?? [])]);
    this.draftDeclension.set(entry.declension);
    this.draftCaseMode.set(entry.case_mode);
    if (openMobile) {
      this.openMobileEditorView();
    }
  }

  /** Создаёт черновик для ручного добавления новой фамилии из строки поиска. */
  startNewManualSurname(): void {
    const clean = this.personalSearch().trim().toLowerCase().replace(/[^а-яё]/g, '');
    if (clean.length < 2) {
      this.notice.set('Введите русскую фамилию или имя (от 2 букв) в поле поиска.');
      return;
    }
    const existing = this.personalMap().get(clean);
    if (existing) {
      this.selectPersonal(existing, true);
      return;
    }
    this.notice.set('');
    this.selectedContext.set('');
    this.draftLemma.set(clean);
    // Выбираем первую гласную по умолчанию как стартовую подсказку.
    let firstVowel = -1;
    let firstYo = -1;
    for (let i = 0; i < clean.length; i++) {
      if (clean[i] === 'ё' && firstYo < 0) firstYo = i;
      if (firstVowel < 0 && RUSSIAN_VOWELS.has(clean[i])) firstVowel = i;
    }
    this.draftStressPos.set(firstYo >= 0 ? firstYo : firstVowel);
    this.draftYoPos.set(firstYo);
    this.draftEhPositions.set([]);
    this.draftDeclension.set(guessSurnameDeclension(clean));
    this.draftCaseMode.set('any');
    this.openMobileEditorView();
  }

  /** Ставит или снимает ударение по клику на плитку гласной. */
  toggleStress(index: number): void {
    if (this.draftStressPos() === index) {
      this.draftStressPos.set(-1);
    } else {
      this.draftStressPos.set(index);
    }
  }

  /** Переключает «е» ↔ «ё» на выбранной позиции (снимает «э» и переносит ударение на «ё»). */
  toggleYo(index: number): void {
    if (this.draftYoPos() === index) {
      this.draftYoPos.set(-1);
    } else {
      this.draftEhPositions.update((list) => list.filter((p) => p !== index));
      this.draftYoPos.set(index);
      this.draftStressPos.set(index);
    }
  }

  /** Переключает «е» ↔ «э» на выбранной позиции (для твёрдого согласного, ударение не сдвигается). */
  toggleEh(index: number): void {
    const cur = this.draftEhPositions();
    if (cur.includes(index)) {
      this.draftEhPositions.set(cur.filter((p) => p !== index));
    } else {
      if (this.draftYoPos() === index) {
        this.draftYoPos.set(-1);
      }
      this.draftEhPositions.set([...cur, index].sort((a, b) => a - b));
    }
  }

  /** Озвучивает тестовую фразу с текущим черновиком ударения в выбранном голосе. */
  playDraftSample(): void {
    const lemma = this.draftLemma();
    if (!lemma) return;
    const forms = this.expandedDraftForms();
    const first = forms[0]?.silero || this.draftSilero();
    const second = forms[1]?.silero;
    const phrase = second && second !== first
      ? `Говорит ${first}. Мы встретили ${second}.`
      : `В комнате был ${first}.`;
    this.speakSample.emit(phrase);
  }

  /** Сохраняет текущий черновик в персональный словарь (мгновенно для Windows и Android). */
  saveCurrentDraft(): void {
    const lemma = this.draftLemma().trim().toLowerCase();
    if (!lemma || !/^[а-яё]+$/.test(lemma)) {
      this.notice.set('Основа фамилии должна состоять только из русских букв.');
      return;
    }
    const entry: PersonalSurnameEntry = {
      lemma,
      stress_pos: this.draftStressPos(),
      yo_pos: this.draftYoPos(),
      declension: this.draftDeclension(),
      case_mode: this.draftCaseMode(),
      eh_positions: [...this.draftEhPositions()],
    };

    const next = this.personalSurnames().filter((e) => e.lemma !== lemma);
    next.push(entry);
    next.sort((a, b) => a.lemma.localeCompare(b.lemma, 'ru'));

    this.personalSurnamesSaved.emit(next);
    this.notice.set(`Сохранено «${this.draftAccentedDisplay()}» (${this.expandedDraftForms().length} форм) — уже активно в озвучке.`);
  }

  /** Удаляет выбранную запись из персонального словаря. */
  deleteCurrentDraft(): void {
    const lemma = this.draftLemma();
    if (!lemma) return;
    const next = this.personalSurnames().filter((e) => e.lemma !== lemma);
    this.personalSurnamesSaved.emit(next);
    this.notice.set(`Удалено из персонального словаря: «${this.capitalize(lemma)}».`);
    this.mobileEditorOpen.set(false);
  }

  /** Выгружает персональный словарь в файл user_surnames.tsv. */
  exportTsv(): void {
    const entries = this.personalSurnames();
    if (entries.length === 0) return;
    const content = serializeSurnamesTsv(entries);
    const blob = new Blob([content], { type: 'text/tab-separated-values;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'user_surnames.tsv';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    this.notice.set(`Экспортировано фамилий: ${entries.length} (user_surnames.tsv).`);
  }

  /** Импортирует фамилии из выбранного .tsv файла и объединяет их с текущим персональным словарём. */
  async onImportTsv(event: Event): Promise<void> {
    const inputEl = event.target as HTMLInputElement | null;
    const file = inputEl?.files?.[0];
    if (!file) return;

    try {
      const text = await file.text();
      const parsed = parseSurnamesTsv(text);
      if (parsed.length === 0) {
        this.notice.set('В выбранном файле не найдено корректных строк формата TSV.');
        return;
      }

      const merged = new Map<string, PersonalSurnameEntry>();
      for (const cur of this.personalSurnames()) {
        merged.set(cur.lemma, cur);
      }
      for (const incoming of parsed) {
        merged.set(incoming.lemma, incoming);
      }
      const next = Array.from(merged.values()).sort((a, b) => a.lemma.localeCompare(b.lemma, 'ru'));
      this.personalSurnamesSaved.emit(next);
      this.notice.set(`Импортировано фамилий: ${parsed.length} (всего в словаре: ${next.length}).`);
    } catch (err) {
      this.notice.set(`Ошибка чтения файла: ${(err as Error).message}`);
    } finally {
      if (inputEl) inputEl.value = '';
    }
  }

  capitalize(word: string): string {
    return word ? word[0].toUpperCase() + word.slice(1) : '';
  }

  declLabel(decl: SurnameDeclension): string {
    return DECLENSION_LABELS[decl] || decl;
  }

  formatAccentedEntry(entry: PersonalSurnameEntry): string {
    return sileroToAccented(formatSileroWord(entry.lemma, entry.stress_pos, entry.yo_pos, entry.eh_positions ?? []));
  }

  /** Открывает мобильный экран редактора и прокручивает контейнер контента вверх. */
  private openMobileEditorView(): void {
    this.mobileEditorOpen.set(true);
    if (typeof document !== 'undefined') {
      const scrollHost = document.querySelector('.content-area');
      if (scrollHost) scrollHost.scrollTop = 0;
    }
  }
}
