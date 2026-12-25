/**
 * Изолированный standalone-компонент редактора общего словаря имён и фамилий (ru_surnames.tsv).
 * Позволяет редактировать основу (лемму), кликом по гласной выбирать ударение и «ё»,
 * задавать тип склонения и режим регистра («Всегда» / «Только с заглавной как фамилия»),
 * просматривать и прослушивать все автоматически сгенерированные падежные формы.
 */

import { Component, computed, effect, input, output, signal, untracked } from '@angular/core';
import { FormsModule } from '@angular/forms';
import {
  SurnameCaseMode,
  SurnameDeclension,
  SurnameItem,
  SurnamesStats,
} from '../../models/dict.models';

const RU_VOWELS = new Set(['а', 'о', 'у', 'ы', 'э', 'и', 'е', 'я', 'ё', 'ю']);

export interface SurnameDraftSeed {
  lemma: string;
  stressPos: number;
  yoPos: number;
  ehPositions?: number[];
  declension: SurnameDeclension;
  caseMode: SurnameCaseMode;
}

@Component({
  selector: 'de-surnames-editor',
  standalone: true,
  imports: [FormsModule],
  template: `
    <div class="surn-split">
      <!-- Левая панель: поиск и список основ фамилий -->
      <aside class="surn-list-pane">
        <div class="surn-list-head">
          <div class="search-row">
            <input
              type="search"
              placeholder="Поиск фамилии или имени..."
              [ngModel]="search()"
              (ngModelChange)="search.set($event)"
            />
            <button type="button" class="btn btn-primary btn-sm" (click)="startCreate()">
              + Новая
            </button>
          </div>
          @if (stats(); as st) {
            <div class="muted">
              Основ: {{ st.lemmas }} • Автоформ (падежей): {{ st.expanded_forms }}
            </div>
          }
        </div>

        <div class="surn-scroll">
          @for (item of filteredItems(); track item.lemma) {
            <div
              class="surn-row"
              [class.selected]="!isCreating() && selectedLemma() === item.lemma"
              (click)="selectItem(item)"
            >
              <div class="surn-main">
                <div class="surn-top">
                  <strong>{{ item.accented }}</strong>
                  @if (item.yo_pos >= 0) {
                    <span class="yo-tag">ё</span>
                  }
                  @if (item.eh_positions && item.eh_positions.length > 0) {
                    <span class="eh-tag">э</span>
                  }
                  <span
                    class="mode-tag"
                    [class.cap]="item.case_mode === 'cap'"
                  >
                    {{ item.case_mode === 'cap' ? 'С заглавной' : 'Всегда' }}
                  </span>
                </div>
                <div class="surn-sub">
                  <span class="mono">{{ item.silero }}</span>
                  <span class="muted">{{ item.forms_count }} форм</span>
                </div>
              </div>
              <button
                type="button"
                class="btn btn-secondary btn-sm btn-icon"
                [disabled]="speakingKey() === 'surn:row:' + item.lemma"
                (click)="$event.stopPropagation(); speakDirectRequested.emit({ key: 'surn:row:' + item.lemma, text: item.silero })"
              >
                {{ speakingKey() === 'surn:row:' + item.lemma ? '…' : '▶' }}
              </button>
            </div>
          }
        </div>
      </aside>

      <!-- Правая панель: редактор основы и предпросмотр всех падежей -->
      <section class="surn-editor-pane">
        <div class="editor-head">
          <div>
            <h2 class="editor-title">
              {{ isCreating() ? 'Добавление фамилии / имени' : 'Фамилия: ' + cleanLemma() }}
            </h2>
            <p class="muted">
              Хранится по основе в <code>models/ru_surnames.tsv</code> и синхронизируется с Android.
              Все падежи генерируются автоматически при загрузке.
            </p>
          </div>
          <div class="head-actions">
            @if (!isCreating() && selectedLemma()) {
              <button
                type="button"
                class="btn btn-danger btn-sm"
                [disabled]="saving()"
                (click)="deleteRequested.emit(selectedLemma()!)"
              >
                Удалить
              </button>
            }
            <button
              type="button"
              class="btn btn-primary"
              [disabled]="saving() || !isValid()"
              (click)="onSave()"
            >
              {{ saving() ? 'Сохранение...' : 'Сохранить (Windows + Android)' }}
            </button>
          </div>
        </div>

        <div class="card">
          <div class="form-grid">
            <label class="field">
              <span>Основа (именительный падеж, нижний регистр)</span>
              <input
                type="text"
                placeholder="Например: королев, волков, фандорин"
                [ngModel]="lemmaDraft()"
                (ngModelChange)="onLemmaChange($event)"
              />
            </label>

            <label class="field">
              <span>Тип склонения</span>
              <select
                [ngModel]="declensionDraft()"
                (ngModelChange)="onDeclensionChange($event)"
              >
                <option value="ov">-ов / -ев / -ёв (Королёв, Волков)</option>
                <option value="in">-ин / -ын (Пушкин, Фандорин)</option>
                <option value="skiy">-ский / -цкий (Достоевский)</option>
                <option value="oy">-ой (Толстой, Донской)</option>
                <option value="masc">Муж. на согласную (Поттер, Холмс)</option>
                <option value="fem">Жен. на -а / -я (Гермиона, Ахматова)</option>
                <option value="none">Несклоняемая (Шевченко, Дарси, Гарри)</option>
              </select>
            </label>

            <label class="field">
              <span>Режим распознавания</span>
              <select
                [ngModel]="caseModeDraft()"
                (ngModelChange)="onCaseModeChange($event)"
              >
                <option value="any">Всегда (однозначная фамилия / с «ё»)</option>
                <option value="cap">Только с заглавной / после имени или звания (омонимы: Волков, Морозов)</option>
              </select>
            </label>
          </div>

          @if (tiles().length > 0) {
            <div class="tiles-block">
              <div class="tiles-head">
                <span class="muted">Кликните по гласной для ударения (повторный клик убирает ударение):</span>
                <button
                  type="button"
                  class="btn btn-sm"
                  [class.btn-danger]="stressPosDraft() >= 0"
                  [class.btn-ghost]="stressPosDraft() < 0"
                  [disabled]="stressPosDraft() < 0"
                  (click)="clearStress()"
                >
                  {{ stressPosDraft() >= 0 ? '✕ Убрать ударение' : 'Ударение не задано' }}
                </button>
              </div>
              <div class="tiles-row">
                @for (t of tiles(); track t.index) {
                  <div class="tile-col">
                    <button
                      type="button"
                      class="letter-tile"
                      [class.vowel]="t.isVowel"
                      [class.stressed]="t.isStressed"
                      [class.yo-active]="t.isYo"
                      [class.eh-active]="t.isEh"
                      [disabled]="!t.isVowel"
                      (click)="toggleStress(t.index)"
                    >
                      @if (t.isStressed) {
                        <span class="stress-mark">+</span>
                      }
                      <span>{{ t.displayChar }}</span>
                    </button>
                    <span class="tile-idx">{{ t.index }}</span>
                    @if (t.canBeYo || t.canBeEh) {
                      <div class="e-toggles">
                        @if (t.canBeYo) {
                          <button
                            type="button"
                            class="yo-toggle"
                            [class.active]="t.isYo"
                            title="Переключить е → ё"
                            (click)="toggleYo(t.index)"
                          >
                            ё
                          </button>
                        }
                        @if (t.canBeEh) {
                          <button
                            type="button"
                            class="eh-toggle"
                            [class.active]="t.isEh"
                            title="Переключить е → э (твёрдый согласный)"
                            (click)="toggleEh(t.index)"
                          >
                            э
                          </button>
                        }
                      </div>
                    } @else {
                      <span class="yo-spacer"></span>
                    }
                  </div>
                }
              </div>
            </div>
          }
        </div>

        <!-- Автоматически сгенерированные падежи -->
        @if (preview(); as pr) {
          <div class="card">
            <div class="section-head">
              <div>
                <span class="section-title">
                  Автоматически сгенерированные формы ({{ pr.inflections?.length || pr.forms_count }})
                </span>
                <div class="muted">Строка TSV: <code>{{ pr.tsv_line }}</code></div>
              </div>
              <button
                type="button"
                class="btn btn-primary btn-sm"
                [disabled]="speakingKey() === 'surn:base'"
                (click)="speakDirectRequested.emit({ key: 'surn:base', text: pr.silero })"
              >
                {{ speakingKey() === 'surn:base' ? 'Синтез...' : '▶ Прослушать основу' }}
              </button>
            </div>

            <div class="forms-grid">
              @for (f of pr.inflections || []; track f.plain) {
                <div class="form-chip">
                  <div class="form-info">
                    <strong>{{ f.accented }}</strong>
                    <span class="mono muted">{{ f.silero }}</span>
                    <span class="phonetic">{{ f.phonetic_ru }}</span>
                  </div>
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm btn-icon"
                    [disabled]="speakingKey() === 'surn:f:' + f.plain"
                    (click)="speakDirectRequested.emit({ key: 'surn:f:' + f.plain, text: f.silero })"
                  >
                    {{ speakingKey() === 'surn:f:' + f.plain ? '…' : '▶' }}
                  </button>
                </div>
              }
            </div>
          </div>
        }

        <!-- Проверка в контексте фразы -->
        <div class="card">
          <span class="section-title">Проверка распознавания в предложении</span>
          <p class="muted">
            Например, для омонима: «Сергей Волков увидел стаю волков.» — проверяет срабатывание
            детектора регистра и званий (для сохранённой фамилии).
          </p>
          <div class="test-row">
            <input
              type="text"
              [ngModel]="testPhrase()"
              (ngModelChange)="testPhrase.set($event)"
            />
            <button
              type="button"
              class="btn btn-secondary"
              [disabled]="!testPhrase().trim() || speakingKey() === 'surn:test'"
              (click)="speakPhraseRequested.emit(testPhrase())"
            >
              {{ speakingKey() === 'surn:test' ? 'Синтез...' : '▶ Прослушать фразу' }}
            </button>
          </div>
        </div>
      </section>
    </div>
  `,
  styles: [
    `
      :host {
        display: flex;
        flex: 1;
        min-height: 0;
        height: 100%;
        overflow: hidden;
      }

      .surn-split {
        flex: 1;
        min-height: 0;
        height: 100%;
        overflow: hidden;
        display: grid;
        grid-template-columns: 350px 1fr;
        grid-template-rows: minmax(0, 1fr);
      }

      .surn-list-pane {
        display: flex;
        flex-direction: column;
        min-height: 0;
        height: 100%;
        overflow: hidden;
        background: var(--bg-panel);
        border-right: 1px solid var(--border);
      }

      .surn-list-head {
        flex-shrink: 0;
        display: flex;
        flex-direction: column;
        gap: 8px;
        padding: 12px;
        border-bottom: 1px solid var(--border);
      }

      .search-row {
        display: flex;
        gap: 8px;
      }

      .surn-scroll {
        flex: 1;
        min-height: 0;
        overflow-y: auto;
        padding: 8px;
        display: flex;
        flex-direction: column;
        gap: 5px;
      }

      .surn-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        padding: 9px 10px;
        border-radius: 8px;
        background: var(--bg-card);
        border: 1px solid transparent;
        cursor: pointer;
      }

      .surn-row:hover {
        border-color: var(--border-strong);
      }

      .surn-row.selected {
        border-color: var(--accent);
        background: rgba(79, 124, 255, 0.13);
      }

      .surn-main {
        display: flex;
        flex-direction: column;
        gap: 3px;
        min-width: 0;
      }

      .surn-top {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 6px;
        font-size: 14.5px;
      }

      .yo-tag {
        font-size: 10.5px;
        font-weight: 700;
        padding: 0 6px;
        border-radius: 999px;
        background: var(--yo-soft);
        color: var(--yo-color);
      }

      .mode-tag {
        font-size: 10.5px;
        padding: 1px 6px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.08);
        color: var(--text-muted);
      }

      .mode-tag.cap {
        background: rgba(154, 120, 255, 0.2);
        color: #c8b3ff;
      }

      .surn-sub {
        display: flex;
        gap: 10px;
        font-size: 12px;
        color: #9cb8ff;
      }

      .surn-editor-pane {
        height: 100%;
        min-height: 0;
        overflow-y: auto;
        padding: 18px 22px;
        display: flex;
        flex-direction: column;
        gap: 14px;
      }

      .editor-head {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-start;
        gap: 12px;
      }

      .editor-title {
        margin: 0 0 4px 0;
        font-size: 19px;
      }

      .head-actions {
        display: flex;
        gap: 8px;
      }

      .form-grid {
        display: grid;
        grid-template-columns: 1fr 1fr 1fr;
        gap: 12px;
      }

      .field {
        display: flex;
        flex-direction: column;
        gap: 5px;
      }

      .field > span {
        font-size: 12px;
        color: var(--text-muted);
      }

      .tiles-block {
        margin-top: 14px;
        padding-top: 14px;
        border-top: 1px solid var(--border);
      }

      .tiles-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 10px;
      }

      .tiles-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
      }

      .tile-col {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 4px;
      }

      .letter-tile {
        position: relative;
        width: 46px;
        height: 52px;
        border-radius: 10px;
        border: 1px solid var(--border);
        background: var(--bg-input);
        color: var(--text-muted);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 21px;
        font-weight: 700;
        cursor: default;
      }

      .letter-tile.vowel {
        color: var(--text-main);
        background: var(--bg-elevated);
        border-color: var(--border-strong);
        cursor: pointer;
      }

      .letter-tile.stressed {
        background: var(--accent);
        border-color: #82a3ff;
        color: #fff;
        box-shadow: 0 0 0 3px rgba(79, 124, 255, 0.28);
      }

      .letter-tile.yo-active:not(.stressed) {
        border-color: var(--yo-color);
        color: var(--yo-color);
      }

      .stress-mark {
        position: absolute;
        top: 2px;
        left: 6px;
        font-size: 13px;
        font-weight: 800;
        color: #ffe28a;
      }

      .tile-idx {
        font-size: 11px;
        font-family: var(--font-mono);
        color: var(--text-muted);
      }

      .yo-toggle {
        width: 30px;
        height: 22px;
        border-radius: 6px;
        border: 1px solid var(--border);
        background: var(--bg-input);
        color: var(--text-muted);
        font-size: 12px;
        font-weight: 700;
        cursor: pointer;
      }

      .yo-toggle.active {
        background: var(--yo-soft);
        border-color: var(--yo-color);
        color: var(--yo-color);
      }

      .yo-spacer {
        height: 22px;
      }

      .section-head {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 12px;
      }

      .section-title {
        font-size: 12.5px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.4px;
        color: #cfd8f5;
      }

      .forms-grid {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
        gap: 8px;
      }

      .form-chip {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        padding: 8px 10px;
        border-radius: 8px;
        background: var(--bg-input);
        border: 1px solid var(--border);
      }

      .form-info {
        display: flex;
        flex-direction: column;
        gap: 2px;
        font-size: 13px;
      }

      .phonetic {
        font-size: 11.5px;
        color: #8ee0b5;
      }

      .eh-tag {
        padding: 1px 6px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 700;
        background: rgba(240, 165, 50, 0.2);
        color: #ffd085;
        border: 1px solid rgba(240, 165, 50, 0.45);
      }

      .letter-tile.eh-active:not(.stressed) {
        border-color: #f0a532;
        color: #ffd085;
        background: rgba(240, 165, 50, 0.14);
      }

      .e-toggles {
        display: flex;
        gap: 4px;
      }

      .eh-toggle {
        width: 26px;
        height: 24px;
        border-radius: 6px;
        border: 1px solid rgba(243, 174, 78, 0.55);
        background: rgba(184, 111, 24, 0.18);
        color: #ffd58a;
        font-size: 12.5px;
        font-weight: 700;
        cursor: pointer;
        padding: 0;
      }

      .eh-toggle.active {
        background: #c97a16;
        border-color: #ffd085;
        color: #fff;
      }

      .test-row {
        margin-top: 8px;
        display: flex;
        gap: 8px;
      }

      @media (max-width: 1020px) {
        .form-grid {
          grid-template-columns: 1fr;
        }
        .surn-split {
          grid-template-columns: 1fr;
          grid-template-rows: minmax(240px, 38vh) minmax(0, 1fr);
        }
      }
    `,
  ],
})
export class SurnamesEditorComponent {
  readonly items = input<SurnameItem[]>([]);
  readonly stats = input<SurnamesStats | null>(null);
  readonly preview = input<SurnameItem | null>(null);
  readonly seedDraft = input<SurnameDraftSeed | null>(null);
  readonly saving = input<boolean>(false);
  readonly speakingKey = input<string | null>(null);

  readonly previewRequested = output<{
    lemma: string;
    stress_pos: number;
    yo_pos: number;
    eh_positions: number[];
    declension: SurnameDeclension;
    case_mode: SurnameCaseMode;
  }>();
  readonly saveRequested = output<{
    lemma: string;
    stress_pos: number;
    yo_pos: number;
    eh_positions: number[];
    declension: SurnameDeclension;
    case_mode: SurnameCaseMode;
  }>();
  readonly deleteRequested = output<string>();
  readonly speakDirectRequested = output<{ key: string; text: string }>();
  readonly speakPhraseRequested = output<string>();

  readonly search = signal<string>('');
  readonly selectedLemma = signal<string | null>(null);
  readonly isCreating = signal<boolean>(false);

  readonly lemmaDraft = signal<string>('');
  readonly stressPosDraft = signal<number>(-1);
  readonly yoPosDraft = signal<number>(-1);
  readonly ehPositionsDraft = signal<number[]>([]);
  readonly declensionDraft = signal<SurnameDeclension>('ov');
  readonly caseModeDraft = signal<SurnameCaseMode>('any');
  readonly testPhrase = signal<string>('Сергей Волков увидел стаю волков в лесу.');

  readonly cleanLemma = computed(() => this.lemmaDraft().trim().toLowerCase());
  readonly isValid = computed(() => /^[а-яё]+$/.test(this.cleanLemma()));

  readonly filteredItems = computed(() => {
    const q = this.search().trim().toLowerCase();
    const list = this.items();
    if (!q) return list;
    return list.filter((i) => i.lemma.includes(q) || i.silero.includes(q));
  });

  readonly tiles = computed(() => {
    const w = this.cleanLemma();
    const s = this.stressPosDraft();
    const y = this.yoPosDraft();
    const ehSet = new Set(this.ehPositionsDraft());
    const out: Array<{
      index: number;
      displayChar: string;
      isVowel: boolean;
      canBeYo: boolean;
      canBeEh: boolean;
      isStressed: boolean;
      isYo: boolean;
      isEh: boolean;
    }> = [];
    for (let i = 0; i < w.length; i++) {
      const ch = w[i];
      const isYo = y === i && (ch === 'е' || ch === 'ё');
      const isEh = ehSet.has(i) && ch === 'е';
      out.push({
        index: i,
        displayChar: isYo ? 'ё' : (isEh ? 'э' : ch),
        isVowel: RU_VOWELS.has(ch),
        canBeYo: ch === 'е' || ch === 'ё',
        canBeEh: ch === 'е',
        isStressed: s === i,
        isYo,
        isEh,
      });
    }
    return out;
  });

  private lastAppliedSeed: SurnameDraftSeed | null = null;

  constructor() {
    effect(() => {
      const seed = this.seedDraft();
      const list = this.items();
      untracked(() => {
        if (seed && seed !== this.lastAppliedSeed) {
          this.lastAppliedSeed = seed;
          const existing = list.find((i) => i.lemma === seed.lemma);
          if (existing) {
            this.selectItem(existing);
          } else {
            this.isCreating.set(true);
            this.selectedLemma.set(null);
            this.lemmaDraft.set(seed.lemma);
            this.stressPosDraft.set(seed.stressPos);
            this.yoPosDraft.set(seed.yoPos);
            this.ehPositionsDraft.set([...(seed.ehPositions ?? [])]);
            this.declensionDraft.set(seed.declension);
            this.caseModeDraft.set(seed.caseMode);
            this.emitPreview();
          }
          return;
        }
        if (!seed) {
          this.lastAppliedSeed = null;
        }
        if (!this.isCreating() && !this.selectedLemma() && list.length > 0) {
          this.selectItem(list[0]);
        }
      });
    });
  }

  selectItem(item: SurnameItem): void {
    this.isCreating.set(false);
    this.selectedLemma.set(item.lemma);
    this.lemmaDraft.set(item.lemma);
    this.stressPosDraft.set(item.stress_pos);
    this.yoPosDraft.set(item.yo_pos);
    this.ehPositionsDraft.set([...(item.eh_positions ?? [])]);
    this.declensionDraft.set(item.declension);
    this.caseModeDraft.set(item.case_mode);
    this.emitPreview();
  }

  startCreate(): void {
    this.isCreating.set(true);
    this.selectedLemma.set(null);
    this.lemmaDraft.set('');
    this.stressPosDraft.set(-1);
    this.yoPosDraft.set(-1);
    this.ehPositionsDraft.set([]);
    this.declensionDraft.set('ov');
    this.caseModeDraft.set('any');
  }

  onLemmaChange(val: string): void {
    this.lemmaDraft.set(val);
    const w = val.trim().toLowerCase();
    let s = this.stressPosDraft();
    let y = this.yoPosDraft();
    if (s >= w.length || (s >= 0 && !RU_VOWELS.has(w[s]))) {
      s = this.firstVowel(w);
      this.stressPosDraft.set(s);
    }
    if (y >= w.length || (y >= 0 && w[y] !== 'е' && w[y] !== 'ё')) {
      y = -1;
      this.yoPosDraft.set(y);
    }
    this.ehPositionsDraft.set(this.ehPositionsDraft().filter((p) => p >= 0 && p < w.length && w[p] === 'е' && p !== y));
    this.emitPreview();
  }

  onDeclensionChange(val: SurnameDeclension): void {
    this.declensionDraft.set(val);
    this.emitPreview();
  }

  onCaseModeChange(val: SurnameCaseMode): void {
    this.caseModeDraft.set(val);
    this.emitPreview();
  }

  toggleStress(idx: number): void {
    this.stressPosDraft.set(this.stressPosDraft() === idx ? -1 : idx);
    this.emitPreview();
  }

  clearStress(): void {
    this.stressPosDraft.set(-1);
    this.emitPreview();
  }

  toggleYo(idx: number): void {
    const nextYo = this.yoPosDraft() === idx ? -1 : idx;
    if (nextYo >= 0) {
      this.ehPositionsDraft.update((list) => list.filter((p) => p !== nextYo));
    }
    this.yoPosDraft.set(nextYo);
    this.emitPreview();
  }

  /** Переключает замену е → э на указанном индексе (без изменения ударения). */
  toggleEh(idx: number): void {
    const cur = this.ehPositionsDraft();
    if (cur.includes(idx)) {
      this.ehPositionsDraft.set(cur.filter((p) => p !== idx));
    } else {
      if (this.yoPosDraft() === idx) {
        this.yoPosDraft.set(-1);
      }
      this.ehPositionsDraft.set([...cur, idx].sort((a, b) => a - b));
    }
    this.emitPreview();
  }

  onSave(): void {
    if (!this.isValid()) return;
    this.saveRequested.emit({
      lemma: this.cleanLemma(),
      stress_pos: this.stressPosDraft(),
      yo_pos: this.yoPosDraft(),
      eh_positions: [...this.ehPositionsDraft()],
      declension: this.declensionDraft(),
      case_mode: this.caseModeDraft(),
    });
  }

  private emitPreview(): void {
    if (!this.isValid()) return;
    this.previewRequested.emit({
      lemma: this.cleanLemma(),
      stress_pos: this.stressPosDraft(),
      yo_pos: this.yoPosDraft(),
      eh_positions: [...this.ehPositionsDraft()],
      declension: this.declensionDraft(),
      case_mode: this.caseModeDraft(),
    });
  }

  private firstVowel(w: string): number {
    for (let i = 0; i < w.length; i++) {
      if (RU_VOWELS.has(w[i])) return i;
    }
    return -1;
  }
}
