/**
 * Изолированный компонент редактора общего контекстного словаря омографов (ru_homographs.json).
 * Позволяет настраивать зависимость ударения от соседних слов («его глаза́» vs «нет гла́за»),
 * просматривать транскрипцию вариантов и проверять звуком на тестовых фразах (Windows + Android).
 */

import { Component, computed, effect, input, output, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { HomographItem, HomographRule } from '../../models/dict.models';

interface EditableRuleDraft {
  stressed: string;
  prevWordsCsv: string;
  prevSuffixesCsv: string;
  prevExcludeCsv: string;
  nextWordsCsv: string;
  nextSuffixesCsv: string;
  nextExcludeCsv: string;
}

@Component({
  selector: 'de-homographs-editor',
  standalone: true,
  imports: [FormsModule],
  template: `
    <div class="homo-split">
      <!-- Левая колонка: список омографов -->
      <aside class="homo-list-pane">
        <div class="homo-list-header">
          <div class="search-row">
            <input
              type="search"
              placeholder="Фильтр омографов..."
              [ngModel]="search()"
              (ngModelChange)="search.set($event)"
            />
            <button type="button" class="btn btn-primary btn-sm" (click)="startCreate()">
              + Новый
            </button>
          </div>
          <div class="muted">Всего омографов: {{ items().length }}</div>
        </div>

        <div class="homo-scroll">
          @for (item of filteredItems(); track item.word) {
            <div
              class="homo-row"
              [class.selected]="!isCreating() && selectedWord() === item.word"
              (click)="selectItem(item)"
            >
              <div class="homo-row-top">
                <strong>{{ item.word }}</strong>
                <span class="badge badge-warn">{{ item.default_accented || item.default }}</span>
              </div>
              <div class="homo-variants">
                @for (r of item.rules; track $index) {
                  <span class="variant-pill">{{ r.accented || r.stressed }}</span>
                }
              </div>
              @if (item.description) {
                <div class="homo-desc">{{ item.description }}</div>
              }
            </div>
          }
        </div>
      </aside>

      <!-- Правая колонка: редактор выбранного омографа и правил контекста -->
      <section class="homo-editor-pane">
        <div class="editor-head">
          <div>
            <h2 class="editor-title">
              {{ isCreating() ? 'Новый контекстный омограф' : 'Омограф: ' + wordDraft() }}
            </h2>
            <p class="muted">
              Общий файл <code>models/ru_homographs.json</code> работает синхронно в Windows и
              Android. При совпадении контекстных маркеров слева или справа применяется правило,
              иначе — вариант по умолчанию.
            </p>
          </div>
          <div class="head-actions">
            @if (!isCreating() && selectedWord()) {
              <button
                type="button"
                class="btn btn-danger btn-sm"
                [disabled]="saving()"
                (click)="deleteRequested.emit(selectedWord()!)"
              >
                Удалить
              </button>
            }
            <button
              type="button"
              class="btn btn-primary"
              [disabled]="saving() || !isFormValid()"
              (click)="onSave()"
            >
              {{ saving() ? 'Сохранение...' : 'Сохранить (Windows + Android)' }}
            </button>
          </div>
        </div>

        <!-- Основные поля омографа -->
        <div class="card">
          <div class="base-grid">
            <label class="field">
              <span>Слово-омограф (ключ, нижний регистр)</span>
              <input
                type="text"
                placeholder="Например: глаза"
                [ngModel]="wordDraft()"
                (ngModelChange)="wordDraft.set($event)"
              />
            </label>

            <label class="field">
              <span>Ударение по умолчанию (формат Silero с «+»)</span>
              <div class="inline-play">
                <input
                  type="text"
                  placeholder="Например: глаз+а"
                  [ngModel]="defaultDraft()"
                  (ngModelChange)="defaultDraft.set($event)"
                />
                <button
                  type="button"
                  class="btn btn-secondary btn-sm"
                  [disabled]="!defaultDraft().trim() || speakingKey() === 'homo:default'"
                  (click)="speakDirectRequested.emit({ key: 'homo:default', text: defaultDraft() })"
                >
                  {{ speakingKey() === 'homo:default' ? '…' : '▶' }}
                </button>
              </div>
            </label>
          </div>

          <label class="field desc-field">
            <span>Пояснение (для памяти)</span>
            <input
              type="text"
              placeholder="Например: Мн. ч. «глаза́» vs род. п. ед. ч. «гла́за»"
              [ngModel]="descDraft()"
              (ngModelChange)="descDraft.set($event)"
            />
          </label>
        </div>

        <!-- Контекстные правила -->
        <div class="rules-header">
          <span class="section-title">Контекстные правила ({{ rulesDraft().length }})</span>
          <button type="button" class="btn btn-secondary btn-sm" (click)="addRule()">
            + Добавить правило
          </button>
        </div>

        @for (rule of rulesDraft(); track $index; let idx = $index) {
          <div class="card rule-card">
            <div class="rule-top">
              <label class="field rule-stress-field">
                <span>Вариант ударения при совпадении контекста (с «+»)</span>
                <div class="inline-play">
                  <input
                    type="text"
                    placeholder="Например: гл+аза"
                    [ngModel]="rule.stressed"
                    (ngModelChange)="updateRule(idx, 'stressed', $event)"
                  />
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    [disabled]="!rule.stressed.trim() || speakingKey() === 'homo:rule:' + idx"
                    (click)="speakDirectRequested.emit({ key: 'homo:rule:' + idx, text: rule.stressed })"
                  >
                    {{ speakingKey() === 'homo:rule:' + idx ? '…' : '▶' }}
                  </button>
                </div>
              </label>

              <button
                type="button"
                class="btn btn-danger btn-sm"
                (click)="removeRule(idx)"
              >
                Удалить правило
              </button>
            </div>

            <div class="rule-grid">
              <label class="field">
                <span>Слова слева (через запятую)</span>
                <textarea
                  rows="2"
                  placeholder="нет, без, одного, из, у, цвет..."
                  [ngModel]="rule.prevWordsCsv"
                  (ngModelChange)="updateRule(idx, 'prevWordsCsv', $event)"
                ></textarea>
              </label>

              <label class="field">
                <span>Окончания слова слева (через запятую)</span>
                <input
                  type="text"
                  placeholder="ого, его"
                  [ngModel]="rule.prevSuffixesCsv"
                  (ngModelChange)="updateRule(idx, 'prevSuffixesCsv', $event)"
                />
                <span class="sub-label">Исключения слева (не срабатывать на):</span>
                <input
                  type="text"
                  placeholder="его, него, всего, того"
                  [ngModel]="rule.prevExcludeCsv"
                  (ngModelChange)="updateRule(idx, 'prevExcludeCsv', $event)"
                />
              </label>

              <label class="field">
                <span>Слова справа (через запятую)</span>
                <textarea
                  rows="2"
                  placeholder="часть, половина, за, деньги..."
                  [ngModel]="rule.nextWordsCsv"
                  (ngModelChange)="updateRule(idx, 'nextWordsCsv', $event)"
                ></textarea>
              </label>

              <label class="field">
                <span>Окончания слова справа (через запятую)</span>
                <input
                  type="text"
                  placeholder="ть, ться"
                  [ngModel]="rule.nextSuffixesCsv"
                  (ngModelChange)="updateRule(idx, 'nextSuffixesCsv', $event)"
                />
                <span class="sub-label">Исключения справа:</span>
                <input
                  type="text"
                  placeholder=""
                  [ngModel]="rule.nextExcludeCsv"
                  (ngModelChange)="updateRule(idx, 'nextExcludeCsv', $event)"
                />
              </label>
            </div>
          </div>
        }

        <!-- Быстрая проверка контекста звуком -->
        <div class="card">
          <span class="section-title">Быстрая проверка контекста звуком</span>
          <p class="muted">
            Проверьте, как сохранённый омограф озвучивается в разных фразах (например, «его глаза»
            и «нет глаза»):
          </p>
          <div class="test-row">
            <input
              type="text"
              placeholder="Введите тестовую фразу..."
              [ngModel]="testPhrase()"
              (ngModelChange)="testPhrase.set($event)"
            />
            <button
              type="button"
              class="btn btn-secondary"
              [disabled]="!testPhrase().trim() || speakingKey() === 'homo:test'"
              (click)="speakPhraseRequested.emit(testPhrase())"
            >
              {{ speakingKey() === 'homo:test' ? 'Синтез...' : '▶ Прослушать фразу' }}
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

      .homo-split {
        flex: 1;
        min-height: 0;
        height: 100%;
        overflow: hidden;
        display: grid;
        grid-template-columns: 340px 1fr;
        grid-template-rows: minmax(0, 1fr);
      }

      .homo-list-pane {
        display: flex;
        flex-direction: column;
        min-height: 0;
        height: 100%;
        overflow: hidden;
        background: var(--bg-panel);
        border-right: 1px solid var(--border);
      }

      .homo-list-header {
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

      .homo-scroll {
        flex: 1;
        min-height: 0;
        overflow-y: auto;
        padding: 8px;
        display: flex;
        flex-direction: column;
        gap: 6px;
      }

      .homo-row {
        padding: 10px 11px;
        border-radius: 8px;
        background: var(--bg-card);
        border: 1px solid transparent;
        cursor: pointer;
        display: flex;
        flex-direction: column;
        gap: 5px;
      }

      .homo-row:hover {
        border-color: var(--border-strong);
      }

      .homo-row.selected {
        border-color: var(--accent);
        background: rgba(79, 124, 255, 0.13);
      }

      .homo-row-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        font-size: 15px;
      }

      .homo-variants {
        display: flex;
        flex-wrap: wrap;
        gap: 5px;
      }

      .variant-pill {
        font-size: 11.5px;
        padding: 1px 7px;
        border-radius: 999px;
        background: var(--accent-soft);
        color: #9cb8ff;
      }

      .homo-desc {
        font-size: 11.5px;
        color: var(--text-muted);
        line-height: 1.35;
      }

      .homo-editor-pane {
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
        align-items: center;
        gap: 8px;
      }

      .base-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 12px;
      }

      .desc-field {
        margin-top: 10px;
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

      .sub-label {
        margin-top: 6px;
        font-size: 11.5px;
        color: var(--text-muted);
      }

      .inline-play {
        display: flex;
        gap: 6px;
      }

      .rules-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
      }

      .section-title {
        font-size: 12.5px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.4px;
        color: #cfd8f5;
      }

      .rule-card {
        display: flex;
        flex-direction: column;
        gap: 12px;
      }

      .rule-top {
        display: flex;
        align-items: flex-end;
        justify-content: space-between;
        gap: 12px;
        flex-wrap: wrap;
      }

      .rule-stress-field {
        flex: 1;
        min-width: 240px;
      }

      .rule-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 12px;
      }

      .test-row {
        margin-top: 8px;
        display: flex;
        gap: 8px;
      }

      @media (max-width: 960px) {
        .homo-split {
          grid-template-columns: 1fr;
          grid-template-rows: minmax(240px, 38vh) minmax(0, 1fr);
        }
        .base-grid,
        .rule-grid {
          grid-template-columns: 1fr;
        }
      }
    `,
  ],
})
export class HomographsEditorComponent {
  readonly items = input<HomographItem[]>([]);
  readonly focusWord = input<string | null>(null);
  readonly saving = input<boolean>(false);
  readonly speakingKey = input<string | null>(null);

  readonly saveRequested = output<HomographItem>();
  readonly deleteRequested = output<string>();
  readonly speakDirectRequested = output<{ key: string; text: string }>();
  readonly speakPhraseRequested = output<string>();

  readonly search = signal<string>('');
  readonly selectedWord = signal<string | null>(null);
  readonly isCreating = signal<boolean>(false);

  readonly wordDraft = signal<string>('');
  readonly defaultDraft = signal<string>('');
  readonly descDraft = signal<string>('');
  readonly rulesDraft = signal<EditableRuleDraft[]>([]);
  readonly testPhrase = signal<string>('Его глаза блестели, а у пирата нет глаза.');

  readonly filteredItems = computed(() => {
    const q = this.search().trim().toLowerCase();
    const list = this.items();
    if (!q) return list;
    return list.filter(
      (i) => i.word.includes(q) || i.description.toLowerCase().includes(q),
    );
  });

  readonly isFormValid = computed(() => {
    const w = this.wordDraft().trim().toLowerCase();
    const d = this.defaultDraft().trim();
    if (!/^[а-яё]+$/.test(w) || !d.includes('+')) return false;
    return this.rulesDraft().every((r) => r.stressed.trim().includes('+'));
  });

  constructor() {
    effect(() => {
      const list = this.items();
      const target = this.focusWord();
      if (target) {
        const found = list.find((i) => i.word === target);
        if (found) {
          this.selectItem(found);
          return;
        }
      }
      if (!this.isCreating() && !this.selectedWord() && list.length > 0) {
        this.selectItem(list[0]);
      }
    });
  }

  selectItem(item: HomographItem): void {
    this.isCreating.set(false);
    this.selectedWord.set(item.word);
    this.wordDraft.set(item.word);
    this.defaultDraft.set(item.default);
    this.descDraft.set(item.description || '');
    this.rulesDraft.set(
      item.rules.map((r) => ({
        stressed: r.stressed,
        prevWordsCsv: r.prev_words.join(', '),
        prevSuffixesCsv: r.prev_suffixes.join(', '),
        prevExcludeCsv: r.prev_exclude.join(', '),
        nextWordsCsv: r.next_words.join(', '),
        nextSuffixesCsv: r.next_suffixes.join(', '),
        nextExcludeCsv: r.next_exclude.join(', '),
      })),
    );
  }

  startCreate(): void {
    this.isCreating.set(true);
    this.selectedWord.set(null);
    this.wordDraft.set('');
    this.defaultDraft.set('');
    this.descDraft.set('');
    this.rulesDraft.set([
      {
        stressed: '',
        prevWordsCsv: '',
        prevSuffixesCsv: '',
        prevExcludeCsv: '',
        nextWordsCsv: '',
        nextSuffixesCsv: '',
        nextExcludeCsv: '',
      },
    ]);
  }

  addRule(): void {
    this.rulesDraft.update((list) => [
      ...list,
      {
        stressed: '',
        prevWordsCsv: '',
        prevSuffixesCsv: '',
        prevExcludeCsv: '',
        nextWordsCsv: '',
        nextSuffixesCsv: '',
        nextExcludeCsv: '',
      },
    ]);
  }

  removeRule(idx: number): void {
    this.rulesDraft.update((list) => list.filter((_, i) => i !== idx));
  }

  updateRule(idx: number, field: keyof EditableRuleDraft, value: string): void {
    this.rulesDraft.update((list) =>
      list.map((r, i) => (i === idx ? { ...r, [field]: value } : r)),
    );
  }

  onSave(): void {
    if (!this.isFormValid()) return;
    const rules: HomographRule[] = this.rulesDraft().map((r) => ({
      stressed: r.stressed.trim().toLowerCase(),
      prev_words: this.splitCsv(r.prevWordsCsv),
      prev_suffixes: this.splitCsv(r.prevSuffixesCsv),
      prev_exclude: this.splitCsv(r.prevExcludeCsv),
      next_words: this.splitCsv(r.nextWordsCsv),
      next_suffixes: this.splitCsv(r.nextSuffixesCsv),
      next_exclude: this.splitCsv(r.nextExcludeCsv),
    }));

    this.saveRequested.emit({
      word: this.wordDraft().trim().toLowerCase(),
      default: this.defaultDraft().trim().toLowerCase(),
      description: this.descDraft().trim(),
      rules,
    });
  }

  private splitCsv(raw: string): string[] {
    return raw
      .split(/[,;\n]+/)
      .map((s) => s.trim().toLowerCase())
      .filter((s) => s.length > 0);
  }
}
