/**
 * Изолированный компонент визуального редактора одного слова общего словаря (ru_stress_dict.tsv).
 * Позволяет кликом по буквам выбирать ударную гласную и позицию «ё», просматривать все виды
 * транскрипции в реальном времени, сравнивать с нейросетью и сразу прослушивать через Silero v5.
 */

import { Component, computed, effect, input, output, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { NeuralSuggestion, StressWordItem } from '../../models/dict.models';

const RU_VOWELS = new Set(['а', 'о', 'у', 'ы', 'э', 'и', 'е', 'я', 'ё', 'ю']);

export interface LetterTile {
  index: number;
  char: string;
  displayChar: string;
  isVowel: boolean;
  canBeYo: boolean;
  canBeEh: boolean;
  isStressed: boolean;
  isYo: boolean;
  isEh: boolean;
}

@Component({
  selector: 'de-word-editor',
  standalone: true,
  imports: [FormsModule],
  template: `
    <section class="editor-pane">
      <div class="editor-header">
        <div>
          <h2 class="editor-title">
            {{ isNewMode() ? 'Добавление слова в общий словарь' : 'Редактирование слова' }}
          </h2>
          <p class="muted">
            Изменения сохраняются в общий <code>models/ru_stress_dict.tsv</code> и автоматически
            синхронизируются с Android (<code>assets/models/ru_stress_dict.tsv</code>).
          </p>
        </div>

        <div class="header-actions">
          @if (!isNewMode() && existsInDict()) {
            <button
              class="btn btn-danger btn-sm"
              [disabled]="saving()"
              (click)="deleteRequested.emit(cleanWord())"
            >
              Удалить из словаря
            </button>
          }
          <button
            class="btn btn-primary"
            [disabled]="saving() || !isWordValid()"
            (click)="onSave()"
          >
            {{ saving() ? 'Сохранение...' : 'Сохранить (Windows + Android)' }}
          </button>
        </div>
      </div>

      <!-- Поле ввода слова и числовых индексов -->
      <div class="card">
        <div class="word-inputs-grid">
          <label class="field">
            <span>Слово (ключ в нижнем регистре, только русские буквы)</span>
            <input
              type="text"
              placeholder="Например: договора, нее, гарри"
              [ngModel]="wordInput()"
              (ngModelChange)="onWordInputChange($event)"
            />
          </label>

          <label class="field small-field">
            <span>Индекс ударения</span>
            <input
              type="number"
              [min]="-1"
              [max]="cleanWord().length - 1"
              [ngModel]="stressPos()"
              (ngModelChange)="onManualStressChange($event)"
            />
          </label>

          <label class="field small-field">
            <span>Индекс «ё» (-1 нет)</span>
            <input
              type="number"
              [min]="-1"
              [max]="cleanWord().length - 1"
              [ngModel]="yoPos()"
              (ngModelChange)="onManualYoChange($event)"
            />
          </label>
        </div>

        @if (cleanWord().length > 0 && !isWordValid()) {
          <div class="validation-error">
            Слово должно состоять только из русских букв (а–я, ё) без пробелов и знаков препинания.
          </div>
        }

        <!-- Интерактивная лента букв -->
        @if (tiles().length > 0) {
          <div class="tiles-section">
            <div class="tiles-caption">
              <span>
                Кликните по гласной для ударения. Под буквой «е» можно включить «ё» или «э» (твёрдый согласный):
              </span>
              <button
                type="button"
                class="btn btn-sm"
                [class.btn-danger]="stressPos() >= 0"
                [class.btn-ghost]="stressPos() < 0"
                [disabled]="stressPos() < 0"
                (click)="clearStress()"
              >
                {{ stressPos() >= 0 ? '✕ Убрать ударение' : 'Ударение не задано' }}
              </button>
            </div>

            <div class="tiles-row">
              @for (tile of tiles(); track tile.index) {
                <div class="tile-col">
                  <button
                    type="button"
                    class="letter-tile"
                    [class.vowel]="tile.isVowel"
                    [class.stressed]="tile.isStressed"
                    [class.yo-active]="tile.isYo"
                    [class.eh-active]="tile.isEh"
                    [disabled]="!tile.isVowel"
                    [title]="
                      !tile.isVowel
                        ? 'Согласная (индекс ' + tile.index + ')'
                        : tile.isStressed
                          ? 'Клик — убрать ударение с индекса ' + tile.index
                          : 'Клик — поставить ударение на индекс ' + tile.index
                    "
                    (click)="toggleStress(tile.index)"
                  >
                    @if (tile.isStressed) {
                      <span class="stress-mark">+</span>
                    }
                    <span class="tile-char">{{ tile.displayChar }}</span>
                  </button>

                  <span class="tile-index">{{ tile.index }}</span>

                  @if (tile.canBeYo || tile.canBeEh) {
                    <div class="e-toggles">
                      @if (tile.canBeYo) {
                        <button
                          type="button"
                          class="yo-toggle"
                          [class.active]="tile.isYo"
                          title="Переключить замену е → ё на индексе {{ tile.index }}"
                          (click)="toggleYo(tile.index)"
                        >
                          ё
                        </button>
                      }
                      @if (tile.canBeEh) {
                        <button
                          type="button"
                          class="eh-toggle"
                          [class.active]="tile.isEh"
                          title="Переключить замену е → э (твёрдый согласный) на индексе {{ tile.index }}"
                          (click)="toggleEh(tile.index)"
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

      <!-- Блок транскрипции и воспроизведения звуком -->
      @if (preview(); as pr) {
        <div class="card">
          <div class="section-head">
            <span class="section-title">Транскрипция и озвучка</span>
            <div class="audio-actions">
              <button
                class="btn btn-primary"
                [disabled]="speakingKey() === 'editor:word'"
                (click)="speakWordRequested.emit(pr.silero)"
              >
                {{ speakingKey() === 'editor:word' ? 'Озвучивание...' : '▶ Прослушать слово' }}
              </button>
              @if (speakingKey()) {
                <button class="btn btn-ghost btn-sm" (click)="stopAudioRequested.emit()">
                  ■ Стоп
                </button>
              }
            </div>
          </div>

          <div class="transcription-grid">
            <div class="tr-box">
              <span class="tr-label">Читаемое ударение</span>
              <span class="tr-value large">{{ pr.accented }}</span>
            </div>
            <div class="tr-box">
              <span class="tr-label">Фонетическая (орфоэпия)</span>
              <span class="tr-value large phonetic">{{ pr.phonetic_ru }}</span>
            </div>
            <div class="tr-box">
              <span class="tr-label">МФА / IPA</span>
              <span class="tr-value mono ipa">{{ pr.ipa }}</span>
            </div>
            <div class="tr-box">
              <span class="tr-label">Разметка Silero</span>
              <span class="tr-value mono accent">{{ pr.silero }}</span>
            </div>
            <div class="tr-box">
              <span class="tr-label">Слоги (ударный прописными)</span>
              <span class="tr-value">{{ pr.syllables }}</span>
            </div>
            <div class="tr-box">
              <span class="tr-label">Строка в ru_stress_dict.tsv</span>
              <span class="tr-value mono">{{ pr.tsv_line }}</span>
            </div>
          </div>

          <!-- Проверка произношения в контексте фразы -->
          <div class="context-box">
            <label class="field">
              <span>Проверить слово в контекстной фразе (используйте <code>&#123;word&#125;</code> для подстановки)</span>
              <div class="context-row">
                <input
                  type="text"
                  [ngModel]="contextTemplate()"
                  (ngModelChange)="contextTemplate.set($event)"
                />
                <button
                  class="btn btn-secondary"
                  [disabled]="speakingKey() === 'editor:context'"
                  (click)="onSpeakContext(pr.silero)"
                >
                  {{ speakingKey() === 'editor:context' ? 'Синтез...' : '▶ В фразе' }}
                </button>
              </div>
            </label>
          </div>
        </div>
      }

      <!-- Сравнение с эталонной нейросетью silero-stress -->
      @if (neuralSuggestion(); as ns) {
        <div class="card neural-card">
          <div class="section-head">
            <div>
              <span class="section-title">Предсказание нейросети silero-stress (без словаря)</span>
              <p class="muted">
                Помогает понять, нужно ли держать слово в словаре исключений или нейросеть уже
                озвучивает его верно.
              </p>
            </div>
            <button
              class="btn btn-secondary btn-sm"
              [disabled]="speakingKey() === 'editor:neural'"
              (click)="speakNeuralRequested.emit(ns.silero)"
            >
              {{ speakingKey() === 'editor:neural' ? 'Синтез...' : '▶ Прослушать нейросеть' }}
            </button>
          </div>

          <div class="neural-row">
            <span>Ударение: <strong>{{ ns.accented }}</strong></span>
            <span>Silero: <code>{{ ns.silero }}</code></span>
            <span>Транскрипция: <strong>{{ ns.phonetic_ru }}</strong></span>
            <span class="mono muted">{{ ns.ipa }}</span>
          </div>
        </div>
      }
    </section>
  `,
  styles: [
    `
      :host {
        display: flex;
        flex-direction: column;
        min-height: 0;
        height: 100%;
        overflow: hidden;
      }

      .editor-pane {
        flex: 1;
        min-height: 0;
        height: 100%;
        overflow-y: auto;
        padding: 18px 22px;
        display: flex;
        flex-direction: column;
        gap: 14px;
      }

      .editor-header {
        display: flex;
        flex-wrap: wrap;
        align-items: flex-start;
        justify-content: space-between;
        gap: 12px;
      }

      .editor-title {
        margin: 0 0 4px 0;
        font-size: 19px;
        font-weight: 700;
      }

      .header-actions {
        display: flex;
        align-items: center;
        gap: 8px;
      }

      .word-inputs-grid {
        display: grid;
        grid-template-columns: 1fr 140px 150px;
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

      .validation-error {
        margin-top: 8px;
        padding: 8px 10px;
        border-radius: 7px;
        background: var(--danger-soft);
        color: #ff9c98;
        font-size: 12.5px;
      }

      .tiles-section {
        margin-top: 14px;
        padding-top: 14px;
        border-top: 1px solid var(--border);
      }

      .tiles-caption {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 12px;
        font-size: 12.5px;
        color: var(--text-muted);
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
        width: 48px;
        height: 54px;
        border-radius: 10px;
        border: 1px solid var(--border);
        background: var(--bg-input);
        color: var(--text-muted);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 22px;
        font-weight: 700;
        cursor: default;
        transition: transform 0.1s ease, border-color 0.15s ease, background 0.15s ease;
      }

      .letter-tile.vowel {
        color: var(--text-main);
        background: var(--bg-elevated);
        border-color: var(--border-strong);
        cursor: pointer;
      }

      .letter-tile.vowel:hover {
        transform: translateY(-2px);
        border-color: var(--accent);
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

      .letter-tile.eh-active:not(.stressed) {
        border-color: #f0a532;
        color: #ffd085;
        background: rgba(240, 165, 50, 0.14);
      }

      .stress-mark {
        position: absolute;
        top: 2px;
        left: 6px;
        font-size: 13px;
        font-weight: 800;
        color: #ffe28a;
      }

      .tile-index {
        font-size: 11px;
        font-family: var(--font-mono);
        color: var(--text-muted);
      }

      .e-toggles {
        display: flex;
        gap: 4px;
      }

      .yo-toggle,
      .eh-toggle {
        width: 26px;
        height: 24px;
        border-radius: 6px;
        font-size: 12.5px;
        font-weight: 700;
        cursor: pointer;
        padding: 0;
      }

      .yo-toggle {
        border: 1px solid rgba(90, 209, 154, 0.45);
        background: rgba(47, 125, 88, 0.16);
        color: #8be8be;
      }

      .eh-toggle {
        border: 1px solid rgba(243, 174, 78, 0.55);
        background: rgba(184, 111, 24, 0.18);
        color: #ffd58a;
      }

      .yo-toggle.active {
        background: #2f7d58;
        border-color: #5ad19a;
        color: #fff;
      }

      .eh-toggle.active {
        background: #c97a16;
        border-color: #ffd085;
        color: #fff;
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
        font-size: 13px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.4px;
        color: #cfd8f5;
      }

      .audio-actions {
        display: flex;
        align-items: center;
        gap: 8px;
      }

      .transcription-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 10px;
      }

      .tr-box {
        background: var(--bg-input);
        border: 1px solid var(--border);
        border-radius: 9px;
        padding: 10px 12px;
        display: flex;
        flex-direction: column;
        gap: 4px;
      }

      .tr-label {
        font-size: 11.5px;
        color: var(--text-muted);
      }

      .tr-value {
        font-size: 15px;
        font-weight: 600;
        word-break: break-word;
      }

      .tr-value.large {
        font-size: 19px;
      }

      .tr-value.phonetic {
        color: #8ee0b5;
      }

      .tr-value.ipa {
        color: #d6bcff;
      }

      .tr-value.accent {
        color: #8eb0ff;
      }

      .context-box {
        margin-top: 14px;
        padding-top: 12px;
        border-top: 1px solid var(--border);
      }

      .context-row {
        display: flex;
        gap: 8px;
      }

      .neural-card {
        border-color: #2b385a;
      }

      .neural-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 14px;
        font-size: 13.5px;
      }

      @media (max-width: 900px) {
        .word-inputs-grid {
          grid-template-columns: 1fr;
        }
      }
    `,
  ],
})
export class WordEditorComponent {
  readonly entry = input<StressWordItem | null>(null);
  readonly initialWord = input<string>('');
  readonly isNewMode = input<boolean>(false);
  readonly existsInDict = input<boolean>(false);
  readonly preview = input<StressWordItem | null>(null);
  readonly neuralSuggestion = input<NeuralSuggestion | null>(null);
  readonly saving = input<boolean>(false);
  readonly speakingKey = input<string | null>(null);

  readonly draftChanged = output<{ word: string; stressPos: number; yoPos: number; ehPositions: number[] }>();
  readonly saveRequested = output<{ word: string; stressPos: number; yoPos: number; ehPositions: number[] }>();
  readonly deleteRequested = output<string>();
  readonly speakWordRequested = output<string>();
  readonly speakContextRequested = output<string>();
  readonly speakNeuralRequested = output<string>();
  readonly stopAudioRequested = output<void>();

  readonly wordInput = signal<string>('');
  readonly stressPos = signal<number>(-1);
  readonly yoPos = signal<number>(-1);
  readonly ehPositions = signal<number[]>([]);
  readonly contextTemplate = signal<string>('В предложении слово {word} звучит естественно.');

  readonly cleanWord = computed(() => this.wordInput().trim().toLowerCase());
  readonly isWordValid = computed(() => /^[а-яё]+$/.test(this.cleanWord()));

  /** Формирует интерактивные плитки букв с состоянием ударения, «ё» и «э». */
  readonly tiles = computed<LetterTile[]>(() => {
    const w = this.cleanWord();
    const sIdx = this.stressPos();
    const yIdx = this.yoPos();
    const ehSet = new Set(this.ehPositions());
    const out: LetterTile[] = [];
    for (let i = 0; i < w.length; i++) {
      const ch = w[i];
      const isYo = yIdx === i && (ch === 'е' || ch === 'ё');
      const isEh = ehSet.has(i) && ch === 'е';
      out.push({
        index: i,
        char: ch,
        displayChar: isYo ? 'ё' : (isEh ? 'э' : ch),
        isVowel: RU_VOWELS.has(ch),
        canBeYo: ch === 'е' || ch === 'ё',
        canBeEh: ch === 'е',
        isStressed: sIdx === i,
        isYo,
        isEh,
      });
    }
    return out;
  });

  constructor() {
    // Синхронизируем локальный черновик при выборе слова из списка или создании нового.
    effect(() => {
      const current = this.entry();
      const newMode = this.isNewMode();
      const initWord = this.initialWord();
      if (current && !newMode) {
        this.wordInput.set(current.word);
        this.stressPos.set(current.stress_pos);
        this.yoPos.set(current.yo_pos);
        this.ehPositions.set([...(current.eh_positions ?? [])]);
      } else if (newMode) {
        const cleaned = initWord.trim().toLowerCase().replace(/[^а-яё]/g, '');
        this.wordInput.set(cleaned);
        const firstVowel = this.findFirstVowel(cleaned);
        this.stressPos.set(firstVowel);
        this.yoPos.set(-1);
        this.ehPositions.set([]);
        if (cleaned) {
          this.draftChanged.emit({ word: cleaned, stressPos: firstVowel, yoPos: -1, ehPositions: [] });
        }
      }
    });
  }

  onWordInputChange(value: string): void {
    this.wordInput.set(value);
    const w = value.trim().toLowerCase();
    let s = this.stressPos();
    let y = this.yoPos();
    if (s >= w.length || (s >= 0 && !RU_VOWELS.has(w[s]))) {
      s = this.findFirstVowel(w);
      this.stressPos.set(s);
    }
    if (y >= w.length || (y >= 0 && w[y] !== 'е' && w[y] !== 'ё')) {
      y = -1;
      this.yoPos.set(y);
    }
    const nextEh = this.ehPositions().filter((p) => p >= 0 && p < w.length && w[p] === 'е' && p !== y);
    this.ehPositions.set(nextEh);
    if (/^[а-яё]+$/.test(w)) {
      this.draftChanged.emit({ word: w, stressPos: s, yoPos: y, ehPositions: nextEh });
    }
  }

  /** Переключает ударение на гласной: повторный клик по уже ударной гласной снимает ударение (-1). */
  toggleStress(idx: number): void {
    const next = this.stressPos() === idx ? -1 : idx;
    this.stressPos.set(next);
    this.emitDraft();
  }

  /** Явно убирает ударение со слова (устанавливает индекс -1). */
  clearStress(): void {
    this.stressPos.set(-1);
    this.emitDraft();
  }

  toggleYo(idx: number): void {
    const nextYo = this.yoPos() === idx ? -1 : idx;
    if (nextYo >= 0) {
      this.ehPositions.update((list) => list.filter((p) => p !== nextYo));
    }
    this.yoPos.set(nextYo);
    this.emitDraft();
  }

  /** Переключает замену е → э на указанном индексе (без изменения ударения). */
  toggleEh(idx: number): void {
    const cur = this.ehPositions();
    if (cur.includes(idx)) {
      this.ehPositions.set(cur.filter((p) => p !== idx));
    } else {
      if (this.yoPos() === idx) {
        this.yoPos.set(-1);
      }
      this.ehPositions.set([...cur, idx].sort((a, b) => a - b));
    }
    this.emitDraft();
  }

  onManualStressChange(val: number | string | null): void {
    if (val === '' || val === null || val === undefined) return;
    const parsed = Number(val);
    if (!Number.isInteger(parsed)) return;
    if (parsed < -1 || parsed >= this.cleanWord().length) return;
    this.stressPos.set(parsed);
    this.emitDraft();
  }

  onManualYoChange(val: number | string | null): void {
    if (val === '' || val === null || val === undefined) return;
    const parsed = Number(val);
    if (!Number.isInteger(parsed)) return;
    if (parsed < -1 || parsed >= this.cleanWord().length) return;
    if (parsed >= 0) {
      this.ehPositions.update((list) => list.filter((p) => p !== parsed));
    }
    this.yoPos.set(parsed);
    this.emitDraft();
  }

  onSave(): void {
    if (!this.isWordValid()) return;
    this.saveRequested.emit({
      word: this.cleanWord(),
      stressPos: this.stressPos(),
      yoPos: this.yoPos(),
      ehPositions: [...this.ehPositions()],
    });
  }

  onSpeakContext(sileroWord: string): void {
    const tpl = this.contextTemplate().trim() || '{word}';
    const phrase = tpl.includes('{word}') ? tpl.replaceAll('{word}', sileroWord) : `${tpl} ${sileroWord}`;
    this.speakContextRequested.emit(phrase);
  }

  private emitDraft(): void {
    if (!this.isWordValid()) return;
    this.draftChanged.emit({
      word: this.cleanWord(),
      stressPos: this.stressPos(),
      yoPos: this.yoPos(),
      ehPositions: [...this.ehPositions()],
    });
  }

  private findFirstVowel(word: string): number {
    for (let i = 0; i < word.length; i++) {
      if (RU_VOWELS.has(word[i])) return i;
    }
    return -1;
  }
}
