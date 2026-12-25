/**
 * Изолированный компонент списка и поиска по общему словарю ударений (ru_stress_dict.tsv).
 * Обеспечивает мгновенную фильтрацию, всегда закреплённую пагинацию с быстрым переходом
 * по номеру страницы и прослушивание любой строки.
 */

import { Component, ElementRef, effect, input, output, signal, viewChild } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { StressFilterMode, StressWordItem } from '../../models/dict.models';

@Component({
  selector: 'de-word-list',
  standalone: true,
  imports: [FormsModule],
  template: `
    <section class="list-pane">
      <div class="search-header">
        <div class="search-row">
          <input
            type="search"
            placeholder="Поиск слова в словаре (19 660+ записей)..."
            [ngModel]="query()"
            (ngModelChange)="queryChanged.emit($event)"
          />
          <button
            type="button"
            class="btn btn-primary btn-sm"
            title="Добавить новое слово в общий словарь"
            (click)="newWordRequested.emit(query())"
          >
            + Новое
          </button>
        </div>

        <div class="filter-row">
          <div class="filter-pills">
            <button
              type="button"
              class="pill"
              [class.active]="filterMode() === 'all'"
              (click)="filterChanged.emit('all')"
            >
              Все
            </button>
            <button
              type="button"
              class="pill"
              [class.active]="filterMode() === 'yo'"
              (click)="filterChanged.emit('yo')"
            >
              С «ё»
            </button>
            <button
              type="button"
              class="pill"
              [class.active]="filterMode() === 'eh'"
              (click)="filterChanged.emit('eh')"
            >
              С «э»
            </button>
            <button
              type="button"
              class="pill"
              [class.active]="filterMode() === 'no_yo'"
              (click)="filterChanged.emit('no_yo')"
            >
              Без «ё»
            </button>
          </div>

          <label class="exact-toggle">
            <input
              type="checkbox"
              [ngModel]="exactMatch()"
              (ngModelChange)="exactChanged.emit($event)"
            />
            <span>Точное</span>
          </label>
        </div>

        <div class="meta-row">
          <span class="muted">Найдено: {{ total() }}</span>
          <span class="muted">Стр. {{ page() }} из {{ totalPages() }}</span>
        </div>
      </div>

      <div class="word-scroll" #wordScroll>
        @if (loading()) {
          <div class="empty-box">Загрузка записей словаря...</div>
        } @else if (items().length === 0) {
          <div class="empty-box">
            <div>Совпадений не найдено.</div>
            @if (query().trim()) {
              <button
                type="button"
                class="btn btn-primary btn-sm"
                (click)="newWordRequested.emit(query().trim())"
              >
                + Добавить «{{ query().trim() }}» в общий словарь
              </button>
            }
          </div>
        } @else {
          @for (item of items(); track item.word) {
            <div
              class="word-row"
              [class.selected]="selectedWord() === item.word"
              (click)="wordSelected.emit(item)"
            >
              <div class="word-main">
                <div class="word-top">
                  <span class="word-accented">{{ item.accented }}</span>
                  @if (item.yo_pos >= 0) {
                    <span class="yo-tag">ё</span>
                  }
                  @if (item.eh_positions && item.eh_positions.length > 0) {
                    <span class="eh-tag">э</span>
                  }
                  @if (item.stress_pos < 0) {
                    <span class="nostress-tag">без уд.</span>
                  }
                </div>
                <div class="word-sub">
                  <span class="mono silero-tag">{{ item.silero }}</span>
                  <span class="phonetic-tag">{{ item.phonetic_ru }}</span>
                </div>
              </div>

              <button
                type="button"
                class="btn btn-secondary btn-sm btn-icon"
                [disabled]="speakingKey() === 'row:' + item.word"
                title="Озвучить через Silero v5"
                (click)="$event.stopPropagation(); speakRequested.emit(item)"
              >
                {{ speakingKey() === 'row:' + item.word ? '…' : '▶' }}
              </button>
            </div>
          }
        }
      </div>

      <div class="pager">
        <div class="pager-nav">
          <button
            type="button"
            class="btn btn-secondary btn-sm btn-icon"
            title="Первая страница"
            [disabled]="page() <= 1 || loading()"
            (click)="goToPage(1)"
          >
            «
          </button>
          <button
            type="button"
            class="btn btn-secondary btn-sm"
            title="Предыдущая страница"
            [disabled]="page() <= 1 || loading()"
            (click)="goToPage(page() - 1)"
          >
            ←
          </button>
        </div>

        <div class="pager-jump">
          <input
            type="number"
            class="page-input"
            [min]="1"
            [max]="totalPages()"
            [ngModel]="pageInput()"
            (ngModelChange)="pageInput.set($event)"
            (keydown.enter)="commitPageJump()"
            (blur)="commitPageJump()"
            title="Введите номер страницы и нажмите Enter"
          />
          <span class="muted">/ {{ totalPages() }}</span>
        </div>

        <div class="pager-nav">
          <button
            type="button"
            class="btn btn-secondary btn-sm"
            title="Следующая страница"
            [disabled]="page() >= totalPages() || loading()"
            (click)="goToPage(page() + 1)"
          >
            →
          </button>
          <button
            type="button"
            class="btn btn-secondary btn-sm btn-icon"
            title="Последняя страница"
            [disabled]="page() >= totalPages() || loading()"
            (click)="goToPage(totalPages())"
          >
            »
          </button>
        </div>
      </div>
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

      .list-pane {
        display: flex;
        flex-direction: column;
        flex: 1;
        height: 100%;
        min-height: 0;
        overflow: hidden;
        background: var(--bg-panel);
        border-right: 1px solid var(--border);
      }

      .search-header {
        flex-shrink: 0;
        display: flex;
        flex-direction: column;
        gap: 9px;
        padding: 12px;
        border-bottom: 1px solid var(--border);
      }

      .search-row {
        display: flex;
        gap: 8px;
      }

      .filter-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
      }

      .filter-pills {
        display: flex;
        gap: 5px;
      }

      .pill {
        border: 1px solid var(--border);
        background: var(--bg-input);
        color: var(--text-muted);
        border-radius: 6px;
        padding: 4px 9px;
        font-size: 12px;
        cursor: pointer;
      }

      .pill.active {
        background: var(--accent-soft);
        color: #9bb8ff;
        border-color: var(--accent);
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

      .exact-toggle {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        font-size: 12px;
        color: var(--text-muted);
        cursor: pointer;
        user-select: none;
      }

      .meta-row {
        display: flex;
        justify-content: space-between;
      }

      .word-scroll {
        flex: 1;
        min-height: 0;
        overflow-y: auto;
        padding: 8px;
        display: flex;
        flex-direction: column;
        gap: 5px;
      }

      .empty-box {
        padding: 26px 14px;
        text-align: center;
        color: var(--text-muted);
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 12px;
      }

      .word-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        padding: 9px 10px;
        border-radius: 8px;
        border: 1px solid transparent;
        background: var(--bg-card);
        cursor: pointer;
        transition: border-color 0.12s ease, background 0.12s ease;
      }

      .word-row:hover {
        border-color: var(--border-strong);
      }

      .word-row.selected {
        border-color: var(--accent);
        background: rgba(79, 124, 255, 0.13);
      }

      .word-main {
        min-width: 0;
        display: flex;
        flex-direction: column;
        gap: 3px;
      }

      .word-top {
        display: flex;
        align-items: center;
        gap: 6px;
      }

      .word-accented {
        font-size: 15px;
        font-weight: 600;
        color: var(--text-main);
      }

      .yo-tag {
        font-size: 11px;
        font-weight: 700;
        padding: 0 6px;
        border-radius: 999px;
        background: var(--yo-soft);
        color: var(--yo-color);
      }

      .nostress-tag {
        font-size: 10.5px;
        padding: 0 6px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.08);
        color: var(--text-muted);
      }

      .word-sub {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        font-size: 12px;
      }

      .silero-tag {
        color: #9cb8ff;
      }

      .phonetic-tag {
        color: var(--text-muted);
      }

      .pager {
        flex-shrink: 0;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        padding: 10px 12px;
        background: var(--bg-panel);
        border-top: 1px solid var(--border);
      }

      .pager-nav {
        display: flex;
        align-items: center;
        gap: 5px;
      }

      .pager-jump {
        display: flex;
        align-items: center;
        gap: 6px;
      }

      .page-input {
        width: 62px;
        padding: 4px 6px;
        text-align: center;
        font-size: 12.5px;
      }
    `,
  ],
})
export class WordListComponent {
  readonly items = input<StressWordItem[]>([]);
  readonly total = input<number>(0);
  readonly page = input<number>(1);
  readonly pageSize = input<number>(60);
  readonly query = input<string>('');
  readonly filterMode = input<StressFilterMode>('all');
  readonly exactMatch = input<boolean>(false);
  readonly loading = input<boolean>(false);
  readonly selectedWord = input<string | null>(null);
  readonly speakingKey = input<string | null>(null);

  readonly queryChanged = output<string>();
  readonly filterChanged = output<StressFilterMode>();
  readonly exactChanged = output<boolean>();
  readonly pageChanged = output<number>();
  readonly wordSelected = output<StressWordItem>();
  readonly newWordRequested = output<string>();
  readonly speakRequested = output<StressWordItem>();

  readonly pageInput = signal<number | string>(1);
  private readonly scrollContainer = viewChild<ElementRef<HTMLDivElement>>('wordScroll');

  constructor() {
    // Синхронизируем поле ввода номера страницы и возвращаем скролл вверх при смене страницы.
    effect(() => {
      const currentPage = this.page();
      this.pageInput.set(currentPage);
      const el = this.scrollContainer()?.nativeElement;
      if (el) {
        el.scrollTop = 0;
      }
    });
  }

  totalPages(): number {
    return Math.max(1, Math.ceil(this.total() / Math.max(1, this.pageSize())));
  }

  goToPage(target: number): void {
    const clamped = Math.max(1, Math.min(this.totalPages(), Math.trunc(target)));
    if (clamped !== this.page()) {
      this.pageChanged.emit(clamped);
    } else {
      this.pageInput.set(clamped);
    }
  }

  commitPageJump(): void {
    const parsed = Number(this.pageInput());
    if (!Number.isFinite(parsed) || parsed < 1) {
      this.pageInput.set(this.page());
      return;
    }
    this.goToPage(parsed);
  }
}
