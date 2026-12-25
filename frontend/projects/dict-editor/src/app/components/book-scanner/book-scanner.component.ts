/**
 * Изолированный standalone-компонент автосканера имён и фамилий персонажей книги.
 * Позволяет выбрать уже загруженную книгу из библиотеки reederFB или загрузить файл
 * (.fb2, .fb2.zip, .txt), найти всех повторяющихся персонажей, сгруппированных по падежам,
 * прослушать текущую озвучку и в 1 клик добавить/поправить их в общем словаре фамилий.
 */

import { Component, computed, input, output, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { BookScanResponse, ScannedNameItem, ScannerLibraryBook } from '../../models/dict.models';

@Component({
  selector: 'de-book-scanner',
  standalone: true,
  imports: [FormsModule],
  template: `
    <section class="scanner-pane">
      <div class="card">
        <h2 class="pane-title">Автосканер имён и фамилий книги (.fb2 / .fb2.zip / .txt)</h2>
        <p class="muted">
          Находит всех героев и фамилии в тексте книги, группирует их падежные формы и позволяет
          за полминуты прослушать и исправить спорные ударения перед чтением или экспортом аудиокниги.
        </p>

        <div class="source-grid">
          <!-- Выбор книги из уже загруженной библиотеки -->
          <div class="source-box">
            <span class="source-label">Из библиотеки reederFB</span>
            <div class="source-row">
              <select
                [ngModel]="selectedBookId()"
                (ngModelChange)="selectedBookId.set($event)"
              >
                <option value="">— Выберите книгу из библиотеки —</option>
                @for (b of libraryBooks(); track b.id) {
                  <option [value]="b.id">{{ b.title }} ({{ b.author || 'без автора' }})</option>
                }
              </select>
              <button
                type="button"
                class="btn btn-primary"
                [disabled]="scanning() || !selectedBookId()"
                (click)="scanLibraryRequested.emit({ bookId: selectedBookId(), minCount: minCount() })"
              >
                {{ scanning() ? 'Сканирование...' : 'Сканировать' }}
              </button>
            </div>
          </div>

          <!-- Загрузка произвольного файла книги -->
          <div class="source-box">
            <span class="source-label">Или загрузите файл книги с диска</span>
            <div class="source-row">
              <label class="btn btn-secondary upload-btn">
                <input
                  type="file"
                  accept=".fb2,.zip,.txt"
                  style="display: none"
                  [disabled]="scanning()"
                  (change)="onFileSelected($event)"
                />
                📂 Выбрать .fb2 / .fb2.zip / .txt
              </label>

              <label class="min-count-box">
                <span class="muted">Мин. повторов:</span>
                <input
                  type="number"
                  min="1"
                  max="20"
                  style="width: 68px"
                  [ngModel]="minCount()"
                  (ngModelChange)="minCount.set(+$event || 2)"
                />
              </label>
            </div>
          </div>
        </div>
      </div>

      @if (result(); as res) {
        <div class="card">
          <div class="res-head">
            <div>
              <strong>{{ res.book_title }}</strong>
              @if (res.author) {
                <span class="muted"> — {{ res.author }}</span>
              }
              <div class="muted">
                Абзацев: {{ res.total_paragraphs }} • Найдено персонажей/фамилий: {{ res.found_total }}
                (новых: {{ res.new_count }}, уже в словаре: {{ res.in_dict_count }})
              </div>
            </div>

            <div class="filter-pills">
              <button
                type="button"
                class="pill"
                [class.active]="onlyNew()"
                (click)="onlyNew.set(true)"
              >
                Только новые ({{ res.new_count }})
              </button>
              <button
                type="button"
                class="pill"
                [class.active]="!onlyNew()"
                (click)="onlyNew.set(false)"
              >
                Все ({{ res.found_total }})
              </button>
            </div>
          </div>

          @if (visibleItems().length === 0) {
            <div class="empty-note">Нет записей по выбранному фильтру.</div>
          } @else {
            <div class="cards-list">
              @for (item of visibleItems(); track item.lemma) {
                <div class="cand-row" [class.in-dict]="item.in_surnames_dict">
                  <div class="cand-main">
                    <div class="cand-top">
                      <span class="cand-accented">{{ item.current_accented }}</span>
                      <span class="badge badge-accent">{{ item.count }}× в книге</span>
                      @if (item.in_surnames_dict) {
                        <span class="badge badge-ok">В словаре фамилий</span>
                      } @else {
                        <span class="badge badge-warn">Новое</span>
                      }
                    </div>

                    <div class="cand-tr">
                      <span class="mono silero">{{ item.current_silero }}</span>
                      <span class="phonetic">{{ item.current_phonetic_ru }}</span>
                      <span class="muted">Формы: {{ item.forms_in_book.join(', ') }}</span>
                    </div>

                    @if (item.sample_context) {
                      <div class="cand-quote">«{{ item.sample_context }}»</div>
                    }
                  </div>

                  <div class="cand-actions">
                    <button
                      type="button"
                      class="btn btn-secondary btn-sm"
                      [disabled]="speakingKey() === 'scan:' + item.lemma"
                      (click)="speakRequested.emit({ key: 'scan:' + item.lemma, text: item.current_silero })"
                    >
                      {{ speakingKey() === 'scan:' + item.lemma ? '…' : '▶ Слушать' }}
                    </button>
                    <button
                      type="button"
                      class="btn btn-primary btn-sm"
                      (click)="editInSurnamesRequested.emit(item)"
                    >
                      {{ item.in_surnames_dict ? 'Править' : '+ В словарь' }}
                    </button>
                  </div>
                </div>
              }
            </div>
          }
        </div>
      }
    </section>
  `,
  styles: [
    `
      .scanner-pane {
        max-width: 1180px;
        width: 100%;
        margin: 0 auto;
        padding: 20px;
        display: flex;
        flex-direction: column;
        gap: 14px;
      }

      .pane-title {
        margin: 0 0 4px 0;
        font-size: 18px;
      }

      .source-grid {
        margin-top: 12px;
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 14px;
      }

      .source-box {
        background: var(--bg-input);
        border: 1px solid var(--border);
        border-radius: 9px;
        padding: 12px;
        display: flex;
        flex-direction: column;
        gap: 8px;
      }

      .source-label {
        font-size: 12px;
        color: var(--text-muted);
      }

      .source-row {
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
      }

      .source-row select {
        flex: 1;
        min-width: 180px;
      }

      .min-count-box {
        display: inline-flex;
        align-items: center;
        gap: 6px;
      }

      .res-head {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
        margin-bottom: 12px;
      }

      .filter-pills {
        display: flex;
        gap: 6px;
      }

      .pill {
        border: 1px solid var(--border);
        background: var(--bg-input);
        color: var(--text-muted);
        border-radius: 7px;
        padding: 5px 11px;
        font-size: 12.5px;
        cursor: pointer;
      }

      .pill.active {
        background: var(--accent-soft);
        border-color: var(--accent);
        color: #9bb8ff;
      }

      .empty-note {
        padding: 20px;
        text-align: center;
        color: var(--text-muted);
      }

      .cards-list {
        display: flex;
        flex-direction: column;
        gap: 8px;
      }

      .cand-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        padding: 11px 13px;
        border-radius: 9px;
        background: var(--bg-input);
        border: 1px solid var(--border);
      }

      .cand-row.in-dict {
        border-color: rgba(52, 199, 123, 0.35);
      }

      .cand-main {
        display: flex;
        flex-direction: column;
        gap: 4px;
        min-width: 0;
      }

      .cand-top {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
      }

      .cand-accented {
        font-size: 16px;
        font-weight: 700;
      }

      .cand-tr {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        font-size: 12.5px;
      }

      .silero {
        color: #9cb8ff;
      }

      .phonetic {
        color: #8ee0b5;
      }

      .cand-quote {
        font-size: 12px;
        color: var(--text-muted);
        font-style: italic;
      }

      .cand-actions {
        display: flex;
        align-items: center;
        gap: 8px;
        flex-shrink: 0;
      }

      @media (max-width: 860px) {
        .source-grid {
          grid-template-columns: 1fr;
        }
        .cand-row {
          flex-direction: column;
          align-items: flex-start;
        }
      }
    `,
  ],
})
export class BookScannerComponent {
  readonly libraryBooks = input<ScannerLibraryBook[]>([]);
  readonly result = input<BookScanResponse | null>(null);
  readonly scanning = input<boolean>(false);
  readonly speakingKey = input<string | null>(null);

  readonly scanLibraryRequested = output<{ bookId: string; minCount: number }>();
  readonly scanUploadRequested = output<{ file: File; minCount: number }>();
  readonly speakRequested = output<{ key: string; text: string }>();
  readonly editInSurnamesRequested = output<ScannedNameItem>();

  readonly selectedBookId = signal<string>('');
  readonly minCount = signal<number>(2);
  readonly onlyNew = signal<boolean>(true);

  readonly visibleItems = computed(() => {
    const res = this.result();
    if (!res) return [];
    return this.onlyNew() ? res.items.filter((i) => !i.in_surnames_dict) : res.items;
  });

  onFileSelected(event: Event): void {
    const inputEl = event.target as HTMLInputElement;
    const file = inputEl.files?.[0];
    if (!file) return;
    this.scanUploadRequested.emit({ file, minCount: this.minCount() });
    inputEl.value = '';
  }
}
