/**
 * Изолированный standalone-компонент библиотеки электронных книг (FB2 / FB2.ZIP / TXT).
 * Отвечает только за загрузку новых файлов, отображение карточек книг с прогрессом
 * чтения и генерацию событий выбора/удаления книги.
 */

import { Component, input, output } from '@angular/core';
import { LibraryBookMeta } from '../../models/reader.models';

@Component({
  selector: 'app-library-panel',
  standalone: true,
  template: `
    <section class="lib-wrap">
      <div class="lib-header">
        <div>
          <h2>Библиотека книг</h2>
          <p class="muted">Форматы FB2, FB2.ZIP и TXT • полностью офлайн</p>
        </div>
        <label class="btn btn-primary upload-btn">
          + Открыть книгу (FB2 / ZIP / TXT)
          <input
            type="file"
            accept=".fb2,.zip,.txt"
            (change)="onFileSelected($event)"
            hidden
          />
        </label>
      </div>

      @if (books().length === 0) {
        <div class="empty-box">
          <h3>Книг пока нет</h3>
          <p class="muted">
            Нажмите «+ Открыть книгу» и выберите любой файл <code>.fb2</code>, <code>.fb2.zip</code> или <code>.txt</code>.
          </p>
        </div>
      } @else {
        <div class="books-grid">
          @for (book of books(); track book.id) {
            <article class="book-card" [class.active]="book.id === activeBookId()">
              <div class="book-cover" (click)="bookSelected.emit(book.id)">
                @if (book.cover_data_url) {
                  <img [src]="book.cover_data_url" [alt]="book.title" />
                } @else {
                  <div class="cover-placeholder">FB2</div>
                }
              </div>

              <div class="book-info">
                <h3 class="book-title" (click)="bookSelected.emit(book.id)">{{ book.title }}</h3>
                <div class="book-author">{{ book.author }}</div>
                <div class="book-stats">
                  <span>Глав: {{ book.chapter_count }}</span>
                  <span>Прочитано: {{ progressPercent(book) }}%</span>
                </div>
                <div class="progress-track">
                  <div class="progress-fill" [style.width.%]="progressPercent(book)"></div>
                </div>
                <div class="book-actions">
                  <button class="btn btn-primary btn-sm" (click)="bookSelected.emit(book.id)">
                    {{ book.current_paragraph > 0 ? 'Продолжить' : 'Читать' }}
                  </button>
                  <button class="btn btn-danger-ghost btn-sm" (click)="onDelete(book)">
                    Удалить
                  </button>
                </div>
              </div>
            </article>
          }
        </div>
      }
    </section>
  `,
  styles: [`
    .lib-wrap { display: flex; flex-direction: column; gap: 14px; }
    .lib-header { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
    .lib-header h2 { margin: 0; font-size: 18px; }
    .upload-btn { cursor: pointer; display: inline-flex; align-items: center; gap: 6px; }
    .empty-box { background: var(--bg-card); border: 1px dashed var(--border); border-radius: 12px; padding: 36px 20px; text-align: center; }
    .books-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 12px; }
    .book-card { display: flex; gap: 12px; background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
    .book-card.active { border-color: var(--accent); }
    .book-cover { width: 74px; height: 108px; border-radius: 6px; overflow: hidden; flex-shrink: 0; cursor: pointer; background: #101420; display: grid; place-items: center; }
    .book-cover img { width: 100%; height: 100%; object-fit: cover; }
    .cover-placeholder { font-weight: 700; color: #7a8bb8; font-size: 15px; }
    .book-info { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 5px; }
    .book-title { margin: 0; font-size: 14.5px; cursor: pointer; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .book-author { font-size: 12.5px; color: var(--text-muted); }
    .book-stats { display: flex; justify-content: space-between; font-size: 12px; color: var(--text-muted); }
    .progress-track { height: 5px; background: #10131d; border-radius: 99px; overflow: hidden; }
    .progress-fill { height: 100%; background: var(--accent); transition: width 0.2s; }
    .book-actions { display: flex; gap: 8px; margin-top: auto; padding-top: 6px; }
  `],
})
export class LibraryPanelComponent {
  /** Список книг в локальной библиотеке. */
  readonly books = input.required<LibraryBookMeta[]>();
  /** Идентификатор открытой в данный момент книги. */
  readonly activeBookId = input<string | null>(null);

  /** Событие выбора файла книги пользователем. */
  readonly fileUploaded = output<File>();
  /** Событие открытия книги для чтения и озвучки. */
  readonly bookSelected = output<string>();
  /** Событие удаления книги из библиотеки. */
  readonly bookDeleted = output<string>();

  /** Вычисляет процент прочтения книги по номеру текущего абзаца. */
  progressPercent(book: LibraryBookMeta): number {
    if (!book.paragraph_count) return 0;
    return Math.min(100, Math.round(((book.current_paragraph + 1) / book.paragraph_count) * 100));
  }

  /** Передаёт выбранный файл родителю и сбрасывает input для повторного выбора. */
  onFileSelected(event: Event): void {
    const inputEl = event.target as HTMLInputElement;
    const file = inputEl.files?.[0];
    if (file) {
      this.fileUploaded.emit(file);
      inputEl.value = '';
    }
  }

  /** Запрашивает подтверждение перед удалением книги. */
  onDelete(book: LibraryBookMeta): void {
    if (confirm(`Удалить книгу «${book.title}» из библиотеки?`)) {
      this.bookDeleted.emit(book.id);
    }
  }
}
