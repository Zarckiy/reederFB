/**
 * Изолированный компонент редактора общего словаря текстовых замен и аббревиатур
 * (data/dictionary.json <-> frontend/public/shared-dictionary.json для Android).
 */

import { Component, input, output, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { PronunciationDictItem } from '../../models/dict.models';

@Component({
  selector: 'de-replacements-editor',
  standalone: true,
  imports: [FormsModule],
  template: `
    <section class="repl-pane">
      <div class="card">
        <h2 class="pane-title">Общий словарь замен и аббревиатур (Windows + Android)</h2>
        <p class="muted">
          Подходит для аббревиатур (<code>КПП → ка пэ пэ</code>), имён собственных с явным
          ударением (<code>Гарри → г+арри</code>) и нестандартных сокращений. Сохраняется в
          <code>data/dictionary.json</code> и автоматически зеркалируется для сборки Android.
        </p>

        <div class="add-row">
          <input
            type="text"
            placeholder="Исходное слово / аббревиатура (например: Гарри)"
            [ngModel]="newSource()"
            (ngModelChange)="newSource.set($event)"
          />
          <input
            type="text"
            placeholder="Как озвучивать (например: г+арри)"
            [ngModel]="newReplacement()"
            (ngModelChange)="newReplacement.set($event)"
          />
          <button
            class="btn btn-primary"
            [disabled]="saving() || !newSource().trim() || !newReplacement().trim()"
            (click)="onAdd()"
          >
            + Добавить и сохранить
          </button>
        </div>
      </div>

      <div class="card table-card">
        @if (items().length === 0) {
          <div class="muted">Словарь замен пока пуст.</div>
        } @else {
          <div class="repl-list">
            @for (item of items(); track item.source) {
              <div class="repl-row">
                <div class="repl-main">
                  <div class="repl-pair">
                    <span class="src-word">{{ item.source }}</span>
                    <span class="arrow">→</span>
                    <span class="dst-word">{{ item.replacement }}</span>
                  </div>
                  <div class="repl-tr">
                    <span>{{ item.accented }}</span>
                    <span class="phonetic">{{ item.phonetic_ru }}</span>
                    <span class="mono muted">{{ item.ipa }}</span>
                  </div>
                </div>

                <div class="repl-actions">
                  <button
                    class="btn btn-secondary btn-sm"
                    [disabled]="speakingKey() === 'repl:' + item.source"
                    (click)="speakRequested.emit(item)"
                  >
                    {{ speakingKey() === 'repl:' + item.source ? '…' : '▶ Слушать' }}
                  </button>
                  <button
                    class="btn btn-danger btn-sm"
                    [disabled]="saving()"
                    (click)="deleteRequested.emit(item.source)"
                  >
                    Удалить
                  </button>
                </div>
              </div>
            }
          </div>
        }
      </div>
    </section>
  `,
  styles: [
    `
      .repl-pane {
        max-width: 1120px;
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

      .add-row {
        margin-top: 12px;
        display: grid;
        grid-template-columns: 1fr 1fr auto;
        gap: 10px;
      }

      .repl-list {
        display: flex;
        flex-direction: column;
        gap: 8px;
      }

      .repl-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        padding: 10px 12px;
        border-radius: 9px;
        background: var(--bg-input);
        border: 1px solid var(--border);
      }

      .repl-main {
        display: flex;
        flex-direction: column;
        gap: 4px;
        min-width: 0;
      }

      .repl-pair {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        font-size: 15px;
      }

      .src-word {
        font-weight: 700;
        color: var(--text-main);
      }

      .arrow {
        color: var(--text-muted);
      }

      .dst-word {
        font-family: var(--font-mono);
        color: #8eb0ff;
      }

      .repl-tr {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        font-size: 12.5px;
      }

      .phonetic {
        color: #8ee0b5;
      }

      .repl-actions {
        display: flex;
        align-items: center;
        gap: 8px;
        flex-shrink: 0;
      }

      @media (max-width: 820px) {
        .add-row {
          grid-template-columns: 1fr;
        }
        .repl-row {
          flex-direction: column;
          align-items: flex-start;
        }
      }
    `,
  ],
})
export class ReplacementsEditorComponent {
  readonly items = input<PronunciationDictItem[]>([]);
  readonly saving = input<boolean>(false);
  readonly speakingKey = input<string | null>(null);

  readonly addRequested = output<{ source: string; replacement: string }>();
  readonly deleteRequested = output<string>();
  readonly speakRequested = output<PronunciationDictItem>();

  readonly newSource = signal<string>('');
  readonly newReplacement = signal<string>('');

  onAdd(): void {
    const source = this.newSource().trim();
    const replacement = this.newReplacement().trim();
    if (!source || !replacement) return;
    this.addRequested.emit({ source, replacement });
    this.newSource.set('');
    this.newReplacement.set('');
  }
}
