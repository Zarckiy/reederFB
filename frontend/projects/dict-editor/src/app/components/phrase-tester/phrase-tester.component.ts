/**
 * Изолированный компонент проверки и транскрибирования произвольной фразы.
 * Показывает итоговую разметку Silero, орфоэпическую транскрипцию, МФА,
 * воспроизводит фразу звуком и выделяет слова из общего словаря/нейросети
 * с переходом к редактированию любого слова в один клик.
 */

import { Component, input, output, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { PhraseAnalyzeResponse, PhraseTokenInfo } from '../../models/dict.models';

@Component({
  selector: 'de-phrase-tester',
  standalone: true,
  imports: [FormsModule],
  template: `
    <section class="tester-pane">
      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="pane-title">Проверка фразы с общим словарём (Windows + Android)</h2>
            <p class="muted">
              Фраза проходит через общий словарь замен (<code>dictionary.json</code>), общий словарь
              ударений (<code>ru_stress_dict.tsv</code>) и нейросеть <code>silero-stress</code>.
            </p>
          </div>
        </div>

        <textarea
          rows="4"
          placeholder="Введите предложение или абзац из книги для проверки ударений, транскрипции и озвучки..."
          [ngModel]="phraseText()"
          (ngModelChange)="phraseText.set($event)"
        ></textarea>

        <div class="controls-row">
          <button
            class="btn btn-primary"
            [disabled]="analyzing() || !phraseText().trim()"
            (click)="analyzeRequested.emit(phraseText())"
          >
            {{ analyzing() ? 'Анализ...' : 'Показать транскрипцию' }}
          </button>

          <button
            class="btn btn-secondary"
            [disabled]="speakingKey() === 'phrase:play' || !phraseText().trim()"
            (click)="speakPhraseRequested.emit(result()?.silero || phraseText())"
          >
            {{ speakingKey() === 'phrase:play' ? 'Озвучивание...' : '▶ Прослушать фразу' }}
          </button>

          @if (speakingKey()) {
            <button class="btn btn-ghost btn-sm" (click)="stopAudioRequested.emit()">■ Стоп</button>
          }
        </div>
      </div>

      @if (result(); as res) {
        <div class="card">
          <div class="result-grid">
            <div class="res-block">
              <span class="res-label">Читаемая акцентуация</span>
              <div class="res-value big">{{ res.accented }}</div>
            </div>
            <div class="res-block">
              <span class="res-label">Фонетическая транскрипция</span>
              <div class="res-value phonetic">{{ res.phonetic_ru }}</div>
            </div>
            <div class="res-block">
              <span class="res-label">МФА / IPA</span>
              <div class="res-value mono ipa">{{ res.ipa }}</div>
            </div>
            <div class="res-block">
              <span class="res-label">Строка, передаваемая в Silero v5</span>
              <div class="res-value mono accent">{{ res.silero }}</div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="tokens-head">
            <span class="section-title">Пословный разбор (кликните по слову, чтобы поправить ударение в словаре)</span>
          </div>

          <div class="tokens-wrap">
            @for (tok of res.tokens; track $index) {
              <button
                type="button"
                class="token-chip"
                [class.from-surname]="tok.in_surnames"
                [class.from-homograph]="!tok.in_surnames && tok.in_homographs"
                [class.from-dict]="!tok.in_surnames && !tok.in_homographs && tok.in_stress_dict"
                (click)="editTokenRequested.emit(tok)"
              >
                <span class="tok-top">
                  <strong>{{ tok.accented }}</strong>
                  <span class="tok-source">
                    {{
                      tok.in_surnames
                        ? 'Фамилия'
                        : tok.in_homographs
                          ? 'Омограф'
                          : tok.in_stress_dict
                            ? 'Словарь'
                            : 'Нейросеть'
                    }}
                  </span>
                </span>
                <span class="tok-tr">{{ tok.phonetic_ru }}</span>
              </button>
            }
          </div>
        </div>
      }
    </section>
  `,
  styles: [
    `
      .tester-pane {
        max-width: 1120px;
        margin: 0 auto;
        padding: 20px;
        display: flex;
        flex-direction: column;
        gap: 14px;
        width: 100%;
      }

      .pane-title {
        margin: 0 0 4px 0;
        font-size: 18px;
      }

      textarea {
        margin-top: 10px;
        resize: vertical;
        line-height: 1.5;
      }

      .controls-row {
        margin-top: 12px;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 10px;
      }

      .result-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 12px;
      }

      .res-block {
        background: var(--bg-input);
        border: 1px solid var(--border);
        border-radius: 9px;
        padding: 12px;
        display: flex;
        flex-direction: column;
        gap: 6px;
      }

      .res-label {
        font-size: 11.5px;
        color: var(--text-muted);
      }

      .res-value {
        font-size: 14.5px;
        line-height: 1.55;
        word-break: break-word;
      }

      .res-value.big {
        font-size: 16.5px;
        font-weight: 600;
      }

      .res-value.phonetic {
        color: #8ee0b5;
      }

      .res-value.ipa {
        color: #d6bcff;
      }

      .res-value.accent {
        color: #8eb0ff;
      }

      .section-title {
        font-size: 12.5px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.4px;
        color: #cfd8f5;
      }

      .tokens-wrap {
        margin-top: 12px;
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
      }

      .token-chip {
        display: flex;
        flex-direction: column;
        align-items: flex-start;
        gap: 3px;
        padding: 8px 11px;
        border-radius: 9px;
        border: 1px solid var(--border);
        background: var(--bg-input);
        color: var(--text-main);
        cursor: pointer;
        transition: border-color 0.14s ease, transform 0.1s ease;
      }

      .token-chip:hover {
        border-color: var(--accent);
        transform: translateY(-1px);
      }

      .token-chip.from-surname {
        border-color: rgba(154, 120, 255, 0.55);
        background: rgba(154, 120, 255, 0.12);
      }

      .token-chip.from-surname .tok-source {
        background: rgba(154, 120, 255, 0.22);
        color: #c8b3ff;
      }

      .token-chip.from-homograph {
        border-color: rgba(245, 166, 35, 0.5);
        background: rgba(245, 166, 35, 0.1);
      }

      .token-chip.from-homograph .tok-source {
        background: var(--yo-soft);
        color: var(--yo-color);
      }

      .token-chip.from-dict {
        border-color: rgba(52, 199, 123, 0.45);
        background: rgba(52, 199, 123, 0.08);
      }

      .tok-top {
        display: flex;
        align-items: center;
        gap: 7px;
        font-size: 14px;
      }

      .tok-source {
        font-size: 10.5px;
        padding: 1px 6px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.08);
        color: var(--text-muted);
      }

      .token-chip.from-dict .tok-source {
        background: var(--ok-soft);
        color: var(--ok-color);
      }

      .tok-tr {
        font-size: 12px;
        color: var(--text-muted);
      }

      @media (max-width: 820px) {
        .result-grid {
          grid-template-columns: 1fr;
        }
      }
    `,
  ],
})
export class PhraseTesterComponent {
  readonly result = input<PhraseAnalyzeResponse | null>(null);
  readonly analyzing = input<boolean>(false);
  readonly speakingKey = input<string | null>(null);

  readonly analyzeRequested = output<string>();
  readonly speakPhraseRequested = output<string>();
  readonly stopAudioRequested = output<void>();
  readonly editTokenRequested = output<PhraseTokenInfo>();

  readonly phraseText = signal<string>('У нее и его не было времени для подписания договора.');
}
