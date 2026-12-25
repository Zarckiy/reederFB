/**
 * Изолированный компонент верхней панели редактора словаря:
 * - переключение вкладок (Словарь ударений TSV / Словарь замен JSON / Проверка фразы);
 * - выбор диктора Silero v5 и темпа для мгновенного прослушивания;
 * - индикатор синхронизации общего словаря между Windows и Android.
 */

import { Component, input, output } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { EditorTab, EngineStatus, SpeakerOption, StressDictStats } from '../../models/dict.models';

@Component({
  selector: 'de-toolbar',
  standalone: true,
  imports: [FormsModule],
  template: `
    <header class="topbar">
      <div class="brand-block">
        <div class="brand-title">reederFB • Редактор словаря</div>
        <div class="brand-sub">
          <span>{{ engine()?.device || 'Silero v5 MIT' }}</span>
          @if (stats(); as st) {
            <span class="dot">•</span>
            <span
              class="badge"
              [class.badge-ok]="st.synced"
              [class.badge-warn]="!st.synced"
              title="Канонический файл models/ru_stress_dict.tsv и копия в Android assets"
            >
              {{ st.synced ? 'Windows ↔ Android синхронизированы' : 'Требуется синхронизация' }}
            </span>
            @if (!st.synced) {
              <button class="btn btn-sm btn-secondary" (click)="syncClicked.emit()">
                Синхронизировать
              </button>
            }
          }
        </div>
      </div>

      <nav class="tabs">
        <button
          class="tab-btn"
          [class.active]="activeTab() === 'stress'"
          (click)="tabChanged.emit('stress')"
        >
          Словарь ударений
          @if (stats(); as st) {
            <span class="tab-count">{{ st.total_words }}</span>
          }
        </button>
        <button
          class="tab-btn"
          [class.active]="activeTab() === 'homographs'"
          (click)="tabChanged.emit('homographs')"
        >
          Омографы
          <span class="tab-count">{{ homographsCount() }}</span>
        </button>
        <button
          class="tab-btn"
          [class.active]="activeTab() === 'surnames'"
          (click)="tabChanged.emit('surnames')"
        >
          Фамилии
          <span class="tab-count">{{ surnamesCount() }}</span>
        </button>
        <button
          class="tab-btn"
          [class.active]="activeTab() === 'scanner'"
          (click)="tabChanged.emit('scanner')"
        >
          Сканер книги
        </button>
        <button
          class="tab-btn"
          [class.active]="activeTab() === 'phrase'"
          (click)="tabChanged.emit('phrase')"
        >
          Проверка фразы
        </button>
        <button
          class="tab-btn"
          [class.active]="activeTab() === 'replacements'"
          (click)="tabChanged.emit('replacements')"
        >
          Словарь замен
          <span class="tab-count">{{ pronunciationCount() }}</span>
        </button>
      </nav>

      <div class="voice-controls">
        <label class="voice-field">
          <span>Диктор Silero</span>
          <select
            [ngModel]="selectedSpeaker()"
            (ngModelChange)="speakerChanged.emit($event)"
          >
            @for (sp of speakers(); track sp.id) {
              <option [value]="sp.id">{{ sp.name }}</option>
            }
          </select>
        </label>

        <label class="rate-field">
          <span>Темп</span>
          <select
            [ngModel]="selectedRate()"
            (ngModelChange)="rateChanged.emit($event)"
          >
            <option value="85%">0.85×</option>
            <option value="medium">1.0×</option>
            <option value="110%">1.1×</option>
            <option value="125%">1.25×</option>
          </select>
        </label>
      </div>
    </header>
  `,
  styles: [
    `
      .topbar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 14px;
        padding: 12px 18px;
        background: var(--bg-panel);
        border-bottom: 1px solid var(--border);
      }

      .brand-block {
        display: flex;
        flex-direction: column;
        gap: 4px;
      }

      .brand-title {
        font-size: 16px;
        font-weight: 700;
        letter-spacing: 0.2px;
      }

      .brand-sub {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        font-size: 12px;
        color: var(--text-muted);
      }

      .dot {
        opacity: 0.5;
      }

      .tabs {
        display: flex;
        align-items: center;
        gap: 6px;
        background: var(--bg-input);
        padding: 4px;
        border-radius: 10px;
        border: 1px solid var(--border);
      }

      .tab-btn {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        border: none;
        border-radius: 7px;
        padding: 7px 13px;
        background: transparent;
        color: var(--text-muted);
        font-size: 13px;
        font-weight: 600;
        cursor: pointer;
        transition: background 0.15s ease, color 0.15s ease;
      }

      .tab-btn:hover {
        color: var(--text-main);
      }

      .tab-btn.active {
        background: var(--accent);
        color: #fff;
      }

      .tab-count {
        font-size: 11px;
        padding: 1px 6px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.14);
      }

      .voice-controls {
        display: flex;
        align-items: flex-end;
        gap: 10px;
      }

      .voice-field,
      .rate-field {
        display: flex;
        flex-direction: column;
        gap: 3px;
        font-size: 11px;
        color: var(--text-muted);
      }

      .voice-field select {
        width: 240px;
        padding: 6px 8px;
        font-size: 12.5px;
      }

      .rate-field select {
        width: 84px;
        padding: 6px 8px;
        font-size: 12.5px;
      }
    `,
  ],
})
export class ToolbarComponent {
  readonly activeTab = input.required<EditorTab>();
  readonly engine = input<EngineStatus | null>(null);
  readonly stats = input<StressDictStats | null>(null);
  readonly homographsCount = input<number>(0);
  readonly surnamesCount = input<number>(0);
  readonly pronunciationCount = input<number>(0);
  readonly speakers = input<SpeakerOption[]>([]);
  readonly selectedSpeaker = input.required<string>();
  readonly selectedRate = input.required<string>();

  readonly tabChanged = output<EditorTab>();
  readonly speakerChanged = output<string>();
  readonly rateChanged = output<string>();
  readonly syncClicked = output<void>();
}
