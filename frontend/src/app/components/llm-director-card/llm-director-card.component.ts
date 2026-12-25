/**
 * Изолированный standalone-компонент настройки и запуска ИИ-режиссёра (LLM-разметка ролей и эмоций).
 * Работает с любым OpenAI-совместимым сервером: локальным Ollama / llama.cpp (0 ₽) или облачным BYOK API.
 */

import { Component, computed, effect, input, output, signal } from '@angular/core';
import {
  DEFAULT_LLM_DIRECTOR_CONFIG,
  LlmAnnotateJobStatus,
  LlmDirectorConfig,
  ParsedBookData,
} from '../../models/reader.models';

export interface LlmRunRequest {
  chapterIndex: number | null;
  config: LlmDirectorConfig;
}

@Component({
  selector: 'app-llm-director-card',
  standalone: true,
  template: `
    <div class="card llm-card">
      <div class="llm-head">
        <div>
          <div class="card-title">🤖 ИИ-режиссёр — авторазметка ролей и эмоций (LLM)</div>
          <p class="muted llm-sub">
            Уточняет скрытые диалоги и расставляет эмоции (шёпот, гнев, грусть, радость, мысли).
            Пре-фильтр пропускает нейтральное повествование и экономит ~60% токенов.
          </p>
        </div>
        <button
          type="button"
          class="btn btn-ghost btn-sm"
          (click)="expanded.set(!expanded())"
        >
          {{ expanded() ? 'Свернуть ▲' : 'Настроить и запустить ▼' }}
        </button>
      </div>

      @if (isAndroid()) {
        <div class="android-note">
          На Android эмоции (шёпот, гнев, грусть, радость, мысли) воспроизводятся офлайн через DSP
          автоматически после сканирования. Для глубокой LLM-разметки используйте Windows-версию reederFB.
        </div>
      } @else if (expanded()) {
        <div class="preset-row">
          <span class="muted" style="font-size: 12px;">Пресет сервера:</span>
          <button type="button" class="btn btn-secondary btn-sm" (click)="applyPreset('llamacpp')">
            ⚡ Встроенный llama.cpp (0 ₽, авто-VRAM)
          </button>
          <button type="button" class="btn btn-ghost btn-sm" (click)="applyPreset('ollama')">
            Ollama (11434)
          </button>
          <button type="button" class="btn btn-ghost btn-sm" (click)="applyPreset('lmstudio')">
            LM Studio (1234)
          </button>
          <button type="button" class="btn btn-ghost btn-sm" (click)="applyPreset('gemini')">
            Google Gemini API
          </button>
          <button type="button" class="btn btn-ghost btn-sm" (click)="applyPreset('openrouter')">
            OpenRouter / BYOK
          </button>
        </div>

        <div class="llm-grid">
          <label class="field">
            <span>Base URL (OpenAI-compatible /v1)</span>
            <input
              type="text"
              [value]="draft().base_url"
              (input)="patchDraft({ base_url: asStr($event) })"
              placeholder="http://127.0.0.1:11434/v1"
            />
          </label>
          <label class="field">
            <span>Модель</span>
            <input
              type="text"
              list="llm-models-datalist"
              [value]="draft().model"
              (input)="patchDraft({ model: asStr($event) })"
              placeholder="qwen3:8b"
            />
            <datalist id="llm-models-datalist">
              @for (m of availableModels(); track m) {
                <option [value]="m"></option>
              }
            </datalist>
          </label>
          <label class="field">
            <span>API-ключ (пусто для локального сервера)</span>
            <div class="key-input-wrap">
              <input
                [type]="showApiKey() ? 'text' : 'password'"
                name="llm_api_key_custom"
                autocomplete="new-password"
                spellcheck="false"
                [value]="draft().api_key"
                (input)="patchDraft({ api_key: asStr($event) })"
                (change)="patchDraft({ api_key: asStr($event) })"
                placeholder="Опционально для облака"
              />
              <button
                type="button"
                class="btn btn-ghost btn-sm key-eye-btn"
                (click)="showApiKey.set(!showApiKey())"
                [title]="showApiKey() ? 'Скрыть ключ' : 'Показать ключ'"
              >
                {{ showApiKey() ? '🙈' : '👁' }}
              </button>
            </div>
          </label>
          <label class="field">
            <span>Абзацев за батч (4–40)</span>
            <input
              type="number"
              min="4"
              max="40"
              [value]="draft().batch_size"
              (input)="patchDraft({ batch_size: asNum($event, 18) })"
            />
          </label>
        </div>

        <label class="check-row">
          <input
            type="checkbox"
            [checked]="draft().skip_neutral_prose"
            (change)="patchDraft({ skip_neutral_prose: asBool($event) })"
          />
          <span>Пре-фильтр повествования (отправлять в LLM только диалоги и эмоциональные сцены)</span>
        </label>

        <label class="check-row">
          <input
            type="checkbox"
            [checked]="draft().auto_manage_local !== false"
            (change)="patchDraft({ auto_manage_local: asBool($event) })"
          />
          <span>Автозапуск портативного llama-server по требованию (выгружает VRAM сразу после разметки)</span>
        </label>

        <div class="llm-actions">
          <label class="field" style="flex: 1; min-width: 210px;">
            <span>Область разметки</span>
            <select [value]="targetChapter()" (change)="targetChapter.set(asStr($event))">
              <option value="all" [selected]="targetChapter() === 'all'">
                Вся книга ({{ book().chapters.length }} глав)
              </option>
              @for (ch of book().chapters; track ch.index) {
                <option [value]="'' + ch.index" [selected]="targetChapter() === '' + ch.index">
                  {{ ch.index + 1 }}. {{ ch.title }}
                </option>
              }
            </select>
          </label>

          <button
            type="button"
            class="btn btn-secondary"
            [disabled]="testing() || isRunning()"
            (click)="onTestClick()"
          >
            {{ testing() ? 'Проверка...' : '🔌 Проверить связь' }}
          </button>

          <button
            type="button"
            class="btn btn-primary"
            [disabled]="isRunning()"
            (click)="onRunClick()"
          >
            {{ isRunning() ? 'Разметка LLM...' : '🤖 Разметить роли и эмоции' }}
          </button>
        </div>

        @if (testMessage()) {
          <div class="test-msg" [class.ok]="testOk()" [class.err]="!testOk()">
            {{ testMessage() }}
          </div>
        }

        @if (job(); as j) {
          <div class="job-box">
            <div class="job-head">
              <strong>
                {{
                  j.status === 'running'
                    ? 'ИИ-режиссёр анализирует сцену...'
                    : j.status === 'done'
                      ? 'Разметка LLM завершена'
                      : 'Ошибка LLM-разметки'
                }}{{ lastRunScopeLabel() ? ' (' + lastRunScopeLabel() + ')' : '' }}
              </strong>
              <span>Батчи: {{ j.done_batches }} / {{ j.total_batches }}</span>
            </div>
            <div class="progress-track">
              <div class="progress-fill" [style.width.%]="jobPercent()"></div>
            </div>
            <div class="muted" style="font-size: 12px;">
              Кандидатов: {{ j.candidates }} · Пропущено нейтральной прозы (экономия): {{ j.skipped_prose }} ·
              Обновлено сегментов: {{ j.updated_segments }}
            </div>
            @if (j.status === 'running' && j.status_detail) {
              <div class="retry-note">{{ j.status_detail }}</div>
            }
            @if (j.error) {
              <div class="err-text">{{ j.error }}</div>
            }
          </div>
        }
      }
    </div>
  `,
  styles: [`
    .llm-card { display: flex; flex-direction: column; gap: 10px; border-left: 4px solid #b48ead; }
    .llm-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; flex-wrap: wrap; }
    .llm-sub { margin: 4px 0 0 0; font-size: 12.5px; }
    .android-note { font-size: 12.5px; color: var(--text-muted); background: #101521; padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border); }
    .preset-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
    .llm-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 8px; }
    .key-input-wrap { display: flex; align-items: center; gap: 4px; }
    .key-input-wrap input { flex: 1; min-width: 0; }
    .key-eye-btn { padding: 4px 8px; flex-shrink: 0; }
    .check-row { display: flex; align-items: center; gap: 8px; font-size: 12.5px; cursor: pointer; }
    .llm-actions { display: flex; align-items: flex-end; gap: 8px; flex-wrap: wrap; }
    .test-msg { font-size: 12.5px; padding: 6px 10px; border-radius: 6px; }
    .test-msg.ok { background: rgba(46, 160, 67, 0.16); color: #9be9a8; border: 1px solid rgba(63, 185, 80, 0.4); }
    .test-msg.err { background: rgba(248, 81, 73, 0.14); color: #f48781; border: 1px solid rgba(248, 81, 73, 0.4); }
    .job-box { background: #10141f; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; display: flex; flex-direction: column; gap: 6px; }
    .job-head { display: flex; justify-content: space-between; font-size: 13px; }
    .progress-track { height: 6px; background: #1e2433; border-radius: 99px; overflow: hidden; }
    .progress-fill { height: 100%; background: #b48ead; transition: width 0.2s; }
    .retry-note { color: #f5a623; font-size: 12px; }
    .err-text { color: #f48781; font-size: 12.5px; }
  `],
})
export class LlmDirectorCardComponent {
  readonly book = input.required<ParsedBookData>();
  readonly isAndroid = input<boolean>(false);
  readonly config = input<LlmDirectorConfig>(DEFAULT_LLM_DIRECTOR_CONFIG);
  readonly job = input<LlmAnnotateJobStatus | null>(null);
  readonly testing = input<boolean>(false);
  readonly testMessage = input<string>('');
  readonly testOk = input<boolean>(false);
  readonly availableModels = input<string[]>([]);

  readonly configSaved = output<LlmDirectorConfig>();
  readonly testRequested = output<LlmDirectorConfig>();
  readonly annotateRequested = output<LlmRunRequest>();

  readonly expanded = signal<boolean>(false);
  readonly showApiKey = signal<boolean>(false);
  readonly targetChapter = signal<string>('all');
  readonly lastRunScopeLabel = signal<string>('');
  readonly draft = signal<LlmDirectorConfig>({ ...DEFAULT_LLM_DIRECTOR_CONFIG });

  readonly isRunning = computed(() => this.job()?.status === 'running');
  readonly jobPercent = computed(() => {
    const j = this.job();
    if (!j || !j.total_batches) return 0;
    return Math.min(100, Math.round((j.done_batches / j.total_batches) * 100));
  });

  constructor() {
    effect(() => {
      this.draft.set({ ...this.config() });
    });
    effect(() => {
      const chs = this.book().chapters;
      if (chs.length > 0 && this.targetChapter() !== 'all') {
        const cur = Number(this.targetChapter());
        if (!chs.some((c) => c.index === cur)) {
          this.targetChapter.set(String(chs[0].index));
        }
      }
    });
  }

  applyPreset(kind: 'ollama' | 'llamacpp' | 'lmstudio' | 'gemini' | 'openrouter'): void {
    if (kind === 'llamacpp') {
      this.patchDraft({
        base_url: 'http://127.0.0.1:8080/v1',
        model: 'Qwen3-8B-Q4_K_M.gguf',
        api_key: '',
        auto_manage_local: true,
      });
    } else if (kind === 'ollama') {
      this.patchDraft({
        base_url: 'http://127.0.0.1:11434/v1',
        model: 'qwen3:8b',
        api_key: '',
        auto_manage_local: false,
      });
    } else if (kind === 'lmstudio') {
      this.patchDraft({
        base_url: 'http://127.0.0.1:1234/v1',
        model: 'local-model',
        api_key: '',
        auto_manage_local: false,
      });
    } else if (kind === 'gemini') {
      // Официальный OpenAI-совместимый эндпоинт Google Gemini API; введённый ключ сохраняется.
      this.patchDraft({
        base_url: 'https://generativelanguage.googleapis.com/v1beta/openai',
        model: 'gemini-3.5-flash-lite',
        auto_manage_local: false,
      });
    } else {
      this.patchDraft({
        base_url: 'https://openrouter.ai/api/v1',
        model: 'google/gemini-2.5-flash-lite',
        auto_manage_local: false,
      });
    }
  }

  patchDraft(patch: Partial<LlmDirectorConfig>): void {
    this.draft.update((cur) => ({ ...cur, ...patch }));
  }

  onTestClick(): void {
    const cfg = { ...this.draft() };
    this.configSaved.emit(cfg);
    this.testRequested.emit(cfg);
  }

  onRunClick(): void {
    const cfg = { ...this.draft() };
    this.configSaved.emit(cfg);
    const val = this.targetChapter();
    if (val === 'all') {
      this.lastRunScopeLabel.set(`вся книга, ${this.book().chapters.length} глав`);
    } else {
      const ch = this.book().chapters.find((c) => c.index === Number(val));
      this.lastRunScopeLabel.set(ch ? `${ch.index + 1}. ${ch.title}` : `глава ${Number(val) + 1}`);
    }
    this.annotateRequested.emit({
      chapterIndex: val === 'all' ? null : Number(val),
      config: cfg,
    });
  }

  asStr(ev: Event): string {
    return (ev.target as HTMLInputElement).value;
  }

  asNum(ev: Event, fallback: number): number {
    const n = Number((ev.target as HTMLInputElement).value);
    return Number.isFinite(n) ? n : fallback;
  }

  asBool(ev: Event): boolean {
    return (ev.target as HTMLInputElement).checked;
  }
}
