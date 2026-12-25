/**
 * Изолированный standalone-компонент экспорта глав книги в аудиокнигу (M4B с главами/обложкой или WAV)
 * и редактирования словаря произношения терминов/аббревиатур.
 */

import { Component, computed, input, output, signal } from '@angular/core';
import {
  AsrVerifyMode,
  ExportAudioFormat,
  ExportJobStatus,
  ExportQualityProfile,
  ExportRequestPayload,
  ParsedBookData,
  StudioEngineStatus,
  StudioVoiceItem,
} from '../../models/reader.models';
import {
  StudioVoiceUploadPayload,
  StudioVoicesCardComponent,
} from '../studio-voices-card/studio-voices-card.component';

@Component({
  selector: 'app-export-panel',
  standalone: true,
  imports: [StudioVoicesCardComponent],
  template: `
    <section class="exp-wrap">
      <div class="card">
        <div class="card-title">Экспорт аудиокниги (M4B с главами и обложкой / WAV, LUFS −18)</div>
        @if (dramaActive()) {
          <div class="drama-export-banner">
            🎭 Активен режим <strong>«Аудиоспектакль»</strong> — экспорт выполнится многоголосо по ролям
            из сценария текущей книги с выравниванием громкости голосов (LUFS).
          </div>
        }
        @if (!book()) {
          <p class="muted">Сначала откройте книгу во вкладке «Библиотека».</p>
        } @else {
          <div class="exp-controls">
            <label class="field" style="flex: 1; min-width: 220px;">
              <span>Что экспортировать</span>
              <select [value]="selectedChapter()" (change)="onChapterSelect($event)">
                <option value="all">Вся книга ({{ book()!.chapters.length }} глав)</option>
                @for (ch of book()!.chapters; track ch.index) {
                  <option [value]="ch.index">{{ ch.index + 1 }}. {{ ch.title }} ({{ ch.paragraph_count }} абз.)</option>
                }
              </select>
            </label>
            <label class="field" style="min-width: 220px;">
              <span>Формат аудиокниги</span>
              <select [value]="selectedFormat()" (change)="onFormatSelect($event)">
                <option value="m4b">M4B — единый файл с главами и обложкой</option>
                <option value="wav">WAV — несжатый PCM 16-bit по главам</option>
              </select>
            </label>
            @if (!isAndroid()) {
              <label class="field" style="min-width: 230px;">
                <span>Движок и качество синтеза</span>
                <select [value]="selectedProfile()" (change)="onProfileSelect($event)">
                  <option value="fast">⚡ Быстрый (Silero v5 / ONNX + DSP)</option>
                  <option value="hybrid" [disabled]="!studioStatus()?.installed">
                    🎭 Гибрид (эмоции/диалоги — CosyVoice 3.0)
                  </option>
                  <option value="studio" [disabled]="!studioStatus()?.installed">
                    🎙 Полная студия (вся книга — CosyVoice 3.0)
                  </option>
                </select>
              </label>
              @if (selectedProfile() !== 'fast') {
                <label class="field" style="min-width: 210px;">
                  <span>Контроль качества (ASR GigaAM-v3)</span>
                  <select [value]="selectedAsrMode()" (change)="onAsrModeSelect($event)">
                    <option value="fast">2-ступенчатый (сек/слог + GigaAM)</option>
                    <option value="strict">Строгий (GigaAM на каждый сегмент)</option>
                    <option value="off">Отключён</option>
                  </select>
                </label>
              }
            }
            <button
              class="btn btn-primary"
              [disabled]="isExportActive()"
              (click)="startExport()"
            >
              {{
                exportJob()?.status === 'paused'
                  ? 'Экспорт на паузе...'
                  : isExportActive()
                    ? 'Идёт экспорт...'
                    : selectedFormat() === 'm4b'
                      ? '⬇ Экспортировать M4B'
                      : '⬇ Экспортировать WAV'
              }}
            </button>
            @if (!isAndroid()) {
              <button class="btn btn-secondary" (click)="openFolder.emit()">
                Открыть папку audiobooks
              </button>
            }
          </div>

          @if (exportJob(); as job) {
            <div class="job-box">
              <div class="job-head">
                <strong>{{ jobHeadline(job) }}</strong>
                <div class="job-head-right">
                  <span>{{ job.done }} / {{ job.total }} абз. ({{ jobPercent() }}%)</span>
                  @if (job.status === 'running') {
                    <button type="button" class="btn btn-secondary btn-sm" (click)="pauseExportRequested.emit()">
                      ⏸ Пауза
                    </button>
                  } @else if (job.status === 'paused') {
                    <button type="button" class="btn btn-primary btn-sm" (click)="resumeExportRequested.emit()">
                      ▶ Продолжить
                    </button>
                  }
                  @if (job.status === 'running' || job.status === 'paused') {
                    <button type="button" class="btn btn-danger-ghost btn-sm" (click)="cancelExportRequested.emit()">
                      ✕ Отменить
                    </button>
                  } @else if (job.status === 'cancelling') {
                    <button type="button" class="btn btn-danger-ghost btn-sm" disabled>
                      Останавливаем...
                    </button>
                  }
                </div>
              </div>
              <div class="progress-track">
                <div
                  class="progress-fill"
                  [class.paused]="job.status === 'paused'"
                  [class.cancelled]="job.status === 'cancelled' || job.status === 'cancelling'"
                  [style.width.%]="jobPercent()"
                ></div>
              </div>
              @if (job.status_detail || job.elapsed_sec) {
                <div class="muted job-metrics">
                  @if (job.status_detail) {
                    <span>{{ job.status_detail }}</span>
                  }
                  @if (job.elapsed_sec && job.elapsed_sec > 0) {
                    <span>
                      Прошло: {{ fmtSec(job.elapsed_sec) }}
                      @if (job.avg_para_sec && job.avg_para_sec > 0) {
                        · {{ job.avg_para_sec }} с/абз
                      }
                      @if (job.eta_sec && job.eta_sec > 0 && isExportActive()) {
                        · Осталось ~{{ fmtSec(job.eta_sec) }}
                      }
                    </span>
                  }
                </div>
              }
              @if (job.output_dir) {
                <div class="muted">Папка: {{ job.output_dir }}</div>
              }
              @if (job.asr_stats && job.asr_stats.studio_segments > 0) {
                <div class="muted" style="font-size: 12px;">
                  Студия CosyVoice3: {{ job.asr_stats.studio_segments }} сегм. ·
                  ASR-пересинтезов: {{ job.asr_stats.retries }} ·
                  Авто-фолбэков: {{ job.asr_stats.fallbacks }}
                </div>
              }
              @if (job.log_tail && job.log_tail.length > 0) {
                <details class="log-details">
                  <summary>Лог экспорта ({{ job.log_tail.length }})</summary>
                  <pre class="log-pre">{{ job.log_tail.join('\n') }}</pre>
                </details>
              }
              @if (job.error) {
                <div class="err-text">{{ job.error }}</div>
              }
              @if (job.files.length > 0) {
                <ul class="exported-list">
                  @for (f of job.files; track f.name) {
                    <li><code>{{ f.name }}</code> — {{ f.chapter_title }} ({{ f.duration }} с)</li>
                  }
                </ul>
              }
            </div>
          }
        }
      </div>

      @if (!isAndroid()) {
        <app-studio-voices-card
          [status]="studioStatus()"
          [voices]="studioVoices()"
          [busy]="studioBusy()"
          (uploadRequested)="studioVoiceUploaded.emit($event)"
          (deleteRequested)="studioVoiceDeleted.emit($event)"
          (previewRequested)="studioVoicePreview.emit($event)"
          (unloadVram)="studioUnloadVram.emit()"
        />
      }

      <div class="card">
        <div class="card-title">Словарь произношения (аббревиатуры, имена, термины)</div>
        <div class="dict-form">
          <input type="text" placeholder="Слово (например: АМК)" [value]="newKey()" (input)="newKey.set(asStr($event))" />
          <input type="text" placeholder="Произношение (например: а эм ка)" [value]="newVal()" (input)="newVal.set(asStr($event))" />
          <button class="btn btn-secondary" (click)="addEntry()">+ Добавить</button>
        </div>

        <div class="dict-list">
          @for (pair of dictEntries(); track pair[0]) {
            <div class="dict-row">
              <code>{{ pair[0] }}</code>
              <span>→ {{ pair[1] }}</span>
              <button class="btn btn-danger-ghost btn-sm" (click)="removeEntry(pair[0])">✕</button>
            </div>
          }
        </div>
      </div>
    </section>
  `,
  styles: [`
    .exp-wrap { display: flex; flex-direction: column; gap: 14px; }
    .drama-export-banner { background: rgba(46, 160, 67, 0.16); border: 1px solid rgba(63, 185, 80, 0.45); color: #9be9a8; border-radius: 8px; padding: 8px 12px; font-size: 13px; }
    .exp-controls { display: flex; align-items: flex-end; gap: 10px; flex-wrap: wrap; }
    .job-box { background: #10141f; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; display: flex; flex-direction: column; gap: 8px; }
    .job-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 13px; }
    .job-head-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .job-metrics { display: flex; justify-content: space-between; gap: 10px; flex-wrap: wrap; font-size: 12px; }
    .progress-track { height: 6px; background: #1e2433; border-radius: 99px; overflow: hidden; }
    .progress-fill { height: 100%; background: #3fb950; transition: width 0.2s; }
    .progress-fill.paused { background: #d29922; }
    .progress-fill.cancelled { background: #f85149; }
    .log-details { font-size: 12px; color: var(--text-muted); }
    .log-details summary { cursor: pointer; user-select: none; }
    .log-pre { margin: 6px 0 0 0; padding: 8px; background: #0a0d14; border: 1px solid var(--border); border-radius: 6px; font-size: 11.5px; line-height: 1.45; max-height: 180px; overflow-y: auto; white-space: pre-wrap; color: #b7c2d9; }
    .exported-list { margin: 4px 0 0 0; padding-left: 18px; font-size: 12.5px; }
    .err-text { color: #f48781; font-size: 12.5px; }
    .dict-form { display: grid; grid-template-columns: 1fr 1.2fr auto; gap: 8px; }
    .dict-list { display: flex; flex-direction: column; gap: 6px; max-height: 280px; overflow-y: auto; }
    .dict-row { display: grid; grid-template-columns: 140px 1fr auto; align-items: center; gap: 8px; padding: 6px 8px; background: #111520; border: 1px solid var(--border); border-radius: 6px; font-size: 12.5px; }
    @media (max-width: 720px) { .dict-form { grid-template-columns: 1fr; } }
  `],
})
export class ExportPanelComponent {
  readonly book = input<ParsedBookData | null>(null);
  readonly isAndroid = input<boolean>(false);
  readonly dramaActive = input<boolean>(false);
  readonly exportJob = input<ExportJobStatus | null>(null);
  readonly dictionary = input.required<Record<string, string>>();
  readonly studioStatus = input<StudioEngineStatus | null>(null);
  readonly studioVoices = input<StudioVoiceItem[]>([]);
  readonly studioBusy = input<boolean>(false);

  readonly exportRequested = output<ExportRequestPayload>();
  readonly pauseExportRequested = output<void>();
  readonly resumeExportRequested = output<void>();
  readonly cancelExportRequested = output<void>();
  readonly openFolder = output<void>();
  readonly dictionarySaved = output<Record<string, string>>();
  readonly studioVoiceUploaded = output<StudioVoiceUploadPayload>();
  readonly studioVoiceDeleted = output<string>();
  readonly studioVoicePreview = output<string>();
  readonly studioUnloadVram = output<void>();

  readonly selectedChapter = signal<string>('all');
  readonly selectedFormat = signal<ExportAudioFormat>('m4b');
  readonly selectedProfile = signal<ExportQualityProfile>('fast');
  readonly selectedAsrMode = signal<AsrVerifyMode>('fast');
  readonly newKey = signal('');
  readonly newVal = signal('');

  readonly dictEntries = computed(() =>
    Object.entries(this.dictionary()).sort(([a], [b]) => a.localeCompare(b, 'ru')),
  );

  readonly isExportActive = computed(() => {
    const st = this.exportJob()?.status;
    return st === 'running' || st === 'paused' || st === 'cancelling';
  });

  readonly jobPercent = computed(() => {
    const j = this.exportJob();
    if (!j || !j.total) return 0;
    return Math.min(100, Math.round((j.done / j.total) * 100));
  });

  jobHeadline(job: ExportJobStatus): string {
    switch (job.status) {
      case 'running':
        return `Синтез: ${job.current_chapter}`;
      case 'paused':
        return `Пауза: ${job.current_chapter}`;
      case 'cancelling':
        return 'Остановка экспорта...';
      case 'cancelled':
        return 'Экспорт отменён';
      case 'done':
        return 'Экспорт завершён';
      default:
        return 'Ошибка экспорта';
    }
  }

  fmtSec(sec: number): string {
    const total = Math.max(0, Math.round(sec));
    if (total < 60) return `${total} с`;
    const mins = Math.floor(total / 60);
    const rem = total % 60;
    if (mins < 60) return `${mins} мин ${String(rem).padStart(2, '0')} с`;
    const hrs = Math.floor(mins / 60);
    const remM = mins % 60;
    return `${hrs} ч ${String(remM).padStart(2, '0')} мин`;
  }

  onChapterSelect(event: Event): void {
    this.selectedChapter.set((event.target as HTMLSelectElement).value);
  }

  onFormatSelect(event: Event): void {
    const val = (event.target as HTMLSelectElement).value;
    this.selectedFormat.set(val === 'wav' ? 'wav' : 'm4b');
  }

  onProfileSelect(event: Event): void {
    const val = (event.target as HTMLSelectElement).value;
    this.selectedProfile.set(val === 'hybrid' || val === 'studio' ? val : 'fast');
  }

  onAsrModeSelect(event: Event): void {
    const val = (event.target as HTMLSelectElement).value;
    this.selectedAsrMode.set(val === 'off' || val === 'strict' ? val : 'fast');
  }

  startExport(): void {
    const val = this.selectedChapter();
    this.exportRequested.emit({
      chapterIndex: val === 'all' ? null : Number(val),
      format: this.selectedFormat(),
      qualityProfile: this.isAndroid() ? 'fast' : this.selectedProfile(),
      asrVerifyMode: this.isAndroid() ? 'off' : this.selectedAsrMode(),
    });
  }

  addEntry(): void {
    const k = this.newKey().trim();
    const v = this.newVal().trim();
    if (!k || !v) return;
    this.dictionarySaved.emit({ ...this.dictionary(), [k]: v });
    this.newKey.set('');
    this.newVal.set('');
  }

  removeEntry(key: string): void {
    const copy = { ...this.dictionary() };
    delete copy[key];
    this.dictionarySaved.emit(copy);
  }

  asStr(event: Event): string {
    return (event.target as HTMLInputElement).value;
  }
}
