/**
 * Изолированный standalone-компонент Angular 22 для копирования манеры чтения диктора
 * по эталонной аудиозаписи (.wav, .mp3, .ogg, .flac, .m4a) поверх Silero v5 (Вариант 1).
 *
 * Позволяет загрузить запись 15–120 сек, извлечь паузы, темп, диапазон интонации,
 * 5-точечный повествовательный контур F0 и спектральный EQ, применить профиль в 1 клик,
 * а также экспортировать/импортировать профили в JSON между Windows и Android.
 */

import { Component, computed, input, output, signal } from '@angular/core';
import { ReaderSettings, VoiceStyleProfile } from '../../models/reader.models';

@Component({
  selector: 'app-voice-style-clone-card',
  standalone: true,
  template: `
    <div class="card style-clone-card">
      <div class="card-head-row">
        <div>
          <div class="card-title">Копировать манеру диктора по записи (Silero v5 • Windows + Android)</div>
          <p class="muted" style="margin: 2px 0 0 0;">
            Загрузите 20–120 сек чистой речи диктора (.wav, .mp3, .ogg, .flac, .m4a) — система измерит его ритм,
            паузы, темп, диапазон интонаций, 5-точечный контур повествования и EQ-баланс.
          </p>
        </div>
      </div>

      <div class="upload-row">
        <input
          type="text"
          class="name-input"
          placeholder="Название стиля (например: Диктор аудиокниги)"
          [value]="styleName()"
          (input)="styleName.set(asText($event))"
          [disabled]="analyzing()"
        />

        <label class="btn btn-primary btn-sm file-btn" [class.disabled]="analyzing()">
          <span>{{ analyzing() ? 'Анализ записи...' : 'Загрузить запись диктора' }}</span>
          <input
            type="file"
            accept="audio/*,.wav,.mp3,.ogg,.flac,.m4a"
            (change)="onAudioFilePicked($event)"
            [disabled]="analyzing()"
            hidden
          />
        </label>

        <label class="btn btn-ghost btn-sm file-btn" title="Импортировать сохранённый JSON-профиль с ПК/телефона">
          <span>Импорт JSON</span>
          <input type="file" accept=".json,application/json" (change)="onImportJson($event)" hidden />
        </label>
      </div>

      <label class="checkbox-row" style="margin-top: 2px;">
        <input
          type="checkbox"
          [checked]="applyRecommendedSpeaker()"
          (change)="applyRecommendedSpeaker.set(asChecked($event))"
        />
        <span>Автоматически подбирать ближайший голос Silero v5 при применении профиля</span>
      </label>

      @if (localError()) {
        <div class="style-error">{{ localError() }}</div>
      }

      @if (hasActiveContour()) {
        <div class="contour-box">
          <div class="contour-info">
            <div class="contour-label">Активный контур повествовательной фразы (полутона F0)</div>
            <div class="contour-values">
              @for (v of activeContour(); track $index) {
                <span class="contour-chip">{{ fmtSt(v) }}</span>
              }
            </div>
          </div>
          <svg class="contour-svg" viewBox="0 0 180 48" preserveAspectRatio="none" aria-label="Интонационный контур">
            <line x1="6" y1="24" x2="174" y2="24" stroke="#36415c" stroke-dasharray="3 3" stroke-width="1" />
            <polyline
              fill="none"
              stroke="#5b8cff"
              stroke-width="2.5"
              stroke-linecap="round"
              stroke-linejoin="round"
              [attr.points]="contourPolyline(activeContour())"
            />
          </svg>
          <button type="button" class="btn btn-ghost btn-sm" (click)="resetContour.emit()">
            Сбросить контур
          </button>
        </div>
      }

      @if (styles().length > 0) {
        <div class="profiles-list">
          @for (prof of styles(); track prof.id) {
            <div class="profile-item" [class.active]="isProfileActive(prof)">
              <div class="profile-main">
                <div class="profile-head">
                  <strong class="profile-name">{{ prof.name }}</strong>
                  <span class="profile-meta">
                    {{ prof.metrics.gender === 'male' ? 'Муж.' : 'Жен.' }} •
                    {{ prof.metrics.median_f0_hz }} Гц •
                    размах {{ prof.metrics.pitch_range_st }} пт •
                    {{ prof.metrics.syllables_per_sec }} слог/с •
                    {{ prof.duration_sec }} с
                  </span>
                </div>
                <div class="profile-details">
                  Паузы: «,» {{ prof.settings.comma_pause_ms }} мс · «—» {{ prof.settings.dash_pause_ms }} мс ·
                  «.» {{ prof.settings.period_pause_ms }} мс · Интонация: ! {{ prof.settings.intonation_excl_amount }}% /
                  ? {{ prof.settings.intonation_quest_amount }}% · Темп: {{ prof.settings.silero_rate }}
                </div>
              </div>
              <div class="profile-actions">
                <button
                  type="button"
                  class="btn btn-sm"
                  [class.btn-primary]="isProfileActive(prof)"
                  [class.btn-secondary]="!isProfileActive(prof)"
                  (click)="emitApply(prof)"
                >
                  {{ isProfileActive(prof) ? 'Активен' : 'Применить' }}
                </button>
                <button
                  type="button"
                  class="btn btn-ghost btn-sm"
                  title="Скачать JSON-профиль для переноса на Android/ПК"
                  (click)="exportJson(prof)"
                >
                  JSON
                </button>
                <button
                  type="button"
                  class="btn btn-ghost btn-sm"
                  title="Удалить профиль"
                  (click)="deleteRequested.emit(prof.id)"
                >
                  ✕
                </button>
              </div>
            </div>
          }
        </div>
      }
    </div>
  `,
  styles: [`
    :host { display: block; width: 100%; min-width: 0; }
    .style-clone-card { display: flex; flex-direction: column; gap: 10px; }
    .upload-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .name-input {
      flex: 1 1 220px;
      min-width: 180px;
      background: #141926;
      color: #e6ecf8;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 7px 10px;
      font-size: 13px;
    }
    .file-btn { cursor: pointer; display: inline-flex; align-items: center; gap: 6px; user-select: none; }
    .file-btn.disabled { opacity: 0.6; pointer-events: none; }
    .style-error {
      background: rgba(235, 87, 87, 0.14);
      border: 1px solid rgba(235, 87, 87, 0.45);
      color: #ff9c9c;
      border-radius: 6px;
      padding: 8px 10px;
      font-size: 12.5px;
    }
    .contour-box {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      background: #141926;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 12px;
    }
    .contour-info { display: flex; flex-direction: column; gap: 4px; }
    .contour-label { font-size: 12px; color: #9db0d5; }
    .contour-values { display: flex; gap: 5px; flex-wrap: wrap; }
    .contour-chip {
      font-family: var(--font-mono);
      font-size: 11.5px;
      padding: 2px 6px;
      border-radius: 4px;
      background: #20283d;
      color: #c5d6ff;
    }
    .contour-svg { width: 180px; height: 46px; flex-shrink: 0; }
    .profiles-list { display: flex; flex-direction: column; gap: 8px; }
    .profile-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
      background: #161c2b;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 9px 12px;
    }
    .profile-item.active { border-color: var(--accent); background: rgba(79, 124, 255, 0.12); }
    .profile-main { display: flex; flex-direction: column; gap: 3px; min-width: 0; flex: 1 1 280px; }
    .profile-head { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
    .profile-name { font-size: 13.5px; color: #eef3ff; }
    .profile-meta { font-size: 11.5px; color: #8da2cb; font-family: var(--font-mono); }
    .profile-details { font-size: 12px; color: #aebcda; }
    .profile-actions { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }
  `],
})
export class VoiceStyleCloneCardComponent {
  readonly styles = input.required<VoiceStyleProfile[]>();
  readonly settings = input.required<ReaderSettings>();
  readonly analyzing = input<boolean>(false);

  readonly analyzeRequested = output<{ file: File; name: string; switchSpeaker: boolean }>();
  readonly applyRequested = output<{ profile: VoiceStyleProfile; switchSpeaker: boolean }>();
  readonly importRequested = output<{ profile: VoiceStyleProfile; switchSpeaker: boolean }>();
  readonly deleteRequested = output<string>();
  readonly resetContour = output<void>();

  readonly styleName = signal('');
  readonly applyRecommendedSpeaker = signal(true);
  readonly localError = signal<string | null>(null);

  readonly activeContour = computed<number[]>(() => {
    const raw = this.settings().narrative_contour_st;
    return Array.isArray(raw) && raw.length === 5 ? raw : [0, 0, 0, 0, 0];
  });

  readonly hasActiveContour = computed<boolean>(() =>
    this.activeContour().some((v) => Math.abs(v) >= 0.08),
  );

  isProfileActive(prof: VoiceStyleProfile): boolean {
    return this.settings().eq_preset === `voice_style:${prof.id}`;
  }

  onAudioFilePicked(event: Event): void {
    const inputEl = event.target as HTMLInputElement;
    const file = inputEl.files?.[0];
    inputEl.value = '';
    if (!file) return;
    this.localError.set(null);
    this.analyzeRequested.emit({
      file,
      name: this.styleName().trim(),
      switchSpeaker: this.applyRecommendedSpeaker(),
    });
    this.styleName.set('');
  }

  async onImportJson(event: Event): Promise<void> {
    const inputEl = event.target as HTMLInputElement;
    const file = inputEl.files?.[0];
    inputEl.value = '';
    if (!file) return;
    this.localError.set(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as VoiceStyleProfile;
      if (!parsed || typeof parsed !== 'object' || !parsed.id || !parsed.settings) {
        throw new Error('Файл не похож на профиль диктора reederFB.');
      }
      this.importRequested.emit({
        profile: parsed,
        switchSpeaker: this.applyRecommendedSpeaker(),
      });
    } catch (err) {
      this.localError.set((err as Error).message || 'Не удалось прочитать JSON-профиль.');
    }
  }

  emitApply(profile: VoiceStyleProfile): void {
    this.applyRequested.emit({
      profile,
      switchSpeaker: this.applyRecommendedSpeaker(),
    });
  }

  exportJson(profile: VoiceStyleProfile): void {
    const blob = new Blob([JSON.stringify(profile, null, 2)], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${profile.id}.voice-style.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  contourPolyline(values: number[]): string {
    const xs = [6, 48, 90, 132, 174];
    return values
      .slice(0, 5)
      .map((v, i) => {
        const clamped = Math.max(-1.8, Math.min(1.8, Number(v) || 0));
        const y = 24 - (clamped / 1.8) * 18;
        return `${xs[i]},${y.toFixed(1)}`;
      })
      .join(' ');
  }

  fmtSt(v: number): string {
    const n = Number(v) || 0;
    return `${n >= 0 ? '+' : ''}${n.toFixed(2)}`;
  }

  asText(ev: Event): string {
    return (ev.target as HTMLInputElement).value;
  }

  asChecked(ev: Event): boolean {
    return (ev.target as HTMLInputElement).checked;
  }
}
