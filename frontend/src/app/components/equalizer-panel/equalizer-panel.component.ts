/**
 * Изолированный standalone-компонент голосового DSP-эквалайзера и эффектов тембра.
 * Включает готовые пресеты (женский студийный, мужской баритон/бас, робот ИИ, киборг, рация),
 * 4-полосный параметрический EQ, срез низов, компрессор, сдвиг высоты и эффект робота.
 */

import { Component, input, output, signal } from '@angular/core';
import { EqPresetOption, OnnxVoiceItem, ReaderSettings, VoiceStyleProfile } from '../../models/reader.models';
import { OnnxImportPayload, OnnxVoicesCardComponent } from '../onnx-voices-card/onnx-voices-card.component';
import { VoiceStyleCloneCardComponent } from '../voice-style-clone-card/voice-style-clone-card.component';

@Component({
  selector: 'app-equalizer-panel',
  standalone: true,
  imports: [OnnxVoicesCardComponent, VoiceStyleCloneCardComponent],
  template: `
    <section class="eq-wrap">
      <div class="eq-bar">
        <label class="checkbox-row">
          <input
            type="checkbox"
            [checked]="settings().eq_enabled"
            (change)="patch({ eq_enabled: asChecked($event) })"
          />
          <strong>Включить голосовой эквалайзер и эффекты</strong>
        </label>
        <label class="checkbox-row">
          <input
            type="checkbox"
            [checked]="autoSwitchSpeaker()"
            (change)="autoSwitchSpeaker.set(asChecked($event))"
          />
          <span>Подбирать диктора под пресет</span>
        </label>
        <button class="btn btn-secondary btn-sm" (click)="testVoice.emit()">
          ▶ Проверить голос на тестовой фразе
        </button>
      </div>

      <app-onnx-voices-card
        [voices]="onnxVoices()"
        [activeSpeaker]="settings().speaker"
        [busyVoiceId]="onnxBusyId()"
        (installRequested)="onnxInstall.emit($event)"
        (selectRequested)="patch({ speaker: $event })"
        (previewRequested)="onnxPreview.emit($event)"
        (deleteRequested)="onnxDelete.emit($event)"
        (importRequested)="onnxImport.emit($event)"
      />

      <app-voice-style-clone-card
        [styles]="voiceStyles()"
        [settings]="settings()"
        [analyzing]="voiceStyleAnalyzing()"
        (analyzeRequested)="voiceStyleAnalyze.emit($event)"
        (applyRequested)="voiceStyleApply.emit($event)"
        (importRequested)="voiceStyleImport.emit($event)"
        (deleteRequested)="voiceStyleDelete.emit($event)"
        (resetContour)="patch({ narrative_contour_st: [0, 0, 0, 0, 0] })"
      />

      <div class="card">
        <div class="card-title">Готовые пресеты (девушка / мужчина / робот / рация)</div>
        <div class="preset-grid">
          @for (p of presets(); track p.id) {
            <button
              class="preset-btn"
              [class.active]="settings().eq_preset === p.id"
              (click)="applyPreset(p)"
            >
              {{ p.name }}
            </button>
          }
        </div>
        <p class="muted" style="margin: 4px 0 0 0;">{{ activePresetDescription() }}</p>
      </div>

      <div class="eq-grid">
        <div class="card">
          <div class="card-title">4-полосный эквалайзер</div>
          <div class="slider-row">
            <div class="slider-head"><span>Теплота / Бас (180 Гц)</span><span>{{ fmtDb(settings().eq_low_db) }}</span></div>
            <input type="range" min="-12" max="12" step="0.5" [value]="settings().eq_low_db" (input)="patchCustom({ eq_low_db: asNum($event) })" />
          </div>
          <div class="slider-row">
            <div class="slider-head"><span>Тело / Коробочность (500 Гц)</span><span>{{ fmtDb(settings().eq_mid_db) }}</span></div>
            <input type="range" min="-12" max="12" step="0.5" [value]="settings().eq_mid_db" (input)="patchCustom({ eq_mid_db: asNum($event) })" />
          </div>
          <div class="slider-row">
            <div class="slider-head"><span>Чёткость / Присутствие (2.8 кГц)</span><span>{{ fmtDb(settings().eq_presence_db) }}</span></div>
            <input type="range" min="-12" max="12" step="0.5" [value]="settings().eq_presence_db" (input)="patchCustom({ eq_presence_db: asNum($event) })" />
          </div>
          <div class="slider-row">
            <div class="slider-head"><span>Воздух / Шипящие (8 кГц)</span><span>{{ fmtDb(settings().eq_air_db) }}</span></div>
            <input type="range" min="-12" max="12" step="0.5" [value]="settings().eq_air_db" (input)="patchCustom({ eq_air_db: asNum($event) })" />
          </div>
        </div>

        <div class="card">
          <div class="card-title">Тембр, компрессия и робот</div>
          <div class="slider-row">
            <div class="slider-head"><span>Срез низов (High-Pass)</span><span>{{ settings().eq_highpass_hz }} Гц</span></div>
            <input type="range" min="0" max="300" step="5" [value]="settings().eq_highpass_hz" (input)="patchCustom({ eq_highpass_hz: asNum($event) })" />
          </div>
          <div class="slider-row">
            <div class="slider-head"><span>Компрессор (плотность)</span><span>{{ settings().eq_compression }}%</span></div>
            <input type="range" min="0" max="100" step="5" [value]="settings().eq_compression" (input)="patchCustom({ eq_compression: asNum($event) })" />
          </div>
          <div class="slider-row">
            <div class="slider-head"><span>Сдвиг высоты (Pitch)</span><span>{{ fmtPitch(settings().eq_pitch_semitones) }}</span></div>
            <input type="range" min="-6" max="6" step="0.5" [value]="settings().eq_pitch_semitones" (input)="patchCustom({ eq_pitch_semitones: asNum($event) })" />
          </div>
          <div class="slider-row">
            <div class="slider-head"><span>Эффект робота / ИИ</span><span>{{ settings().eq_robot_amount }}%</span></div>
            <input type="range" min="0" max="100" step="5" [value]="settings().eq_robot_amount" (input)="patchCustom({ eq_robot_amount: asNum($event) })" />
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-head-row">
          <div class="card-title">Живая интонация («!», «?», «?!», «…»)</div>
          <div class="preset-grid">
            @for (sp of intonationPresets; track sp.id) {
              <button
                type="button"
                class="preset-btn"
                [class.active]="activeIntonationPreset() === sp.id"
                (click)="applyIntonationPreset(sp.excl, sp.quest)"
              >
                {{ sp.name }}
              </button>
            }
          </div>
        </div>
        <p class="muted" style="margin: 0;">
          Контурный просодический DSP: различает общий и специальный вопросы (ИК-3 / ИК-2),
          выделяет прямую речь и авторские ремарки в диалогах, добавляет повествовательную каденцию,
          энергию восклицаниям и плавно затухает на многоточии «…» (работает на Windows и Android).
        </p>
        <div class="eq-grid">
          <div class="slider-row">
            <div class="slider-head"><span>Выразительность восклицаний «!» / «?!»</span><span>{{ settings().intonation_excl_amount }}%</span></div>
            <input type="range" min="0" max="100" step="5" [value]="settings().intonation_excl_amount" (input)="patch({ intonation_excl_amount: asNum($event) })" />
          </div>
          <div class="slider-row">
            <div class="slider-head"><span>Выразительность вопросов «?» (ИК-2 / ИК-3)</span><span>{{ settings().intonation_quest_amount }}%</span></div>
            <input type="range" min="0" max="100" step="5" [value]="settings().intonation_quest_amount" (input)="patch({ intonation_quest_amount: asNum($event) })" />
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-head-row">
          <div class="card-title">Задержки на знаках препинания и абзацах</div>
          <button type="button" class="btn btn-ghost btn-sm" (click)="resetPauses()">
            Сбросить паузы
          </button>
        </div>

        <div class="eq-grid">
          <div class="slider-row">
            <div class="slider-head"><span>Точка / многоточие «.» «…»</span><span>{{ settings().period_pause_ms }} мс</span></div>
            <input type="range" min="0" max="1000" step="20" [value]="settings().period_pause_ms" (input)="patch({ period_pause_ms: asNum($event) })" />
          </div>
          <div class="slider-row">
            <div class="slider-head"><span>Запятая «,»</span><span>{{ settings().comma_pause_ms }} мс</span></div>
            <input type="range" min="0" max="800" step="20" [value]="settings().comma_pause_ms" (input)="patch({ comma_pause_ms: asNum($event) })" />
          </div>
          <div class="slider-row">
            <div class="slider-head"><span>Тире «—» (и диалоги)</span><span>{{ settings().dash_pause_ms }} мс</span></div>
            <input type="range" min="0" max="1000" step="20" [value]="settings().dash_pause_ms" (input)="patch({ dash_pause_ms: asNum($event) })" />
          </div>
          <div class="slider-row">
            <div class="slider-head"><span>Восклицание / вопрос «!» «?»</span><span>{{ settings().exclamation_pause_ms }} мс</span></div>
            <input type="range" min="0" max="1000" step="20" [value]="settings().exclamation_pause_ms" (input)="patch({ exclamation_pause_ms: asNum($event) })" />
          </div>
          <div class="slider-row">
            <div class="slider-head"><span>Точка с запятой / двоеточие «;» «:»</span><span>{{ settings().semicolon_pause_ms }} мс</span></div>
            <input type="range" min="0" max="800" step="20" [value]="settings().semicolon_pause_ms" (input)="patch({ semicolon_pause_ms: asNum($event) })" />
          </div>
        </div>

        <div class="inline-settings" style="margin-top: 4px;">
          <label class="field" style="max-width: 240px;">
            <span>Пауза между абзацами (мс)</span>
            <input type="number" min="0" max="2000" step="50" [value]="settings().paragraph_pause_ms" (change)="patch({ paragraph_pause_ms: asNum($event) })" />
          </label>
          <label class="checkbox-row">
            <input type="checkbox" [checked]="settings().auto_stress" (change)="patch({ auto_stress: asChecked($event) })" />
            <span>Автоударения (silero-stress • MIT)</span>
          </label>
          <label class="checkbox-row">
            <input type="checkbox" [checked]="settings().convert_numbers" (change)="patch({ convert_numbers: asChecked($event) })" />
            <span>Переводить числа в слова</span>
          </label>
        </div>
      </div>
      <div class="card">
        <div class="card-head-row">
          <div class="card-title">О приложении и лицензии</div>
          <span class="about-version">v1.2.0</span>
        </div>
        <p class="muted" style="margin: 0;">
          <strong>reederFB</strong> работает на 100% офлайн: без доступа в интернет, без рекламы, аналитики и отправки данных.
          Все книги, словари, закладки и настройки хранятся только на вашем устройстве.
        </p>
        <div class="about-licenses muted">
          <div>• <strong>MIT:</strong> Silero TTS v5, Microsoft ONNX Runtime, silero-stress, Angular, Capacitor, fflate</div>
          <div>• <strong>Apache-2.0:</strong> AndroidX (AppCompat, Media, Core, CoordinatorLayout)</div>
          <div>• <strong>CC0-1.0:</strong> опциональные русские VITS-голоса (Дмитрий, Денис)</div>
        </div>
        <div class="about-links">
          <a
            class="about-link"
            href="https://zarckiy.github.io/reederFB/privacy-policy.html"
            target="_blank"
            rel="noopener noreferrer"
          >
            Политика конфиденциальности
          </a>
        </div>
      </div>
    </section>
  `,
  styles: [`
    .eq-wrap { display: flex; flex-direction: column; gap: 12px; }
    .eq-bar { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; }
    .preset-grid { display: flex; flex-wrap: wrap; gap: 6px; }
    .preset-btn { background: #23293a; color: #d3dcf5; border: 1px solid var(--border); border-radius: 6px; padding: 6px 11px; font-size: 12.5px; cursor: pointer; }
    .preset-btn.active { background: rgba(79, 124, 255, 0.25); border-color: var(--accent); color: #fff; font-weight: 600; }
    .eq-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    .slider-row { display: flex; flex-direction: column; gap: 4px; }
    .slider-head { display: flex; justify-content: space-between; font-size: 12.5px; }
    .slider-head span:last-child { font-family: var(--font-mono); color: #91b5ff; }
    .inline-settings { display: flex; align-items: center; gap: 18px; flex-wrap: wrap; }
    .card-head-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
    .about-version { font-family: var(--font-mono); font-size: 11.5px; color: #91b5ff; background: #10131c; border: 1px solid var(--border); padding: 2px 8px; border-radius: 99px; }
    .about-licenses { display: flex; flex-direction: column; gap: 3px; font-size: 12px; }
    .about-links { display: flex; gap: 12px; flex-wrap: wrap; }
    .about-link { color: #8cb2ff; font-size: 12.5px; text-decoration: none; border-bottom: 1px dashed rgba(140, 178, 255, 0.45); }
    .about-link:hover { color: #b5ceff; }
    @media (max-width: 820px) { .eq-grid { grid-template-columns: 1fr; } }
  `],
})
export class EqualizerPanelComponent {
  readonly presets = input.required<EqPresetOption[]>();
  readonly settings = input.required<ReaderSettings>();
  readonly onnxVoices = input<OnnxVoiceItem[]>([]);
  readonly onnxBusyId = input<string | null>(null);
  readonly voiceStyles = input<VoiceStyleProfile[]>([]);
  readonly voiceStyleAnalyzing = input<boolean>(false);

  readonly settingsPatched = output<Partial<ReaderSettings>>();
  readonly testVoice = output<void>();
  readonly onnxInstall = output<string>();
  readonly onnxPreview = output<string>();
  readonly onnxDelete = output<string>();
  readonly onnxImport = output<OnnxImportPayload>();
  readonly voiceStyleAnalyze = output<{ file: File; name: string; switchSpeaker: boolean }>();
  readonly voiceStyleApply = output<{ profile: VoiceStyleProfile; switchSpeaker: boolean }>();
  readonly voiceStyleImport = output<{ profile: VoiceStyleProfile; switchSpeaker: boolean }>();
  readonly voiceStyleDelete = output<string>();

  readonly autoSwitchSpeaker = signal(true);

  readonly intonationPresets = [
    { id: 'flat', name: 'Ровный (0%)', excl: 0, quest: 0 },
    { id: 'book', name: 'Книжный (65%)', excl: 65, quest: 65 },
    { id: 'artistic', name: 'Художественный (90%)', excl: 85, quest: 90 },
  ] as const;

  activeIntonationPreset(): string {
    const e = this.settings().intonation_excl_amount;
    const q = this.settings().intonation_quest_amount;
    const found = this.intonationPresets.find((p) => p.excl === e && p.quest === q);
    return found ? found.id : 'custom';
  }

  applyIntonationPreset(excl: number, quest: number): void {
    this.settingsPatched.emit({
      intonation_excl_amount: excl,
      intonation_quest_amount: quest,
    });
  }

  activePresetDescription(): string {
    const found = this.presets().find((p) => p.id === this.settings().eq_preset);
    return found ? found.description : 'Пользовательская настройка ползунков эквалайзера.';
  }

  applyPreset(p: EqPresetOption): void {
    const next: Partial<ReaderSettings> = {
      eq_preset: p.id,
      eq_enabled: p.eq_enabled,
      eq_highpass_hz: p.eq_highpass_hz,
      eq_low_db: p.eq_low_db,
      eq_mid_db: p.eq_mid_db,
      eq_presence_db: p.eq_presence_db,
      eq_air_db: p.eq_air_db,
      eq_compression: p.eq_compression,
      eq_pitch_semitones: p.eq_pitch_semitones,
      eq_robot_amount: p.eq_robot_amount,
    };
    if (p.id === 'flat') {
      next.narrative_contour_st = [0, 0, 0, 0, 0];
    }
    if (this.autoSwitchSpeaker() && p.recommended_speaker) {
      next.speaker = p.recommended_speaker;
    }
    this.settingsPatched.emit(next);
  }

  patch(partial: Partial<ReaderSettings>): void {
    this.settingsPatched.emit(partial);
  }

  patchCustom(partial: Partial<ReaderSettings>): void {
    this.settingsPatched.emit({ ...partial, eq_enabled: true, eq_preset: 'custom' });
  }

  /** Возвращает комфортные книжные задержки на знаках препинания по умолчанию. */
  resetPauses(): void {
    this.settingsPatched.emit({
      period_pause_ms: 460,
      comma_pause_ms: 200,
      dash_pause_ms: 320,
      exclamation_pause_ms: 480,
      semicolon_pause_ms: 280,
      paragraph_pause_ms: 750,
    });
  }

  fmtDb(val: number): string {
    return `${val > 0 ? '+' : ''}${val.toFixed(1)} дБ`;
  }

  fmtPitch(val: number): string {
    return `${val > 0 ? '+' : ''}${val.toFixed(1)} пт`;
  }

  asNum(event: Event): number {
    return Number((event.target as HTMLInputElement).value);
  }

  asChecked(event: Event): boolean {
    return (event.target as HTMLInputElement).checked;
  }
}
