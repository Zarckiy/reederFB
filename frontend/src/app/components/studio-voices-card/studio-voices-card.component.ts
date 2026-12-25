/**
 * Изолированный standalone-компонент управления студийными голосовыми эталонами
 * Fun-CosyVoice3-0.5B (Apache-2.0) и ASR-верификатором GigaAM-v3-CTC (MIT) на Windows.
 */

import { Component, input, output, signal } from '@angular/core';
import { StudioEngineStatus, StudioVoiceItem } from '../../models/reader.models';

export interface StudioVoiceUploadPayload {
  file: File;
  name: string;
  gender: 'female' | 'male';
  promptText: string;
}

@Component({
  selector: 'app-studio-voices-card',
  standalone: true,
  template: `
    <div class="card studio-card">
      <div class="studio-head">
        <div>
          <div class="card-title">🎙 Студийный TTS (Fun-CosyVoice3-0.5B · Apache-2.0) + ASR GigaAM-v3 (MIT)</div>
          <p class="muted studio-sub">
            Загрузите чистый 5–15 сек фрагмент речи диктора для zero-shot клонирования —
            текст эталона автоматически распознаётся через GigaAM-v3-CTC (CPU, 0 МБ VRAM).
            Все встроенные голоса Silero/ONNX также поддерживают студийный режим автоматически.
          </p>
        </div>
        @if (status()?.loaded) {
          <button type="button" class="btn btn-secondary btn-sm" (click)="unloadVram.emit()">
            Освободить VRAM
          </button>
        }
      </div>

      @if (status(); as st) {
        <div class="status-pills">
          <span class="pill" [class.ok]="st.installed" [class.warn]="!st.installed">
            CosyVoice3: {{ st.installed ? (st.loaded ? 'В VRAM' : 'Готов (автозагрузка)') : 'Не установлен' }}
          </span>
          <span class="pill" [class.ok]="st.asr?.package_installed">
            ASR: {{ st.asr?.model_name || 'gigaam-v3-ctc' }} ({{ st.asr?.device || 'CPU' }})
          </span>
        </div>
      }

      <div class="upload-grid">
        <label class="field">
          <span>Имя голоса</span>
          <input
            type="text"
            placeholder="Например: Диктор Ксения"
            [value]="voiceName()"
            (input)="voiceName.set(asStr($event))"
          />
        </label>
        <label class="field">
          <span>Пол</span>
          <select [value]="voiceGender()" (change)="onGenderChange($event)">
            <option value="female">Женский</option>
            <option value="male">Мужской</option>
          </select>
        </label>
        <label class="field">
          <span>Аудиофайл (5–15 с, WAV/MP3/OGG)</span>
          <input type="file" accept=".wav,.mp3,.ogg,.flac,.m4a" (change)="onFileSelected($event)" />
        </label>
        <label class="field" style="grid-column: 1 / -1;">
          <span>Текст эталона (оставьте пустым — GigaAM-v3 распознает автоматически)</span>
          <input
            type="text"
            placeholder="Автоматическое распознавание через GigaAM-v3-CTC..."
            [value]="promptText()"
            (input)="promptText.set(asStr($event))"
          />
        </label>
      </div>

      <div class="upload-actions">
        <button
          type="button"
          class="btn btn-primary btn-sm"
          [disabled]="busy() || !selectedFile()"
          (click)="submitUpload()"
        >
          {{ busy() ? 'Обработка и транскрипция...' : '+ Добавить студийный голос' }}
        </button>
      </div>

      @if (voices().length > 0) {
        <div class="voice-list">
          @for (v of voices(); track v.id) {
            <div class="voice-row">
              <div class="voice-info">
                <strong>{{ v.name }}</strong>
                <span class="muted">
                  ({{ v.gender === 'male' ? 'М' : 'Ж' }}, {{ v.duration_sec }} с)
                </span>
                @if (v.prompt_text) {
                  <div class="prompt-preview">«{{ v.prompt_text }}»</div>
                }
              </div>
              <div class="voice-btns">
                <button
                  type="button"
                  class="btn btn-secondary btn-sm"
                  (click)="previewRequested.emit(v.speaker_id)"
                  title="Прослушать тестовую фразу этим студийным голосом"
                >
                  ▶ Тест
                </button>
                <button
                  type="button"
                  class="btn btn-danger-ghost btn-sm"
                  (click)="deleteRequested.emit(v.id)"
                  title="Удалить студийный эталон"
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
    .studio-card { display: flex; flex-direction: column; gap: 10px; border-left: 4px solid #39c5cf; }
    .studio-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; flex-wrap: wrap; }
    .studio-sub { margin: 4px 0 0 0; font-size: 12.5px; }
    .status-pills { display: flex; gap: 8px; flex-wrap: wrap; }
    .pill { font-size: 12px; padding: 3px 9px; border-radius: 99px; background: #101521; border: 1px solid var(--border); }
    .pill.ok { border-color: rgba(63, 185, 80, 0.5); color: #9be9a8; }
    .pill.warn { border-color: rgba(245, 166, 35, 0.5); color: #f5c97a; }
    .upload-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 8px; }
    .upload-actions { display: flex; gap: 8px; }
    .voice-list { display: flex; flex-direction: column; gap: 6px; }
    .voice-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; padding: 7px 10px; background: #101521; border: 1px solid var(--border); border-radius: 6px; }
    .voice-info { flex: 1; min-width: 0; font-size: 13px; }
    .prompt-preview { font-size: 11.5px; color: var(--text-muted); font-style: italic; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; margin-top: 2px; }
    .voice-btns { display: flex; gap: 6px; flex-shrink: 0; }
  `],
})
export class StudioVoicesCardComponent {
  readonly status = input<StudioEngineStatus | null>(null);
  readonly voices = input<StudioVoiceItem[]>([]);
  readonly busy = input<boolean>(false);

  readonly uploadRequested = output<StudioVoiceUploadPayload>();
  readonly deleteRequested = output<string>();
  readonly previewRequested = output<string>();
  readonly unloadVram = output<void>();

  readonly voiceName = signal('');
  readonly voiceGender = signal<'female' | 'male'>('female');
  readonly promptText = signal('');
  readonly selectedFile = signal<File | null>(null);

  onGenderChange(ev: Event): void {
    this.voiceGender.set((ev.target as HTMLSelectElement).value === 'male' ? 'male' : 'female');
  }

  onFileSelected(ev: Event): void {
    const input = ev.target as HTMLInputElement;
    const f = input.files && input.files.length > 0 ? input.files[0] : null;
    this.selectedFile.set(f);
    if (f && !this.voiceName().trim()) {
      this.voiceName.set(f.name.replace(/\.[^.]+$/, ''));
    }
  }

  submitUpload(): void {
    const f = this.selectedFile();
    if (!f) return;
    this.uploadRequested.emit({
      file: f,
      name: this.voiceName().trim() || f.name.replace(/\.[^.]+$/, ''),
      gender: this.voiceGender(),
      promptText: this.promptText().trim(),
    });
    this.voiceName.set('');
    this.promptText.set('');
    this.selectedFile.set(null);
  }

  asStr(ev: Event): string {
    return (ev.target as HTMLInputElement).value;
  }
}
