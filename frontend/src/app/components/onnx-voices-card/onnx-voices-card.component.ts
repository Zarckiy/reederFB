/**
 * Изолированный standalone-компонент Angular 22 для управления подключаемыми ONNX VITS голосами
 * (лицензионно чистый Microsoft ONNX Runtime MIT + CC0 Public Domain голоса без espeak-ng/GPLv3).
 */

import { Component, input, output, signal } from '@angular/core';
import { OnnxVoiceItem } from '../../models/reader.models';

export interface OnnxImportPayload {
  onnxFile: File;
  configFile: File;
  name: string;
  gender: 'male' | 'female';
}

@Component({
  selector: 'app-onnx-voices-card',
  standalone: true,
  template: `
    <div class="card onnx-card">
      <div class="card-head-row">
        <div>
          <div class="card-title">Дополнительные голоса ONNX (MIT / CC0 • Windows + Android)</div>
          <p class="muted" style="margin: 2px 0 0 0;">
            Подключаемые мужские голоса Piper VITS с лицензией CC0 (Public Domain) и собственный русский G2P
            без GPLv3. Поддерживают весь словарь ударений, фамилии, «ё»/«э», Аудиоспектакль и экспорт WAV.
          </p>
        </div>
      </div>

      <div class="onnx-list">
        @for (v of voices(); track v.id) {
          <div class="onnx-item" [class.active]="activeSpeaker() === v.speaker_id">
            <div class="onnx-main">
              <div class="onnx-head">
                <strong>{{ v.name }}</strong>
                <span class="badge badge-license">{{ v.license }}</span>
                <span class="badge badge-size">{{ v.size_mb }} МБ</span>
                @if (v.installed) {
                  <span class="badge badge-ok">Установлен</span>
                }
              </div>
              <div class="onnx-hint">{{ v.hint }}</div>
            </div>
            <div class="onnx-actions">
              @if (!v.installed) {
                <button
                  type="button"
                  class="btn btn-primary btn-sm"
                  [disabled]="busyVoiceId() !== null"
                  (click)="installRequested.emit(v.id)"
                >
                  {{ busyVoiceId() === v.id ? 'Скачивание...' : 'Скачать' }}
                </button>
              } @else {
                <button
                  type="button"
                  class="btn btn-sm"
                  [class.btn-primary]="activeSpeaker() === v.speaker_id"
                  [class.btn-secondary]="activeSpeaker() !== v.speaker_id"
                  (click)="selectRequested.emit(v.speaker_id)"
                >
                  {{ activeSpeaker() === v.speaker_id ? 'Выбран' : 'Выбрать' }}
                </button>
                <button
                  type="button"
                  class="btn btn-secondary btn-sm"
                  (click)="previewRequested.emit(v.speaker_id)"
                >
                  ▶ Тест
                </button>
                <button
                  type="button"
                  class="btn btn-ghost btn-sm"
                  title="Удалить голос с диска"
                  [disabled]="busyVoiceId() !== null"
                  (click)="deleteRequested.emit(v.id)"
                >
                  ✕
                </button>
              }
            </div>
          </div>
        }
      </div>

      <details class="import-details">
        <summary>Импортировать свой ONNX VITS голос (.onnx + .onnx.json)</summary>
        <div class="import-box">
          <div class="import-row">
            <input
              type="text"
              class="text-input"
              placeholder="Название голоса (например: Мой диктор)"
              [value]="customName()"
              (input)="customName.set(asText($event))"
            />
            <select class="select-input" [value]="customGender()" (change)="customGender.set(asGender($event))">
              <option value="male" [selected]="customGender() === 'male'">Мужской</option>
              <option value="female" [selected]="customGender() === 'female'">Женский</option>
            </select>
          </div>
          <div class="import-row">
            <label class="btn btn-secondary btn-sm file-btn">
              <span>{{ pickedOnnx() ? '✓ ' + pickedOnnx()!.name : 'Выбрать .onnx' }}</span>
              <input type="file" accept=".onnx" (change)="onPickOnnx($event)" hidden />
            </label>
            <label class="btn btn-secondary btn-sm file-btn">
              <span>{{ pickedConfig() ? '✓ ' + pickedConfig()!.name : 'Выбрать .onnx.json' }}</span>
              <input type="file" accept=".json,application/json" (change)="onPickConfig($event)" hidden />
            </label>
            <button
              type="button"
              class="btn btn-primary btn-sm"
              [disabled]="!pickedOnnx() || !pickedConfig() || busyVoiceId() !== null"
              (click)="submitImport()"
            >
              {{ busyVoiceId() === '__import__' ? 'Импорт...' : 'Импортировать' }}
            </button>
          </div>
        </div>
      </details>
    </div>
  `,
  styles: [`
    :host { display: block; width: 100%; min-width: 0; }
    .onnx-card { display: flex; flex-direction: column; gap: 10px; }
    .onnx-list { display: flex; flex-direction: column; gap: 8px; }
    .onnx-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
      background: #161c2b;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }
    .onnx-item.active { border-color: var(--accent); background: rgba(79, 124, 255, 0.12); }
    .onnx-main { display: flex; flex-direction: column; gap: 3px; flex: 1 1 260px; min-width: 0; }
    .onnx-head { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; font-size: 13.5px; }
    .onnx-hint { font-size: 12px; color: #9db0d5; }
    .onnx-actions { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }
    .badge {
      font-size: 11px;
      padding: 2px 6px;
      border-radius: 4px;
      font-family: var(--font-mono);
    }
    .badge-license { background: rgba(52, 199, 123, 0.16); color: #6be5a4; border: 1px solid rgba(52, 199, 123, 0.35); }
    .badge-size { background: #20283d; color: #b7c8eb; }
    .badge-ok { background: rgba(79, 124, 255, 0.22); color: #a7c3ff; }
    .import-details {
      background: #141926;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 12px;
    }
    .import-details summary { cursor: pointer; font-size: 12.5px; color: #b7c8eb; user-select: none; }
    .import-box { display: flex; flex-direction: column; gap: 8px; margin-top: 10px; }
    .import-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .text-input, .select-input {
      background: #101521;
      color: #e6ecf8;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 12.5px;
    }
    .text-input { flex: 1 1 200px; min-width: 160px; }
    .file-btn { cursor: pointer; display: inline-flex; align-items: center; }
  `],
})
export class OnnxVoicesCardComponent {
  readonly voices = input.required<OnnxVoiceItem[]>();
  readonly activeSpeaker = input.required<string>();
  readonly busyVoiceId = input<string | null>(null);

  readonly installRequested = output<string>();
  readonly selectRequested = output<string>();
  readonly previewRequested = output<string>();
  readonly deleteRequested = output<string>();
  readonly importRequested = output<OnnxImportPayload>();

  readonly customName = signal('');
  readonly customGender = signal<'male' | 'female'>('male');
  readonly pickedOnnx = signal<File | null>(null);
  readonly pickedConfig = signal<File | null>(null);

  onPickOnnx(ev: Event): void {
    const f = (ev.target as HTMLInputElement).files?.[0] || null;
    this.pickedOnnx.set(f);
    if (f && !this.customName().trim()) {
      this.customName.set(f.name.replace(/\.onnx$/i, ''));
    }
  }

  onPickConfig(ev: Event): void {
    const f = (ev.target as HTMLInputElement).files?.[0] || null;
    this.pickedConfig.set(f);
  }

  submitImport(): void {
    const onnxFile = this.pickedOnnx();
    const configFile = this.pickedConfig();
    if (!onnxFile || !configFile) return;
    this.importRequested.emit({
      onnxFile,
      configFile,
      name: this.customName().trim() || 'Свой ONNX-голос',
      gender: this.customGender(),
    });
    this.pickedOnnx.set(null);
    this.pickedConfig.set(null);
    this.customName.set('');
  }

  asText(ev: Event): string {
    return (ev.target as HTMLInputElement).value;
  }

  asGender(ev: Event): 'male' | 'female' {
    return (ev.target as HTMLSelectElement).value === 'female' ? 'female' : 'male';
  }
}
