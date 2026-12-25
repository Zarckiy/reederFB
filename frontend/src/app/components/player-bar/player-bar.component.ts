/**
 * Изолированный standalone-компонент нижней панели аудиоплеера книги.
 * Управляет воспроизведением (Play/Pause, переход по абзацам и главам),
 * выбором голоса, темпа речи, таймером сна и отображает оставшееся время текущей главы.
 */

import { Component, computed, input, output } from '@angular/core';
import { ParsedBookData, ReaderSettings, SleepTimerMode, SpeakerOption } from '../../models/reader.models';

@Component({
  selector: 'app-player-bar',
  standalone: true,
  template: `
    <footer class="player-bar">
      <div class="player-controls">
        <button class="btn btn-ghost btn-sm" [disabled]="!book()" (click)="prevChapter.emit()" title="Предыдущая глава">
          ⏮ Глава
        </button>
        <button class="btn btn-ghost btn-sm" [disabled]="!book()" (click)="prevParagraph.emit()" title="Предыдущий абзац">
          ◀
        </button>
        <button class="btn btn-primary play-btn" [disabled]="!book()" (click)="togglePlay.emit()">
          {{ isPlaying() ? '⏸ Пауза' : '▶ Слушать' }}
        </button>
        <button class="btn btn-ghost btn-sm" [disabled]="!book()" (click)="nextParagraph.emit()" title="Следующий абзац">
          ▶
        </button>
        <button class="btn btn-ghost btn-sm" [disabled]="!book()" (click)="nextChapter.emit()" title="Следующая глава">
          Глава ⏭
        </button>
        <button
          type="button"
          class="btn btn-sm drama-quick-btn"
          [class.is-on]="dramaActive()"
          [class.btn-ghost]="!dramaActive()"
          [disabled]="!book()"
          (click)="dramaToggled.emit()"
          title="Включить или выключить многоголосый режим «Аудиоспектакль»"
        >
          🎭 {{ dramaActive() ? 'Спектакль: ВКЛ' : 'Спектакль' }}
        </button>
      </div>

      <div class="player-status">
        @if (book()) {
          <span class="pos-badge">
            Абзац {{ currentParagraph() + 1 }} / {{ book()!.paragraphs.length }}
          </span>
          @if (chapterRemainingLabel()) {
            <span class="pos-badge" title="Оценка оставшегося времени текущей главы">
              ⏱ {{ chapterRemainingLabel() }}
            </span>
          }
        }
        @if (sleepLabel()) {
          <span class="pos-badge sleep-badge" title="Активный таймер сна">
            💤 {{ sleepLabel() }}
          </span>
        }
        @if (statusText()) {
          <span class="muted">{{ statusText() }}</span>
        }
      </div>

      <div class="player-voice">
        <select [value]="settings().speaker" (change)="onSpeakerChange($event)" title="Голос диктора Silero v5 (запоминается для текущей книги)">
          <optgroup label="Женские голоса (Silero v5 MIT)">
            @for (sp of femaleSpeakers(); track sp.id) {
              <option [value]="sp.id">{{ sp.name }}</option>
            }
          </optgroup>
          <optgroup label="Мужские голоса (Silero v5 MIT)">
            @for (sp of maleSpeakers(); track sp.id) {
              <option [value]="sp.id">{{ sp.name }}</option>
            }
          </optgroup>
        </select>

        <select [value]="settings().silero_rate" (change)="onRateChange($event)" title="Темп чтения">
          <option value="slow">Медленно</option>
          <option value="90%">0.9x</option>
          <option value="medium">1.0x</option>
          <option value="110%">1.1x</option>
          <option value="fast">Быстро</option>
        </select>

        <select [value]="sleepMode()" (change)="onSleepChange($event)" title="Таймер сна (работает и при выключенном экране)">
          <option value="off">Сон: выкл</option>
          <option value="15">Сон: 15 мин</option>
          <option value="30">Сон: 30 мин</option>
          <option value="45">Сон: 45 мин</option>
          <option value="60">Сон: 60 мин</option>
          <option value="chapter">Сон: конец главы</option>
        </select>
      </div>
    </footer>
  `,
  styles: [`
    .player-bar { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 10px calc(14px + env(safe-area-inset-right, 0px)) calc(10px + env(safe-area-inset-bottom, 0px)) calc(14px + env(safe-area-inset-left, 0px)); background: var(--bg-panel); border-top: 1px solid var(--border); flex-wrap: wrap; flex-shrink: 0; }
    .player-controls { display: flex; align-items: center; gap: 6px; }
    .play-btn { min-width: 110px; font-weight: 600; }
    .drama-quick-btn { font-weight: 600; border: 1px solid var(--border); }
    .drama-quick-btn.is-on { background: rgba(46, 160, 67, 0.25); border-color: #3fb950; color: #8be6b4; }
    .player-status { display: flex; align-items: center; gap: 6px; font-size: 12.5px; flex-wrap: wrap; }
    .pos-badge { background: var(--bg-card); border: 1px solid var(--border); padding: 3px 8px; border-radius: 99px; font-family: var(--font-mono); font-size: 11.5px; }
    .sleep-badge { border-color: rgba(79, 124, 255, 0.55); color: #9fc0ff; }
    .player-voice { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
    .player-voice select { width: auto; max-width: 215px; padding: 6px 8px; font-size: 12.5px; }
    @media (max-width: 768px) {
      .player-bar { padding: 7px calc(10px + env(safe-area-inset-right, 0px)) calc(7px + env(safe-area-inset-bottom, 0px)) calc(10px + env(safe-area-inset-left, 0px)); gap: 6px; }
      .play-btn { min-width: 86px; padding: 6px 10px; font-size: 12.5px; }
      .player-status { font-size: 11.5px; gap: 4px; }
      .player-voice { gap: 4px; }
      .player-voice select { max-width: 140px; padding: 5px 6px; font-size: 12px; }
    }
  `],
})
export class PlayerBarComponent {
  readonly book = input<ParsedBookData | null>(null);
  readonly currentParagraph = input<number>(0);
  readonly isPlaying = input<boolean>(false);
  readonly statusText = input<string>('');
  readonly speakers = input.required<SpeakerOption[]>();
  readonly settings = input.required<ReaderSettings>();
  readonly sleepMode = input<SleepTimerMode>('off');
  readonly sleepRemainingSec = input<number>(0);
  readonly dramaActive = input<boolean>(false);

  readonly togglePlay = output<void>();
  readonly prevParagraph = output<void>();
  readonly nextParagraph = output<void>();
  readonly prevChapter = output<void>();
  readonly nextChapter = output<void>();
  readonly settingsPatched = output<Partial<ReaderSettings>>();
  readonly sleepModeChanged = output<SleepTimerMode>();
  readonly dramaToggled = output<void>();

  readonly femaleSpeakers = computed(() => this.speakers().filter((s) => s.gender === 'female'));
  readonly maleSpeakers = computed(() => this.speakers().filter((s) => s.gender === 'male'));

  /** Оценка оставшегося времени чтения текущей главы с учётом скорости речи (~14.5 симв/с при 1.0x). */
  readonly chapterRemainingLabel = computed(() => {
    const b = this.book();
    if (!b || b.paragraphs.length === 0) return '';
    const idx = Math.min(this.currentParagraph(), b.paragraphs.length - 1);
    const chIdx = b.paragraphs[idx]?.chapter_index ?? 0;
    const ch = b.chapters[chIdx];
    if (!ch) return '';

    let chars = 0;
    for (let i = idx; i <= ch.end_paragraph; i++) {
      chars += b.paragraphs[i]?.text.length || 0;
    }
    const rateMap: Record<string, number> = { slow: 0.85, '90%': 0.9, medium: 1.0, '110%': 1.1, fast: 1.2 };
    const mult = rateMap[this.settings().silero_rate] ?? 1.0;
    const pauseSec = ((ch.end_paragraph - idx) * Math.max(0, this.settings().paragraph_pause_ms)) / 1000;
    const totalSec = Math.max(1, Math.round(chars / (14.5 * mult) + pauseSec));

    if (totalSec < 60) return `~${totalSec} с`;
    const mins = Math.floor(totalSec / 60);
    const secs = totalSec % 60;
    return `~${mins} мин ${secs < 10 ? '0' : ''}${secs} с`;
  });

  /** Форматирует остаток таймера сна для отображения на панели плеера. */
  readonly sleepLabel = computed(() => {
    const mode = this.sleepMode();
    if (mode === 'off') return '';
    if (mode === 'chapter') return 'до конца главы';
    const rem = this.sleepRemainingSec();
    if (rem <= 0) return '';
    const mins = Math.floor(rem / 60);
    const secs = rem % 60;
    return `${mins}:${secs < 10 ? '0' : ''}${secs}`;
  });

  onSpeakerChange(event: Event): void {
    this.settingsPatched.emit({ speaker: (event.target as HTMLSelectElement).value });
  }

  onRateChange(event: Event): void {
    this.settingsPatched.emit({ silero_rate: (event.target as HTMLSelectElement).value });
  }

  onSleepChange(event: Event): void {
    this.sleepModeChanged.emit((event.target as HTMLSelectElement).value as SleepTimerMode);
  }
}
