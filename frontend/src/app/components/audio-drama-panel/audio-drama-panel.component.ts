/**
 * Изолированный standalone-компонент раздела «Аудиоспектакль» (Angular 22).
 * Позволяет включать/выключать режим многоголосого чтения отдельной кнопкой,
 * запускать автономное офлайн-сканирование книги с расстановкой голосовых меток,
 * переназначать голоса Рассказчика и персонажей, объединять псевдонимы и править
 * отдельные реплики по главам.
 */

import { Component, computed, effect, input, output, signal } from '@angular/core';
import {
  AudioDramaScript,
  DEFAULT_LLM_DIRECTOR_CONFIG,
  DRAMA_EMOTION_OPTIONS,
  DRAMA_NARRATOR_ID,
  DramaCharacter,
  DramaEmotion,
  DramaGender,
  LlmAnnotateJobStatus,
  LlmDirectorConfig,
  ParsedBookData,
  ReaderSettings,
  SpeakDramaSegmentPayload,
  SpeakerOption,
} from '../../models/reader.models';
import {
  mergeDramaCharacters,
  pickDefaultSpeakerForGender,
  recalculateCharacterCounts,
  removeDramaCharacterToNarrator,
  resolveVoiceForCharacter,
} from '../../services/audio-drama-scanner';
import {
  LlmDirectorCardComponent,
  LlmRunRequest,
} from '../llm-director-card/llm-director-card.component';

type DramaSubTab = 'roles' | 'script';

export interface DramaPreviewRequest {
  label: string;
  segments: SpeakDramaSegmentPayload[];
  speakerSwitchPauseMs: number;
}

@Component({
  selector: 'app-audio-drama-panel',
  standalone: true,
  imports: [LlmDirectorCardComponent],
  template: `
    <section class="drama-wrap">
      @if (!book()) {
        <div class="empty-card">
          <h3>Книга не открыта</h3>
          <p class="muted">
            Откройте художественную книгу во вкладке «Библиотека», чтобы просканировать диалоги
            и создать аудиоспектакль по ролям.
          </p>
        </div>
      } @else {
        <!-- Верхняя панель управления аудиоспектаклем -->
        <div class="card hero-card">
          <div class="hero-top">
            <div class="hero-title-block">
              <div class="card-title">🎭 Аудиоспектакль — многоголосая озвучка по ролям</div>
              <p class="muted hero-desc">
                Книга: <strong>{{ book()!.title }}</strong>. Исходный текст книги не изменяется —
                голосовые метки хранятся в отдельном сценарии.
              </p>
            </div>

            <div class="hero-actions">
              <button
                type="button"
                class="btn toggle-main-btn"
                [class.is-on]="isDramaEnabled()"
                [class.btn-primary]="isDramaEnabled()"
                [class.btn-secondary]="!isDramaEnabled()"
                [disabled]="scanning()"
                (click)="onToggleMain()"
              >
                {{ isDramaEnabled() ? '🎭 Аудиоспектакль: ВКЛ' : '🎭 Аудиоспектакль: ВЫКЛ' }}
              </button>

              <button
                type="button"
                class="btn btn-primary"
                [disabled]="scanning()"
                (click)="scanRequested.emit()"
              >
                {{
                  scanning()
                    ? 'Сканирование...'
                    : script()
                      ? '↻ Пересканировать книгу'
                      : '🔍 Сканировать книгу и расставить метки'
                }}
              </button>

              @if (script()) {
                <button
                  type="button"
                  class="btn btn-danger-ghost btn-sm"
                  (click)="deleteRequested.emit()"
                  title="Удалить сценарий разметки для этой книги"
                >
                  Сбросить
                </button>
              }
            </div>
          </div>

          @if (script(); as sc) {
            <div class="stats-bar">
              <span class="stat-pill">Персонажей: <strong>{{ sc.characters.length }}</strong></span>
              <span class="stat-pill">Диалоговых абзацев: <strong>{{ dialogueParagraphCount() }}</strong></span>
              <span class="stat-pill">Реплик в книге: <strong>{{ totalReplicasCount() }}</strong></span>
              <span class="stat-pill">С эмоциями: <strong>{{ emotionalSegmentsCount() }}</strong></span>
              @if (sc.llm_annotated_at) {
                <span
                  class="stat-pill llm-applied-pill"
                  [title]="'Последняя ИИ-разметка: ' + sc.llm_annotated_at"
                >
                  🤖 ИИ: <strong>{{ sc.llm_model || 'применён' }}</strong>
                </span>
              }
              <span class="stat-pill">
                Пауза смены голоса:
                <strong>{{ sc.speaker_switch_pause_ms }} мс</strong>
                <input
                  type="range"
                  class="pause-slider"
                  min="0"
                  max="400"
                  step="10"
                  [value]="sc.speaker_switch_pause_ms"
                  (input)="onSwitchPauseChange($event)"
                />
              </span>
            </div>

            <div class="subtabs">
              <button
                type="button"
                class="subtab-btn"
                [class.active]="subTab() === 'roles'"
                (click)="subTab.set('roles')"
              >
                Роли и голоса ({{ sc.characters.length + 1 }})
              </button>
              <button
                type="button"
                class="subtab-btn"
                [class.active]="subTab() === 'script'"
                (click)="subTab.set('script')"
              >
                Разметка по главам ({{ dialogueParagraphCount() }})
              </button>
            </div>
          } @else {
            <div class="hint-box">
              Нажмите <strong>«Сканировать книгу и расставить метки»</strong> — офлайн-анализатор за долю
              секунды выделит диалоги, определит персонажей, их пол и базовые эмоции, и подберёт разные голоса Silero v5
              (11 женских и 6 мужских).
            </div>
          }
        </div>

        <!-- Карточка ИИ-режиссёра (LLM-разметка ролей и эмоций) -->
        <app-llm-director-card
          [book]="book()!"
          [isAndroid]="isAndroid()"
          [config]="llmConfig()"
          [job]="llmJob()"
          [testing]="llmTesting()"
          [testMessage]="llmTestMessage()"
          [testOk]="llmTestOk()"
          [availableModels]="llmModels()"
          (configSaved)="llmConfigSaved.emit($event)"
          (testRequested)="llmTestRequested.emit($event)"
          (annotateRequested)="llmAnnotateRequested.emit($event)"
        />

        <!-- Подвкладка 1: Рассказчик и список ролей -->
        @if (script(); as sc) {
          @if (subTab() === 'roles') {
            <!-- Карточка Рассказчика (слов автора) -->
            <div class="card role-card narrator-card">
              <div class="role-head">
                <div class="role-ident">
                  <span class="role-dot" style="background: #949eb8;"></span>
                  <div>
                    <div class="role-name">Рассказчик (слова автора и повествование)</div>
                    <div class="muted role-meta">Читает авторский текст и ремарки внутри диалогов</div>
                  </div>
                </div>
                <button
                  type="button"
                  class="btn btn-secondary btn-sm"
                  (click)="previewNarrator(sc)"
                >
                  ▶ Прослушать
                </button>
              </div>

              <div class="role-controls">
                <label class="field">
                  <span>Голос рассказчика</span>
                  <select [value]="sc.narrator_speaker" (change)="onNarratorSpeakerChange($event)">
                    <optgroup label="Женские голоса (Silero v5)">
                      @for (sp of femaleSpeakers(); track sp.id) {
                        <option [value]="sp.id" [selected]="sp.id === sc.narrator_speaker">{{ sp.name }}</option>
                      }
                    </optgroup>
                    <optgroup label="Мужские голоса (Silero v5)">
                      @for (sp of maleSpeakers(); track sp.id) {
                        <option [value]="sp.id" [selected]="sp.id === sc.narrator_speaker">{{ sp.name }}</option>
                      }
                    </optgroup>
                  </select>
                </label>

                <label class="field rate-field">
                  <span>Темп</span>
                  <select [value]="sc.narrator_rate" (change)="onNarratorRateChange($event)">
                    <option value="slow" [selected]="sc.narrator_rate === 'slow'">Медленно</option>
                    <option value="90%" [selected]="sc.narrator_rate === '90%'">0.9x</option>
                    <option value="medium" [selected]="sc.narrator_rate === 'medium'">1.0x</option>
                    <option value="110%" [selected]="sc.narrator_rate === '110%'">1.1x</option>
                    <option value="fast" [selected]="sc.narrator_rate === 'fast'">Быстро</option>
                  </select>
                </label>
              </div>
            </div>

            <!-- Карточки персонажей -->
            @if (sc.characters.length === 0) {
              <div class="card">
                <p class="muted">
                  В этой книге не найдено оформленных диалогов (тире или прямая речь в кавычках).
                </p>
              </div>
            } @else {
              <div class="roles-grid">
                @for (ch of sc.characters; track ch.id) {
                  <div class="card role-card" [style.border-left]="'4px solid ' + ch.color">
                    <div class="role-head">
                      <div class="role-ident">
                        <span class="role-dot" [style.background]="ch.color"></span>
                        <div>
                          <div class="role-name">
                            {{ ch.name }}
                            <span class="count-badge">{{ ch.replica_count }} репл.</span>
                          </div>
                          @if (ch.aliases.length > 0) {
                            <div class="muted role-meta">Также: {{ ch.aliases.join(', ') }}</div>
                          }
                        </div>
                      </div>

                      <div class="role-quick">
                        <div class="gender-group" title="Пол персонажа (автоподбор голоса)">
                          <button
                            type="button"
                            class="g-btn"
                            [class.active]="ch.gender === 'female'"
                            (click)="onCharacterGenderChange(ch, 'female')"
                          >
                            Ж
                          </button>
                          <button
                            type="button"
                            class="g-btn"
                            [class.active]="ch.gender === 'male'"
                            (click)="onCharacterGenderChange(ch, 'male')"
                          >
                            М
                          </button>
                        </div>
                        <button
                          type="button"
                          class="btn btn-secondary btn-sm"
                          (click)="previewCharacter(ch, sc)"
                          title="Прослушать пример реплики голосом персонажа"
                        >
                          ▶
                        </button>
                      </div>
                    </div>

                    @if (ch.sample_line) {
                      <div class="sample-quote">«{{ ch.sample_line }}»</div>
                    }

                    <div class="role-controls">
                      <label class="field">
                        <span>Голос персонажа</span>
                        <select [value]="ch.speaker" (change)="onCharacterSpeakerChange(ch.id, $event)">
                          <optgroup label="Женские голоса (Silero v5)">
                            @for (sp of femaleSpeakers(); track sp.id) {
                              <option [value]="sp.id" [selected]="sp.id === ch.speaker">{{ sp.name }}</option>
                            }
                          </optgroup>
                          <optgroup label="Мужские голоса (Silero v5)">
                            @for (sp of maleSpeakers(); track sp.id) {
                              <option [value]="sp.id" [selected]="sp.id === ch.speaker">{{ sp.name }}</option>
                            }
                          </optgroup>
                        </select>
                      </label>

                      <label class="field rate-field">
                        <span>Темп</span>
                        <select [value]="ch.silero_rate" (change)="onCharacterRateChange(ch.id, $event)">
                          <option value="slow" [selected]="ch.silero_rate === 'slow'">Медленно</option>
                          <option value="90%" [selected]="ch.silero_rate === '90%'">0.9x</option>
                          <option value="medium" [selected]="ch.silero_rate === 'medium'">1.0x</option>
                          <option value="110%" [selected]="ch.silero_rate === '110%'">1.1x</option>
                          <option value="fast" [selected]="ch.silero_rate === 'fast'">Быстро</option>
                        </select>
                      </label>
                    </div>

                    <div class="role-footer">
                      @if (sc.characters.length > 1) {
                        <select
                          class="merge-select"
                          [value]="''"
                          (change)="onMergeCharacter(ch.id, $event)"
                          title="Объединить дубль персонажа с другим героем"
                        >
                          <option value="">Объединить с другим персонажем…</option>
                          @for (other of sc.characters; track other.id) {
                            @if (other.id !== ch.id) {
                              <option [value]="other.id">→ {{ other.name }} ({{ other.replica_count }})</option>
                            }
                          }
                        </select>
                      }
                      <button
                        type="button"
                        class="btn btn-ghost btn-sm"
                        (click)="onRemoveCharacter(ch.id)"
                        title="Убрать роль и передать её реплики Рассказчику"
                      >
                        → Рассказчику
                      </button>
                    </div>
                  </div>
                }
              </div>
            }
          } @else {
            <!-- Подвкладка 2: Разметка по главам и ручная правка меток -->
            <div class="card script-toolbar">
              <label class="field" style="flex: 1; min-width: 200px;">
                <span>Глава книги</span>
                <select [value]="selectedChapter()" (change)="onChapterChange($event)">
                  <option value="all" [selected]="selectedChapter() === 'all'">
                    Все главы ({{ dialogueParagraphCount() }} диалогов)
                  </option>
                  @for (ch of book()!.chapters; track ch.index) {
                    <option [value]="ch.index" [selected]="selectedChapter() === '' + ch.index">
                      {{ ch.index + 1 }}. {{ ch.title }}
                    </option>
                  }
                </select>
              </label>

              <label class="field" style="flex: 1; min-width: 180px;">
                <span>Фильтр по тексту или персонажу</span>
                <input
                  type="search"
                  placeholder="Поиск реплики..."
                  [value]="scriptFilter()"
                  (input)="onScriptFilterInput($event)"
                />
              </label>
            </div>

            @if (filteredDialogueItems().length === 0) {
              <div class="card">
                <p class="muted">В выбранной главе нет размеченных диалогов по текущему фильтру.</p>
              </div>
            } @else {
              <div class="script-list">
                @for (item of pagedDialogueItems(); track item.paragraphIndex) {
                  <div class="card para-script-card">
                    <div class="para-script-head">
                      <span class="pos-tag">Абзац #{{ item.paragraphIndex + 1 }}</span>
                      <div class="para-script-actions">
                        <button
                          type="button"
                          class="btn btn-secondary btn-sm"
                          (click)="previewParagraph(item.paragraphIndex, sc)"
                        >
                          ▶ Прослушать по ролям
                        </button>
                        <button
                          type="button"
                          class="btn btn-ghost btn-sm"
                          (click)="jumpToParagraph.emit(item.paragraphIndex)"
                        >
                          В читалку ↗
                        </button>
                      </div>
                    </div>

                    <div class="segments-list">
                      @for (seg of item.segments; track $index) {
                        <div
                          class="seg-row"
                          [style.border-left]="'3px solid ' + characterColor(seg.character_id, sc)"
                        >
                          <div class="seg-top">
                            <select
                              class="seg-char-select"
                              [value]="seg.character_id"
                              (change)="onSegmentCharacterChange(item.paragraphIndex, $index, $event)"
                            >
                              <option [value]="narratorId" [selected]="seg.character_id === narratorId">
                                Рассказчик (Автор)
                              </option>
                              @for (ch of sc.characters; track ch.id) {
                                <option [value]="ch.id" [selected]="seg.character_id === ch.id">
                                  {{ ch.name }}
                                </option>
                              }
                            </select>
                            <select
                              class="seg-emo-select"
                              [class.has-emo]="(seg.emotion || 'neutral') !== 'neutral'"
                              [value]="seg.emotion || 'neutral'"
                              (change)="onSegmentEmotionChange(item.paragraphIndex, $index, $event)"
                              title="Эмоциональная подача реплики"
                            >
                              @for (em of emotionOptions; track em.id) {
                                <option [value]="em.id" [selected]="(seg.emotion || 'neutral') === em.id">
                                  {{ em.label }}
                                </option>
                              }
                            </select>
                            <span class="seg-voice-tag">
                              {{ speakerShortName(resolveSegSpeaker(seg.character_id, sc)) }}
                            </span>
                          </div>
                          <div class="seg-text">{{ seg.text }}</div>
                        </div>
                      }
                    </div>
                  </div>
                }
              </div>

              @if (totalScriptPages() > 1) {
                <div class="pager-bar">
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    [disabled]="scriptPage() <= 1"
                    (click)="scriptPage.set(scriptPage() - 1)"
                  >
                    ← Назад
                  </button>
                  <span class="muted">
                    Страница {{ scriptPage() }} из {{ totalScriptPages() }}
                    ({{ filteredDialogueItems().length }} абз.)
                  </span>
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    [disabled]="scriptPage() >= totalScriptPages()"
                    (click)="scriptPage.set(scriptPage() + 1)"
                  >
                    Вперёд →
                  </button>
                </div>
              }
            }
          }
        }
      }
    </section>
  `,
  styles: [`
    :host { display: block; width: 100%; min-width: 0; max-width: 100%; }
    .drama-wrap { display: flex; flex-direction: column; gap: 12px; width: 100%; min-width: 0; max-width: 100%; padding-bottom: 18px; }
    .empty-card { background: var(--bg-card); border: 1px dashed var(--border); border-radius: 12px; padding: 40px 20px; text-align: center; }
    .hero-card { display: flex; flex-direction: column; gap: 12px; min-width: 0; max-width: 100%; }
    .hero-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; }
    .hero-title-block { flex: 1; min-width: 220px; }
    .hero-desc { margin: 4px 0 0 0; font-size: 13px; }
    .hero-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .toggle-main-btn { font-weight: 600; min-width: 210px; }
    .toggle-main-btn.is-on { background: #2ea043; border-color: #3fb950; color: #fff; }
    .stats-bar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .stat-pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 99px; background: #101521; border: 1px solid var(--border); font-size: 12.5px; }
    .llm-applied-pill { border-color: rgba(180, 142, 173, 0.55); background: rgba(180, 142, 173, 0.12); color: #e2c8ff; }
    .pause-slider { width: 96px; accent-color: var(--accent); }
    .hint-box { background: rgba(79, 124, 255, 0.1); border: 1px solid rgba(79, 124, 255, 0.3); border-radius: 8px; padding: 10px 12px; font-size: 13px; line-height: 1.5; }
    .subtabs { display: flex; gap: 8px; border-top: 1px solid var(--border); padding-top: 10px; flex-wrap: wrap; }
    .subtab-btn { background: #121723; border: 1px solid var(--border); color: var(--text-muted); padding: 7px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 500; }
    .subtab-btn.active { background: rgba(79, 124, 255, 0.2); border-color: var(--accent); color: #fff; }
    .roles-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(320px, 100%), 1fr)); gap: 12px; width: 100%; min-width: 0; }
    .role-card { display: flex; flex-direction: column; gap: 10px; min-width: 0; max-width: 100%; overflow: hidden; }
    .narrator-card { border-left: 4px solid #949eb8; }
    .role-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; min-width: 0; }
    .role-ident { display: flex; align-items: flex-start; gap: 8px; min-width: 0; flex: 1; }
    .role-ident > div { min-width: 0; flex: 1; }
    .role-dot { width: 11px; height: 11px; border-radius: 50%; flex-shrink: 0; margin-top: 5px; }
    .role-name { font-weight: 600; font-size: 14px; display: flex; align-items: center; gap: 6px; flex-wrap: wrap; word-break: break-word; }
    .role-meta { font-size: 12px; margin-top: 2px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .count-badge { font-size: 11px; font-weight: 500; padding: 1px 7px; border-radius: 99px; background: #121723; border: 1px solid var(--border); color: var(--text-muted); }
    .role-quick { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }
    .gender-group { display: inline-flex; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }
    .g-btn { background: #121723; border: 0; color: var(--text-muted); padding: 4px 8px; font-size: 12px; font-weight: 600; cursor: pointer; }
    .g-btn.active { background: var(--accent); color: #fff; }
    .sample-quote { min-width: 0; max-width: 100%; font-size: 12.5px; color: #c9d4ec; background: #10141f; border-radius: 6px; padding: 6px 9px; font-style: italic; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .role-controls { display: grid; grid-template-columns: minmax(0, 1fr) 96px; gap: 8px; min-width: 0; }
    .role-controls .field { min-width: 0; overflow: hidden; }
    .role-controls select { width: 100%; min-width: 0; max-width: 100%; text-overflow: ellipsis; }
    .role-footer { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; min-width: 0; border-top: 1px solid rgba(255, 255, 255, 0.06); padding-top: 8px; }
    .merge-select { flex: 1 1 140px; min-width: 0; max-width: 100%; font-size: 12px; padding: 5px 7px; text-overflow: ellipsis; }
    .script-toolbar { display: flex; gap: 10px; flex-wrap: wrap; min-width: 0; }
    .script-list { display: flex; flex-direction: column; gap: 10px; min-width: 0; }
    .para-script-card { display: flex; flex-direction: column; gap: 8px; min-width: 0; overflow: hidden; }
    .para-script-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
    .para-script-actions { display: flex; gap: 6px; flex-wrap: wrap; }
    .pos-tag { font-family: var(--font-mono); font-size: 12px; color: #9fc0ff; background: rgba(79, 124, 255, 0.14); padding: 2px 8px; border-radius: 99px; }
    .segments-list { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
    .seg-row { background: #101521; border-radius: 6px; padding: 7px 10px; display: flex; flex-direction: column; gap: 5px; min-width: 0; }
    .seg-top { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; min-width: 0; }
    .seg-char-select { width: auto; max-width: 100%; padding: 4px 8px; font-size: 12.5px; }
    .seg-emo-select { width: auto; max-width: 100%; padding: 4px 8px; font-size: 12px; }
    .seg-emo-select.has-emo { border-color: #b48ead; color: #e2c8ff; background: rgba(180, 142, 173, 0.14); }
    .seg-voice-tag { font-size: 11.5px; color: var(--text-muted); font-family: var(--font-mono); }
    .seg-text { font-size: 13.5px; line-height: 1.5; word-break: break-word; }
    .pager-bar { display: flex; align-items: center; justify-content: center; gap: 12px; padding: 6px 0; }
    @media (max-width: 720px) {
      .roles-grid { grid-template-columns: 1fr; }
      .role-controls { grid-template-columns: 1fr; }
      .toggle-main-btn { width: 100%; }
    }
  `],
})
export class AudioDramaPanelComponent {
  readonly narratorId = DRAMA_NARRATOR_ID;
  readonly emotionOptions = DRAMA_EMOTION_OPTIONS;
  private readonly pageSize = 40;

  readonly book = input<ParsedBookData | null>(null);
  readonly script = input<AudioDramaScript | null>(null);
  readonly speakers = input.required<SpeakerOption[]>();
  readonly settings = input.required<ReaderSettings>();
  readonly scanning = input<boolean>(false);
  readonly isAndroid = input<boolean>(false);
  readonly llmConfig = input<LlmDirectorConfig>(DEFAULT_LLM_DIRECTOR_CONFIG);
  readonly llmJob = input<LlmAnnotateJobStatus | null>(null);
  readonly llmTesting = input<boolean>(false);
  readonly llmTestMessage = input<string>('');
  readonly llmTestOk = input<boolean>(false);
  readonly llmModels = input<string[]>([]);

  readonly scanRequested = output<void>();
  readonly toggleEnabledRequested = output<boolean>();
  readonly scriptUpdated = output<AudioDramaScript>();
  readonly deleteRequested = output<void>();
  readonly previewDramaRequested = output<DramaPreviewRequest>();
  readonly jumpToParagraph = output<number>();
  readonly llmConfigSaved = output<LlmDirectorConfig>();
  readonly llmTestRequested = output<LlmDirectorConfig>();
  readonly llmAnnotateRequested = output<LlmRunRequest>();

  readonly subTab = signal<DramaSubTab>('roles');
  readonly selectedChapter = signal<string>('all');
  readonly scriptFilter = signal<string>('');
  readonly scriptPage = signal<number>(1);

  readonly femaleSpeakers = computed(() => this.speakers().filter((s) => s.gender === 'female'));
  readonly maleSpeakers = computed(() => this.speakers().filter((s) => s.gender === 'male'));
  readonly isDramaEnabled = computed(() => Boolean(this.script()?.enabled));

  readonly dialogueParagraphCount = computed(() => {
    const sc = this.script();
    return sc ? Object.keys(sc.assignments).length : 0;
  });

  readonly totalReplicasCount = computed(() => {
    const sc = this.script();
    if (!sc) return 0;
    return sc.characters.reduce((acc, ch) => acc + ch.replica_count, 0);
  });

  readonly emotionalSegmentsCount = computed(() => {
    const sc = this.script();
    if (!sc) return 0;
    let count = 0;
    for (const segs of Object.values(sc.assignments)) {
      for (const s of segs) {
        if (s.emotion && s.emotion !== 'neutral') count++;
      }
    }
    return count;
  });

  /** Отфильтрованный список размеченных диалоговых абзацев для вкладки «Разметка по главам». */
  readonly filteredDialogueItems = computed(() => {
    const b = this.book();
    const sc = this.script();
    if (!b || !sc) return [];

    const chFilter = this.selectedChapter();
    let startIdx = 0;
    let endIdx = b.paragraphs.length - 1;
    if (chFilter !== 'all') {
      const ch = b.chapters.find((c) => c.index === Number(chFilter));
      if (ch) {
        startIdx = ch.start_paragraph;
        endIdx = ch.end_paragraph;
      }
    }

    const q = this.scriptFilter().trim().toLowerCase();
    const charNameMap = new Map<string, string>();
    charNameMap.set(DRAMA_NARRATOR_ID, 'рассказчик автор');
    for (const ch of sc.characters) {
      charNameMap.set(ch.id, ch.name.toLowerCase());
    }

    const indices = Object.keys(sc.assignments)
      .map((k) => Number(k))
      .filter((idx) => idx >= startIdx && idx <= endIdx)
      .sort((a, bIdx) => a - bIdx);

    const out: Array<{ paragraphIndex: number; segments: AudioDramaScript['assignments'][string] }> = [];
    for (const idx of indices) {
      const segs = sc.assignments[String(idx)];
      if (!segs || segs.length === 0) continue;
      if (q) {
        const matches = segs.some(
          (s) =>
            s.text.toLowerCase().includes(q) ||
            (charNameMap.get(s.character_id) || '').includes(q),
        );
        if (!matches) continue;
      }
      out.push({ paragraphIndex: idx, segments: segs });
    }
    return out;
  });

  readonly totalScriptPages = computed(() =>
    Math.max(1, Math.ceil(this.filteredDialogueItems().length / this.pageSize)),
  );

  readonly pagedDialogueItems = computed(() => {
    const p = Math.min(this.scriptPage(), this.totalScriptPages());
    const from = (p - 1) * this.pageSize;
    return this.filteredDialogueItems().slice(from, from + this.pageSize);
  });

  constructor() {
    // При смене открытой книги сбрасываем локальные фильтры главы и страницы.
    effect(() => {
      this.book()?.id;
      this.selectedChapter.set('all');
      this.scriptFilter.set('');
      this.scriptPage.set(1);
    });
  }

  onToggleMain(): void {
    const sc = this.script();
    if (!sc) {
      // Если сценария ещё нет — сразу запускаем сканирование с автоматическим включением.
      this.toggleEnabledRequested.emit(true);
      return;
    }
    this.toggleEnabledRequested.emit(!sc.enabled);
  }

  onSwitchPauseChange(event: Event): void {
    const sc = this.script();
    if (!sc) return;
    const ms = Number((event.target as HTMLInputElement).value);
    this.scriptUpdated.emit({
      ...sc,
      speaker_switch_pause_ms: Math.max(0, Math.min(400, ms)),
      updated_at: new Date().toISOString(),
    });
  }

  onNarratorSpeakerChange(event: Event): void {
    const sc = this.script();
    if (!sc) return;
    this.scriptUpdated.emit({
      ...sc,
      narrator_speaker: (event.target as HTMLSelectElement).value,
      updated_at: new Date().toISOString(),
    });
  }

  onNarratorRateChange(event: Event): void {
    const sc = this.script();
    if (!sc) return;
    this.scriptUpdated.emit({
      ...sc,
      narrator_rate: (event.target as HTMLSelectElement).value,
      updated_at: new Date().toISOString(),
    });
  }

  onCharacterSpeakerChange(charId: string, event: Event): void {
    const sc = this.script();
    if (!sc) return;
    const nextSpeaker = (event.target as HTMLSelectElement).value;
    this.scriptUpdated.emit({
      ...sc,
      characters: sc.characters.map((c) => (c.id === charId ? { ...c, speaker: nextSpeaker } : c)),
      updated_at: new Date().toISOString(),
    });
  }

  onCharacterRateChange(charId: string, event: Event): void {
    const sc = this.script();
    if (!sc) return;
    const nextRate = (event.target as HTMLSelectElement).value;
    this.scriptUpdated.emit({
      ...sc,
      characters: sc.characters.map((c) => (c.id === charId ? { ...c, silero_rate: nextRate } : c)),
      updated_at: new Date().toISOString(),
    });
  }

  onCharacterGenderChange(ch: DramaCharacter, nextGender: DramaGender): void {
    const sc = this.script();
    if (!sc || ch.gender === nextGender) return;
    const used = new Set(sc.characters.filter((c) => c.id !== ch.id).map((c) => c.speaker));
    const nextSpeaker = pickDefaultSpeakerForGender(nextGender, this.speakers(), used, sc.narrator_speaker);
    this.scriptUpdated.emit({
      ...sc,
      characters: sc.characters.map((c) =>
        c.id === ch.id ? { ...c, gender: nextGender, speaker: nextSpeaker } : c,
      ),
      updated_at: new Date().toISOString(),
    });
  }

  onMergeCharacter(sourceCharId: string, event: Event): void {
    const sc = this.script();
    const sel = event.target as HTMLSelectElement;
    const targetCharId = sel.value;
    sel.value = '';
    if (!sc || !targetCharId) return;
    this.scriptUpdated.emit(mergeDramaCharacters(sc, sourceCharId, targetCharId));
  }

  onRemoveCharacter(charId: string): void {
    const sc = this.script();
    if (!sc) return;
    this.scriptUpdated.emit(removeDramaCharacterToNarrator(sc, charId));
  }

  onChapterChange(event: Event): void {
    this.selectedChapter.set((event.target as HTMLSelectElement).value);
    this.scriptPage.set(1);
  }

  onScriptFilterInput(event: Event): void {
    this.scriptFilter.set((event.target as HTMLInputElement).value);
    this.scriptPage.set(1);
  }

  onSegmentCharacterChange(paragraphIndex: number, segIdx: number, event: Event): void {
    const sc = this.script();
    if (!sc) return;
    const nextCharId = (event.target as HTMLSelectElement).value;
    const key = String(paragraphIndex);
    const currentSegs = sc.assignments[key];
    if (!currentSegs) return;

    const updatedSegs = currentSegs.map((s, i) =>
      i === segIdx
        ? {
            ...s,
            character_id: nextCharId,
            kind: nextCharId === DRAMA_NARRATOR_ID ? ('narration' as const) : ('speech' as const),
          }
        : s,
    );

    const nextScript = recalculateCharacterCounts({
      ...sc,
      assignments: { ...sc.assignments, [key]: updatedSegs },
    });
    this.scriptUpdated.emit(nextScript);
  }

  onSegmentEmotionChange(paragraphIndex: number, segIdx: number, event: Event): void {
    const sc = this.script();
    if (!sc) return;
    const nextEmotion = ((event.target as HTMLSelectElement).value || 'neutral') as DramaEmotion;
    const key = String(paragraphIndex);
    const currentSegs = sc.assignments[key];
    if (!currentSegs) return;

    const updatedSegs = currentSegs.map((s, i) =>
      i === segIdx ? { ...s, emotion: nextEmotion } : s,
    );
    this.scriptUpdated.emit({
      ...sc,
      assignments: { ...sc.assignments, [key]: updatedSegs },
      updated_at: new Date().toISOString(),
    });
  }

  previewNarrator(sc: AudioDramaScript): void {
    this.previewDramaRequested.emit({
      label: 'Голос рассказчика',
      segments: [
        {
          text: 'Вечерний ветер тихо шелестел листвой, когда они остановились у старых ворот.',
          speaker: sc.narrator_speaker,
          silero_rate: sc.narrator_rate || 'medium',
        },
      ],
      speakerSwitchPauseMs: sc.speaker_switch_pause_ms,
    });
  }

  previewCharacter(ch: DramaCharacter, sc: AudioDramaScript): void {
    const sample = ch.sample_line?.trim() || `Привет, меня зовут ${ch.name}. Проверим мой голос в спектакле!`;
    this.previewDramaRequested.emit({
      label: `Роль: ${ch.name}`,
      segments: [
        {
          text: sample,
          speaker: ch.speaker,
          silero_rate: ch.silero_rate || 'medium',
        },
      ],
      speakerSwitchPauseMs: sc.speaker_switch_pause_ms,
    });
  }

  previewParagraph(paragraphIndex: number, sc: AudioDramaScript): void {
    const segs = sc.assignments[String(paragraphIndex)];
    if (!segs || segs.length === 0) return;
    const payload: SpeakDramaSegmentPayload[] = [];
    for (const s of segs) {
      const txt = s.text.trim();
      if (!txt) continue;
      const voice = resolveVoiceForCharacter(s.character_id, sc);
      const emo: DramaEmotion = s.emotion || 'neutral';
      const prev = payload[payload.length - 1];
      if (
        prev &&
        prev.speaker === voice.speaker &&
        prev.silero_rate === voice.silero_rate &&
        (prev.emotion || 'neutral') === emo
      ) {
        prev.text = `${prev.text} ${txt}`;
      } else {
        payload.push({ text: txt, speaker: voice.speaker, silero_rate: voice.silero_rate, emotion: emo });
      }
    }
    if (payload.length === 0) return;
    this.previewDramaRequested.emit({
      label: `Абзац #${paragraphIndex + 1} по ролям`,
      segments: payload,
      speakerSwitchPauseMs: sc.speaker_switch_pause_ms,
    });
  }

  characterColor(characterId: string, sc: AudioDramaScript): string {
    if (characterId === DRAMA_NARRATOR_ID) return '#949eb8';
    return sc.characters.find((c) => c.id === characterId)?.color || '#5b8cff';
  }

  resolveSegSpeaker(characterId: string, sc: AudioDramaScript): string {
    return resolveVoiceForCharacter(characterId, sc).speaker;
  }

  speakerShortName(speakerId: string): string {
    const sp = this.speakers().find((s) => s.id === speakerId);
    if (!sp) return speakerId;
    return sp.name.split('—')[0].trim();
  }
}
