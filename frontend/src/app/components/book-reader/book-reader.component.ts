/**
 * Изолированный standalone-компонент читалки книги FB2/TXT.
 * Отображает оглавление глав, текст активной главы с подсветкой читаемого абзаца,
 * закладки, регулировку шрифта и позволяет начать озвучивание с любого абзаца по клику.
 */

import { Component, computed, effect, input, output, signal } from '@angular/core';
import { AudioDramaScript, DRAMA_NARRATOR_ID, DramaEmotion, ParsedBookData } from '../../models/reader.models';

/** Метаданные компактных бейджей не-нейтральных эмоций, назначаемых ИИ-режиссёром в «Читалке». */
const EMOTION_BADGE_META: Record<Exclude<DramaEmotion, 'neutral'>, { label: string; color: string }> = {
  whisper: { label: '🤫 шёпот', color: '#7ec8e3' },
  angry: { label: '😠 гнев', color: '#f07178' },
  sad: { label: '😔 грусть', color: '#9ca8c9' },
  excited: { label: '😄 радость', color: '#f5a623' },
  thought: { label: '💭 мысли', color: '#b48ead' },
};

@Component({
  selector: 'app-book-reader',
  standalone: true,
  template: `
    @if (!book()) {
      <div class="empty-reader">
        <h3>Книга не выбрана</h3>
        <p class="muted">Откройте книгу во вкладке «Библиотека», чтобы начать чтение и озвучивание.</p>
      </div>
    } @else {
      <div class="reader-layout">
        <!-- Панель оглавления и закладок -->
        <aside class="toc-sidebar" [class.collapsed]="!tocOpen()">
          <div class="toc-head">
            <strong>Оглавление ({{ book()!.chapters.length }})</strong>
            <button class="btn btn-ghost btn-sm" (click)="tocOpen.set(false)">✕</button>
          </div>
          <div class="toc-list">
            @for (ch of book()!.chapters; track ch.index) {
              <button
                class="toc-item"
                [class.active]="ch.index === activeChapterIndex()"
                (click)="selectChapter(ch.start_paragraph)"
              >
                <span class="toc-num">{{ ch.index + 1 }}.</span>
                <span class="toc-name">{{ ch.title }}</span>
              </button>
            }
          </div>

          @if (book()!.bookmarks.length > 0) {
            <div class="toc-head" style="margin-top: 8px;">
              <strong>Закладки ({{ book()!.bookmarks.length }})</strong>
            </div>
            <div class="bookmarks-list">
              @for (bm of book()!.bookmarks; track bm) {
                <button class="toc-item" (click)="paragraphSelected.emit(bm)">
                  ★ Абзац #{{ bm + 1 }}
                </button>
              }
            </div>
          }
        </aside>

        <!-- Текстовая область текущей главы -->
        <section class="reader-body">
          <div class="reader-toolbar">
            <button class="btn btn-secondary btn-sm" (click)="tocOpen.set(!tocOpen())">
              ☰ Главы
            </button>
            <div class="chapter-caption">
              <strong>{{ book()!.title }}</strong>
              <span class="muted"> — {{ activeChapterTitle() }}</span>
            </div>
            <div class="font-controls">
              <button class="btn btn-ghost btn-sm" (click)="fontSizeChanged.emit(fontSize() - 2)">A−</button>
              <span class="muted">{{ fontSize() }}px</span>
              <button class="btn btn-ghost btn-sm" (click)="fontSizeChanged.emit(fontSize() + 2)">A+</button>
              <button
                class="btn btn-sm"
                [class.btn-primary]="isCurrentBookmarked()"
                [class.btn-ghost]="!isCurrentBookmarked()"
                (click)="bookmarkToggled.emit(currentParagraph())"
                title="Добавить или убрать закладку на текущем абзаце"
              >
                {{ isCurrentBookmarked() ? '★ В закладках' : '☆ Закладка' }}
              </button>
            </div>
          </div>

          <div class="paragraphs-scroll" [style.font-size.px]="fontSize()">
            @for (p of visibleParagraphs(); track p.index) {
              <p
                [id]="'para-' + p.index"
                class="book-para"
                [class.is-title]="p.is_title || p.block_type === 'title'"
                [class.is-poem]="p.block_type === 'poem'"
                [class.is-stanza-end]="p.block_type === 'poem' && p.stanza_end"
                [class.is-epigraph]="p.block_type === 'epigraph'"
                [class.is-cite]="p.block_type === 'cite'"
                [class.is-active]="p.index === currentParagraph()"
                [class.is-playing]="p.index === currentParagraph() && isPlaying()"
                (click)="paragraphSelected.emit(p.index)"
              >
                @if (book()!.bookmarks.includes(p.index)) {
                  <span class="bm-star" title="Закладка">★ </span>
                }
                @if (paragraphRoleBadges().get(p.index); as badges) {
                  <span class="role-badges-inline" (click)="$event.stopPropagation()">
                    @if (editingRoleParaIndex() === p.index && dramaScript(); as sc) {
                      <select
                        class="inline-role-select"
                        [value]="badges[0].id"
                        (change)="onInlineRoleSelected(p.index, $event)"
                        title="Переназначить роль для этого абзаца"
                      >
                        <option [value]="narratorId" [selected]="badges[0].id === narratorId">
                          Рассказчик (Автор)
                        </option>
                        @for (ch of sc.characters; track ch.id) {
                          <option [value]="ch.id" [selected]="ch.id === badges[0].id">
                            {{ ch.name }}
                          </option>
                        }
                      </select>
                      <button
                        type="button"
                        class="role-close-btn"
                        (click)="editingRoleParaIndex.set(null)"
                        title="Закрыть выбор роли"
                      >
                        ✕
                      </button>
                    } @else {
                      @for (b of badges; track b.id) {
                        <button
                          type="button"
                          class="role-badge"
                          [style.border-color]="b.color"
                          [style.color]="b.color"
                          title="Нажмите, чтобы переназначить роль этого абзаца"
                          (click)="toggleRolePicker(p.index, $event)"
                        >
                          {{ b.name }}
                        </button>
                      }
                    }
                  </span>
                }
                @if (paragraphEmotionBadges().get(p.index); as emos) {
                  <span class="emo-badges-inline">
                    @for (em of emos; track em.key) {
                      <span
                        class="emo-badge"
                        [style.border-color]="em.color"
                        [style.color]="em.color"
                        [title]="'Эмоция озвучки: ' + em.label"
                      >{{ em.label }}</span>
                    }
                  </span>
                }
                {{ p.text }}
              </p>
            }
          </div>
        </section>
      </div>
    }
  `,
  styles: [`
    .empty-reader { background: var(--bg-card); border: 1px dashed var(--border); border-radius: 12px; padding: 48px 20px; text-align: center; }
    .reader-layout { display: grid; grid-template-columns: 270px 1fr; gap: 12px; height: 100%; min-height: 0; }
    .toc-sidebar { background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px; display: flex; flex-direction: column; overflow: hidden; }
    .toc-sidebar.collapsed { display: none; }
    .toc-head { padding: 10px 12px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; font-size: 13px; }
    .toc-list, .bookmarks-list { overflow-y: auto; padding: 6px; display: flex; flex-direction: column; gap: 4px; }
    .toc-list { flex: 1; }
    .toc-item { text-align: left; background: transparent; border: 1px solid transparent; color: var(--text-muted); padding: 7px 9px; border-radius: 6px; cursor: pointer; font-size: 12.5px; display: flex; gap: 6px; }
    .toc-item:hover { background: #232a3b; color: var(--text-main); }
    .toc-item.active { background: rgba(79, 124, 255, 0.2); border-color: var(--accent); color: #fff; font-weight: 600; }
    .toc-num { opacity: 0.65; }
    .reader-body { display: flex; flex-direction: column; min-height: 0; background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
    .reader-toolbar { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 10px 14px; border-bottom: 1px solid var(--border); flex-wrap: wrap; }
    .chapter-caption { flex: 1; min-width: 160px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 13.5px; }
    .font-controls { display: flex; align-items: center; gap: 6px; }
    .paragraphs-scroll { flex: 1; overflow-y: auto; padding: 18px 24px; line-height: 1.72; }
    .book-para { margin: 0 0 12px 0; padding: 8px 12px; border-radius: 8px; cursor: pointer; border-left: 3px solid transparent; transition: background 0.15s, border-color 0.15s; }
    .book-para:hover { background: rgba(255, 255, 255, 0.04); }
    .book-para.is-title { font-size: 1.22em; font-weight: 700; color: #dce6ff; margin-top: 8px; }
    .book-para.is-poem { margin: 0 0 2px 26px; padding: 4px 12px; font-style: italic; color: #d5e2ff; border-left: 2px solid rgba(91, 140, 255, 0.35); }
    .book-para.is-stanza-end { margin-bottom: 14px; }
    .book-para.is-epigraph { margin: 0 0 8px 32px; padding: 6px 14px; font-style: italic; color: #b8c4dc; border-left: 2px solid rgba(180, 142, 173, 0.55); background: rgba(180, 142, 173, 0.06); }
    .book-para.is-cite { margin: 0 0 8px 18px; padding: 6px 12px; font-style: italic; color: #c7d1e6; border-left: 2px solid rgba(245, 166, 35, 0.45); background: rgba(245, 166, 35, 0.05); }
    .book-para.is-active { background: rgba(79, 124, 255, 0.18); border-left-color: var(--accent); color: #fff; }
    .book-para.is-playing { background: rgba(46, 160, 67, 0.2); border-left-color: #3fb950; }
    .bm-star { color: #f2cc60; }
    .role-badges-inline { display: inline-flex; align-items: center; gap: 4px; margin-right: 6px; vertical-align: middle; flex-wrap: wrap; }
    .role-badge { display: inline-block; font-size: 11px; line-height: 1.25; font-weight: 600; padding: 2px 7px; border-radius: 99px; border: 1px solid currentColor; background: rgba(16, 21, 33, 0.85); cursor: pointer; font-family: inherit; }
    .role-badge:hover { background: rgba(79, 124, 255, 0.22); }
    .emo-badges-inline { display: inline-flex; align-items: center; gap: 4px; margin-right: 6px; vertical-align: middle; flex-wrap: wrap; }
    .emo-badge { display: inline-block; font-size: 11px; line-height: 1.2; font-weight: 500; padding: 1px 6px; border-radius: 999px; border: 1px solid currentColor; background: rgba(16, 21, 33, 0.72); opacity: 0.92; vertical-align: 1px; }
    .inline-role-select { width: auto; max-width: 220px; padding: 2px 6px; font-size: 12px; border-radius: 6px; }
    .role-close-btn { background: transparent; border: 1px solid var(--border); color: var(--text-muted); border-radius: 5px; padding: 1px 6px; font-size: 11px; cursor: pointer; }
    @media (max-width: 860px) {
      .reader-layout { grid-template-columns: 1fr; }
      .toc-sidebar { max-height: 240px; }
      .paragraphs-scroll { padding: 14px; }
    }
  `],
})
export class BookReaderComponent {
  /** Текущая открытая книга. */
  readonly book = input<ParsedBookData | null>(null);
  /** Индекс активного (читаемого) абзаца. */
  readonly currentParagraph = input<number>(0);
  /** Флаг активного озвучивания. */
  readonly isPlaying = input<boolean>(false);
  /** Размер шрифта текста книги в пикселях. */
  readonly fontSize = input<number>(18);
  /** Активный сценарий аудиоспектакля (для отображения цветных меток говорящих). */
  readonly dramaScript = input<AudioDramaScript | null>(null);

  /** Событие выбора абзаца пользователем. */
  readonly paragraphSelected = output<number>();
  /** Событие переключения закладки на абзаце. */
  readonly bookmarkToggled = output<number>();
  /** Событие изменения размера шрифта. */
  readonly fontSizeChanged = output<number>();
  /** Событие быстрого переназначения роли абзаца по клику на бейдж в читалке. */
  readonly dramaRoleAssigned = output<{ paragraphIndex: number; characterId: string }>();

  readonly narratorId = DRAMA_NARRATOR_ID;
  /** Индекс абзаца, для которого сейчас открыт компактный селектор смены роли. */
  readonly editingRoleParaIndex = signal<number | null>(null);

  /** Открыта ли боковая панель оглавления. */
  readonly tocOpen = signal(typeof window !== 'undefined' ? window.innerWidth > 860 : true);

  /** Индекс текущей главы по активному абзацу. */
  readonly activeChapterIndex = computed(() => {
    const b = this.book();
    if (!b || b.paragraphs.length === 0) return 0;
    const p = b.paragraphs[Math.min(this.currentParagraph(), b.paragraphs.length - 1)];
    return p ? p.chapter_index : 0;
  });

  /** Заголовок активной главы. */
  readonly activeChapterTitle = computed(() => {
    const b = this.book();
    if (!b) return '';
    return b.chapters[this.activeChapterIndex()]?.title || '';
  });

  /** Абзацы только активной главы — гарантирует мгновенный рендер даже книг на 1000 страниц. */
  readonly visibleParagraphs = computed(() => {
    const b = this.book();
    if (!b) return [];
    const ch = b.chapters[this.activeChapterIndex()];
    if (!ch) return b.paragraphs.slice(0, 200);
    return b.paragraphs.slice(ch.start_paragraph, ch.end_paragraph + 1);
  });

  /** Карта цветных бейджей персонажей для диалоговых абзацев активной главы (при включённом спектакле). */
  readonly paragraphRoleBadges = computed(() => {
    const map = new Map<number, Array<{ id: string; name: string; color: string }>>();
    const sc = this.dramaScript();
    if (!sc || !sc.enabled) return map;

    const charLookup = new Map<string, { id: string; name: string; color: string }>();
    for (const ch of sc.characters) {
      charLookup.set(ch.id, { id: ch.id, name: ch.name, color: ch.color });
    }

    for (const p of this.visibleParagraphs()) {
      const segs = sc.assignments[String(p.index)];
      if (!segs || segs.length === 0) continue;
      const seen = new Set<string>();
      const list: Array<{ id: string; name: string; color: string }> = [];
      for (const s of segs) {
        if (s.character_id === DRAMA_NARRATOR_ID || seen.has(s.character_id)) continue;
        seen.add(s.character_id);
        const info = charLookup.get(s.character_id);
        if (info) list.push(info);
      }
      if (list.length > 0) {
        map.set(p.index, list);
      }
    }
    return map;
  });

  /** Карта бейджей не-нейтральных эмоций для абзацев активной главы (включая мысли рассказчика). */
  readonly paragraphEmotionBadges = computed(() => {
    const map = new Map<number, Array<{ key: string; label: string; color: string }>>();
    const sc = this.dramaScript();
    if (!sc || !sc.enabled) return map;

    for (const p of this.visibleParagraphs()) {
      const segs = sc.assignments[String(p.index)];
      if (!segs || segs.length === 0) continue;
      const seen = new Set<string>();
      const list: Array<{ key: string; label: string; color: string }> = [];
      for (const s of segs) {
        const emo = s.emotion;
        if (!emo || emo === 'neutral' || seen.has(emo)) continue;
        const meta = EMOTION_BADGE_META[emo];
        if (!meta) continue;
        seen.add(emo);
        list.push({ key: emo, label: meta.label, color: meta.color });
      }
      if (list.length > 0) {
        map.set(p.index, list);
      }
    }
    return map;
  });

  /** Проверяет, стоит ли закладка на текущем абзаце. */
  readonly isCurrentBookmarked = computed(() => {
    const b = this.book();
    return Boolean(b && b.bookmarks.includes(this.currentParagraph()));
  });

  constructor() {
    // Плавно прокручиваем экран к текущему озвучиваемому абзацу при его смене.
    effect(() => {
      const idx = this.currentParagraph();
      setTimeout(() => {
        const el = document.getElementById(`para-${idx}`);
        el?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }, 40);
    });
  }

  /** Переход к началу выбранной главы и закрытие оглавления на узких экранах. */
  selectChapter(startParagraph: number): void {
    this.editingRoleParaIndex.set(null);
    this.paragraphSelected.emit(startParagraph);
    if (typeof window !== 'undefined' && window.innerWidth <= 860) {
      this.tocOpen.set(false);
    }
  }

  /** Открывает или закрывает компактный выбор роли прямо на бейдже абзаца. */
  toggleRolePicker(paragraphIndex: number, event: Event): void {
    event.stopPropagation();
    this.editingRoleParaIndex.set(
      this.editingRoleParaIndex() === paragraphIndex ? null : paragraphIndex,
    );
  }

  /** Применяет выбранную роль к абзацу и закрывает inline-селектор. */
  onInlineRoleSelected(paragraphIndex: number, event: Event): void {
    event.stopPropagation();
    const characterId = (event.target as HTMLSelectElement).value;
    this.editingRoleParaIndex.set(null);
    this.dramaRoleAssigned.emit({ paragraphIndex, characterId });
  }
}
