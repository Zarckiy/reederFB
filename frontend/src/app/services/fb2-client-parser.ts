/**
 * Автономный клиентский парсер книг FB2, FB2.ZIP и TXT на чистом TypeScript + fflate (ESM).
 * Используется в Android-сборке Capacitor, чтобы открывать и разбирать книги
 * прямо на телефоне полностью офлайн без какого-либо сервера.
 */

import { unzipSync } from 'fflate';
import { BookChapter, BookParagraph, ParagraphBlockType, ParsedBookData } from '../models/reader.models';

/**
 * Разбивает длинный абзац на фрагменты до 320 символов по границам предложений
 * для быстрого старта озвучивания и точной подсветки читаемого фрагмента.
 */
function splitLongParagraph(text: string, maxChars = 320): string[] {
  const cleaned = text.replace(/\s+/g, ' ').trim();
  if (!cleaned) return [];
  if (cleaned.length <= maxChars) return [cleaned];

  const sentences = cleaned.split(/(?<=[.!?…])\s+/);
  const chunks: string[] = [];
  let current = '';

  for (const s of sentences) {
    const sent = s.trim();
    if (!sent) continue;
    if (!current) {
      current = sent;
    } else if (current.length + 1 + sent.length <= maxChars) {
      current = `${current} ${sent}`;
    } else {
      chunks.push(current);
      current = sent;
    }
  }
  if (current) chunks.push(current);
  return chunks;
}

/**
 * Декодирует байты файла с автоматическим распознаванием UTF-8 и Windows-1251.
 */
function decodeTextBytes(source: ArrayBuffer | Uint8Array): string {
  const bytes = source instanceof Uint8Array ? source : new Uint8Array(source);
  const asciiHead = new TextDecoder('latin1').decode(bytes.slice(0, 256));
  const encMatch = asciiHead.match(/encoding=["']([^"']+)["']/i);
  const preferred = encMatch ? encMatch[1].toLowerCase() : 'utf-8';

  const candidates = [preferred, 'utf-8', 'windows-1251', 'koi8-r'];
  for (const enc of candidates) {
    try {
      return new TextDecoder(enc, { fatal: true }).decode(bytes);
    } catch {
      // Переходим к следующей кодировке, если текущая не подошла.
    }
  }
  return new TextDecoder('utf-8').decode(bytes);
}

/**
 * Вычисляет компактный детерминированный идентификатор книги по заголовку и размеру.
 */
function buildBookId(filename: string, size: number): string {
  let hash = 2166136261;
  const seed = `${filename}:${size}`;
  for (let i = 0; i < seed.length; i++) {
    hash ^= seed.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return `bk_${(hash >>> 0).toString(16).padStart(8, '0')}`;
}

/**
 * Разбирает XML-текст FictionBook 2.0 с помощью встроенного браузерного DOMParser.
 */
function parseFb2XmlString(xmlText: string, filename: string, bookId: string): ParsedBookData {
  // Обновляем encoding в XML-декларации на utf-8, чтобы DOMParser не пытался перекодировать
  // уже декодированную строку по старой кодировке (например, KOI8-R или windows-1251).
  const sanitized = xmlText
    .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f]/g, '')
    .replace(/(<\?xml\b[^>]*?encoding=["'])[^"']+(["'])/i, '$1utf-8$2');
  const doc = new DOMParser().parseFromString(sanitized, 'application/xml');

  const getText = (el: Element | null | undefined): string =>
    (el?.textContent || '').replace(/\s+/g, ' ').trim();

  const titleEl = doc.querySelector('title-info > book-title');
  const title = getText(titleEl) || filename.replace(/\.fb2(\.zip)?$/i, '');

  const authorEls = Array.from(doc.querySelectorAll('title-info > author'));
  const authors = authorEls
    .map((a) =>
      [getText(a.querySelector('first-name')), getText(a.querySelector('middle-name')), getText(a.querySelector('last-name'))]
        .filter(Boolean)
        .join(' '),
    )
    .filter(Boolean);

  const annotation = getText(doc.querySelector('title-info > annotation')).slice(0, 800);

  // Извлекаем встроенную обложку из тега <binary>.
  let coverDataUrl: string | null = null;
  const coverImg = doc.querySelector('coverpage image');
  if (coverImg) {
    const hrefAttr = Array.from(coverImg.attributes).find((a) => a.name.toLowerCase().endsWith('href'));
    const coverId = hrefAttr?.value.replace(/^#/, '');
    if (coverId) {
      const bin = Array.from(doc.querySelectorAll('binary')).find((b) => b.getAttribute('id') === coverId);
      if (bin && bin.textContent) {
        const ctype = bin.getAttribute('content-type') || 'image/jpeg';
        coverDataUrl = `data:${ctype};base64,${bin.textContent.replace(/\s+/g, '')}`;
      }
    }
  }

  const bodies = Array.from(doc.querySelectorAll('FictionBook > body'));
  const mainBody = bodies.find((b) => (b.getAttribute('name') || '').toLowerCase() !== 'notes') || bodies[0];

  const chapters: BookChapter[] = [];
  const paragraphs: BookParagraph[] = [];
  const groupCounters: Record<string, number> = { poem: 0, epigraph: 0, cite: 0 };

  const nextGroupId = (kind: string): string => {
    groupCounters[kind] = (groupCounters[kind] || 0) + 1;
    return `${kind}_${groupCounters[kind]}`;
  };

  const appendBlockText = (
    txt: string,
    chIdx: number,
    blockType: ParagraphBlockType,
    groupId: string | null = null,
    isTitle = false,
    markLastStanzaEnd = false,
  ): void => {
    const pieces = splitLongParagraph(txt);
    pieces.forEach((piece, pIdx) => {
      paragraphs.push({
        index: paragraphs.length,
        chapter_index: chIdx,
        text: piece,
        is_title: isTitle,
        block_type: blockType,
        group_id: groupId,
        stanza_end: markLastStanzaEnd && pIdx === pieces.length - 1,
      });
    });
  };

  const collectStructuredBlock = (
    blk: Element,
    chIdx: number,
    kind: ParagraphBlockType,
    groupId: string,
  ): void => {
    for (const child of Array.from(blk.children)) {
      const ctag = child.localName.toLowerCase();
      if (ctag === 'stanza') {
        const verses = Array.from(child.children).filter((v) =>
          ['v', 'p'].includes(v.localName.toLowerCase()),
        );
        verses.forEach((vEl, vIdx) => {
          const txt = getText(vEl);
          if (txt) {
            appendBlockText(txt, chIdx, kind, groupId, false, vIdx === verses.length - 1);
          }
        });
      } else if (ctag === 'poem') {
        collectStructuredBlock(child, chIdx, kind, groupId);
      } else if (ctag === 'title' || ctag === 'subtitle') {
        const txt = getText(child);
        if (txt) {
          appendBlockText(txt, chIdx, 'title', groupId, true, false);
        }
      } else if (ctag === 'text-author') {
        const txt = getText(child);
        if (txt) {
          appendBlockText(txt, chIdx, 'cite', groupId, false, true);
        }
      } else if (ctag === 'p' || ctag === 'v') {
        const txt = getText(child);
        if (txt) {
          appendBlockText(txt, chIdx, kind, groupId, false, false);
        }
      } else if (ctag === 'epigraph' || ctag === 'cite') {
        collectStructuredBlock(child, chIdx, ctag as ParagraphBlockType, groupId);
      }
    }
  };

  const collectSection = (sec: Element): void => {
    const children = Array.from(sec.children);
    const subSections = children.filter((c) => c.localName.toLowerCase() === 'section');
    const directBlocks = children.filter((c) =>
      ['p', 'subtitle', 'cite', 'poem', 'epigraph'].includes(c.localName.toLowerCase()),
    );
    const titleNode = children.find((c) => c.localName.toLowerCase() === 'title');
    const secTitle = getText(titleNode);

    if (directBlocks.length > 0 || subSections.length === 0) {
      const chIdx = chapters.length;
      const chTitle = secTitle || `Глава ${chIdx + 1}`;
      const startP = paragraphs.length;

      if (secTitle) {
        paragraphs.push({
          index: paragraphs.length,
          chapter_index: chIdx,
          text: secTitle,
          is_title: true,
          block_type: 'title',
          group_id: null,
          stanza_end: false,
        });
      }

      for (const blk of directBlocks) {
        const tag = blk.localName.toLowerCase();
        if (tag === 'poem' || tag === 'cite' || tag === 'epigraph') {
          const gid = nextGroupId(tag);
          const before = paragraphs.length;
          collectStructuredBlock(blk, chIdx, tag as ParagraphBlockType, gid);
          if (paragraphs.length === before) {
            const lines = Array.from(blk.querySelectorAll('p, v'));
            for (const ln of lines) {
              const txt = getText(ln);
              if (txt) {
                appendBlockText(txt, chIdx, tag as ParagraphBlockType, gid, false, false);
              }
            }
          }
        } else {
          const isSub = tag === 'subtitle';
          appendBlockText(getText(blk), chIdx, isSub ? 'title' : 'prose', null, isSub, false);
        }
      }

      const endP = paragraphs.length - 1;
      if (endP >= startP) {
        chapters.push({
          index: chIdx,
          title: chTitle,
          start_paragraph: startP,
          end_paragraph: endP,
          paragraph_count: endP - startP + 1,
        });
      }
    }

    for (const sub of subSections) {
      collectSection(sub);
    }
  };

  if (mainBody) {
    const topSections = Array.from(mainBody.children).filter((c) => c.localName.toLowerCase() === 'section');
    if (topSections.length > 0) {
      topSections.forEach(collectSection);
    } else {
      collectSection(mainBody);
    }
  }

  if (paragraphs.length === 0) {
    throw new Error('В файле FB2 не обнаружен читаемый текст.');
  }

  return {
    id: bookId,
    filename,
    title,
    author: authors.length > 0 ? authors.join(', ') : 'Неизвестный автор',
    annotation,
    cover_data_url: coverDataUrl,
    chapters,
    paragraphs,
    current_paragraph: 0,
    bookmarks: [],
  };
}

/**
 * Разбирает файл книги (.fb2, .fb2.zip, .txt) прямо на клиенте (Android / браузер).
 */
export async function parseBookFileLocally(file: File): Promise<ParsedBookData> {
  const buffer = await file.arrayBuffer();
  const bookId = buildBookId(file.name, buffer.byteLength);
  const lower = file.name.toLowerCase();

  if (lower.endsWith('.zip')) {
    // Распаковываем ZIP-архив нативной ESM-библиотекой fflate (без CommonJS-предупреждений Angular).
    const unzipped = unzipSync(new Uint8Array(buffer));
    const fb2Name = Object.keys(unzipped).find((name) => name.toLowerCase().endsWith('.fb2'));
    if (!fb2Name) {
      throw new Error('Внутри ZIP-архива не найден файл .fb2.');
    }
    return parseFb2XmlString(decodeTextBytes(unzipped[fb2Name]), fb2Name, bookId);
  }

  if (lower.endsWith('.fb2')) {
    return parseFb2XmlString(decodeTextBytes(buffer), file.name, bookId);
  }

  if (lower.endsWith('.txt')) {
    const text = decodeTextBytes(buffer);
    const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const paragraphs: BookParagraph[] = [];
    for (const line of lines) {
      for (const piece of splitLongParagraph(line)) {
        paragraphs.push({ index: paragraphs.length, chapter_index: 0, text: piece, is_title: false });
      }
    }
    if (paragraphs.length === 0) {
      throw new Error('Текстовый файл пуст.');
    }
    return {
      id: bookId,
      filename: file.name,
      title: file.name.replace(/\.txt$/i, ''),
      author: 'Текстовый файл',
      annotation: '',
      cover_data_url: null,
      chapters: [
        {
          index: 0,
          title: 'Текст книги',
          start_paragraph: 0,
          end_paragraph: paragraphs.length - 1,
          paragraph_count: paragraphs.length,
        },
      ],
      paragraphs,
      current_paragraph: 0,
      bookmarks: [],
    };
  }

  throw new Error('Поддерживаются форматы .fb2, .fb2.zip и .txt.');
}
