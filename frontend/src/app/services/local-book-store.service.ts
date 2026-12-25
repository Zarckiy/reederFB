/**
 * Локальное хранилище библиотеки книг, позиций чтения и настроек на базе IndexedDB.
 * Обеспечивает полностью автономную работу приложения на Android без внешнего сервера.
 */

import { Injectable } from '@angular/core';
import { AudioDramaScript, LibraryBookMeta, ParsedBookData } from '../models/reader.models';

const DB_NAME = 'reederfb_offline_db';
const DB_VERSION = 2;
const STORE_BOOKS = 'books';
const STORE_DRAMA = 'drama_scripts';

@Injectable({ providedIn: 'root' })
export class LocalBookStoreService {
  private dbPromise: Promise<IDBDatabase> | null = null;

  /**
   * Открывает или инициализирует локальную базу IndexedDB.
   */
  private openDb(): Promise<IDBDatabase> {
    if (this.dbPromise) return this.dbPromise;
    this.dbPromise = new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_BOOKS)) {
          db.createObjectStore(STORE_BOOKS, { keyPath: 'id' });
        }
        if (!db.objectStoreNames.contains(STORE_DRAMA)) {
          db.createObjectStore(STORE_DRAMA, { keyPath: 'book_id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
    return this.dbPromise;
  }

  /**
   * Сохраняет разобранную книгу вместе с её прогрессом чтения в IndexedDB.
   */
  async saveBook(book: ParsedBookData): Promise<void> {
    const db = await this.openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_BOOKS, 'readwrite');
      tx.objectStore(STORE_BOOKS).put({ ...book, added_at: new Date().toISOString().slice(0, 16).replace('T', ' ') });
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  /**
   * Возвращает список метаданных всех сохранённых на устройстве книг.
   */
  async listLibrary(): Promise<LibraryBookMeta[]> {
    const db = await this.openDb();
    const all = await new Promise<Array<ParsedBookData & { added_at?: string }>>((resolve, reject) => {
      const tx = db.transaction(STORE_BOOKS, 'readonly');
      const req = tx.objectStore(STORE_BOOKS).getAll();
      req.onsuccess = () => resolve(req.result || []);
      req.onerror = () => reject(req.error);
    });

    return all.map((b) => ({
      id: b.id,
      title: b.title,
      author: b.author,
      annotation: b.annotation,
      cover_data_url: b.cover_data_url,
      chapter_count: b.chapters.length,
      paragraph_count: b.paragraphs.length,
      current_paragraph: b.current_paragraph || 0,
      bookmarks: b.bookmarks || [],
      added_at: b.added_at || '',
    }));
  }

  /**
   * Загружает полный текст и главы книги из IndexedDB по идентификатору.
   */
  async getBook(bookId: string): Promise<ParsedBookData | null> {
    const db = await this.openDb();
    return new Promise<ParsedBookData | null>((resolve, reject) => {
      const tx = db.transaction(STORE_BOOKS, 'readonly');
      const req = tx.objectStore(STORE_BOOKS).get(bookId);
      req.onsuccess = () => resolve((req.result as ParsedBookData) || null);
      req.onerror = () => reject(req.error);
    });
  }

  /**
   * Обновляет позицию чтения, закладки и индивидуальные настройки голоса для книги.
   */
  async updateProgress(
    bookId: string,
    currentParagraph: number,
    bookmarks?: number[],
    voiceSpeaker?: string,
    voiceRate?: string,
  ): Promise<void> {
    const existing = await this.getBook(bookId);
    if (!existing) return;
    existing.current_paragraph = Math.max(0, currentParagraph);
    if (bookmarks !== undefined) {
      existing.bookmarks = Array.from(new Set(bookmarks)).sort((a, b) => a - b);
    }
    if (voiceSpeaker !== undefined) {
      existing.voice_speaker = voiceSpeaker;
    }
    if (voiceRate !== undefined) {
      existing.voice_rate = voiceRate;
    }
    await this.saveBook(existing);
  }

  /**
   * Удаляет книгу и её сценарий аудиоспектакля из локальной базы IndexedDB.
   */
  async deleteBook(bookId: string): Promise<void> {
    const db = await this.openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction([STORE_BOOKS, STORE_DRAMA], 'readwrite');
      tx.objectStore(STORE_BOOKS).delete(bookId);
      tx.objectStore(STORE_DRAMA).delete(bookId);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  /**
   * Загружает сохранённый сценарий раздела «Аудиоспектакль» для книги (или null).
   */
  async getDramaScript(bookId: string): Promise<AudioDramaScript | null> {
    const db = await this.openDb();
    return new Promise<AudioDramaScript | null>((resolve, reject) => {
      const tx = db.transaction(STORE_DRAMA, 'readonly');
      const req = tx.objectStore(STORE_DRAMA).get(bookId);
      req.onsuccess = () => resolve((req.result as AudioDramaScript) || null);
      req.onerror = () => reject(req.error);
    });
  }

  /**
   * Сохраняет сценарий раздела «Аудиоспектакль» в IndexedDB без изменения исходной книги.
   */
  async saveDramaScript(script: AudioDramaScript): Promise<void> {
    const db = await this.openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_DRAMA, 'readwrite');
      tx.objectStore(STORE_DRAMA).put(script);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  /**
   * Удаляет сценарий аудиоспектакля книги из IndexedDB.
   */
  async deleteDramaScript(bookId: string): Promise<void> {
    const db = await this.openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_DRAMA, 'readwrite');
      tx.objectStore(STORE_DRAMA).delete(bookId);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }
}
