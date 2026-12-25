/**
 * Автономный офлайн-сканер имён и фамилий персонажей из открытой книги для reederFB.
 *
 * Работает полностью локально в браузере Windows и в Android WebView без сети:
 * - находит слова с заглавной буквы в середине фраз, а также после инициалов, званий и личных имён;
 * - группирует падежные формы одного персонажа в общую лемму ДО фильтрации по частоте;
 * - оценивает омонимичность (если слово встречается со строчной — предлагает режим 'cap');
 * - умеет разворачивать запись в падежные формы и сериализовать/импортировать формат TSV,
 *   на 100% совместимый с backend/surnames.py и Android RussianStressHelper.java.
 */

import type {
  PersonalSurnameEntry,
  ScannedBookName,
  SurnameCaseMode,
  SurnameDeclension,
} from '../models/reader.models';

export const RUSSIAN_VOWELS = new Set(['а', 'о', 'у', 'ы', 'э', 'и', 'е', 'я', 'ё', 'ю']);

const VALID_DECLENSIONS = new Set<SurnameDeclension>(['ov', 'in', 'skiy', 'oy', 'masc', 'fem', 'none']);

const WORD_SPAN_RE = /[А-Яа-яЁё]+/g;
const SENTENCE_END_RE = /[.!?…\n\r]/;
const CLAUSE_BREAK_RE = /[.,!?;:()[\]«»"—–\n\r]/;

/** Звания, обращения и титулы, указывающие на фамилию справа. */
const TITLE_MARKERS = new Set<string>([
  'господин', 'господина', 'господину', 'господином', 'господине',
  'госпожа', 'госпожи', 'госпоже', 'госпожу', 'госпожой',
  'товарищ', 'товарища', 'товарищу', 'товарищем', 'гражданин', 'гражданина', 'гражданка', 'гражданки',
  'мистер', 'мистера', 'мистеру', 'мистером', 'миссис', 'мисс', 'сэр', 'сэра', 'сэру', 'сэром',
  'леди', 'лорд', 'лорда', 'лорду', 'лордом', 'герцог', 'герцога', 'барон', 'барона', 'баронесса',
  'князь', 'князя', 'князю', 'князем', 'княгиня', 'княгини', 'граф', 'графа', 'графу', 'графом', 'графиня',
  'доктор', 'доктора', 'доктору', 'доктором', 'профессор', 'профессора', 'профессору', 'профессором',
  'академик', 'академика', 'инспектор', 'инспектора', 'комиссар', 'комиссара', 'детектив', 'детектива',
  'капитан', 'капитана', 'капитану', 'капитаном', 'майор', 'майора', 'майору', 'майором',
  'подполковник', 'подполковника', 'полковник', 'полковника', 'полковнику', 'генерал', 'генерала', 'генералу',
  'лейтенант', 'лейтенанта', 'сержант', 'сержанта', 'старшина', 'адмирал', 'адмирала', 'маршал', 'маршала',
  'отец', 'отца', 'отцу', 'отцом', 'брат', 'брата', 'дядя', 'дяди', 'дяде', 'дядю', 'тётя', 'тетя', 'тёти', 'тети',
  'дед', 'пан', 'пана', 'пани', 'дон', 'дона', 'донья', 'сеньор', 'сеньора', 'месье', 'мадам', 'мадемуазель', 'фрау', 'герр',
]);

/** Основы распространённых личных имён, которые часто стоят рядом с фамилией. */
const FIRST_NAME_STEMS: readonly string[] = [
  'иван', 'серге', 'александр', 'дмитри', 'андре', 'алексе', 'михаил', 'никола', 'петр', 'пётр',
  'павл', 'павел', 'владимир', 'виктор', 'евгени', 'роман', 'игор', 'олег', 'максим', 'борис',
  'васили', 'григори', 'федор', 'фёдор', 'константин', 'антон', 'денис', 'артем', 'артём',
  'кирилл', 'юри', 'валери', 'витали', 'георги', 'иль', 'леонид', 'степан', 'тимофе', 'яков',
  'вадим', 'станислав', 'вячеслав', 'ярослав', 'руслан', 'тимур', 'эдуард', 'аркади',
  'семён', 'семен', 'матве', 'никит', 'даниил', 'данил', 'егор', 'глеб', 'филипп',
  'анн', 'елен', 'мари', 'ольг', 'наталь', 'натали', 'татьян', 'ирин', 'светлан', 'екатерин',
  'вер', 'надежд', 'любов', 'софь', 'софи', 'дарь', 'алис', 'полин', 'юли', 'галин', 'ларис',
  'марин', 'людмил', 'валентин', 'тамар', 'нин', 'алл', 'инн', 'ксен', 'оксан', 'диан',
  'анастаси', 'варвар', 'лиди', 'раис', 'кристин', 'марф',
  'гарри', 'шерлок', 'эраст', 'джон', 'джейн', 'артур', 'генри', 'чарльз', 'уильям', 'роберт',
  'джеймс', 'томас', 'ричард', 'эдвард', 'фред', 'джордж', 'дэвид', 'майкл', 'питер', 'пол',
];

/** Служебные слова, география, месяцы и дни недели, которые не стоит считать фамилиями. */
const STOP_WORDS = new Set<string>([
  'глава', 'часть', 'том', 'книга', 'пролог', 'эпилог', 'примечание', 'автор',
  'россия', 'москва', 'петербург', 'ленинград', 'европа', 'америка', 'англия', 'франция',
  'германия', 'италия', 'испания', 'китай', 'япония', 'лондон', 'париж', 'берлин', 'рим',
  'январь', 'февраль', 'март', 'апрель', 'май', 'июнь', 'июль', 'август', 'сентябрь',
  'октябрь', 'ноябрь', 'декабрь', 'понедельник', 'вторник', 'среда', 'четверг', 'пятница',
  'суббота', 'воскресенье', 'бог', 'бога', 'богу', 'богом', 'господь', 'господа', 'господи',
  'земля', 'земли', 'земле', 'землю', 'солнце', 'луна', 'север', 'юг', 'восток', 'запад',
  'нет', 'да', 'вот', 'там', 'тут', 'здесь', 'теперь', 'потом', 'тогда', 'когда', 'если',
  'что', 'кто', 'как', 'где', 'куда', 'откуда', 'почему', 'зачем', 'чтобы', 'хотя', 'ведь',
  'однако', 'впрочем', 'конечно', 'может', 'быть', 'надо', 'нужно', 'можно', 'нельзя',
  'он', 'она', 'оно', 'они', 'мы', 'вы', 'ты', 'его', 'её', 'ее', 'их', 'наш', 'ваш', 'свой',
  'этот', 'эта', 'это', 'эти', 'тот', 'та', 'то', 'те', 'весь', 'вся', 'всё', 'все', 'сам',
  'господин', 'госпожа', 'мистер', 'миссис', 'мисс', 'доктор', 'профессор', 'капитан',
  'майор', 'полковник', 'генерал', 'лейтенант', 'сержант', 'инспектор', 'комиссар',
  'товарищ', 'гражданин', 'князь', 'княгиня', 'граф', 'графиня', 'барон', 'лорд', 'леди',
  'сэр', 'отец', 'мать', 'брат', 'сестра', 'дядя', 'тётя', 'тетя', 'дед',
]);

const OV_SUFS = ['овым', 'овых', 'овой', 'овы', 'ова', 'ову', 'ове'];
const EV_SUFS = ['евым', 'евых', 'евой', 'евы', 'ева', 'еву', 'еве'];
const YOV_SUFS = ['ёвым', 'ёвых', 'ёвой', 'ёвы', 'ёва', 'ёву', 'ёве'];
const IN_SUFS = ['иным', 'иных', 'иной', 'ины', 'ина', 'ину', 'ине'];
const YN_SUFS = ['ыным', 'ыных', 'ыной', 'ыны', 'ына', 'ыну', 'ыне'];
const SKIY_SUFS = ['ского', 'скому', 'ским', 'ском', 'ская', 'ской', 'скую', 'ские', 'ских', 'скими'];
const TSKIY_SUFS = ['цкого', 'цкому', 'цким', 'цком', 'цкая', 'цкой', 'цкую', 'цкие', 'цких', 'цкими'];

export const DECLENSION_LABELS: Record<SurnameDeclension, string> = {
  ov: 'На -ов / -ев / -ёв',
  in: 'На -ин / -ын',
  skiy: 'На -ский / -цкий',
  oy: 'На -ой (Толстой)',
  masc: 'Мужское (согласная)',
  fem: 'Женское (-а / -я)',
  none: 'Не склоняется',
};

/** Проверяет, начинается ли слово с заглавной русской буквы и не является ли короткой аббревиатурой. */
function isCapitalizedName(token: string): boolean {
  if (!token) return false;
  const first = token[0];
  if (!((first >= 'А' && first <= 'Я') || first === 'Ё')) return false;
  let letters = 0;
  let allUpper = true;
  for (let i = 0; i < token.length; i++) {
    const ch = token[i];
    if (/[А-Яа-яЁё]/.test(ch)) {
      letters++;
      if (ch !== ch.toUpperCase()) allUpper = false;
    }
  }
  return !(letters <= 4 && allUpper);
}

/** Определяет, является ли слово маркером имени/звания/инициала. */
function isNameOrTitleMarker(cleanWord: string): boolean {
  if (!cleanWord) return false;
  if (cleanWord.length === 1) return true;
  if (TITLE_MARKERS.has(cleanWord)) return true;
  if (cleanWord.length >= 3) {
    for (const stem of FIRST_NAME_STEMS) {
      if (cleanWord.startsWith(stem)) return true;
    }
  }
  return false;
}

/** Эвристически определяет тип склонения фамилии или имени по окончанию. */
export function guessSurnameDeclension(lemma: string): SurnameDeclension {
  const w = lemma.trim().toLowerCase();
  if (!w) return 'none';
  if (/(енко|ко|о|и|е|у|ю|ы)$/.test(w)) return 'none';
  if (/(ов|ев|ёв)$/.test(w) && w.length >= 4) return 'ov';
  if (/(ова|ева|ёва)$/.test(w) && w.length >= 5) return 'fem';
  if (/(ин|ын)$/.test(w) && w.length >= 4) return 'in';
  if (/(ский|цкий)$/.test(w) && w.length >= 6) return 'skiy';
  if (w.endsWith('ой') && w.length >= 5) return 'oy';
  if (w.endsWith('ая') && w.length >= 5) return 'fem';
  if (/(а|я)$/.test(w) && w.length >= 3) return 'fem';
  const last = w[w.length - 1];
  if (!RUSSIAN_VOWELS.has(last) && last !== 'ь' && last !== 'ъ' && last !== 'й') {
    return 'masc';
  }
  return 'none';
}

/** Преобразует формат Silero («в+олков») в наглядный вид с диакритикой («во́лков»). */
export function sileroToAccented(silero: string): string {
  if (!silero) return '';
  let out = '';
  for (let i = 0; i < silero.length; i++) {
    if (silero[i] === '+' && i + 1 < silero.length) {
      out += silero[i + 1] + '\u0301';
      i++;
    } else {
      out += silero[i];
    }
  }
  return out;
}

/** Формирует строку Silero («в+олков», «фр+эд») по лемме, ударению, «ё» и индексам «е» -> «э». */
export function formatSileroWord(
  lemma: string,
  stressPos: number,
  yoPos: number,
  ehPositions: readonly number[] = [],
): string {
  const chars = Array.from(lemma.trim().toLowerCase());
  for (const pos of ehPositions) {
    if (pos >= 0 && pos < chars.length && chars[pos] === 'е') {
      chars[pos] = 'э';
    }
  }
  if (yoPos >= 0 && yoPos < chars.length && chars[yoPos] === 'е') {
    chars[yoPos] = 'ё';
  }
  const w = chars.join('');
  if (stressPos >= 0 && stressPos < w.length) {
    return w.slice(0, stressPos) + '+' + w.slice(stressPos);
  }
  return w;
}

/** Извлекает индексы stress_pos, yo_pos и eh_positions из строки Silero («фр+эд») относительно леммы. */
export function extractStressAndYo(
  sileroWord: string,
  baseLemma = '',
): { stressPos: number; yoPos: number; ehPositions: number[] } {
  const cleanChars: string[] = [];
  let stressPos = -1;
  let yoPos = -1;
  const w = sileroWord.trim().toLowerCase();
  for (let i = 0; i < w.length; i++) {
    const ch = w[i];
    if (ch === '+' && i + 1 < w.length) {
      stressPos = cleanChars.length;
    } else if (/[а-яё]/.test(ch)) {
      if (ch === 'ё' && yoPos < 0) yoPos = cleanChars.length;
      cleanChars.push(ch);
    }
  }
  const ehPositions: number[] = [];
  const base = baseLemma.trim().toLowerCase();
  if (base.length === cleanChars.length) {
    for (let i = 0; i < base.length; i++) {
      if (base[i] === 'е' && cleanChars[i] === 'э') {
        ehPositions.push(i);
      }
    }
  }
  return { stressPos, yoPos, ehPositions };
}

/** Разворачивает запись фамилии во все падежные формы (идентично backend/surnames.py и Android Java). */
export function expandSurnameForms(entry: PersonalSurnameEntry): Array<{ plain: string; silero: string; accented: string }> {
  const lemma = entry.lemma.trim().toLowerCase();
  if (!lemma) return [];
  const eh = Array.isArray(entry.eh_positions) ? entry.eh_positions : [];

  const result = new Map<string, string>();
  const addForm = (plain: string, sIdx: number, yIdx: number, ehPos: readonly number[], overwrite = false): void => {
    if (!plain) return;
    const silero = formatSileroWord(plain, sIdx, yIdx, ehPos);
    if (overwrite || !result.has(plain)) {
      result.set(plain, silero);
    }
  };

  addForm(lemma, entry.stress_pos, entry.yo_pos, eh, true);

  if (entry.declension === 'ov' || entry.declension === 'in') {
    for (const suf of ['а', 'у', 'ым', 'е', 'ой', 'ы', 'ых', 'ыми']) {
      addForm(lemma + suf, entry.stress_pos, entry.yo_pos, eh);
    }
  } else if (entry.declension === 'skiy' && lemma.length >= 4 && (lemma.endsWith('ий') || lemma.endsWith('ый'))) {
    const stem = lemma.slice(0, -2);
    const effS = entry.stress_pos < stem.length ? entry.stress_pos : stem.length;
    const effY = entry.yo_pos < stem.length ? entry.yo_pos : -1;
    const effEh = eh.filter((p) => p < stem.length);
    for (const suf of ['ий', 'ого', 'ому', 'им', 'ом', 'ая', 'ой', 'ую', 'ие', 'их', 'ими']) {
      addForm(stem + suf, effS, effY, effEh);
    }
  } else if (entry.declension === 'oy' && lemma.length >= 4 && lemma.endsWith('ой')) {
    const stem = lemma.slice(0, -2);
    const stressOnEnd = entry.stress_pos >= stem.length;
    const effY = entry.yo_pos < stem.length ? entry.yo_pos : -1;
    const effEh = eh.filter((p) => p < stem.length);
    for (const suf of ['ой', 'ого', 'ому', 'ым', 'ом', 'ая', 'ую', 'ые', 'ых', 'ыми']) {
      const effS = stressOnEnd ? stem.length : entry.stress_pos;
      addForm(stem + suf, effS, effY, effEh);
    }
  } else if (entry.declension === 'masc') {
    for (const suf of ['а', 'у', 'ом', 'ем', 'е', 'ы', 'ов', 'ам', 'ами', 'ах']) {
      addForm(lemma + suf, entry.stress_pos, entry.yo_pos, eh);
    }
  } else if (entry.declension === 'fem' && lemma.length >= 3 && (lemma.endsWith('а') || lemma.endsWith('я'))) {
    const stem = lemma.slice(0, -1);
    const isYa = lemma.endsWith('я');
    const stressOnEnd = entry.stress_pos >= stem.length;
    const effY = entry.yo_pos < stem.length ? entry.yo_pos : -1;
    const effEh = eh.filter((p) => p < stem.length);
    const sufs = isYa ? ['я', 'и', 'е', 'ю', 'ей', 'ёй'] : ['а', 'ы', 'и', 'е', 'у', 'ой', 'ей'];
    for (const suf of sufs) {
      const effS = stressOnEnd ? stem.length : entry.stress_pos;
      addForm(stem + suf, effS, effY, effEh);
    }
  }

  return Array.from(result.entries()).map(([plain, silero]) => ({
    plain,
    silero,
    accented: sileroToAccented(silero),
  }));
}

/** Сериализует персональный список фамилий в формат user_surnames.tsv (совместим с Windows и Android). */
export function serializeSurnamesTsv(entries: PersonalSurnameEntry[]): string {
  return (
    entries
      .map((e) => {
        const base = `${e.lemma}\t${e.stress_pos}\t${e.yo_pos}\t${e.declension}\t${e.case_mode}`;
        const eh = Array.isArray(e.eh_positions) ? e.eh_positions.filter((p) => p >= 0) : [];
        return eh.length > 0 ? `${base}\t${eh.join(',')}` : base;
      })
      .join('\n') + (entries.length ? '\n' : '')
  );
}

/** Разбирает TSV-файл фамилий при импорте (поддерживает 5 и 6 колонок), валидируя все поля. */
export function parseSurnamesTsv(rawText: string): PersonalSurnameEntry[] {
  const dedup = new Map<string, PersonalSurnameEntry>();
  const lines = rawText.split(/\r?\n/);
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const parts = line.split('\t');
    if (parts.length < 2) continue;
    const lemma = parts[0].trim().toLowerCase();
    if (!lemma || !/^[а-яё]+$/.test(lemma)) continue;

    const parsedStress = Number.parseInt(parts[1].trim(), 10);
    const stress_pos =
      Number.isFinite(parsedStress) && parsedStress >= -1 && parsedStress < lemma.length ? parsedStress : -1;

    const parsedYo = parts.length >= 3 ? Number.parseInt(parts[2].trim(), 10) : -1;
    const yo_pos =
      Number.isFinite(parsedYo) && parsedYo >= -1 && parsedYo < lemma.length && (parsedYo === -1 || lemma[parsedYo] === 'е' || lemma[parsedYo] === 'ё')
        ? parsedYo
        : -1;

    const rawDecl = (parts.length >= 4 ? parts[3].trim().toLowerCase() : 'ov') as SurnameDeclension;
    const declension: SurnameDeclension = VALID_DECLENSIONS.has(rawDecl) ? rawDecl : guessSurnameDeclension(lemma);

    const rawMode = parts.length >= 5 ? parts[4].trim().toLowerCase() : 'any';
    const case_mode: SurnameCaseMode = rawMode === 'cap' ? 'cap' : 'any';

    const ehSet = new Set<number>();
    if (parts.length >= 6 && parts[5].trim() && parts[5].trim() !== '-1') {
      for (const chunk of parts[5].split(',')) {
        const p = Number.parseInt(chunk.trim(), 10);
        if (Number.isFinite(p) && p >= 0 && p < lemma.length && p !== yo_pos && (lemma[p] === 'е' || lemma[p] === 'э')) {
          ehSet.add(p);
        }
      }
    }
    const eh_positions = Array.from(ehSet).sort((a, b) => a - b);

    dedup.set(lemma, { lemma, stress_pos, yo_pos, declension, case_mode, eh_positions });
  }
  return Array.from(dedup.values());
}

/** Сводит падежную форму к базовой лемме для объединения всех падежей одного персонажа. */
function normalizeCandidateLemma(
  word: string,
  knownWords: Set<string>,
  personalFormToLemma: Map<string, string>,
): string {
  const knownPersonal = personalFormToLemma.get(word);
  if (knownPersonal) return knownPersonal;

  if (word.length >= 6) {
    for (const suf of SKIY_SUFS) {
      if (word.endsWith(suf)) return word.slice(0, -suf.length) + 'ский';
    }
    for (const suf of TSKIY_SUFS) {
      if (word.endsWith(suf)) return word.slice(0, -suf.length) + 'цкий';
    }
  }

  if (word.length >= 5) {
    for (const suf of OV_SUFS) {
      if (word.endsWith(suf)) {
        const cand = word.slice(0, -suf.length) + 'ов';
        if (cand.length >= 4) return cand;
      }
    }
    for (const suf of EV_SUFS) {
      if (word.endsWith(suf)) {
        const cand = word.slice(0, -suf.length) + 'ев';
        if (cand.length >= 4) return cand;
      }
    }
    for (const suf of YOV_SUFS) {
      if (word.endsWith(suf)) {
        const cand = word.slice(0, -suf.length) + 'ёв';
        if (cand.length >= 4) return cand;
      }
    }
    for (const suf of IN_SUFS) {
      if (word.endsWith(suf)) {
        const cand = word.slice(0, -suf.length) + 'ин';
        if (cand.length >= 4 && (knownWords.has(cand) || word.length >= 6)) return cand;
      }
    }
    for (const suf of YN_SUFS) {
      if (word.endsWith(suf)) {
        const cand = word.slice(0, -suf.length) + 'ын';
        if (cand.length >= 4 && (knownWords.has(cand) || word.length >= 6)) return cand;
      }
    }
  }

  for (const suf of ['ами', 'ом', 'ем', 'ов', 'ам', 'ах', 'а', 'у', 'е', 'ы']) {
    if (word.length - suf.length >= 4 && word.endsWith(suf)) {
      const cand = word.slice(0, -suf.length);
      if (knownWords.has(cand)) return cand;
    }
  }

  for (const suf of ['ой', 'ей', 'ы', 'и', 'е', 'у', 'ю']) {
    if (word.length - suf.length >= 3 && word.endsWith(suf)) {
      const stem = word.slice(0, -suf.length);
      if (knownWords.has(stem + 'а')) return stem + 'а';
      if (knownWords.has(stem + 'я')) return stem + 'я';
    }
  }

  return word;
}

/**
 * Полностью автономно сканирует абзацы текущей книги на имена и фамилии персонажей.
 */
export function scanBookParagraphsLocally(
  paragraphs: string[],
  personalEntries: PersonalSurnameEntry[],
  options: { minCount?: number; maxResults?: number } = {},
): ScannedBookName[] {
  const minCount = Math.max(1, options.minCount ?? 2);
  const maxResults = Math.max(10, options.maxResults ?? 140);

  // Карта словоформа -> лемма из уже сохранённого персонального словаря пользователя.
  const personalFormToLemma = new Map<string, string>();
  const personalByLemma = new Map<string, PersonalSurnameEntry>();
  for (const entry of personalEntries) {
    personalByLemma.set(entry.lemma, entry);
    for (const f of expandSurnameForms(entry)) {
      personalFormToLemma.set(f.plain, entry.lemma);
    }
  }

  const totalCounts = new Map<string, number>();
  const capMidCounts = new Map<string, number>();
  const capStartCounts = new Map<string, number>();
  const sampleContexts = new Map<string, string>();

  for (const rawPara of paragraphs) {
    if (!rawPara) continue;
    const matches: Array<{ text: string; start: number; end: number; low: string }> = [];
    WORD_SPAN_RE.lastIndex = 0;
    let m: RegExpExecArray | null;
    while ((m = WORD_SPAN_RE.exec(rawPara)) !== null) {
      matches.push({
        text: m[0],
        start: m.index,
        end: m.index + m[0].length,
        low: m[0].toLowerCase(),
      });
    }
    if (matches.length === 0) continue;

    for (let idx = 0; idx < matches.length; idx++) {
      const cur = matches[idx];
      if (cur.low.length < 3) continue;
      totalCounts.set(cur.low, (totalCounts.get(cur.low) ?? 0) + 1);

      if (!isCapitalizedName(cur.text)) continue;

      const gapBefore = idx > 0 ? rawPara.slice(matches[idx - 1].end, cur.start) : rawPara.slice(0, cur.start);
      let isSentStart = idx === 0 || SENTENCE_END_RE.test(gapBefore);
      const prevIsInitial = idx > 0 && matches[idx - 1].low.length === 1 && isCapitalizedName(matches[idx - 1].text);
      if (prevIsInitial) isSentStart = false;

      let hasPrevMarker = false;
      if (idx > 0 && (prevIsInitial || !CLAUSE_BREAK_RE.test(gapBefore))) {
        hasPrevMarker = prevIsInitial || isNameOrTitleMarker(matches[idx - 1].low);
      }

      let hasNextMarker = false;
      if (idx + 1 < matches.length) {
        const gapAfter = rawPara.slice(cur.end, matches[idx + 1].start);
        if (!CLAUSE_BREAK_RE.test(gapAfter)) {
          if (isCapitalizedName(matches[idx + 1].text) && isNameOrTitleMarker(matches[idx + 1].low)) {
            hasNextMarker = true;
          }
        }
      }

      if (!isSentStart || hasPrevMarker || hasNextMarker) {
        capMidCounts.set(cur.low, (capMidCounts.get(cur.low) ?? 0) + 1);
        if (!sampleContexts.has(cur.low)) {
          const left = Math.max(0, cur.start - 42);
          const right = Math.min(rawPara.length, cur.end + 48);
          let snippet = rawPara.slice(left, right).replace(/\s+/g, ' ').trim();
          if (left > 0) snippet = '…' + snippet;
          if (right < rawPara.length) snippet = snippet + '…';
          sampleContexts.set(cur.low, snippet);
        }
      } else {
        capStartCounts.set(cur.low, (capStartCounts.get(cur.low) ?? 0) + 1);
      }
    }
  }

  // Сначала собираем все слова, хотя бы раз встретившиеся как имя в середине фразы (чтобы сгруппировать падежи до minCount).
  const candidateForms = new Set<string>();
  for (const [low, midCnt] of capMidCounts.entries()) {
    if (midCnt < 1 || STOP_WORDS.has(low)) continue;
    const total = totalCounts.get(low) ?? midCnt;
    const capTotal = midCnt + (capStartCounts.get(low) ?? 0);
    const lowerCnt = Math.max(0, total - capTotal);
    // Отбрасываем слова, которые почти всегда пишутся со строчной буквы.
    if (lowerCnt > capTotal * 2 && midCnt < 3) continue;
    candidateForms.add(low);
  }

  // Группируем падежные формы в единые карточки лемм.
  const groups = new Map<
    string,
    {
      forms: Set<string>;
      midTotal: number;
      capTotal: number;
      lowerTotal: number;
      sample: string;
    }
  >();

  for (const form of candidateForms) {
    const lemma = normalizeCandidateLemma(form, candidateForms, personalFormToLemma);
    if (STOP_WORDS.has(lemma)) continue;

    let grp = groups.get(lemma);
    if (!grp) {
      grp = { forms: new Set<string>(), midTotal: 0, capTotal: 0, lowerTotal: 0, sample: '' };
      groups.set(lemma, grp);
    }
    const mid = capMidCounts.get(form) ?? 0;
    const cap = mid + (capStartCounts.get(form) ?? 0);
    const lowCnt = Math.max(0, (totalCounts.get(form) ?? cap) - cap);

    grp.forms.add(form);
    grp.midTotal += mid;
    grp.capTotal += cap;
    grp.lowerTotal += lowCnt;
    if (!grp.sample) {
      grp.sample = sampleContexts.get(form) ?? '';
    }
  }

  const results: ScannedBookName[] = [];
  for (const [lemma, grp] of groups.entries()) {
    if (grp.midTotal < minCount) continue;
    const personal = personalByLemma.get(lemma);
    const declension = personal?.declension ?? guessSurnameDeclension(lemma);
    const caseMode: SurnameCaseMode = personal?.case_mode ?? (grp.lowerTotal > 0 ? 'cap' : 'any');
    const silero = personal
      ? formatSileroWord(personal.lemma, personal.stress_pos, personal.yo_pos, personal.eh_positions ?? [])
      : lemma;

    results.push({
      lemma,
      display: lemma[0].toUpperCase() + lemma.slice(1),
      count: grp.capTotal,
      forms: Array.from(grp.forms).sort(),
      sample_context: grp.sample,
      suggested_declension: declension,
      suggested_case_mode: caseMode,
      current_silero: silero,
      current_accented: sileroToAccented(silero),
      in_base: false,
      in_personal: Boolean(personal),
    });
  }

  results.sort((a, b) => b.count - a.count || a.lemma.localeCompare(b.lemma, 'ru'));
  return results.slice(0, maxResults);
}
