/**
 * Типы данных для отдельного приложения «Редактор общего словаря reederFB».
 */

export type EditorTab = 'stress' | 'homographs' | 'surnames' | 'scanner' | 'phrase' | 'replacements';
export type StressFilterMode = 'all' | 'yo' | 'eh' | 'no_yo';
export type SurnameDeclension = 'ov' | 'in' | 'skiy' | 'oy' | 'masc' | 'fem' | 'none';
export type SurnameCaseMode = 'any' | 'cap';

export interface SpeakerOption {
  id: string;
  gender: 'female' | 'male';
  name: string;
  hint: string;
}

export interface EngineStatus {
  model_ready: boolean;
  loaded: boolean;
  cuda_available: boolean;
  device: string;
}

export interface StressDictStats {
  total_words: number;
  with_yo: number;
  with_eh?: number;
  without_yo: number;
  primary_path: string;
  android_mirror_path: string;
  synced: boolean;
}

export interface HomographsStats {
  count: number;
  primary_path: string;
  android_mirror_path: string;
  synced: boolean;
}

export interface SurnamesStats {
  lemmas: number;
  expanded_forms: number;
  primary_path: string;
  android_mirror_path: string;
  synced: boolean;
}

export interface EditorInfoResponse {
  engine: EngineStatus;
  speakers: SpeakerOption[];
  stress_stats: StressDictStats;
  homographs_stats: HomographsStats;
  surnames_stats: SurnamesStats;
  pronunciation_count: number;
}

export interface StressWordItem {
  word: string;
  stress_pos: number;
  yo_pos: number;
  eh_positions?: number[];
  tsv_line: string;
  silero: string;
  accented: string;
  syllables: string;
  phonetic_ru: string;
  ipa: string;
}

export interface StressListResponse {
  items: StressWordItem[];
  total: number;
  page: number;
  page_size: number;
  stats: StressDictStats;
}

export interface NeuralSuggestion {
  silero: string;
  accented: string;
  phonetic_ru: string;
  ipa: string;
}

export interface StressEntryDetailResponse {
  exists: boolean;
  entry: StressWordItem | null;
  neural_suggestion: NeuralSuggestion;
}

export interface PhraseTokenInfo {
  clean: string;
  silero: string;
  accented: string;
  phonetic_ru: string;
  ipa: string;
  in_surnames: boolean;
  surname_lemma: string | null;
  in_homographs: boolean;
  in_stress_dict: boolean;
  stress_pos: number;
  yo_pos: number;
  eh_positions?: number[];
}

export interface PhraseAnalyzeResponse {
  silero: string;
  accented: string;
  phonetic_ru: string;
  ipa: string;
  tokens: PhraseTokenInfo[];
}

export interface PronunciationDictItem {
  source: string;
  replacement: string;
  silero: string;
  accented: string;
  phonetic_ru: string;
  ipa: string;
}

export interface PronunciationDictResponse {
  entries: Record<string, string>;
  items: PronunciationDictItem[];
}

export interface HomographRule {
  stressed: string;
  prev_words: string[];
  prev_suffixes: string[];
  prev_exclude: string[];
  next_words: string[];
  next_suffixes: string[];
  next_exclude: string[];
  accented?: string;
  phonetic_ru?: string;
  ipa?: string;
}

export interface HomographItem {
  word: string;
  default: string;
  default_accented?: string;
  default_phonetic_ru?: string;
  default_ipa?: string;
  description: string;
  rules: HomographRule[];
}

export interface HomographsListResponse {
  items: HomographItem[];
  stats: HomographsStats;
}

export interface SurnameInflection {
  plain: string;
  silero: string;
  accented: string;
  phonetic_ru: string;
  ipa: string;
}

export interface SurnameItem {
  lemma: string;
  stress_pos: number;
  yo_pos: number;
  eh_positions?: number[];
  declension: SurnameDeclension;
  case_mode: SurnameCaseMode;
  tsv_line: string;
  silero: string;
  accented: string;
  phonetic_ru: string;
  ipa: string;
  forms_count: number;
  inflections?: SurnameInflection[];
}

export interface SurnamesListResponse {
  items: SurnameItem[];
  stats: SurnamesStats;
}

export interface ScannerLibraryBook {
  id: string;
  title: string;
  author: string;
  paragraph_count: number;
}

export interface ScannedNameItem {
  lemma: string;
  count: number;
  declension: SurnameDeclension;
  case_mode: SurnameCaseMode;
  in_surnames_dict: boolean;
  forms_in_book: string[];
  sample_context: string;
  current_silero: string;
  current_accented: string;
  current_phonetic_ru: string;
  current_ipa: string;
  suggested_stress_pos: number;
  suggested_yo_pos: number;
}

export interface BookScanResponse {
  book_title: string;
  author: string;
  total_paragraphs: number;
  found_total: number;
  in_dict_count: number;
  new_count: number;
  items: ScannedNameItem[];
}
