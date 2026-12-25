/**
 * Общие модели данных кроссплатформенной читалки и аудиокниг reederFB (Windows + Android).
 * Все интерфейсы используются изолированными standalone-компонентами Angular 22.
 */

/** Семантический тип текстового блока FB2 для поэтического ритма и оформления. */
export type ParagraphBlockType = 'prose' | 'title' | 'epigraph' | 'poem' | 'cite';

/** Поддерживаемый формат экспорта аудиокниги (Windows + Android). */
export type ExportAudioFormat = 'm4b' | 'wav';

/** Профиль качества синтеза при экспорте на Windows. */
export type ExportQualityProfile = 'fast' | 'hybrid' | 'studio';

/** Режим 2-ступенчатой ASR-проверки (сек/слог + GigaAM-v3-CTC ONNX CPU). */
export type AsrVerifyMode = 'off' | 'fast' | 'strict';

/** Параметры запуска экспорта, передаваемые из компонента ExportPanelComponent. */
export interface ExportRequestPayload {
  chapterIndex: number | null;
  format: ExportAudioFormat;
  qualityProfile?: ExportQualityProfile;
  asrVerifyMode?: AsrVerifyMode;
}

/** Пользовательский эталон голоса для студийного движка Fun-CosyVoice3-0.5B (Windows). */
export interface StudioVoiceItem {
  id: string;
  speaker_id: string;
  name: string;
  gender: 'female' | 'male';
  prompt_text: string;
  duration_sec: number;
  created_at: string;
}

/** Статус готовности студийного TTS (CosyVoice 3.0) и ASR-верификатора (GigaAM-v3-CTC). */
export interface StudioEngineStatus {
  installed: boolean;
  loaded: boolean;
  model_dir: string;
  license: string;
  studio_voices_count: number;
  asr?: {
    package_installed: boolean;
    model_name: string;
    model_cached: boolean;
    loaded: boolean;
    device: string;
    license: string;
  };
}

export interface BookParagraph {
  index: number;
  chapter_index: number;
  text: string;
  is_title: boolean;
  /** Семантический тип блока (prose | title | epigraph | poem | cite). */
  block_type?: ParagraphBlockType;
  /** Идентификатор общей смысловой группы (например, «poem_2» объединяет все строки стиха). */
  group_id?: string | null;
  /** Признак последней строки строфы (<stanza>) внутри стиха. */
  stanza_end?: boolean;
}

export interface BookChapter {
  index: number;
  title: string;
  start_paragraph: number;
  end_paragraph: number;
  paragraph_count: number;
}

export interface LibraryBookMeta {
  id: string;
  title: string;
  author: string;
  annotation: string;
  cover_data_url: string | null;
  chapter_count: number;
  paragraph_count: number;
  current_paragraph: number;
  bookmarks: number[];
  added_at: string;
}

export interface ParsedBookData {
  id: string;
  filename: string;
  title: string;
  author: string;
  annotation: string;
  cover_data_url: string | null;
  chapters: BookChapter[];
  paragraphs: BookParagraph[];
  current_paragraph: number;
  bookmarks: number[];
  /** Индивидуальный голос и темп, запомненные именно для этой книги. */
  voice_speaker?: string | null;
  voice_rate?: string | null;
}

export type SleepTimerMode = 'off' | '15' | '30' | '45' | '60' | 'chapter';

/** Тип автосклонения фамилии или имени (совпадает с backend/surnames.py и RussianStressHelper.java). */
export type SurnameDeclension = 'ov' | 'in' | 'skiy' | 'oy' | 'masc' | 'fem' | 'none';

/** Режим учёта регистра: 'any' — всегда, 'cap' — только с заглавной буквы в именном контексте. */
export type SurnameCaseMode = 'any' | 'cap';

/** Одна запись локального персонального словаря фамилий пользователя (user_surnames.tsv). */
export interface PersonalSurnameEntry {
  lemma: string;
  stress_pos: number;
  yo_pos: number;
  declension: SurnameDeclension;
  case_mode: SurnameCaseMode;
  /** Индексы букв «е» в основе, которые нужно заменить на «э» (твёрдый согласный). */
  eh_positions?: number[];
}

/** Результат предпросмотра актуального ударения для слова из сканера книги. */
export interface SurnamePreviewInfo {
  silero: string;
  in_base: boolean;
  in_personal: boolean;
}

/** Карточка кандидата (имени/фамилии), найденного автономным сканером в открытой книге. */
export interface ScannedBookName {
  lemma: string;
  display: string;
  count: number;
  forms: string[];
  sample_context: string;
  suggested_declension: SurnameDeclension;
  suggested_case_mode: SurnameCaseMode;
  current_silero: string;
  current_accented: string;
  in_base: boolean;
  in_personal: boolean;
}

/** Определённый пол персонажа в сценарии аудиоспектакля. */
export type DramaGender = 'female' | 'male' | 'unknown';

/** Эмоциональная подача реплики в аудиоспектакле (DSP на Silero/ONNX/Android + промпт для студийного TTS). */
export type DramaEmotion = 'neutral' | 'whisper' | 'angry' | 'sad' | 'excited' | 'thought';

/** Справочник эмоций с читаемыми подписями для UI «Аудиоспектакля». */
export const DRAMA_EMOTION_OPTIONS: Array<{ id: DramaEmotion; label: string; short: string }> = [
  { id: 'neutral', label: '😐 Обычная', short: 'Обычная' },
  { id: 'whisper', label: '🤫 Шёпот', short: 'Шёпот' },
  { id: 'angry', label: '😠 Гнев / Крик', short: 'Гнев' },
  { id: 'sad', label: '😔 Грусть / Усталость', short: 'Грусть' },
  { id: 'excited', label: '😄 Радость / Восторг', short: 'Радость' },
  { id: 'thought', label: '💭 Мысли про себя', short: 'Мысли' },
];

/** Константный идентификатор роли Рассказчика (авторской речи). */
export const DRAMA_NARRATOR_ID = 'narrator';

/** Карточка одного персонажа в сценарии аудиоспектакля. */
export interface DramaCharacter {
  id: string;
  name: string;
  aliases: string[];
  gender: DramaGender;
  replica_count: number;
  sample_line: string;
  speaker: string;
  silero_rate: string;
  color: string;
}

/** Один голосовой фрагмент (прямая речь или слова автора) внутри абзаца книги. */
export interface DramaSegment {
  /** Идентификатор роли из script.characters или 'narrator' для слов автора. */
  character_id: string;
  text: string;
  kind: 'speech' | 'narration';
  /** Эмоциональная подача фрагмента (по умолчанию 'neutral'). */
  emotion?: DramaEmotion;
}

/** Полный сценарий аудиоспектакля, привязанный к конкретной книге (book_id). */
export interface AudioDramaScript {
  book_id: string;
  enabled: boolean;
  narrator_speaker: string;
  narrator_rate: string;
  speaker_switch_pause_ms: number;
  characters: DramaCharacter[];
  /** Ключ — строковый индекс абзаца книги; отсутствующие абзацы читаются голосом Рассказчика. */
  assignments: Record<string, DramaSegment[]>;
  updated_at: string;
  /** Дата и модель последней разметки ИИ-режиссёром (для индикации в UI). */
  llm_annotated_at?: string;
  llm_model?: string;
}

/** Один голосовой сегмент для передачи в Windows API (/api/tts/speak). */
export interface SpeakDramaSegmentPayload {
  text: string;
  speaker: string;
  silero_rate: string;
  emotion?: DramaEmotion;
}

/** Настройки OpenAI-совместимого LLM-режиссёра (портативный llama.cpp / Ollama / BYOK). */
export interface LlmDirectorConfig {
  base_url: string;
  model: string;
  api_key: string;
  temperature: number;
  batch_size: number;
  timeout_sec: number;
  skip_neutral_prose: boolean;
  /** Автозапуск портативного tools/llama/llama-server.exe по требованию с авто-выгрузкой VRAM. */
  auto_manage_local?: boolean;
}

/** Статус фоновой задачи LLM-разметки ролей и эмоций главы/книги. */
export interface LlmAnnotateJobStatus {
  job_id: string;
  status: 'running' | 'done' | 'error';
  /** Подробное состояние текущего шага (например, ожидание повтора при 503). */
  status_detail?: string;
  done_batches: number;
  total_batches: number;
  skipped_prose: number;
  candidates: number;
  updated_segments: number;
  script: AudioDramaScript | null;
  error: string | null;
}

export const DEFAULT_LLM_DIRECTOR_CONFIG: LlmDirectorConfig = {
  base_url: 'http://127.0.0.1:8080/v1',
  model: 'Qwen3-8B-Q4_K_M.gguf',
  api_key: '',
  temperature: 0.15,
  batch_size: 18,
  timeout_sec: 120,
  skip_neutral_prose: true,
  auto_manage_local: true,
};

export interface SpeakerOption {
  id: string;
  gender: 'female' | 'male';
  name: string;
  hint: string;
}

/** Элемент каталога подключаемых ONNX VITS голосов (CC0 Public Domain и пользовательские модели). */
export interface OnnxVoiceItem {
  id: string;
  speaker_id: string;
  name: string;
  gender: 'female' | 'male';
  hint: string;
  license: string;
  size_mb: number;
  installed: boolean;
  is_custom: boolean;
}

export interface EqPresetOption {
  id: string;
  name: string;
  description: string;
  eq_enabled: boolean;
  eq_highpass_hz: number;
  eq_low_db: number;
  eq_mid_db: number;
  eq_presence_db: number;
  eq_air_db: number;
  eq_compression: number;
  eq_pitch_semitones: number;
  eq_robot_amount: number;
  recommended_speaker: string | null;
}

export interface VoiceDspPayload {
  enabled: boolean;
  highpass_hz: number;
  low_db: number;
  mid_db: number;
  presence_db: number;
  air_db: number;
  compression: number;
  pitch_semitones: number;
  robot_amount: number;
}

export interface PunctuationPausesPayload {
  period_pause_ms: number;
  comma_pause_ms: number;
  dash_pause_ms: number;
  exclamation_pause_ms: number;
  semicolon_pause_ms: number;
  intonation_excl_amount: number;
  intonation_quest_amount: number;
  /** 5-точечный интонационный контур повествовательных фраз в полутонах (из профиля диктора). */
  narrative_contour_st: number[];
}

/** Акустические метрики, извлечённые из эталонной аудиозаписи диктора. */
export interface VoiceStyleMetrics {
  gender: 'female' | 'male';
  median_f0_hz: number;
  pitch_range_st: number;
  syllables_per_sec: number;
  pauses_detected: number;
  active_speech_sec: number;
}

/** Сохранённый профиль манеры чтения диктора (работает на Windows и Android поверх Silero v5). */
export interface VoiceStyleProfile {
  id: string;
  name: string;
  source_filename: string;
  duration_sec: number;
  created_at: string;
  metrics: VoiceStyleMetrics;
  settings: Partial<ReaderSettings>;
}

export interface ReaderSettings {
  speaker: string;
  sample_rate: number;
  silero_rate: string;
  silero_pitch: string;
  auto_stress: boolean;
  convert_numbers: boolean;
  paragraph_pause_ms: number;
  period_pause_ms: number;
  comma_pause_ms: number;
  dash_pause_ms: number;
  exclamation_pause_ms: number;
  semicolon_pause_ms: number;
  intonation_excl_amount: number;
  intonation_quest_amount: number;
  /** 5-точечный контур повествовательных фраз в полутонах [0%, 25%, 50%, 75%, 100%]. */
  narrative_contour_st: number[];
  font_size_px: number;
  eq_enabled: boolean;
  eq_preset: string;
  eq_highpass_hz: number;
  eq_low_db: number;
  eq_mid_db: number;
  eq_presence_db: number;
  eq_air_db: number;
  eq_compression: number;
  eq_pitch_semitones: number;
  eq_robot_amount: number;
}

export interface ExportJobStatus {
  job_id: string;
  status: 'running' | 'paused' | 'cancelling' | 'cancelled' | 'done' | 'error';
  status_detail?: string;
  done: number;
  total: number;
  current_chapter: string;
  output_dir: string;
  files: Array<{ name: string; chapter_title: string; duration: number; full_path: string }>;
  asr_stats?: { studio_segments: number; retries: number; fallbacks: number };
  elapsed_sec?: number;
  avg_para_sec?: number;
  eta_sec?: number;
  last_para_sec?: number;
  log_tail?: string[];
  error: string | null;
}

/**
 * Список русских голосов Silero v5_cis_base (MIT), доступный и на Windows, и на Android.
 */
export const DEFAULT_SILERO_SPEAKERS: SpeakerOption[] = [
  { id: 'ru_ekaterina', gender: 'female', name: 'Екатерина — чистый дикторский', hint: 'Чёткая русская дикция для книг и оповещений.' },
  { id: 'ru_vika', gender: 'female', name: 'Вика — мягкий голос девушки', hint: 'Тёплый естественный тембр молодой девушки.' },
  { id: 'ru_oksana', gender: 'female', name: 'Оксана — спокойный ровный', hint: 'Ровный голос без резких скачков.' },
  { id: 'ru_karina', gender: 'female', name: 'Карина — выразительный женский', hint: 'Живая художественная подача.' },
  { id: 'ru_albina', gender: 'female', name: 'Альбина — чёткий нейтральный', hint: 'Сдержанный книжный тембр.' },
  { id: 'ru_alfia', gender: 'female', name: 'Альфия — тёплый спокойный', hint: 'Мягкий голос для спокойного прослушивания.' },
  { id: 'ru_alfia2', gender: 'female', name: 'Альфия 2 — альтернативный', hint: 'Второй вариант тембра Альфии.' },
  { id: 'ru_aigul', gender: 'female', name: 'Айгуль — светлый женский', hint: 'Лёгкий и разборчивый тембр.' },
  { id: 'ru_ramilia', gender: 'female', name: 'Рамиля — плавный дикторский', hint: 'Плавная повествовательная подача.' },
  { id: 'ru_zara', gender: 'female', name: 'Зара — глубокий женский', hint: 'Низкий бархатный женский тембр.' },
  { id: 'ru_zinaida', gender: 'female', name: 'Зинаида — уверенный зрелый', hint: 'Классический дикторский голос.' },
  { id: 'ru_alexandr', gender: 'male', name: 'Александр — мужской дикторский', hint: 'Чёткий естественный мужской голос.' },
  { id: 'ru_dmitriy', gender: 'male', name: 'Дмитрий — спокойный баритон', hint: 'Ровный приятный мужской баритон.' },
  { id: 'ru_igor', gender: 'male', name: 'Игорь — строгий мужской', hint: 'Собранный тембр для фантастики и нон-фикшна.' },
  { id: 'ru_roman', gender: 'male', name: 'Роман — мягкий мужской', hint: 'Спокойная повествовательная подача.' },
  { id: 'ru_bogdan', gender: 'male', name: 'Богдан — выразительный мужской', hint: 'Плотный тембр с хорошей дикцией.' },
  { id: 'ru_eduard', gender: 'male', name: 'Эдуард — глубокий бас', hint: 'Низкий солидный мужской голос.' },
  { id: 'ru_safarhuja', gender: 'male', name: 'Сафархужа — сверхглубокий бас', hint: 'Очень низкий густой мужской бас с мягкой подачей.' },
  { id: 'ru_kejilgan', gender: 'male', name: 'Кейилган — низкий бас-баритон', hint: 'Глубокий спокойный бас-баритон с ровным ритмом.' },
  { id: 'ru_miyau', gender: 'male', name: 'Мияу — мягкий низкий баритон', hint: 'Мягкий низкий мужской голос для художественной прозы.' },
  { id: 'bel_anatoliy', gender: 'male', name: 'Анатолий — тёплый баритон', hint: 'Уверенный бархатный баритон (Silero v5).' },
  { id: 'ru_marat', gender: 'male', name: 'Марат — спокойный баритон', hint: 'Сдержанный уравновешенный мужской тембр.' },
  { id: 'ru_sibday', gender: 'male', name: 'Сибдай — мягкий мужской', hint: 'Неторопливый мягкий мужской голос для длительного чтения.' },
  { id: 'ru_gamat', gender: 'male', name: 'Гамат — выразительный мужской', hint: 'Лёгкий и живой мужской тенор.' },
];

/**
 * Готовые пресеты эквалайзера (женщина, мужчина, робот, рация), синхронные с бэкендом.
 */
export const DEFAULT_EQ_PRESETS: EqPresetOption[] = [
  {
    id: 'flat', name: 'Ровный (без EQ)', description: 'Оригинальное звучание Silero v5 без обработки.',
    eq_enabled: false, eq_highpass_hz: 0, eq_low_db: 0, eq_mid_db: 0, eq_presence_db: 0, eq_air_db: 0,
    eq_compression: 0, eq_pitch_semitones: 0, eq_robot_amount: 0, recommended_speaker: null,
  },
  {
    id: 'audiobook_female', name: 'Аудиокнига (девушка)', description: 'Мягкий, комфортный студийный звук для длительного прослушивания.',
    eq_enabled: true, eq_highpass_hz: 80, eq_low_db: 2.0, eq_mid_db: -2.0, eq_presence_db: 2.0, eq_air_db: -1.0,
    eq_compression: 30, eq_pitch_semitones: -0.3, eq_robot_amount: 0, recommended_speaker: 'ru_vika',
  },
  {
    id: 'studio_female', name: 'Студийный диктор (женский)', description: 'Чёткая дикция, плотный звук и аккуратная яркость.',
    eq_enabled: true, eq_highpass_hz: 90, eq_low_db: 1.5, eq_mid_db: -2.5, eq_presence_db: 3.0, eq_air_db: 1.5,
    eq_compression: 35, eq_pitch_semitones: 0.0, eq_robot_amount: 0, recommended_speaker: 'ru_ekaterina',
  },
  {
    id: 'male_baritone', name: 'Мужчина — диктор (баритон)', description: 'Тёплый грудной баритон для художественной литературы.',
    eq_enabled: true, eq_highpass_hz: 65, eq_low_db: 4.0, eq_mid_db: -2.0, eq_presence_db: 2.5, eq_air_db: 0.5,
    eq_compression: 40, eq_pitch_semitones: -1.0, eq_robot_amount: 0, recommended_speaker: 'ru_dmitriy',
  },
  {
    id: 'male_deep', name: 'Мужчина — глубокий бас', description: 'Низкий насыщенный мужской тембр.',
    eq_enabled: true, eq_highpass_hz: 55, eq_low_db: 5.5, eq_mid_db: -1.5, eq_presence_db: 2.5, eq_air_db: -0.5,
    eq_compression: 50, eq_pitch_semitones: -3.0, eq_robot_amount: 0, recommended_speaker: 'ru_eduard',
  },
  {
    id: 'robot_ai', name: 'Робот — ИИ-рассказчик', description: 'Чистый кибер-голос с металлическим резонансом.',
    eq_enabled: true, eq_highpass_hz: 150, eq_low_db: -2.0, eq_mid_db: -3.0, eq_presence_db: 5.0, eq_air_db: 2.0,
    eq_compression: 65, eq_pitch_semitones: -1.0, eq_robot_amount: 55, recommended_speaker: 'ru_ekaterina',
  },
  {
    id: 'robot_cyborg', name: 'Робот — тяжёлый киборг', description: 'Низкий синтетический голос промышленного робота.',
    eq_enabled: true, eq_highpass_hz: 90, eq_low_db: 3.5, eq_mid_db: -2.5, eq_presence_db: 4.5, eq_air_db: -2.5,
    eq_compression: 75, eq_pitch_semitones: -3.5, eq_robot_amount: 80, recommended_speaker: 'ru_alexandr',
  },
  {
    id: 'radio_intercom', name: 'Рация / Интерком', description: 'Узкополосный атмосферный эффект радиосвязи.',
    eq_enabled: true, eq_highpass_hz: 280, eq_low_db: -6.0, eq_mid_db: 2.0, eq_presence_db: 5.5, eq_air_db: -9.0,
    eq_compression: 70, eq_pitch_semitones: 0.0, eq_robot_amount: 15, recommended_speaker: null,
  },
];

export const DEFAULT_READER_SETTINGS: ReaderSettings = {
  speaker: 'ru_ekaterina',
  sample_rate: 48000,
  silero_rate: 'medium',
  silero_pitch: 'medium',
  auto_stress: true,
  convert_numbers: true,
  paragraph_pause_ms: 750,
  period_pause_ms: 460,
  comma_pause_ms: 200,
  dash_pause_ms: 320,
  exclamation_pause_ms: 480,
  semicolon_pause_ms: 280,
  intonation_excl_amount: 65,
  intonation_quest_amount: 65,
  narrative_contour_st: [0, 0, 0, 0, 0],
  font_size_px: 18,
  eq_enabled: true,
  eq_preset: 'audiobook_female',
  eq_highpass_hz: 80,
  eq_low_db: 2.0,
  eq_mid_db: -2.0,
  eq_presence_db: 2.0,
  eq_air_db: -1.0,
  eq_compression: 30,
  eq_pitch_semitones: -0.3,
  eq_robot_amount: 0,
};
