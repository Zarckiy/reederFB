package ru.reederfb.app;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import android.content.Context;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.LongBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Нативный офлайн-движок Silero TTS v5 (v5_cis_base_nostress.onnx, MIT) на базе Microsoft ONNX Runtime.
 * Выполняет инференс полностью локально на CPU смартфона/эмулятора без интернета и без PyTorch Android.
 *
 * Ключевые особенности для реальных смартфонов (ARM64 CPU):
 * - сегментация текста по знакам препинания («,», «—», «!», «?», «;», «:», «.») с обрезкой
 *   лишней краевой тишины модели и вставкой точной пользовательской задержки в PCM (0..1000 мс),
 *   благодаря чему настройки пауз в эквалайзере работают с точностью до миллисекунды;
 * - разбиение длинных сегментов до 200 символов ускоряет CPU-инференс и исключает обрезание
 *   хвоста модели на длинных книжных абзацах.
 */
public final class SileroJitEngine {

    public static final int SAMPLE_RATE = 48000;
    private static final int MAX_CHUNK_CHARS = 200;
    private static final int EDGE_KEEP_SAMPLES = (int) (SAMPLE_RATE * 0.018); // 18 мс запас на границах сегмента Silero
    private static final int ONNX_EDGE_KEEP_START = (int) (SAMPLE_RATE * 0.026); // 26 мс запас в начале ONNX-сегмента (защита глухих «с/ф/х/щ»)
    private static final int ONNX_EDGE_KEEP_END = (int) (SAMPLE_RATE * 0.022); // 22 мс запас в конце ONNX-сегмента
    private static final int FADE_SAMPLES = 192; // 4 мс плавный фейд без щелчков
    private static final int ONNX_FADE_SAMPLES = 144; // 3 мс короткий фейд для сохранения атаки согласных
    private static final float SILENCE_THRESHOLD = 0.006f;
    private static final float ONNX_SILENCE_THRESHOLD = 0.0012f;

    // Разделители пауз внутри абзаца: диалоговые тире (включая «:—» / «;—»), восклицание/вопрос, точка/многоточие, точка с запятой, запятая.
    private static final Pattern PAUSE_SPLIT_PATTERN = Pattern.compile(
            "([.!?…]+\\s*[—–]\\s+|[,:;]\\s*[—–]\\s+|\\s+[—–]\\s+|(?<=[А-Яа-яЁёA-Za-z0-9.,!?…;:])[—–](?=[А-Яа-яЁёA-Za-z0-9])|[!?]+\\s+|\\.{3}\\s+|…\\s+|\\.\\s+|[;:]\\s+|,\\s+)"
    );
    private static final Pattern SENTENCE_SPLIT_PATTERN = Pattern.compile("(?<=[.!?…])\\s+");
    private static final Pattern LEADING_DIALOGUE_DASH_PATTERN = Pattern.compile("^\\s*[—–]\\s+.*");
    private static final Pattern RU_WORD_PATTERN = Pattern.compile("[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)?");
    // Служебная метка голоса для режима «Аудиоспектакль»:
    // [[v:speaker_id]], [[v:speaker_id:pause_ms]] или [[v:speaker_id:pause_ms:emotion]]
    // (поддерживает как Silero ru_*, так и подключаемые ONNX-голоса onnx:ru_RU-dmitri-medium).
    private static final Pattern VOICE_TAG_PATTERN = Pattern.compile(
            "\\[\\[v:((?:onnx:)?[A-Za-z0-9_.-]+)(?::(\\d*))?(?::([a-z]+))?\\]\\]"
    );
    // Служебная метка семантического типа блока FB2: [[b:poem:cont]], [[b:poem:stanza]], [[b:epigraph:end]], [[b:cite:end]], [[b:title:end]].
    private static final Pattern BLOCK_TAG_PATTERN = Pattern.compile("^\\[\\[b:([a-z]+)(?::([a-z]+))?\\]\\]");
    private static final int DEFAULT_SPEAKER_SWITCH_PAUSE_MS = 140;
    private static final Locale RU_LOCALE = new Locale("ru", "RU");
    private static final Set<String> WH_WORDS = new HashSet<>(Arrays.asList(
            "кто", "кого", "кому", "кем", "ком",
            "что", "чего", "чему", "чем", "чём",
            "где", "куда", "откуда", "когда", "почему", "зачем", "отчего",
            "как", "сколько", "насколько", "почём", "почем",
            "какой", "какая", "какое", "какие", "какого", "какому", "каким", "какую", "каких",
            "чей", "чья", "чьё", "чье", "чьи", "чьего", "чьей",
            "который", "которая", "которое", "которые"
    ));
    private static final Set<String> INDEFINITE_WH_WORDS = new HashSet<>(Arrays.asList(
            "чтото", "ктото", "гдето", "кудато", "откудато", "когдато", "почемуто", "зачемто",
            "както", "сколькото", "какойто", "какаято", "какоето", "какието", "чейто",
            "чтонибудь", "ктонибудь", "гденибудь", "куданибудь", "когданибудь", "какнибудь", "какойнибудь",
            "чтолибо", "ктолибо", "гделибо", "кудалибо", "когдалибо", "каклибо", "какойлибо"
    ));

    // Точная таблица символов официального пакета Silero v5_cis_base_nostress.jit.
    private static final String SYMBOLS =
            "|||!'+,-.:;?hабвгдежзийклмнопрстуфхцчшщъыьэюяёєіїјўґғҕҗҙқҝҡңҥҫүұҳҷҹһӑӗәӝӟӣӥӧөӯӱӳӵӏ—… ";

    private static final Map<Character, Long> SYMBOL_TO_ID = new HashMap<>();
    private static final Map<String, Long> SPEAKER_TO_ID = new HashMap<>();

    /** Один голосовой блок многоголосого абзаца в режиме «Аудиоспектакль» (с опциональной эмоцией). */
    private static final class VoiceBlock {
        final String speaker;
        final String text;
        final int switchPauseMs;
        final String emotion;

        VoiceBlock(String speaker, String text, int switchPauseMs, String emotion) {
            this.speaker = speaker;
            this.text = text;
            this.switchPauseMs = Math.max(0, Math.min(600, switchPauseMs));
            this.emotion = (emotion != null && !emotion.isEmpty()) ? emotion : "neutral";
        }
    }

    /** Один речевой сегмент с типом интонации, ролью речи и точными паузами до/после него (мс). */
    private static final class SpeechSegment {
        final String text;
        final String intonation;
        final String role;
        final float whPosNorm;
        final boolean isStandalone;
        final int pauseBeforeMs;
        final int pauseAfterMs;
        final int wordCount;

        SpeechSegment(
                String text,
                String intonation,
                String role,
                float whPosNorm,
                boolean isStandalone,
                int pauseBeforeMs,
                int pauseAfterMs,
                int wordCount
        ) {
            this.text = text;
            this.intonation = intonation;
            this.role = role != null ? role : "narration";
            this.whPosNorm = whPosNorm;
            this.isStandalone = isStandalone;
            this.pauseBeforeMs = Math.max(0, pauseBeforeMs);
            this.pauseAfterMs = Math.max(0, pauseAfterMs);
            this.wordCount = Math.max(1, wordCount);
        }
    }

    static {
        for (int i = 0; i < SYMBOLS.length(); i++) {
            SYMBOL_TO_ID.put(SYMBOLS.charAt(i), (long) i);
        }
        // Русские и совместимые СНГ мужские/женские голоса из алфавитной таблицы v5_cis_base_nostress.jit.
        SPEAKER_TO_ID.put("bel_anatoliy", 6L);
        SPEAKER_TO_ID.put("ru_aigul", 20L);
        SPEAKER_TO_ID.put("ru_albina", 21L);
        SPEAKER_TO_ID.put("ru_alexandr", 22L);
        SPEAKER_TO_ID.put("ru_alfia", 23L);
        SPEAKER_TO_ID.put("ru_alfia2", 24L);
        SPEAKER_TO_ID.put("ru_bogdan", 25L);
        SPEAKER_TO_ID.put("ru_dmitriy", 26L);
        SPEAKER_TO_ID.put("ru_eduard", 27L);
        SPEAKER_TO_ID.put("ru_ekaterina", 28L);
        SPEAKER_TO_ID.put("ru_gamat", 29L);
        SPEAKER_TO_ID.put("ru_igor", 30L);
        SPEAKER_TO_ID.put("ru_karina", 31L);
        SPEAKER_TO_ID.put("ru_kejilgan", 32L);
        SPEAKER_TO_ID.put("ru_kermen", 33L);
        SPEAKER_TO_ID.put("ru_marat", 34L);
        SPEAKER_TO_ID.put("ru_miyau", 35L);
        SPEAKER_TO_ID.put("ru_nurgul", 36L);
        SPEAKER_TO_ID.put("ru_oksana", 37L);
        SPEAKER_TO_ID.put("ru_onaoy", 38L);
        SPEAKER_TO_ID.put("ru_ramilia", 39L);
        SPEAKER_TO_ID.put("ru_roman", 40L);
        SPEAKER_TO_ID.put("ru_safarhuja", 41L);
        SPEAKER_TO_ID.put("ru_saida", 42L);
        SPEAKER_TO_ID.put("ru_sibday", 43L);
        SPEAKER_TO_ID.put("ru_vika", 44L);
        SPEAKER_TO_ID.put("ru_zara", 45L);
        SPEAKER_TO_ID.put("ru_zhadyra", 46L);
        SPEAKER_TO_ID.put("ru_zhazira", 47L);
        SPEAKER_TO_ID.put("ru_zinaida", 48L);
    }

    private static SileroJitEngine instance;
    private static final String MODEL_ASSET_PATH = "models/v5_cis_base_nostress.onnx";
    private static final String MODEL_FILE_NAME = "v5_cis_base_nostress.onnx";
    private static final String LEGACY_JIT_FILE_NAME = "v5_cis_base_nostress.jit";
    private static final long MIN_MODEL_BYTES = 50_000_000L;

    private OrtEnvironment ortEnv;
    private OrtSession ortSession;
    private final RussianStressHelper stressHelper = new RussianStressHelper();

    private SileroJitEngine() {}

    public static synchronized SileroJitEngine getInstance() {
        if (instance == null) {
            instance = new SileroJitEngine();
        }
        return instance;
    }

    /** Перечитывает локальный персональный словарь фамилий пользователя без перезагрузки ONNX-модели. */
    public void reloadUserSurnames(Context ctx) {
        stressHelper.ensureLoaded(ctx);
        stressHelper.reloadUserSurnames(ctx);
    }

    /** Возвращает актуальное ударение Silero для одного слова из сканера книги (без загрузки .onnx). */
    public RussianStressHelper.WordPreviewResult previewWord(
            Context ctx,
            String word,
            Map<String, String> userDict
    ) {
        return stressHelper.previewWord(ctx, word, userDict);
    }

    /**
     * Удаляет устаревший кэш PyTorch .jit (если остался после обновления с прошлых версий),
     * извлекает ONNX-модель из assets во внутреннюю память и создаёт оптимизированную сессию ORT.
     */
    private synchronized void ensureLoaded(Context ctx) throws IOException {
        if (ortSession != null) return;

        // Очищаем старую копию v5_cis_base_nostress.jit, чтобы не занимать ~87 МБ на устройстве.
        File legacyRoot = new File(ctx.getFilesDir(), LEGACY_JIT_FILE_NAME);
        if (legacyRoot.exists()) {
            //noinspection ResultOfMethodCallIgnored
            legacyRoot.delete();
        }
        File legacyNested = new File(new File(ctx.getFilesDir(), "models"), LEGACY_JIT_FILE_NAME);
        if (legacyNested.exists()) {
            //noinspection ResultOfMethodCallIgnored
            legacyNested.delete();
        }

        File localModel = new File(ctx.getFilesDir(), MODEL_FILE_NAME);
        if (!localModel.exists() || localModel.length() < MIN_MODEL_BYTES) {
            File tmpModel = new File(ctx.getFilesDir(), MODEL_FILE_NAME + ".tmp");
            try (InputStream is = ctx.getAssets().open(MODEL_ASSET_PATH);
                 FileOutputStream fos = new FileOutputStream(tmpModel)) {
                byte[] buf = new byte[65536];
                int read;
                while ((read = is.read(buf)) != -1) {
                    fos.write(buf, 0, read);
                }
            }
            if (localModel.exists()) {
                //noinspection ResultOfMethodCallIgnored
                localModel.delete();
            }
            if (!tmpModel.renameTo(localModel)) {
                throw new IOException("Не удалось переименовать временный файл модели ONNX: " + tmpModel.getAbsolutePath());
            }
        }
        stressHelper.ensureLoaded(ctx);
        try {
            ortEnv = OrtEnvironment.getEnvironment();
            try (OrtSession.SessionOptions opts = new OrtSession.SessionOptions()) {
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
                int threads = Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors()));
                opts.setIntraOpNumThreads(threads);
                ortSession = ortEnv.createSession(localModel.getAbsolutePath(), opts);
            }
        } catch (OrtException e) {
            throw new IOException("Ошибка загрузки Silero ONNX: " + e.getMessage(), e);
        }
    }

    /** Синтезирует один абзац с дефолтными паузами на знаках препинания. */
    public synchronized float[] synthesize(
            Context ctx,
            String rawText,
            String speaker,
            Map<String, String> dictionary,
            VoiceDspProcessor.DspConfig dsp
    ) throws IOException {
        return synthesize(ctx, rawText, speaker, dictionary, dsp, null);
    }

    /**
     * Синтезирует абзац с расстановкой ударений, точными PCM-паузами по знакам препинания,
     * поддержкой многоголосых меток [[v:speaker_id]] и постобработкой DSP-эквалайзером.
     */
    public synchronized float[] synthesize(
            Context ctx,
            String rawText,
            String speaker,
            Map<String, String> dictionary,
            VoiceDspProcessor.DspConfig dsp,
            RussianStressHelper.PauseConfig pauses
    ) throws IOException {
        if (rawText == null || rawText.trim().isEmpty()) {
            return new float[0];
        }
        // Снимаем служебную метку типа блока [[b:type:mode]] до передачи в акцентуатор и TTS.
        String blockType = "prose";
        boolean stanzaEnd = false;
        String cleanRaw = rawText;
        Matcher bm = BLOCK_TAG_PATTERN.matcher(rawText);
        if (bm.find()) {
            blockType = bm.group(1);
            String mode = bm.group(2);
            stanzaEnd = "stanza".equals(mode) || "end".equals(mode);
            cleanRaw = rawText.substring(bm.end()).trim();
            if (cleanRaw.isEmpty()) {
                return new float[0];
            }
        }

        RussianStressHelper.PauseConfig pCfg = adjustPausesForBlock(
                blockType,
                pauses != null ? pauses.copy() : new RussianStressHelper.PauseConfig()
        );
        String defaultSpeaker = (speaker != null && !speaker.isEmpty()) ? speaker : "ru_ekaterina";

        // Если в тексте присутствуют голосовые метки режима «Аудиоспектакль» — синтезируем
        // каждый голосовой блок своим диктором (Silero v5 или ONNX VITS) и склеиваем с паузой смены говорящего.
        if (cleanRaw.contains("[[v:")) {
            List<VoiceBlock> blocks = parseVoiceBlocks(cleanRaw, defaultSpeaker);
            if (!blocks.isEmpty()) {
                List<float[]> blockAudios = new ArrayList<>(blocks.size());
                List<Integer> blockGaps = new ArrayList<>(blocks.size());
                int totalSamples = 0;

                boolean hasEmotionalBlock = false;
                for (VoiceBlock block : blocks) {
                    float[] part = synthesizeSingleSpeakerRaw(ctx, block.text, block.speaker, dictionary, pCfg);
                    if (part.length == 0) continue;
                    // Применяем эмоциональный DSP-профиль (шёпот, гнев, грусть, радость, мысли)
                    // и выравниваем громкость сегмента с учётом динамического смещения эмоции.
                    boolean emoActive = !"neutral".equals(block.emotion);
                    if (emoActive) {
                        hasEmotionalBlock = true;
                        part = VoiceDspProcessor.applyEmotionStyle(part, SAMPLE_RATE, block.emotion);
                    }
                    if (blocks.size() > 1 || emoActive) {
                        double segLufs = VoiceDspProcessor.getEmotionTargetLufs(block.emotion, -18.0);
                        part = VoiceDspProcessor.normalizeLufs(part, SAMPLE_RATE, segLufs, -1.0);
                    }

                    int gap = (!blockAudios.isEmpty() && block.switchPauseMs > 0)
                            ? (int) (SAMPLE_RATE * (block.switchPauseMs / 1000.0))
                            : 0;
                    blockGaps.add(gap);
                    totalSamples += gap;
                    blockAudios.add(part);
                    totalSamples += part.length;
                }

                if (blockAudios.isEmpty()) {
                    return new float[0];
                }
                float[] merged;
                if (blockAudios.size() == 1 && blockGaps.get(0) == 0) {
                    merged = blockAudios.get(0);
                } else {
                    merged = new float[totalSamples];
                    int pos = 0;
                    for (int i = 0; i < blockAudios.size(); i++) {
                        pos += blockGaps.get(i);
                        float[] p = blockAudios.get(i);
                        System.arraycopy(p, 0, merged, pos, p.length);
                        pos += p.length;
                    }
                }
                if (hasEmotionalBlock) {
                    // Если эмоции уже отбалансированы посегментно (например, шёпот -22 LUFS),
                    // применяем пользовательский EQ без повторного «подтягивания» шёпота обратно к -18 LUFS.
                    float[] processed = merged;
                    if (dsp != null && dsp.enabled) {
                        processed = VoiceDspProcessor.process(merged, SAMPLE_RATE, dsp, blockType, stanzaEnd);
                        // Сохраняем эмоциональный уровень единственного блока (например, целиком шёпот).
                        if (blocks.size() == 1) {
                            double target = VoiceDspProcessor.getEmotionTargetLufs(blocks.get(0).emotion, -18.0);
                            processed = VoiceDspProcessor.normalizeLufs(processed, SAMPLE_RATE, target, -1.0);
                        }
                    } else if (!"prose".equals(blockType) && !"title".equals(blockType)) {
                        processed = VoiceDspProcessor.applyBlockAcousticStyle(processed, SAMPLE_RATE, blockType, stanzaEnd);
                    }
                    return VoiceDspProcessor.softTruePeakLimit(processed, -1.0);
                }
                return VoiceDspProcessor.process(merged, SAMPLE_RATE, dsp, blockType, stanzaEnd);
            }
        }

        // Быстрый однотоновый путь без голосовых меток.
        float[] combined = synthesizeSingleSpeakerRaw(ctx, cleanRaw, defaultSpeaker, dictionary, pCfg);
        if (combined.length == 0) {
            return new float[0];
        }
        return VoiceDspProcessor.process(combined, SAMPLE_RATE, dsp, blockType, stanzaEnd);
    }

    /** Корректирует внутристрочные паузы знаков препинания под тип блока (синхронно с backend/intonation.py). */
    private static RussianStressHelper.PauseConfig adjustPausesForBlock(
            String blockType,
            RussianStressHelper.PauseConfig cfg
    ) {
        if ("poem".equals(blockType)) {
            cfg.periodPauseMs = Math.max(120, (int) Math.round(cfg.periodPauseMs * 0.85));
            cfg.commaPauseMs = Math.max(80, (int) Math.round(cfg.commaPauseMs * 0.72));
            cfg.dashPauseMs = Math.max(140, (int) Math.round(cfg.dashPauseMs * 0.80));
            cfg.exclamationPauseMs = Math.max(160, (int) Math.round(cfg.exclamationPauseMs * 0.85));
            cfg.semicolonPauseMs = Math.max(110, (int) Math.round(cfg.semicolonPauseMs * 0.80));
        } else if ("epigraph".equals(blockType) || "cite".equals(blockType)) {
            cfg.periodPauseMs = Math.min(1500, (int) Math.round(cfg.periodPauseMs * 1.12));
            cfg.commaPauseMs = Math.min(1500, (int) Math.round(cfg.commaPauseMs * 1.08));
            cfg.dashPauseMs = Math.min(1500, (int) Math.round(cfg.dashPauseMs * 1.08));
            cfg.exclamationPauseMs = Math.min(1500, (int) Math.round(cfg.exclamationPauseMs * 1.05));
            cfg.semicolonPauseMs = Math.min(1500, (int) Math.round(cfg.semicolonPauseMs * 1.10));
        }
        return cfg;
    }

    /**
     * Разбирает строку со служебными метками [[v:speaker_id]], [[v:speaker_id:pause_ms]]
     * или [[v:speaker_id:pause_ms:emotion]] на последовательность голосовых блоков.
     */
    private static List<VoiceBlock> parseVoiceBlocks(String rawText, String fallbackSpeaker) {
        List<VoiceBlock> blocks = new ArrayList<>();
        Matcher m = VOICE_TAG_PATTERN.matcher(rawText);
        int cursor = 0;
        String currentSpeaker = (fallbackSpeaker != null && !fallbackSpeaker.isEmpty())
                ? fallbackSpeaker
                : "ru_ekaterina";
        int currentPauseMs = DEFAULT_SPEAKER_SWITCH_PAUSE_MS;
        String currentEmotion = "neutral";

        while (m.find()) {
            String preceding = rawText.substring(cursor, m.start()).trim();
            if (!preceding.isEmpty()) {
                blocks.add(new VoiceBlock(currentSpeaker, preceding, currentPauseMs, currentEmotion));
            }
            currentSpeaker = m.group(1);
            String pauseStr = m.group(2);
            if (pauseStr != null && !pauseStr.isEmpty()) {
                try {
                    currentPauseMs = Integer.parseInt(pauseStr);
                } catch (NumberFormatException ignored) {
                    currentPauseMs = DEFAULT_SPEAKER_SWITCH_PAUSE_MS;
                }
            } else {
                currentPauseMs = DEFAULT_SPEAKER_SWITCH_PAUSE_MS;
            }
            String emoStr = m.group(3);
            currentEmotion = (emoStr != null && !emoStr.isEmpty()) ? emoStr : "neutral";
            cursor = m.end();
        }
        String tail = rawText.substring(cursor).trim();
        if (!tail.isEmpty()) {
            blocks.add(new VoiceBlock(currentSpeaker, tail, currentPauseMs, currentEmotion));
        }
        return blocks;
    }

    /**
     * Выполняет полный цикл подготовки текста (ударения, омографы, знаки препинания, интонация)
     * и синтеза одним диктором (Silero v5 или ONNX VITS) без финального DSP-эквалайзера.
     */
    private float[] synthesizeSingleSpeakerRaw(
            Context ctx,
            String rawText,
            String speakerKey,
            Map<String, String> dictionary,
            RussianStressHelper.PauseConfig pCfg
    ) throws IOException {
        boolean isOnnx = speakerKey != null && speakerKey.startsWith("onnx:");
        long spkId = (!isOnnx && speakerKey != null && SPEAKER_TO_ID.containsKey(speakerKey))
                ? SPEAKER_TO_ID.get(speakerKey)
                : 28L;
        if (!isOnnx) {
            ensureLoaded(ctx);
        }

        // Фиксируем диалоговое тире до prepareForSilero(), так как нормализатор удаляет ведущее тире.
        String normLeadingCheck = rawText.replace('–', '—').trim();
        boolean startsWithDialogueDash = LEADING_DIALOGUE_DASH_PATTERN.matcher(normLeadingCheck).matches()
                || normLeadingCheck.startsWith("- ");

        // Сначала целиком прогоняем фрагмент через омографы и акцентуатор, чтобы контекст
        // («его глаза» vs «нет глаза») не терялся на границах сегментов!
        String fullyPrepared = stressHelper.prepareForSilero(ctx, rawText, dictionary, pCfg);
        if (fullyPrepared.isEmpty()) {
            return new float[0];
        }

        List<SpeechSegment> segments = splitPreparedIntoSegments(fullyPrepared, pCfg, false, startsWithDialogueDash);
        if (segments.isEmpty()) {
            return new float[0];
        }

        boolean hasExclInPara = false;
        for (SpeechSegment seg : segments) {
            if ("excl".equals(seg.intonation) || "excl_quest".equals(seg.intonation)) {
                hasExclInPara = true;
                break;
            }
        }

        List<float[]> audioParts = new ArrayList<>(segments.size());
        List<Integer> preGapList = new ArrayList<>(segments.size());
        List<Integer> postGapList = new ArrayList<>(segments.size());
        int totalSamples = 0;

        for (int i = 0; i < segments.size(); i++) {
            SpeechSegment seg = segments.get(i);
            float[] rawPart;
            if (isOnnx) {
                try {
                    rawPart = OnnxVitsEngine.getInstance().inferPreparedSegment48k(ctx, speakerKey, seg.text);
                } catch (Exception ex) {
                    throw new IOException("Ошибка синтеза ONNX-голоса: " + ex.getMessage(), ex);
                }
            } else {
                rawPart = inferPreparedChunk(seg.text, spkId);
            }
            if (rawPart.length == 0) continue;

            // Обрезаем произвольную краевую тишину модели (для ONNX VITS — с пониженным порогом 0.0012,
            // чтобы не срезать тихие глухие согласные «с», «ф», «х», «щ»), затем накладываем интонацию и фейд.
            float[] trimmed = isOnnx
                    ? trimOuterSilence(rawPart, ONNX_SILENCE_THRESHOLD, ONNX_EDGE_KEEP_START, ONNX_EDGE_KEEP_END)
                    : trimOuterSilence(rawPart, SILENCE_THRESHOLD, EDGE_KEEP_SAMPLES, EDGE_KEEP_SAMPLES);
            if (pCfg.intonationExclAmount > 0 || pCfg.intonationQuestAmount > 0 || pCfg.hasNarrativeContour()) {
                trimmed = VoiceDspProcessor.applySegmentIntonation(
                        trimmed,
                        SAMPLE_RATE,
                        seg.intonation,
                        pCfg.intonationExclAmount,
                        pCfg.intonationQuestAmount,
                        seg.wordCount,
                        hasExclInPara,
                        pCfg.narrativeContourSt,
                        seg.role,
                        seg.whPosNorm,
                        seg.isStandalone
                );
            }
            applyEdgeFade(trimmed, isOnnx ? ONNX_FADE_SAMPLES : FADE_SAMPLES);

            int preGap = (!audioParts.isEmpty() && seg.pauseBeforeMs > 0)
                    ? (int) (SAMPLE_RATE * (seg.pauseBeforeMs / 1000.0))
                    : 0;
            preGapList.add(preGap);
            totalSamples += preGap;

            audioParts.add(trimmed);
            totalSamples += trimmed.length;

            int postGap = 0;
            if (i < segments.size() - 1 && seg.pauseAfterMs > 0) {
                // Вычитаем уже оставленные краевые поля (36 мс у Silero, 48 мс у ONNX), чтобы пауза была точной.
                int edgeReserveMs = isOnnx ? 48 : 36;
                int effectiveMs = Math.max(0, seg.pauseAfterMs - edgeReserveMs);
                postGap = (int) (SAMPLE_RATE * (effectiveMs / 1000.0));
                totalSamples += postGap;
            }
            postGapList.add(postGap);
        }

        if (audioParts.isEmpty()) {
            return new float[0];
        }

        float[] combined;
        if (audioParts.size() == 1 && preGapList.get(0) == 0 && postGapList.get(0) == 0) {
            combined = audioParts.get(0);
        } else {
            combined = new float[totalSamples];
            int pos = 0;
            for (int i = 0; i < audioParts.size(); i++) {
                pos += preGapList.get(i);
                float[] p = audioParts.get(i);
                System.arraycopy(p, 0, combined, pos, p.length);
                pos += p.length + postGapList.get(i);
            }
        }
        // Индивидуальная очистка от звона, дребезжания и сибилянтов для встроенных голосов Silero v5.
        if (!isOnnx && combined.length > 0) {
            combined = VoiceDspProcessor.applySileroVoiceCleanup(combined, SAMPLE_RATE, speakerKey);
        }
        return combined;
    }

    /**
     * Разбивает уже акцентуированный абзац по знакам препинания с определением роли речи
     * (narration / speech / remark), правильного типа интонации и точных пауз (синхронно с backend/intonation.py).
     */
    private static List<SpeechSegment> splitPreparedIntoSegments(
            String prepared,
            RussianStressHelper.PauseConfig pCfg,
            boolean splitOnCommas,
            boolean startsWithDialogueDash
    ) {
        List<SpeechSegment> segments = new ArrayList<>();
        Matcher m = PAUSE_SPLIT_PATTERN.matcher(prepared);
        int cursor = 0;
        StringBuilder pending = new StringBuilder();
        String currentRole = startsWithDialogueDash ? "speech" : "narration";

        while (m.find()) {
            String part = prepared.substring(cursor, m.start()).trim();
            String sep = m.group(1);
            cursor = m.end();

            if (!part.isEmpty()) {
                if (pending.length() > 0) pending.append(' ');
                pending.append(part);
            }

            if (pending.length() == 0) continue;

            String sepTrim = sep.trim();
            boolean hasDash = sepTrim.contains("—") || sepTrim.contains("–");
            String nextRole = currentRole;
            int pauseMs;
            String endPunct;

            if (hasDash) {
                boolean hasPunctBeforeDash = !sepTrim.isEmpty() && ",.!?…:;".indexOf(sepTrim.charAt(0)) >= 0;
                // Тире после «?!»/«!»/«?»/«.»/«:» или внутрифразовое/диалоговое тире.
                if (sepTrim.contains("?!") || sepTrim.contains("!?")) {
                    endPunct = "?!";
                } else if (sepTrim.startsWith("!")) {
                    endPunct = "!";
                } else if (sepTrim.startsWith("?")) {
                    endPunct = "?";
                } else if (sepTrim.startsWith("…") || sepTrim.startsWith("...")) {
                    endPunct = "…";
                } else if (sepTrim.startsWith(".")) {
                    endPunct = ".";
                } else if (sepTrim.startsWith(":") || sepTrim.startsWith(";")) {
                    endPunct = ":";
                } else {
                    endPunct = ",";
                }

                if (!hasPunctBeforeDash) {
                    pauseMs = pCfg.dashPauseMs;
                } else if ("speech".equals(currentRole)) {
                    nextRole = "remark";
                    if ("?".equals(endPunct) || "!".equals(endPunct) || "?!".equals(endPunct)) {
                        pauseMs = Math.max(150, Math.min(250, (int) Math.round(pCfg.dashPauseMs * 0.60)));
                    } else {
                        pauseMs = Math.max(120, Math.min(220, (int) Math.round(pCfg.dashPauseMs * 0.52)));
                    }
                } else if ("remark".equals(currentRole)) {
                    nextRole = "speech";
                    if (".".equals(endPunct) || ":".equals(endPunct) || "…".equals(endPunct)) {
                        pauseMs = Math.max(240, Math.min(400, (int) Math.round(pCfg.dashPauseMs * 0.92)));
                    } else {
                        pauseMs = Math.max(140, Math.min(230, (int) Math.round(pCfg.dashPauseMs * 0.55)));
                    }
                } else if (":".equals(endPunct)) {
                    nextRole = "speech";
                    pauseMs = Math.max(240, Math.min(400, (int) Math.round(pCfg.dashPauseMs * 0.92)));
                } else {
                    pauseMs = pCfg.dashPauseMs;
                }
            } else if (sepTrim.contains("!") && sepTrim.contains("?")) {
                endPunct = "?!";
                pauseMs = pCfg.exclamationPauseMs;
            } else if (sepTrim.contains("!") || sepTrim.contains("?")) {
                endPunct = sepTrim.contains("!") ? "!" : "?";
                pauseMs = pCfg.exclamationPauseMs;
            } else if (sepTrim.startsWith(";") || sepTrim.startsWith(":")) {
                endPunct = ";";
                pauseMs = pCfg.semicolonPauseMs;
            } else if (sepTrim.startsWith(",")) {
                // По умолчанию оставляем запятые внутри предложения (до 180 символов),
                // чтобы и Silero v5, и ONNX VITS плавно интонировали фразу целиком без обрыва тона.
                if (!splitOnCommas && pending.length() < 180) {
                    pending.append(',');
                    continue;
                }
                if (countLetters(pending) < 3 && pCfg.commaPauseMs <= 120) {
                    pending.append(',');
                    continue;
                }
                endPunct = ",";
                pauseMs = pCfg.commaPauseMs;
            } else {
                // Однобуквенные инициалы («А. С. Пушкин») не разрываем паузой точки.
                boolean isEllipsis = sepTrim.contains("…") || sepTrim.contains("...");
                if (!isEllipsis && countLetters(part) <= 1) {
                    pending.append('.');
                    continue;
                }
                // Обычная точка или многоточие между предложениями внутри абзаца.
                endPunct = isEllipsis ? "…" : ".";
                pauseMs = isEllipsis ? Math.max(pCfg.periodPauseMs + 80, 480) : pCfg.periodPauseMs;
                if ("remark".equals(currentRole)) {
                    nextRole = "narration";
                }
            }

            String segText = pending.toString().trim();
            pending.setLength(0);
            if (!segText.isEmpty()) {
                String inton = classifySentenceIntonation(segText, endPunct);
                float whPos = "quest_wh".equals(inton) ? detectWhWordPos(segText) : 0.16f;
                String sileroPunct = "?!".equals(endPunct) ? "?" : endPunct;
                int prePause = (!segments.isEmpty()
                        && ("excl".equals(inton) || "excl_quest".equals(inton))
                        && pCfg.intonationExclAmount >= 25) ? 45 : 0;
                appendSizedSegments(segments, segText, sileroPunct, inton, currentRole, whPos, prePause, pauseMs);
            }
            currentRole = nextRole;
        }

        String tail = prepared.substring(cursor).trim();
        if (!tail.isEmpty()) {
            if (pending.length() > 0) pending.append(' ');
            pending.append(tail);
        }
        if (pending.length() > 0) {
            String lastText = pending.toString().trim();
            String endP;
            String sileroText = lastText;
            if (lastText.endsWith("?!") || lastText.endsWith("!?")) {
                endP = "?!";
                sileroText = lastText.substring(0, lastText.length() - 2) + "?";
            } else if (lastText.endsWith("!")) {
                endP = "!";
            } else if (lastText.endsWith("?")) {
                endP = "?";
            } else if (lastText.endsWith("…") || lastText.endsWith("...")) {
                endP = "…";
            } else {
                char lastCh = lastText.charAt(lastText.length() - 1);
                endP = ".!?…,:;".indexOf(lastCh) >= 0 ? "" : ".";
            }
            String inton = classifySentenceIntonation(lastText, endP);
            float whPos = "quest_wh".equals(inton) ? detectWhWordPos(lastText) : 0.16f;
            int prePause = (!segments.isEmpty()
                    && ("excl".equals(inton) || "excl_quest".equals(inton))
                    && pCfg.intonationExclAmount >= 25) ? 45 : 0;
            String sileroPunct = "?!".equals(endP) ? "" : endP;
            appendSizedSegments(segments, sileroText, sileroPunct, inton, currentRole, whPos, prePause, 0);
        }

        if (segments.size() == 1) {
            SpeechSegment s0 = segments.get(0);
            if ("narration".equals(s0.role) && "plain".equals(s0.intonation) && s0.wordCount <= 4) {
                segments.set(0, new SpeechSegment(
                        s0.text, s0.intonation, s0.role, s0.whPosNorm, true,
                        s0.pauseBeforeMs, s0.pauseAfterMs, s0.wordCount
                ));
            }
        }

        return segments;
    }

    private static boolean isTrueWhWord(String wordRaw) {
        if (wordRaw == null || wordRaw.isEmpty()) return false;
        String w = wordRaw.toLowerCase(RU_LOCALE);
        if (w.indexOf('-') >= 0) {
            String[] parts = w.split("-");
            if (parts.length >= 2) {
                String tail = parts[parts.length - 1];
                if ("то".equals(tail) || "нибудь".equals(tail) || "либо".equals(tail)
                        || "таки".equals(tail) || "ка".equals(tail) || "де".equals(tail)) {
                    return false;
                }
            }
            w = parts[0];
        }
        if (INDEFINITE_WH_WORDS.contains(w)) {
            return false;
        }
        return WH_WORDS.contains(w);
    }

    private static float detectWhWordPos(String text) {
        String cleaned = text.replace("+", "");
        Matcher wm = RU_WORD_PATTERN.matcher(cleaned);
        int textLen = Math.max(1, cleaned.length());
        int idx = 0;
        while (wm.find() && idx < 5) {
            String w = wm.group().toLowerCase(RU_LOCALE);
            if (isTrueWhWord(w)) {
                float norm = wm.start() / (float) textLen;
                return Math.max(0.10f, Math.min(0.55f, norm));
            }
            idx++;
        }
        return -1f;
    }

    /** Определяет интонационный тип реплики (ИК-2 vs ИК-3 для «?», восклицание, удивление, многоточие). */
    private static String classifySentenceIntonation(String text, String endPunct) {
        String ep = endPunct != null ? endPunct.trim() : "";
        if ((ep.contains("!") && ep.contains("?")) || text.endsWith("?!") || text.endsWith("!?")) {
            return "excl_quest";
        }
        if (ep.contains("!") || text.endsWith("!")) {
            return "excl";
        }
        if (ep.contains("?") || text.endsWith("?")) {
            return detectWhWordPos(text) >= 0f ? "quest_wh" : "quest_yesno";
        }
        if (ep.contains("…") || ep.contains("...") || text.endsWith("…") || text.endsWith("...")) {
            return "ellipsis";
        }
        return "plain";
    }

    private static int countWords(String text) {
        Matcher wm = RU_WORD_PATTERN.matcher(text.replace("+", ""));
        int count = 0;
        while (wm.find()) count++;
        return Math.max(1, count);
    }

    private static void appendSizedSegments(
            List<SpeechSegment> out,
            String text,
            String endPunct,
            String intonation,
            String role,
            float whPosNorm,
            int pauseBeforeMs,
            int pauseAfterMs
    ) {
        float safeWh = whPosNorm >= 0f ? whPosNorm : 0.16f;
        if (text.length() <= MAX_CHUNK_CHARS) {
            String withPunct = text;
            if (!endPunct.isEmpty() && !withPunct.endsWith(endPunct)) {
                withPunct = withPunct + endPunct;
            }
            out.add(new SpeechSegment(
                    withPunct, intonation, role, safeWh, false,
                    pauseBeforeMs, pauseAfterMs, countWords(withPunct)
            ));
            return;
        }
        List<String> sub = new ArrayList<>();
        splitOversizedSentence(text, MAX_CHUNK_CHARS, sub);
        for (int i = 0; i < sub.size(); i++) {
            boolean isFirst = (i == 0);
            boolean isLast = (i == sub.size() - 1);
            String s = sub.get(i);
            if (isLast && !endPunct.isEmpty() && !s.endsWith(endPunct)) {
                s = s + endPunct;
            } else if (!isLast && ".!?…,:;".indexOf(s.charAt(s.length() - 1)) < 0) {
                s = s + ",";
            }
            String subInton = isLast ? intonation : ("quest_wh".equals(intonation) && isFirst ? "quest_wh" : "plain");
            out.add(new SpeechSegment(
                    s,
                    subInton,
                    role,
                    safeWh,
                    false,
                    isFirst ? pauseBeforeMs : 0,
                    isLast ? pauseAfterMs : 60,
                    countWords(s)
            ));
        }
    }

    private static int countLetters(CharSequence cs) {
        int count = 0;
        for (int i = 0; i < cs.length(); i++) {
            if (Character.isLetter(cs.charAt(i))) count++;
        }
        return count;
    }

    /** Выполняет прямой инференс одного подготовленного текстового сегмента в ONNX Runtime. */
    private float[] inferPreparedChunk(String prepared, long spkId) {
        // Кодируем текст в последовательность токенов [2, ...ids..., 1] по формату Silero v5.
        long[] tmp = new long[prepared.length() + 2];
        int len = 0;
        boolean hasLetter = false;
        tmp[len++] = 2L;
        for (int i = 0; i < prepared.length(); i++) {
            char ch = prepared.charAt(i);
            Long id = SYMBOL_TO_ID.get(ch);
            if (id != null) {
                tmp[len++] = id;
                if (Character.isLetter(ch)) {
                    hasLetter = true;
                }
            }
        }
        tmp[len++] = 1L;
        // Защищаем модель от вызовов с одной лишь пунктуацией без произносимых букв.
        if (!hasLetter || len <= 2 || ortSession == null || ortEnv == null) {
            return new float[0];
        }

        long[] tokenIds = new long[len];
        System.arraycopy(tmp, 0, tokenIds, 0, len);
        long[] spkArr = new long[]{spkId};

        try (OnnxTensor textTensor = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(tokenIds), new long[]{1, len});
             OnnxTensor spkTensor = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(spkArr), new long[]{1})) {
            Map<String, OnnxTensor> inputs = new HashMap<>(2);
            inputs.put("sequence", textTensor);
            inputs.put("speaker_ids", spkTensor);
            try (OrtSession.Result result = ortSession.run(inputs)) {
                Object val = result.get(0).getValue();
                if (val instanceof float[][]) {
                    float[][] arr2d = (float[][]) val;
                    return arr2d.length > 0 && arr2d[0] != null ? arr2d[0] : new float[0];
                }
                if (val instanceof float[]) {
                    return (float[]) val;
                }
                return new float[0];
            }
        } catch (OrtException e) {
            throw new RuntimeException("Ошибка инференса Silero ONNX: " + e.getMessage(), e);
        }
    }

    /**
     * Обрезает избыточную ведущую и завершающую тишину синтезированного сегмента,
     * оставляя заданный запас с каждой стороны (для точного контроля пауз и сохранения атаки согласных).
     */
    private static float[] trimOuterSilence(
            float[] samples,
            float threshold,
            int keepStartSamples,
            int keepEndSamples
    ) {
        int n = samples.length;
        if (n <= keepStartSamples + keepEndSamples) return samples;

        int firstVoice = 0;
        while (firstVoice < n && Math.abs(samples[firstVoice]) < threshold) {
            firstVoice++;
        }
        if (firstVoice >= n) return samples;

        int lastVoice = n - 1;
        while (lastVoice > firstVoice && Math.abs(samples[lastVoice]) < threshold) {
            lastVoice--;
        }

        int start = Math.max(0, firstVoice - keepStartSamples);
        int end = Math.min(n, lastVoice + 1 + keepEndSamples);
        if (start == 0 && end == n) return samples;

        float[] trimmed = new float[end - start];
        System.arraycopy(samples, start, trimmed, 0, trimmed.length);
        return trimmed;
    }

    /**
     * Разбивает длинный абзац на предложения/фразы не длиннее maxChars (для потокового старта).
     * При наличии голосовых меток [[v:speaker_id]] сохраняет активную метку для каждого чанка.
     */
    public static List<String> splitIntoChunks(String rawText, int maxChars) {
        List<String> result = new ArrayList<>();
        if (rawText == null) return result;
        String trimmed = rawText.replaceAll("\\s+", " ").trim();
        if (trimmed.isEmpty()) return result;

        // Для размеченных абзацев аудиоспектакля разбиваем каждый голосовой блок отдельно,
        // сохраняя его префикс [[v:speaker:pause]], чтобы голос не терялся при потоковом старте.
        if (trimmed.contains("[[v:")) {
            List<VoiceBlock> blocks = parseVoiceBlocks(trimmed, "ru_ekaterina");
            if (!blocks.isEmpty()) {
                for (VoiceBlock b : blocks) {
                    String prefix = "[[v:" + b.speaker + ":" + b.switchPauseMs + "]]";
                    if (b.text.length() <= maxChars) {
                        result.add(prefix + b.text);
                    } else {
                        List<String> subChunks = splitPlainIntoChunks(b.text, maxChars);
                        for (String sc : subChunks) {
                            result.add(prefix + sc);
                        }
                    }
                }
                return result;
            }
        }

        return splitPlainIntoChunks(trimmed, maxChars);
    }

    private static List<String> splitPlainIntoChunks(String trimmed, int maxChars) {
        List<String> result = new ArrayList<>();
        if (trimmed.length() <= maxChars) {
            result.add(trimmed);
            return result;
        }

        String[] sentences = SENTENCE_SPLIT_PATTERN.split(trimmed);
        StringBuilder current = new StringBuilder();
        for (String sent : sentences) {
            String s = sent.trim();
            if (s.isEmpty()) continue;

            if (s.length() > maxChars) {
                if (current.length() > 0) {
                    result.add(current.toString().trim());
                    current.setLength(0);
                }
                splitOversizedSentence(s, maxChars, result);
                continue;
            }

            if (current.length() > 0 && current.length() + 1 + s.length() > maxChars) {
                result.add(current.toString().trim());
                current.setLength(0);
            }
            if (current.length() > 0) current.append(' ');
            current.append(s);
        }
        if (current.length() > 0) {
            result.add(current.toString().trim());
        }
        return result;
    }

    private static void splitOversizedSentence(String sentence, int maxChars, List<String> out) {
        int start = 0;
        int n = sentence.length();
        while (start < n) {
            int limit = Math.min(n, start + maxChars);
            if (limit == n) {
                out.add(sentence.substring(start).trim());
                break;
            }
            int cut = findBestCut(sentence, start, limit);
            String piece = sentence.substring(start, cut).trim();
            if (!piece.isEmpty()) out.add(piece);
            start = cut;
            while (start < n && sentence.charAt(start) == ' ') start++;
        }
    }

    private static int findBestCut(String s, int start, int limit) {
        int minPos = start + Math.max(40, (limit - start) / 2);
        for (int i = limit; i >= minPos; i--) {
            char c = s.charAt(i - 1);
            if (c == '—' || c == ';' || c == ':' || c == ',') {
                return i;
            }
        }
        for (int i = limit; i >= minPos; i--) {
            if (s.charAt(i - 1) == ' ') return i;
        }
        return limit;
    }

    private static void applyEdgeFade(float[] samples, int fadeLen) {
        int n = Math.min(fadeLen, samples.length / 4);
        if (n <= 1) return;
        for (int i = 0; i < n; i++) {
            float gain = i / (float) n;
            samples[i] *= gain;
            samples[samples.length - 1 - i] *= gain;
        }
    }
}
