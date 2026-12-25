package ru.reederfb.app;

import android.content.Context;
import android.util.Log;
import java.io.BufferedInputStream;
import java.io.BufferedReader;
import java.io.DataInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.json.JSONArray;
import org.json.JSONObject;

/**
 * Полноценный офлайн-акцентуатор и ёфикатор русского языка для Android,
 * побитово воспроизводящий нейросетевую модель silero-stress AccentorNgram (MIT).
 *
 * Состав локальных активов (~1.93 МБ суммарно):
 * 1. assets/models/ru_accentor_weights.bin.gz — int8-эмбеддинги FastText (126 523 x 16)
 *    и две 4-слойные нейросети MLP (классификатор ударений stress_clf + ёфикатор yo_clf).
 * 2. assets/models/ru_accentor_vocab.txt.gz — словарь символьных n-грамм (126 523 записей).
 * 3. assets/models/ru_stress_dict.tsv.gz — таблица 19 660 слов-исключений с позициями ударения и «ё».
 */
public final class RussianStressHelper {

    private static final String VOWELS = "аоуыэиеяёю";
    private static final Locale RU_LOCALE = new Locale("ru", "RU");
    private static final Pattern WORD_PATTERN = Pattern.compile("[А-Яа-яЁё+\\-]+");
    private static final Pattern NUMBER_PATTERN = Pattern.compile("\\b\\d{1,6}\\b");
    private static final Pattern CLAUSE_BREAK_PATTERN = Pattern.compile("[.,!?;:()\\[\\]«»\"—–\\n\\r]");
    private static final Pattern SENTENCE_END_PATTERN = Pattern.compile("[.!?…\\n\\r]");
    private static final Set<String> BRIDGE_PREPOSITIONS = new HashSet<>(Arrays.asList(
            "от", "из", "для", "до", "к", "у", "в", "во", "на", "с", "со", "по", "за", "о", "об", "при", "под", "над"
    ));
    private static final Set<String> TITLE_MARKERS = new HashSet<>(Arrays.asList(
            "господин", "господина", "господину", "господином", "госпожа", "госпожи", "госпоже", "госпожу",
            "товарищ", "товарища", "гражданин", "гражданка", "мистер", "мистера", "миссис", "мисс",
            "сэр", "сэра", "леди", "лорд", "лорда", "герцог", "герцога", "барон", "барона", "баронесса",
            "князь", "князя", "княгиня", "граф", "графа", "графиня", "доктор", "доктора", "профессор",
            "профессора", "академик", "инспектор", "инспектора", "комиссар", "детектив", "капитан",
            "капитана", "майор", "майора", "подполковник", "полковник", "полковника", "генерал", "генерала",
            "лейтенант", "сержант", "старшина", "адмирал", "маршал", "отец", "отца", "брат", "дядя", "тётя",
            "тетя", "дед", "пан", "пани", "дон", "сеньор", "месье", "мадам", "мадемуазель", "фрау", "герр"
    ));
    private static final String[] FIRST_NAME_STEMS = new String[]{
            "иван", "серге", "александр", "дмитри", "андре", "алексе", "михаил", "никола", "петр", "пётр",
            "павл", "павел", "владимир", "виктор", "евгени", "роман", "игор", "олег", "максим", "борис",
            "васили", "григори", "федор", "фёдор", "константин", "антон", "денис", "артем", "артём",
            "кирилл", "юри", "валери", "витали", "георги", "иль", "леонид", "степан", "тимофе", "яков",
            "вадим", "станислав", "вячеслав", "ярослав", "руслан", "тимур", "эдуард", "аркади",
            "семён", "семен", "матве", "никит", "даниил", "данил", "егор", "глеб", "филипп",
            "анн", "елен", "мари", "ольг", "наталь", "натали", "татьян", "ирин", "светлан", "екатерин",
            "вер", "надежд", "любов", "софь", "софи", "дарь", "алис", "полин", "юли", "галин", "ларис",
            "марин", "людмил", "валентин", "тамар", "нин", "алл", "инн", "ксен", "оксан", "диан",
            "анастаси", "варвар", "лиди", "раис", "кристин", "марф",
            "гарри", "шерлок", "эраст", "джон", "джейн", "артур", "генри", "чарльз", "уильям", "роберт",
            "джеймс", "томас", "ричард", "эдвард", "фред", "джордж", "дэвид", "майкл", "питер", "пол"
    };
    private static final Pattern ROMAN_CHAPTER = Pattern.compile(
            "(?<![А-Яа-яЁёA-Za-z])(глава|часть|том|книга)\\s+([IVX]{1,5})(?![А-Яа-яЁёA-Za-z])",
            Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CASE
    );

    /** Пользовательские задержки на знаках препинания и выразительность интонации (синхронны с эквалайзером). */
    public static final class PauseConfig {
        public int periodPauseMs = 460;
        public int commaPauseMs = 200;
        public int dashPauseMs = 320;
        public int exclamationPauseMs = 480;
        public int semicolonPauseMs = 280;
        public int intonationExclAmount = 65;
        public int intonationQuestAmount = 65;
        /** 5-точечный интонационный контур повествовательных фраз в полутонах (из профиля диктора). */
        public float[] narrativeContourSt = new float[]{0f, 0f, 0f, 0f, 0f};

        public PauseConfig() {}

        public PauseConfig(int period, int comma, int dash, int excl, int semi, int intonExcl, int intonQuest) {
            this(period, comma, dash, excl, semi, intonExcl, intonQuest, null);
        }

        public PauseConfig(
                int period,
                int comma,
                int dash,
                int excl,
                int semi,
                int intonExcl,
                int intonQuest,
                float[] narrativeContour
        ) {
            this.periodPauseMs = Math.max(0, period);
            this.commaPauseMs = Math.max(0, comma);
            this.dashPauseMs = Math.max(0, dash);
            this.exclamationPauseMs = Math.max(0, excl);
            this.semicolonPauseMs = Math.max(0, semi);
            this.intonationExclAmount = Math.max(0, Math.min(100, intonExcl));
            this.intonationQuestAmount = Math.max(0, Math.min(100, intonQuest));
            if (narrativeContour != null && narrativeContour.length == 5) {
                this.narrativeContourSt = new float[5];
                for (int i = 0; i < 5; i++) {
                    this.narrativeContourSt[i] = Math.max(-1.8f, Math.min(1.8f, narrativeContour[i]));
                }
            }
        }

        public boolean hasNarrativeContour() {
            if (narrativeContourSt == null || narrativeContourSt.length != 5) return false;
            for (float v : narrativeContourSt) {
                if (Math.abs(v) >= 0.08f) return true;
            }
            return false;
        }

        public PauseConfig copy() {
            return new PauseConfig(
                    periodPauseMs,
                    commaPauseMs,
                    dashPauseMs,
                    exclamationPauseMs,
                    semicolonPauseMs,
                    intonationExclAmount,
                    intonationQuestAmount,
                    narrativeContourSt
            );
        }
    }

    /** Источник потоков файлов модели (для работы как из Android assets, так и в JVM-тестах). */
    public interface StreamOpener {
        InputStream open(String relativeName) throws IOException;
    }

    /** Один полносвязный слой MLP (y = W * x + b). */
    private static final class LinearLayer {
        final int outDim;
        final int inDim;
        final float[] weight;
        final float[] bias;

        LinearLayer(int outDim, int inDim, float[] weight, float[] bias) {
            this.outDim = outDim;
            this.inDim = inDim;
            this.weight = weight;
            this.bias = bias;
        }
    }

    /** Запись словаря исключений: позиция ударения, «ё» (-1 если нет) и опциональные индексы «е» -> «э». */
    private static final class ExceptionEntry {
        final int stressPos;
        final int yoPos;
        final int[] ehPositions;

        ExceptionEntry(int stressPos, int yoPos, int[] ehPositions) {
            this.stressPos = stressPos;
            this.yoPos = yoPos;
            this.ehPositions = ehPositions;
        }
    }

    /** Контекстное правило разрешения омографа по соседним словам/окончаниям. */
    private static final class HomographRule {
        final String stressed;
        final Set<String> prevWords;
        final List<String> prevSuffixes;
        final Set<String> prevExclude;
        final Set<String> nextWords;
        final List<String> nextSuffixes;
        final Set<String> nextExclude;

        HomographRule(
                String stressed,
                Set<String> prevWords,
                List<String> prevSuffixes,
                Set<String> prevExclude,
                Set<String> nextWords,
                List<String> nextSuffixes,
                Set<String> nextExclude
        ) {
            this.stressed = stressed;
            this.prevWords = prevWords;
            this.prevSuffixes = prevSuffixes;
            this.prevExclude = prevExclude;
            this.nextWords = nextWords;
            this.nextSuffixes = nextSuffixes;
            this.nextExclude = nextExclude;
        }
    }

    /** Запись контекстного омографа: вариант по умолчанию и список правил. */
    private static final class HomographEntry {
        final String defaultForm;
        final List<HomographRule> rules;

        HomographEntry(String defaultForm, List<HomographRule> rules) {
            this.defaultForm = defaultForm;
            this.rules = rules;
        }
    }

    /** Развёрнутая словоформа из общего словаря имён и фамилий (ru_surnames.tsv). */
    private static final class SurnameForm {
        final String silero;
        final boolean requireCap;

        SurnameForm(String silero, boolean requireCap) {
            this.silero = silero;
            this.requireCap = requireCap;
        }
    }

    /** Относительный путь персонального словаря фамилий во внутренней памяти Android (filesDir). */
    public static final String USER_SURNAMES_REL_PATH = "models/user_surnames.tsv";

    /** Результат предпросмотра актуального ударения для слова из сканера книги. */
    public static final class WordPreviewResult {
        public final String silero;
        public final boolean inBase;
        public final boolean inPersonal;

        public WordPreviewResult(String silero, boolean inBase, boolean inPersonal) {
            this.silero = silero;
            this.inBase = inBase;
            this.inPersonal = inPersonal;
        }
    }

    private final Map<String, ExceptionEntry> exceptions = new HashMap<>(24000);
    private final Map<String, HomographEntry> homographs = new HashMap<>(64);
    private final Map<String, SurnameForm> baseSurnameForms = new HashMap<>(4096);
    // Персональный слой фамилий пользователя (перезагружается на лету без пересборки APK).
    private volatile Map<String, SurnameForm> userSurnameForms = Collections.emptyMap();
    private final Map<String, Integer> ngramDict = new HashMap<>(170000);

    private float embScale = 1.0f;
    private float embZeroPoint = 0.0f;
    private int embDim = 16;
    private byte[] embTable = null;
    private int unkIndex = 0;

    private LinearLayer[] stressLayers = null;
    private LinearLayer[] yoLayers = null;

    private volatile boolean loaded = false;

    /** Загружает нейросетевые веса, базовые словари из assets и персональный слой фамилий из filesDir. */
    public synchronized void ensureLoaded(Context ctx) {
        if (!loaded) {
            ensureLoadedFrom(name -> ctx.getAssets().open("models/" + name));
            reloadUserSurnames(ctx);
        }
    }

    /** Перечитывает персональный словарь фамилий из filesDir/models/user_surnames.tsv на лету. */
    public synchronized void reloadUserSurnames(Context ctx) {
        if (ctx == null) return;
        File userFile = new File(ctx.getFilesDir(), USER_SURNAMES_REL_PATH);
        if (!userFile.isFile()) {
            this.userSurnameForms = Collections.emptyMap();
            return;
        }
        Map<String, SurnameForm> fresh = new HashMap<>(256);
        try (BufferedReader br = new BufferedReader(new InputStreamReader(
                new BufferedInputStream(new FileInputStream(userFile)),
                StandardCharsets.UTF_8
        ))) {
            loadSurnameStreamInto(br, fresh);
            this.userSurnameForms = fresh;
            safeLogInfo("Загружен персональный словарь фамилий: forms=" + fresh.size());
        } catch (Exception ex) {
            safeLogError("Ошибка загрузки персонального словаря user_surnames.tsv: " + ex.getMessage());
        }
    }

    /** Возвращает актуальное ударение Silero для одного слова с указанием источника (персональный/базовый). */
    public WordPreviewResult previewWord(Context ctx, String word, Map<String, String> userDict) {
        ensureLoaded(ctx);
        if (word == null) {
            return new WordPreviewResult("", false, false);
        }
        String clean = word.trim().toLowerCase(RU_LOCALE).replaceAll("[^а-яё]", "");
        if (clean.isEmpty()) {
            return new WordPreviewResult("", false, false);
        }
        Map<String, SurnameForm> userMap = this.userSurnameForms;
        SurnameForm uHit = userMap.get(clean);
        SurnameForm bHit = baseSurnameForms.get(clean);
        if (uHit != null) {
            return new WordPreviewResult(uHit.silero, bHit != null, true);
        }
        if (bHit != null) {
            return new WordPreviewResult(bHit.silero, true, false);
        }
        // Вызываем полный пайплайн в контексте с заглавной буквой, чтобы оценить реальное произношение.
        String capWord = clean.substring(0, 1).toUpperCase(RU_LOCALE) + clean.substring(1);
        String prepared = prepareLoadedText("сказал " + capWord, userDict, null);
        String trimmed = prepared.replaceAll("[.!?,;:…]+$", "").trim();
        int lastSpace = trimmed.lastIndexOf(' ');
        String lastTok = lastSpace >= 0 ? trimmed.substring(lastSpace + 1) : trimmed;
        return new WordPreviewResult(lastTok.isEmpty() ? clean : lastTok, false, false);
    }

    /** Универсальная загрузка из произвольного StreamOpener (Android assets или диск). */
    public synchronized void ensureLoadedFrom(StreamOpener opener) {
        if (loaded) return;

        // 1. Загружаем словарь 19 660 слов-исключений (ударение + позиция «ё»).
        // Файлы хранятся в assets без суффикса .gz, чтобы AAPT2 не искажал их имена.
        try (BufferedReader br = new BufferedReader(new InputStreamReader(
                new BufferedInputStream(opener.open("ru_stress_dict.tsv")),
                StandardCharsets.UTF_8
        ))) {
            String line;
            while ((line = br.readLine()) != null) {
                String[] parts = line.split("\t");
                if (parts.length >= 2) {
                    int sIdx = Integer.parseInt(parts[1].trim());
                    int yIdx = parts.length >= 3 ? Integer.parseInt(parts[2].trim()) : -1;
                    int[] ehPos = parts.length >= 4 ? parseEhPositions(parts[3]) : null;
                    exceptions.put(parts[0], new ExceptionEntry(sIdx, yIdx, ehPos));
                }
            }
        } catch (Exception ex) {
            safeLogError("Ошибка загрузки ru_stress_dict.tsv: " + ex.getMessage());
        }

        // 2. Загружаем упорядоченный словарь 126 523 символьных n-грамм FastText.
        try (BufferedReader br = new BufferedReader(new InputStreamReader(
                new BufferedInputStream(opener.open("ru_accentor_vocab.txt")),
                StandardCharsets.UTF_8
        ))) {
            String line;
            int idx = 0;
            while ((line = br.readLine()) != null) {
                ngramDict.put(line, idx);
                idx++;
            }
            Integer unk = ngramDict.get("UNK");
            unkIndex = unk != null ? unk : 0;
        } catch (Exception ex) {
            safeLogError("Ошибка загрузки ru_accentor_vocab.txt: " + ex.getMessage());
        }

        // 3. Загружаем квантованные int8-эмбеддинги и 4-слойные MLP (stress_clf и yo_clf).
        try (DataInputStream dis = new DataInputStream(
                new BufferedInputStream(opener.open("ru_accentor_weights.bin"))
        )) {
            embScale = dis.readFloat();
            embZeroPoint = dis.readFloat();
            int numEmb = dis.readInt();
            embDim = dis.readInt();
            embTable = new byte[numEmb * embDim];
            dis.readFully(embTable);

            stressLayers = readMlp(dis);
            yoLayers = readMlp(dis);
        } catch (Exception ex) {
            embTable = null;
            stressLayers = null;
            yoLayers = null;
            safeLogError("Ошибка загрузки ru_accentor_weights.bin: " + ex.getMessage());
        }

        // 4. Загружаем общий контекстный словарь омографов (ru_homographs.json).
        try (BufferedReader br = new BufferedReader(new InputStreamReader(
                new BufferedInputStream(opener.open("ru_homographs.json")),
                StandardCharsets.UTF_8
        ))) {
            StringBuilder jsonBuf = new StringBuilder();
            String line;
            while ((line = br.readLine()) != null) {
                jsonBuf.append(line).append('\n');
            }
            JSONArray arr = new JSONArray(jsonBuf.toString());
            for (int i = 0; i < arr.length(); i++) {
                JSONObject obj = arr.optJSONObject(i);
                if (obj == null) continue;
                String word = obj.optString("word", "").trim().toLowerCase(RU_LOCALE);
                String defForm = obj.optString("default", "").trim().toLowerCase(RU_LOCALE);
                if (word.isEmpty() || defForm.isEmpty()) continue;

                List<HomographRule> rules = new ArrayList<>();
                JSONArray rArr = obj.optJSONArray("rules");
                if (rArr != null) {
                    for (int j = 0; j < rArr.length(); j++) {
                        JSONObject ro = rArr.optJSONObject(j);
                        if (ro == null) continue;
                        String stressed = ro.optString("stressed", "").trim().toLowerCase(RU_LOCALE);
                        if (stressed.isEmpty()) continue;
                        rules.add(new HomographRule(
                                stressed,
                                readJsonStringSet(ro.optJSONArray("prev_words")),
                                readJsonStringList(ro.optJSONArray("prev_suffixes")),
                                readJsonStringSet(ro.optJSONArray("prev_exclude")),
                                readJsonStringSet(ro.optJSONArray("next_words")),
                                readJsonStringList(ro.optJSONArray("next_suffixes")),
                                readJsonStringSet(ro.optJSONArray("next_exclude"))
                        ));
                    }
                }
                homographs.put(word, new HomographEntry(defForm, rules));
            }
        } catch (Exception ex) {
            safeLogError("Контекстный словарь ru_homographs.json не загружен: " + ex.getMessage());
        }

        // 5. Загружаем общий словарь имён и фамилий с автосклонением (ru_surnames.tsv).
        try (BufferedReader br = new BufferedReader(new InputStreamReader(
                new BufferedInputStream(opener.open("ru_surnames.tsv")),
                StandardCharsets.UTF_8
        ))) {
            loadSurnameStreamInto(br, baseSurnameForms);
        } catch (Exception ex) {
            safeLogError("Словарь фамилий ru_surnames.tsv не загружен: " + ex.getMessage());
        }

        safeLogInfo("Загружен акцентуатор: exceptions=" + exceptions.size()
                + ", homographs=" + homographs.size()
                + ", baseSurnameForms=" + baseSurnameForms.size()
                + ", ngrams=" + ngramDict.size()
                + ", neuralReady=" + (embTable != null && stressLayers != null));
        loaded = true;
    }

    /** Разбирает TSV-поток словаря фамилий и разворачивает падежные формы в целевую карту. */
    private void loadSurnameStreamInto(BufferedReader br, Map<String, SurnameForm> target) throws IOException {
        String line;
        while ((line = br.readLine()) != null) {
            if (line.isEmpty() || line.startsWith("#")) continue;
            String[] parts = line.split("\t");
            if (parts.length < 2) continue;
            try {
                String lemma = parts[0].trim().toLowerCase(RU_LOCALE);
                if (lemma.isEmpty()) continue;
                int sIdx = Integer.parseInt(parts[1].trim());
                int yIdx = parts.length >= 3 ? Integer.parseInt(parts[2].trim()) : -1;
                String decl = parts.length >= 4 ? parts[3].trim().toLowerCase(Locale.ROOT) : "ov";
                boolean reqCap = parts.length >= 5 && "cap".equalsIgnoreCase(parts[4].trim());
                int[] ehPos = parts.length >= 6 ? parseEhPositions(parts[5]) : null;
                expandSurnameFormsInto(target, lemma, sIdx, yIdx, decl, reqCap, ehPos);
            } catch (NumberFormatException ignored) {
                // Пропускаем повреждённые строки, не прерывая загрузку остальных фамилий.
            }
        }
    }

    /** Разбирает список индексов замены «е» -> «э» из колонки TSV («1,3»). */
    public static int[] parseEhPositions(String raw) {
        if (raw == null) return null;
        String trimmed = raw.trim();
        if (trimmed.isEmpty() || "-1".equals(trimmed)) return null;
        String[] chunks = trimmed.split(",");
        int[] tmp = new int[chunks.length];
        int count = 0;
        for (String ch : chunks) {
            String s = ch.trim();
            if (s.isEmpty() || "-1".equals(s)) continue;
            try {
                int idx = Integer.parseInt(s);
                if (idx >= 0) tmp[count++] = idx;
            } catch (NumberFormatException ignored) {}
        }
        if (count == 0) return null;
        return count == tmp.length ? tmp : Arrays.copyOf(tmp, count);
    }

    /** Заменяет указанные индексы буквы «е» на «э» (твёрдый согласный для Silero v5). */
    private static String applyEhPositions(String word, int[] ehPos) {
        if (ehPos == null || ehPos.length == 0 || word == null || word.isEmpty()) return word;
        char[] chars = word.toCharArray();
        for (int p : ehPos) {
            if (p >= 0 && p < chars.length && chars[p] == 'е') {
                chars[p] = 'э';
            }
        }
        return new String(chars);
    }

    /** Оставляет только индексы «е» -> «э», лежащие внутри обрезанной основы слова. */
    private static int[] filterEhByLimit(int[] ehPos, int limit) {
        if (ehPos == null || ehPos.length == 0) return null;
        int[] tmp = new int[ehPos.length];
        int count = 0;
        for (int p : ehPos) {
            if (p >= 0 && p < limit) tmp[count++] = p;
        }
        return count == 0 ? null : (count == tmp.length ? tmp : Arrays.copyOf(tmp, count));
    }

    private static void safeLogInfo(String msg) {
        try { Log.i("reederFB_Stress", msg); } catch (Throwable ignored) {}
    }

    private static void safeLogError(String msg) {
        try { Log.e("reederFB_Stress", msg); } catch (Throwable ignored) {}
    }

    private static LinearLayer[] readMlp(DataInputStream dis) throws IOException {
        int count = dis.readInt();
        LinearLayer[] layers = new LinearLayer[count];
        for (int i = 0; i < count; i++) {
            int outDim = dis.readInt();
            int inDim = dis.readInt();
            float[] w = new float[outDim * inDim];
            for (int k = 0; k < w.length; k++) {
                w[k] = dis.readFloat();
            }
            float[] b = new float[outDim];
            for (int k = 0; k < b.length; k++) {
                b[k] = dis.readFloat();
            }
            layers[i] = new LinearLayer(outDim, inDim, w, b);
        }
        return layers;
    }

    /** Подготавливает русский книжный абзац к точному озвучиванию в Silero v5 JIT. */
    public String prepareForSilero(Context ctx, String rawText, Map<String, String> userDict) {
        return prepareForSilero(ctx, rawText, userDict, null);
    }

    /** Подготавливает русский книжный абзац с учётом пользовательских задержек на знаках препинания. */
    public String prepareForSilero(
            Context ctx,
            String rawText,
            Map<String, String> userDict,
            PauseConfig pauses
    ) {
        ensureLoaded(ctx);
        return prepareLoadedText(rawText, userDict, pauses);
    }

    /** Основной конвейер нормализации (требует предварительного вызова ensureLoaded/ensureLoadedFrom). */
    public String prepareLoadedText(String rawText, Map<String, String> userDict) {
        return prepareLoadedText(rawText, userDict, null);
    }

    /** Основной конвейер нормализации с настраиваемыми паузами на знаках препинания. */
    public String prepareLoadedText(String rawText, Map<String, String> userDict, PauseConfig pauses) {
        PauseConfig pCfg = pauses != null ? pauses : new PauseConfig();
        if (rawText == null) return "";
        String text = rawText.replaceAll("\\s+", " ").trim();
        if (text.isEmpty()) return "";

        text = text.replace("«", "").replace("»", "").replace("„", "").replace("“", "").replace("”", "").replace("*", "");
        // Нормализуем любые варианты тире (слитные «слово—слово», «,—», « - ») в единое « — ».
        text = text.replaceAll("(?<=[А-Яа-яЁёA-Za-z0-9.,!?…;:])[—–](?=[А-Яа-яЁёA-Za-z0-9])", " — ");
        text = text.replaceAll("(?<=[А-Яа-яЁёA-Za-z0-9.,!?…;:])[—–]\\s+", " — ");
        text = text.replaceAll("\\s+[—–](?=[А-Яа-яЁёA-Za-z0-9])", " — ");
        text = text.replaceAll("(^|\\s)[–—-]\\s+", "$1— ");

        // Переводим римские номера глав («Глава IV» -> «Глава 4»).
        Matcher romM = ROMAN_CHAPTER.matcher(text);
        StringBuffer romBuf = new StringBuffer();
        while (romM.find()) {
            int rVal = romanToInt(romM.group(2));
            if (rVal > 0) {
                romM.appendReplacement(romBuf, Matcher.quoteReplacement(romM.group(1) + " " + rVal));
            }
        }
        romM.appendTail(romBuf);
        text = romBuf.toString();

        text = text.replaceAll("(?<=[А-Яа-яЁёA-Za-z])[-–—](?=\\d)", " ");
        text = text.replaceAll("(?<=\\d)[-–—](?=[А-Яа-яЁёA-Za-z])", " ");

        // Применяем пользовательский словарь произношения, отсортированный по убыванию длины ключа,
        // чтобы многословные фразы («нет глаза») всегда срабатывали раньше одиночных слов («глаза»).
        if (userDict != null && !userDict.isEmpty()) {
            List<String> sortedKeys = new ArrayList<>(userDict.keySet());
            Collections.sort(sortedKeys, (a, b) -> Integer.compare(
                    b != null ? b.length() : 0,
                    a != null ? a.length() : 0
            ));
            for (String key : sortedKeys) {
                String val = userDict.get(key);
                if (key == null || key.isEmpty() || val == null || val.isEmpty()) continue;
                int flags = key.equals(key.toUpperCase(Locale.ROOT)) ? 0 : Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CASE;
                Pattern p = Pattern.compile("(?<![А-Яа-яЁёA-Za-z0-9_])" + Pattern.quote(key) + "(?![А-Яа-яЁёA-Za-z0-9_])", flags);
                text = p.matcher(text).replaceAll(Matcher.quoteReplacement(val));
            }
        }

        // Преобразуем числа в русские числительные.
        Matcher numM = NUMBER_PATTERN.matcher(text);
        StringBuffer numBuf = new StringBuffer();
        while (numM.find()) {
            int val = Integer.parseInt(numM.group());
            numM.appendReplacement(numBuf, Matcher.quoteReplacement(numberToRussian(val)));
        }
        numM.appendTail(numBuf);
        text = numBuf.toString();

        // Применяем общий словарь фамилий и имён ДО приведения к нижнему регистру,
        // чтобы различать омонимы вроде «Сергей В+олков» vs «стая волк+ов».
        text = applySurnames(text);

        // Разрешаем контекстные омографы («его глаз+а» vs «нет гл+аза») до пословной акцентуации.
        text = applyHomographs(text);

        // Проставляем ударения и восстанавливаем «ё» для каждого русского слова.
        Matcher wm = WORD_PATTERN.matcher(text);
        StringBuffer out = new StringBuffer();
        while (wm.find()) {
            String token = wm.group();
            wm.appendReplacement(out, Matcher.quoteReplacement(accentuateToken(token)));
        }
        wm.appendTail(out);

        String result = out.toString().toLowerCase(RU_LOCALE).trim();
        // Убираем диалоговое тире в начале сегмента и лишние пробелы.
        result = result.replaceAll("^\\s*[—–]\\s+", "");
        result = result.replaceAll("\\s+", " ").trim();
        // Если после очистки не осталось ни одной буквы или цифры («.», «...», «—»), возвращаем пустую строку.
        boolean hasLetterOrDigit = false;
        for (int i = 0; i < result.length(); i++) {
            if (Character.isLetterOrDigit(result.charAt(i))) {
                hasLetterOrDigit = true;
                break;
            }
        }
        if (!hasLetterOrDigit) {
            return "";
        }
        // Сохраняем конечную запятую/двоеточие/точку с запятой, чтобы модель Silero
        // выдерживала естественную незавершённую интонацию перед PCM-паузой.
        if (".!?…,;:".indexOf(result.charAt(result.length() - 1)) < 0) {
            result = result + ".";
        }
        return result;
    }

    /** Разворачивает основу фамилии/имени во все падежные формы (идентично backend/surnames.py). */
    private void expandSurnameFormsInto(
            Map<String, SurnameForm> target,
            String lemma,
            int sIdx,
            int yIdx,
            String decl,
            boolean reqCap,
            int[] ehPos
    ) {
        addSurnameFormInto(target, lemma, sIdx, yIdx, reqCap, ehPos, true);
        if ("none".equals(decl)) return;

        if ("ov".equals(decl) || "in".equals(decl)) {
            for (String suf : new String[]{"а", "у", "ым", "е", "ой", "ы", "ых", "ыми"}) {
                addSurnameFormInto(target, lemma + suf, sIdx, yIdx, reqCap, ehPos, false);
            }
        } else if ("skiy".equals(decl) && lemma.length() >= 4 && (lemma.endsWith("ий") || lemma.endsWith("ый"))) {
            String stem = lemma.substring(0, lemma.length() - 2);
            int effS = sIdx < stem.length() ? sIdx : stem.length();
            int effY = yIdx < stem.length() ? yIdx : -1;
            int[] effEh = filterEhByLimit(ehPos, stem.length());
            for (String suf : new String[]{"ий", "ого", "ому", "им", "ом", "ая", "ой", "ую", "ие", "их", "ими"}) {
                addSurnameFormInto(target, stem + suf, effS, effY, reqCap, effEh, false);
            }
        } else if ("oy".equals(decl) && lemma.length() >= 4 && lemma.endsWith("ой")) {
            String stem = lemma.substring(0, lemma.length() - 2);
            boolean stressOnEnd = sIdx >= stem.length();
            int effY = yIdx < stem.length() ? yIdx : -1;
            int[] effEh = filterEhByLimit(ehPos, stem.length());
            for (String suf : new String[]{"ой", "ого", "ому", "ым", "ом", "ая", "ую", "ые", "ых", "ыми"}) {
                int effS = stressOnEnd ? stem.length() : sIdx;
                addSurnameFormInto(target, stem + suf, effS, effY, reqCap, effEh, false);
            }
        } else if ("masc".equals(decl)) {
            for (String suf : new String[]{"а", "у", "ом", "ем", "е", "ы", "ов", "ам", "ами", "ах"}) {
                addSurnameFormInto(target, lemma + suf, sIdx, yIdx, reqCap, ehPos, false);
            }
        } else if ("fem".equals(decl) && lemma.length() >= 3 && (lemma.endsWith("а") || lemma.endsWith("я"))) {
            String stem = lemma.substring(0, lemma.length() - 1);
            boolean isYa = lemma.endsWith("я");
            boolean stressOnEnd = sIdx >= stem.length();
            int effY = yIdx < stem.length() ? yIdx : -1;
            int[] effEh = filterEhByLimit(ehPos, stem.length());
            String[] sufs = isYa
                    ? new String[]{"я", "и", "е", "ю", "ей", "ёй"}
                    : new String[]{"а", "ы", "и", "е", "у", "ой", "ей"};
            for (String suf : sufs) {
                int effS = stressOnEnd ? stem.length() : sIdx;
                addSurnameFormInto(target, stem + suf, effS, effY, reqCap, effEh, false);
            }
        }
    }

    private void addSurnameFormInto(
            Map<String, SurnameForm> target,
            String plain,
            int sIdx,
            int yIdx,
            boolean reqCap,
            int[] ehPos,
            boolean overwrite
    ) {
        if (plain.isEmpty()) return;
        String w = applyEhPositions(plain, ehPos);
        if (yIdx >= 0 && yIdx < w.length() && w.charAt(yIdx) == 'е') {
            w = w.substring(0, yIdx) + 'ё' + w.substring(yIdx + 1);
        }
        String silero = (sIdx >= 0 && sIdx < w.length())
                ? w.substring(0, sIdx) + '+' + w.substring(sIdx)
                : w;
        if (overwrite || !target.containsKey(plain)) {
            target.put(plain, new SurnameForm(silero, reqCap));
        }
        if (silero.indexOf('ё') >= 0) {
            String noYo = plain.replace('ё', 'е');
            if (!target.containsKey(noYo)) {
                target.put(noYo, new SurnameForm(silero, reqCap));
            }
        }
    }

    /** Применяет словарь имён и фамилий с учётом регистра, инициалов, званий и личных имён. */
    private String applySurnames(String text) {
        Map<String, SurnameForm> userMap = this.userSurnameForms;
        if (text.isEmpty() || (userMap.isEmpty() && baseSurnameForms.isEmpty())) return text;

        Matcher m = WORD_PATTERN.matcher(text);
        List<int[]> spans = new ArrayList<>();
        List<String> tokens = new ArrayList<>();
        List<String> cleans = new ArrayList<>();
        while (m.find()) {
            String tok = m.group();
            spans.add(new int[]{m.start(), m.end()});
            tokens.add(tok);
            cleans.add(tok.toLowerCase(RU_LOCALE).replaceAll("[^а-яё]", ""));
        }
        if (spans.isEmpty()) return text;

        StringBuilder out = new StringBuilder(text.length() + 16);
        int cursor = 0;
        for (int i = 0; i < spans.size(); i++) {
            int start = spans.get(i)[0];
            int end = spans.get(i)[1];
            out.append(text, cursor, start);

            String token = tokens.get(i);
            String clean = cleans.get(i);
            // Персональный слой пользователя всегда имеет приоритет над базовым словарём из assets.
            SurnameForm form = userMap.get(clean);
            if (form == null) {
                form = baseSurnameForms.get(clean);
            }

            if (form == null || token.indexOf('+') >= 0 || token.indexOf('-') >= 0) {
                out.append(token);
                cursor = end;
                continue;
            }

            if (!form.requireCap) {
                out.append(form.silero);
                cursor = end;
                continue;
            }

            if (!isCapitalizedName(token)) {
                out.append(token);
                cursor = end;
                continue;
            }

            String gapBefore = i > 0 ? text.substring(spans.get(i - 1)[1], start) : text.substring(0, start);
            boolean isSentStart = (i == 0) || SENTENCE_END_PATTERN.matcher(gapBefore).find();
            boolean prevIsInitial = i > 0 && cleans.get(i - 1).length() == 1 && isCapitalizedName(tokens.get(i - 1));
            if (prevIsInitial) isSentStart = false;

            boolean hasPrevMarker = false;
            if (i > 0 && (prevIsInitial || !CLAUSE_BREAK_PATTERN.matcher(gapBefore).find())) {
                hasPrevMarker = prevIsInitial || isNameOrTitleMarker(cleans.get(i - 1));
            }

            boolean hasNextMarker = false;
            if (i + 1 < spans.size()) {
                String gapAfter = text.substring(end, spans.get(i + 1)[0]);
                if (!CLAUSE_BREAK_PATTERN.matcher(gapAfter).find()) {
                    if (isCapitalizedName(tokens.get(i + 1)) && isNameOrTitleMarker(cleans.get(i + 1))) {
                        hasNextMarker = true;
                    }
                }
            }

            out.append((!isSentStart || hasPrevMarker || hasNextMarker) ? form.silero : token);
            cursor = end;
        }
        out.append(text, cursor, text.length());
        return out.toString();
    }

    private static boolean isCapitalizedName(String token) {
        if (token == null || token.isEmpty()) return false;
        char first = token.charAt(0);
        if (!((first >= 'А' && first <= 'Я') || first == 'Ё')) return false;
        int letters = 0;
        boolean allUpper = true;
        for (int i = 0; i < token.length(); i++) {
            char c = token.charAt(i);
            if (Character.isLetter(c)) {
                letters++;
                if (!Character.isUpperCase(c)) allUpper = false;
            }
        }
        return !(letters <= 4 && allUpper);
    }

    private static boolean isNameOrTitleMarker(String cleanWord) {
        if (cleanWord == null || cleanWord.isEmpty()) return false;
        if (cleanWord.length() == 1) return true;
        if (TITLE_MARKERS.contains(cleanWord)) return true;
        if (cleanWord.length() >= 3) {
            for (String stem : FIRST_NAME_STEMS) {
                if (cleanWord.startsWith(stem)) return true;
            }
        }
        return false;
    }

    /** Разрешает омографы по соседним словам в пределах той же клаузы (идентично backend/homographs.py). */
    private String applyHomographs(String text) {
        if (text.isEmpty() || homographs.isEmpty()) return text;

        Matcher m = WORD_PATTERN.matcher(text);
        List<int[]> spans = new ArrayList<>();
        List<String> tokens = new ArrayList<>();
        List<String> cleans = new ArrayList<>();
        while (m.find()) {
            String tok = m.group();
            spans.add(new int[]{m.start(), m.end()});
            tokens.add(tok);
            cleans.add(tok.toLowerCase(RU_LOCALE).replaceAll("[^а-яё]", ""));
        }
        if (spans.isEmpty()) return text;

        StringBuilder out = new StringBuilder(text.length() + 16);
        int cursor = 0;
        for (int i = 0; i < spans.size(); i++) {
            int start = spans.get(i)[0];
            int end = spans.get(i)[1];
            out.append(text, cursor, start);

            String token = tokens.get(i);
            String lower = token.toLowerCase(RU_LOCALE);
            String clean = cleans.get(i);
            HomographEntry entry = homographs.get(clean);

            if (entry == null || lower.indexOf('+') >= 0 || lower.indexOf('ё') >= 0) {
                out.append(token);
                cursor = end;
                continue;
            }

            String prevWord = "";
            String prevBridgeWord = "";
            if (i > 0) {
                String gapPrev = text.substring(spans.get(i - 1)[1], start);
                if (!CLAUSE_BREAK_PATTERN.matcher(gapPrev).find()) {
                    prevWord = cleans.get(i - 1);
                    if (BRIDGE_PREPOSITIONS.contains(prevWord) && i > 1) {
                        String gapPrev2 = text.substring(spans.get(i - 2)[1], spans.get(i - 1)[0]);
                        if (!CLAUSE_BREAK_PATTERN.matcher(gapPrev2).find()) {
                            prevBridgeWord = cleans.get(i - 2);
                        }
                    }
                }
            }

            String nextWord = "";
            if (i + 1 < spans.size()) {
                String gapNext = text.substring(end, spans.get(i + 1)[0]);
                if (!CLAUSE_BREAK_PATTERN.matcher(gapNext).find()) {
                    nextWord = cleans.get(i + 1);
                }
            }

            String chosen = entry.defaultForm;
            for (HomographRule rule : entry.rules) {
                boolean hitPrev = matchHomographSide(prevWord, rule.prevWords, rule.prevSuffixes, rule.prevExclude);
                boolean hitBridge = !prevBridgeWord.isEmpty()
                        && !rule.prevExclude.contains(prevBridgeWord)
                        && rule.prevWords.contains(prevBridgeWord);
                boolean hitNext = matchHomographSide(nextWord, rule.nextWords, rule.nextSuffixes, rule.nextExclude);
                if (hitPrev || hitBridge || hitNext) {
                    chosen = rule.stressed;
                    break;
                }
            }
            out.append(chosen);
            cursor = end;
        }
        out.append(text, cursor, text.length());
        return out.toString();
    }

    private static boolean matchHomographSide(
            String neighbor,
            Set<String> words,
            List<String> suffixes,
            Set<String> exclude
    ) {
        if (neighbor.isEmpty() || exclude.contains(neighbor)) return false;
        if (words.contains(neighbor)) return true;
        for (String suf : suffixes) {
            if (neighbor.length() > suf.length() && neighbor.endsWith(suf)) {
                return true;
            }
        }
        return false;
    }

    private static Set<String> readJsonStringSet(JSONArray arr) {
        Set<String> set = new HashSet<>();
        if (arr == null) return set;
        for (int i = 0; i < arr.length(); i++) {
            String s = arr.optString(i, "").trim().toLowerCase(RU_LOCALE);
            if (!s.isEmpty()) set.add(s);
        }
        return set;
    }

    private static List<String> readJsonStringList(JSONArray arr) {
        List<String> list = new ArrayList<>();
        if (arr == null) return list;
        for (int i = 0; i < arr.length(); i++) {
            String s = arr.optString(i, "").trim().toLowerCase(RU_LOCALE);
            if (!s.isEmpty()) list.add(s);
        }
        return list;
    }

    /**
     * Обрабатывает отдельное слово (включая дефисные слова вроде «что-то», «как-то»,
     * «по-моему», «всё-таки», «из-за», «кофе-машина») синхронно с backend/text_processor.py.
     *
     * В модели Silero v5 символ дефиса '-' работает как просодический разделитель и вызывает
     * сбой/паузу внутри слова («что — то», «как — то»), поэтому клитики сливаются в единое
     * фонетическое слово, а в остальных составных словах дефис заменяется пробелом.
     */
    private String accentuateToken(String token) {
        if (token.indexOf('-') < 0) {
            return accentuateSingleWord(token);
        }
        String[] rawParts = token.split("-", -1);
        List<String> parts = new ArrayList<>(rawParts.length);
        for (String p : rawParts) {
            if (!p.isEmpty()) parts.add(p);
        }
        if (parts.isEmpty()) return "";
        if (parts.size() == 1) {
            return accentuateSingleWord(parts.get(0));
        }

        List<String> cleans = new ArrayList<>(parts.size());
        for (String p : parts) {
            cleans.add(p.replace("+", "").toLowerCase(RU_LOCALE));
        }

        // 1. Протяжные междометия из одинаковых букв («А-а-а», «О-о-о», «М-м-м»).
        boolean allSameSingle = cleans.get(0).length() == 1;
        if (allSameSingle) {
            String firstC = cleans.get(0);
            for (int i = 1; i < cleans.size(); i++) {
                if (!firstC.equals(cleans.get(i))) {
                    allSameSingle = false;
                    break;
                }
            }
        }
        if (allSameSingle) {
            StringBuilder joined = new StringBuilder();
            for (String c : cleans) joined.append(c);
            char firstChar = cleans.get(0).charAt(0);
            return VOWELS.indexOf(firstChar) >= 0 ? "+" + joined : joined.toString();
        }

        if (parts.size() == 2) {
            String left = parts.get(0);
            String right = parts.get(1);
            String cl = cleans.get(0);
            String cr = cleans.get(1);

            // 2. Сложные безударные предлоги «из-за», «из-под».
            if ("из".equals(cl) && ("за".equals(cr) || "под".equals(cr))) {
                return cl + " " + cr;
            }

            // 3. Наречия «по-моему», «по-твоему», «по-своему», «по-нашему», «по-вашему».
            if ("по".equals(cl)) {
                if ("моему".equals(cr)) return "пом+оему";
                if ("твоему".equals(cr)) return "потв+оему";
                if ("своему".equals(cr)) return "посв+оему";
                if ("нашему".equals(cr)) return "пон+ашему";
                if ("вашему".equals(cr)) return "пов+ашему";
                // 4. Прочие наречия с безударной приставкой «по-» («по-прежнему», «по-русски»).
                if (cr.length() >= 4) {
                    return "по" + accentuateSingleWord(right);
                }
            }

            // 4b. Устойчивая частица «всё-таки» (в текстах без буквы «ё» пишется «все-таки»).
            if (("все".equals(cl) || "всё".equals(cl)) && "таки".equals(cr)) {
                return "вс+ётаки";
            }

            // 5. Постпозитивные безударные частицы «-то», «-таки», «-ка», «-де», «-с».
            if ("то".equals(cr) || "таки".equals(cr) || "ка".equals(cr)
                    || "де".equals(cr) || "с".equals(cr)) {
                return accentuateSingleWord(left) + cr;
            }

            // 6. Неопределённые частицы «-нибудь», «-либо».
            if ("нибудь".equals(cr)) {
                int vowels = 0;
                for (int i = 0; i < cl.length(); i++) {
                    if (VOWELS.indexOf(cl.charAt(i)) >= 0) vowels++;
                }
                if (vowels <= 1) {
                    return cl + "ниб+удь";
                }
                return accentuateSingleWord(left) + " ниб+удь";
            }
            if ("либо".equals(cr)) {
                return accentuateSingleWord(left) + " либо";
            }

            // 7. Приставка «кое-» / «кой-» («кое-что», «кое-как», «кое-где»).
            if ("кое".equals(cl) || "кой".equals(cl)) {
                return cl + accentuateSingleWord(right);
            }
        }

        // 8. Все остальные составные слова («кофе-машина», «темно-сером», «чуть-чуть», «семь-восемь»):
        // заменяем внутрисловный дефис пробелом, чтобы Silero v5 не вставлял паузу тире.
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < parts.size(); i++) {
            if (i > 0) sb.append(' ');
            sb.append(accentuateSingleWord(parts.get(i)));
        }
        return sb.toString();
    }

    /** Ставит ударение и восстанавливает «ё» в одном русском слове алгоритмом AccentorNgram. */
    private String accentuateSingleWord(String rawWord) {
        String lower = rawWord.toLowerCase(RU_LOCALE);
        boolean haveStress = lower.indexOf('+') >= 0;
        boolean haveYo = lower.indexOf('ё') >= 0;

        if (haveStress) return lower;

        // Если в тексте уже есть буква «ё», ставим ударение на каждую «ё».
        if (haveYo) {
            StringBuilder sb = new StringBuilder(lower.length() + 2);
            for (int i = 0; i < lower.length(); i++) {
                char c = lower.charAt(i);
                if (c == 'ё') sb.append('+');
                sb.append(c);
            }
            return sb.toString();
        }

        String clean = lower.replaceAll("[^а-яё]", "");
        if (clean.isEmpty()) return lower;

        // 1. Проверяем словарь исключений (ударение + позиция «ё» + замены «е» -> «э»).
        ExceptionEntry exc = exceptions.get(clean);
        if (exc != null) {
            String w = applyEhPositions(lower, exc.ehPositions);
            if (exc.yoPos >= 0 && exc.yoPos < w.length() && w.charAt(exc.yoPos) == 'е') {
                w = w.substring(0, exc.yoPos) + 'ё' + w.substring(exc.yoPos + 1);
            }
            if (exc.stressPos >= 0 && exc.stressPos < w.length()) {
                return w.substring(0, exc.stressPos) + '+' + w.substring(exc.stressPos);
            }
            if (exc.ehPositions != null && exc.ehPositions.length > 0) {
                // Пользователь заменил «е» -> «э» без явного ударения: передаём слово с «э» в нейросеть.
                lower = w;
            } else {
                return w;
            }
        }

        // Собираем позиции всех гласных и всех букв «е» в слове.
        List<Integer> vowelIds = new ArrayList<>();
        List<Integer> yeIds = new ArrayList<>();
        for (int i = 0; i < lower.length(); i++) {
            char c = lower.charAt(i);
            if (VOWELS.indexOf(c) >= 0) vowelIds.add(i);
            if (c == 'е') yeIds.add(i);
        }
        int numVowels = vowelIds.size();
        if (numVowels == 0) return lower;

        // Односложные слова всегда ударяются на единственную гласную (с проверкой «ё» нейросетью).
        if (numVowels == 1) {
            int pos = vowelIds.get(0);
            String w = lower;
            if (w.charAt(pos) == 'е' && embTable != null && yoLayers != null) {
                float[] emb = computeWordEmbedding(clean);
                float[] yoProbs = softmax(runMlp(emb, yoLayers));
                int yoPred = argmax(yoProbs);
                if (yoPred == 1 && yoProbs[1] > 0.5f) {
                    w = w.substring(0, pos) + 'ё' + w.substring(pos + 1);
                }
            }
            return w.substring(0, pos) + '+' + w.substring(pos);
        }

        // 2. Прогоняем слово через нейросеть FastText EmbeddingBag + stress_clf + yo_clf.
        if (embTable != null && stressLayers != null && yoLayers != null) {
            float[] emb = computeWordEmbedding(clean);
            float[] stressLogits = runMlp(emb, stressLayers);
            float[] yoLogits = runMlp(emb, yoLayers);

            float[] stressProbs = softmax(stressLogits);
            // Выбираем наиболее вероятную гласную в пределах фактического числа гласных слова.
            int bestVowelOrd = 0;
            float bestProb = -1f;
            int limit = Math.min(numVowels, stressProbs.length);
            for (int i = 0; i < limit; i++) {
                if (stressProbs[i] > bestProb) {
                    bestProb = stressProbs[i];
                    bestVowelOrd = i;
                }
            }
            int stressCharPos = vowelIds.get(bestVowelOrd);

            // Проверяем необходимость замены ударной «е» на «ё» (yo_clf, порог 0.5).
            String w = lower;
            float[] yoProbs = softmax(yoLogits);
            int yoPred = argmax(yoProbs);
            if (yoPred > 0 && yoProbs[yoPred] > 0.5f && (yoPred - 1) < yeIds.size()) {
                int yoCharPos = yeIds.get(yoPred - 1);
                if (yoCharPos == stressCharPos && w.charAt(yoCharPos) == 'е') {
                    w = w.substring(0, yoCharPos) + 'ё' + w.substring(yoCharPos + 1);
                }
            }
            return w.substring(0, stressCharPos) + '+' + w.substring(stressCharPos);
        }

        // Резервный вариант на случай повреждённого файла весов.
        int fallbackPos = vowelIds.get(Math.max(0, numVowels - 2));
        return lower.substring(0, fallbackPos) + '+' + lower.substring(fallbackPos);
    }

    /**
     * Вычисляет усреднённый 16-мерный FastText-вектор слова точно по алгоритму
     * NewFastTextEmbeddingBag из silero-stress: word_ngrams(word, 1, len(word) + 3).
     */
    private float[] computeWordEmbedding(String word) {
        String wrapped = "<" + word + ">";
        int wLen = wrapped.length();
        int maxN = Math.min(wLen, word.length() + 3);

        float[] acc = new float[embDim];
        int matched = 0;

        for (int n = 1; n <= maxN; n++) {
            int end = wLen - n;
            for (int i = 0; i <= end; i++) {
                Integer idx = ngramDict.get(wrapped.substring(i, i + n));
                if (idx != null) {
                    int base = idx * embDim;
                    for (int d = 0; d < embDim; d++) {
                        acc[d] += embScale * (embTable[base + d] - embZeroPoint);
                    }
                    matched++;
                }
            }
        }

        if (matched == 0) {
            int base = unkIndex * embDim;
            for (int d = 0; d < embDim; d++) {
                acc[d] = embScale * (embTable[base + d] - embZeroPoint);
            }
            return acc;
        }

        float inv = 1.0f / matched;
        for (int d = 0; d < embDim; d++) {
            acc[d] *= inv;
        }
        return acc;
    }

    /** Прямой проход 4-слойной полносвязной сети (ReLU на скрытых слоях, логиты на выходе). */
    private static float[] runMlp(float[] input, LinearLayer[] layers) {
        float[] x = input;
        for (int li = 0; li < layers.length; li++) {
            LinearLayer layer = layers[li];
            boolean applyRelu = (li < layers.length - 1);
            float[] y = new float[layer.outDim];
            int inDim = layer.inDim;
            float[] w = layer.weight;
            float[] b = layer.bias;

            for (int o = 0; o < layer.outDim; o++) {
                float sum = b[o];
                int row = o * inDim;
                for (int i = 0; i < inDim; i++) {
                    sum += w[row + i] * x[i];
                }
                y[o] = (applyRelu && sum < 0f) ? 0f : sum;
            }
            x = y;
        }
        return x;
    }

    private static float[] softmax(float[] logits) {
        float max = Float.NEGATIVE_INFINITY;
        for (float v : logits) if (v > max) max = v;
        float[] probs = new float[logits.length];
        double sum = 0.0;
        for (int i = 0; i < logits.length; i++) {
            double e = Math.exp(logits[i] - max);
            probs[i] = (float) e;
            sum += e;
        }
        float inv = (float) (1.0 / Math.max(sum, 1e-12));
        for (int i = 0; i < probs.length; i++) probs[i] *= inv;
        return probs;
    }

    private static int argmax(float[] arr) {
        int best = 0;
        for (int i = 1; i < arr.length; i++) {
            if (arr[i] > arr[best]) best = i;
        }
        return best;
    }

    private static int romanToInt(String s) {
        String u = s.toUpperCase(Locale.ROOT);
        switch (u) {
            case "I": return 1; case "II": return 2; case "III": return 3; case "IV": return 4;
            case "V": return 5; case "VI": return 6; case "VII": return 7; case "VIII": return 8;
            case "IX": return 9; case "X": return 10; case "XI": return 11; case "XII": return 12;
            case "XIII": return 13; case "XIV": return 14; case "XV": return 15; case "XVI": return 16;
            case "XVII": return 17; case "XVIII": return 18; case "XIX": return 19; case "XX": return 20;
            default: return 0;
        }
    }

    /** Компактный конвертер целых чисел 0..999999 в русские числительные. */
    private static String numberToRussian(int n) {
        if (n == 0) return "ноль";
        String[] ones = {"", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"};
        String[] onesFem = {"", "одна", "две", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"};
        String[] teens = {"десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать"};
        String[] tens = {"", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто"};
        String[] hundreds = {"", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот"};

        StringBuilder sb = new StringBuilder();
        int thousands = n / 1000;
        int rem = n % 1000;
        if (thousands > 0) {
            appendTriplet(sb, thousands, onesFem, teens, tens, hundreds);
            int lastTwo = thousands % 100;
            int lastOne = thousands % 10;
            if (lastTwo >= 11 && lastTwo <= 19) sb.append(" тысяч ");
            else if (lastOne == 1) sb.append(" тысяча ");
            else if (lastOne >= 2 && lastOne <= 4) sb.append(" тысячи ");
            else sb.append(" тысяч ");
        }
        if (rem > 0) {
            appendTriplet(sb, rem, ones, teens, tens, hundreds);
        }
        return sb.toString().trim().replaceAll("\\s+", " ");
    }

    private static void appendTriplet(StringBuilder sb, int n, String[] ones, String[] teens, String[] tens, String[] hundreds) {
        int h = n / 100;
        int t = (n % 100) / 10;
        int o = n % 10;
        if (h > 0) sb.append(hundreds[h]).append(' ');
        if (t == 1) {
            sb.append(teens[o]).append(' ');
        } else {
            if (t > 1) sb.append(tens[t]).append(' ');
            if (o > 0) sb.append(ones[o]).append(' ');
        }
    }
}
