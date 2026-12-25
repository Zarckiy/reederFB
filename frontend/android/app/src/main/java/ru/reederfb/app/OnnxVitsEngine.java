package ru.reederfb.app;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import android.content.Context;
import android.util.Base64;
import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import org.json.JSONArray;
import org.json.JSONObject;

/**
 * Нативный офлайн-движок ONNX VITS для Android поверх Microsoft ONNX Runtime (MIT).
 * Не использует espeak-ng (GPLv3): подаёт IPA-токены из нашего RussianIpaG2p.java +
 * RussianStressHelper.java, работая в 2 потоках CPU для минимального расхода батареи.
 */
public final class OnnxVitsEngine {

    public static final int OUTPUT_SAMPLE_RATE = 48000;
    private static final String ONNX_DIR_NAME = "onnx_voices";

    /** Описание одного лицензионно проверенного CC0-голоса из официального каталога. */
    public static final class CatalogVoice {
        public final String id;
        public final String speakerId;
        public final String name;
        public final String gender;
        public final String hint;
        public final String license;
        public final double sizeMb;
        public final String onnxUrl;
        public final String configUrl;

        public CatalogVoice(
                String id, String name, String gender, String hint, String license,
                double sizeMb, String onnxUrl, String configUrl
        ) {
            this.id = id;
            this.speakerId = "onnx:" + id;
            this.name = name;
            this.gender = gender;
            this.hint = hint;
            this.license = license;
            this.sizeMb = sizeMb;
            this.onnxUrl = onnxUrl;
            this.configUrl = configUrl;
        }
    }

    public static final List<CatalogVoice> CATALOG = Arrays.asList(
            new CatalogVoice(
                    "ru_RU-dmitri-medium",
                    "Дмитрий (ONNX · CC0)",
                    "male",
                    "Чистый мужской голос Piper VITS (CC0 Public Domain, без espeak-ng).",
                    "CC0-1.0",
                    63.0,
                    "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx",
                    "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx.json"
            ),
            new CatalogVoice(
                    "ru_RU-denis-medium",
                    "Денис (ONNX · CC0)",
                    "male",
                    "Спокойный мужской диктор Piper VITS (CC0 Public Domain, без espeak-ng).",
                    "CC0-1.0",
                    63.0,
                    "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx",
                    "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx.json"
            )
    );

    private static volatile OnnxVitsEngine instance;

    private OrtEnvironment ortEnv;
    private OrtSession activeSession;
    private String loadedVoiceId;
    private Map<String, long[]> activePhonemeMap = new HashMap<>();
    private int activeNativeSr = 22050;
    private float activeNoiseScale = 0.5f;
    private float activeLengthScale = 1.0f;
    private float activeNoiseW = 0.333f;
    private boolean activeHasSid = false;
    // Для готовых моделей Piper (dmitri/denis) оставляем legacy-костыли (rr, авто-запятые, 2-3x PAD),
    // а для собственных моделей reederFB ("reederfb_ru_ipa") отключаем их.
    private boolean activeLegacyPiperHacks = true;

    private OnnxVitsEngine() {}

    public static OnnxVitsEngine getInstance() {
        if (instance == null) {
            synchronized (OnnxVitsEngine.class) {
                if (instance == null) {
                    instance = new OnnxVitsEngine();
                }
            }
        }
        return instance;
    }

    private static File getRootDir(Context ctx) {
        File dir = new File(ctx.getFilesDir(), ONNX_DIR_NAME);
        if (!dir.exists()) dir.mkdirs();
        return dir;
    }

    private static String sanitizeId(String raw) {
        if (raw == null) return "";
        return raw.replaceAll("[^a-zA-Z0-9._-]+", "").replaceAll("^\\.+|\\.+$", "");
    }

    private static File getVoiceDir(Context ctx, String voiceId) {
        String safe = sanitizeId(voiceId);
        if (safe.isEmpty()) throw new IllegalArgumentException("Некорректный ID ONNX-голоса.");
        return new File(getRootDir(ctx), safe);
    }

    private static String readUtf8(File f) throws IOException {
        try (InputStream is = new BufferedInputStream(new FileInputStream(f))) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int r;
            while ((r = is.read(buf)) != -1) bos.write(buf, 0, r);
            return new String(bos.toByteArray(), StandardCharsets.UTF_8);
        }
    }

    private static void writeUtf8(File f, String content) throws IOException {
        try (FileOutputStream fos = new FileOutputStream(f)) {
            fos.write(content.getBytes(StandardCharsets.UTF_8));
        }
    }

    /** Возвращает JSON-список каталога CC0 и всех установленных/импортированных ONNX-голосов. */
    public synchronized JSONArray listCatalogJson(Context ctx) {
        File root = getRootDir(ctx);
        Map<String, CatalogVoice> catMap = new HashMap<>();
        for (CatalogVoice c : CATALOG) catMap.put(c.id, c);

        Map<String, JSONObject> installedMap = new HashMap<>();
        File[] dirs = root.listFiles();
        if (dirs != null) {
            for (File d : dirs) {
                if (!d.isDirectory()) continue;
                File onnx = new File(d, "model.onnx");
                File cfg = new File(d, "model.onnx.json");
                if (!onnx.isFile() || !cfg.isFile()) continue;

                String vid = d.getName();
                JSONObject meta = new JSONObject();
                File mf = new File(d, "meta.json");
                if (mf.isFile()) {
                    try {
                        meta = new JSONObject(readUtf8(mf));
                    } catch (Exception ignored) {
                    }
                }
                CatalogVoice c = catMap.get(vid);
                double sizeMb = Math.round((onnx.length() / (1024.0 * 1024.0)) * 10.0) / 10.0;
                JSONObject item = new JSONObject();
                try {
                    item.put("id", vid);
                    item.put("speaker_id", "onnx:" + vid);
                    item.put("name", meta.optString("name", c != null ? c.name : vid + " (ONNX)"));
                    item.put("gender", meta.optString("gender", c != null ? c.gender : "male"));
                    item.put("hint", meta.optString("hint", c != null ? c.hint : "Локальный ONNX VITS голос."));
                    item.put("license", meta.optString("license", c != null ? c.license : "User"));
                    item.put("size_mb", sizeMb);
                    item.put("installed", true);
                    item.put("is_custom", c == null);
                } catch (Exception ignored) {
                }
                installedMap.put(vid, item);
            }
        }

        JSONArray out = new JSONArray();
        Set<String> seen = new HashSet<>();
        for (CatalogVoice c : CATALOG) {
            seen.add(c.id);
            if (installedMap.containsKey(c.id)) {
                out.put(installedMap.get(c.id));
            } else {
                JSONObject item = new JSONObject();
                try {
                    item.put("id", c.id);
                    item.put("speaker_id", c.speakerId);
                    item.put("name", c.name);
                    item.put("gender", c.gender);
                    item.put("hint", c.hint);
                    item.put("license", c.license);
                    item.put("size_mb", c.sizeMb);
                    item.put("installed", false);
                    item.put("is_custom", false);
                } catch (Exception ignored) {
                }
                out.put(item);
            }
        }
        for (Map.Entry<String, JSONObject> e : installedMap.entrySet()) {
            if (!seen.contains(e.getKey())) {
                out.put(e.getValue());
            }
        }
        return out;
    }

    /** Скачивает проверенный CC0-голос из официального каталога в filesDir/onnx_voices/<id>/. */
    public JSONObject installCatalogVoice(Context ctx, String voiceId) throws Exception {
        CatalogVoice target = null;
        for (CatalogVoice c : CATALOG) {
            if (c.id.equals(voiceId)) {
                target = c;
                break;
            }
        }
        if (target == null) {
            throw new IllegalArgumentException("Голос '" + voiceId + "' отсутствует в проверенном CC0-каталоге.");
        }

        File dir = getVoiceDir(ctx, voiceId);
        if (!dir.exists()) dir.mkdirs();

        downloadToFile(target.configUrl, new File(dir, "model.onnx.json"));
        downloadToFile(target.onnxUrl, new File(dir, "model.onnx"));

        JSONObject meta = new JSONObject();
        meta.put("id", target.id);
        meta.put("name", target.name);
        meta.put("gender", target.gender);
        meta.put("hint", target.hint);
        meta.put("license", target.license);
        writeUtf8(new File(dir, "meta.json"), meta.toString(2));
        return meta;
    }

    /** Импортирует пользовательскую пару .onnx + .onnx.json (переданных в Base64 из WebView). */
    public JSONObject importCustomVoice(
            Context ctx,
            String onnxBase64,
            String configJsonText,
            String name,
            String gender
    ) throws Exception {
        if (onnxBase64 == null || onnxBase64.isEmpty()) {
            throw new IllegalArgumentException("Файл .onnx пуст.");
        }
        JSONObject parsedCfg = new JSONObject(configJsonText);
        if (!parsedCfg.has("phoneme_id_map")) {
            throw new IllegalArgumentException("В .onnx.json отсутствует таблица phoneme_id_map (формат Piper VITS).");
        }
        byte[] onnxBytes = Base64.decode(onnxBase64, Base64.DEFAULT);
        if (onnxBytes.length < 1024) {
            throw new IllegalArgumentException("Файл .onnx повреждён или слишком мал.");
        }

        String cleanName = (name == null || name.trim().isEmpty()) ? "Свой ONNX-голос" : name.trim();
        if (cleanName.length() > 48) cleanName = cleanName.substring(0, 48);
        String slug = cleanName.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9]+", "_");
        if (slug.isEmpty()) slug = "custom";
        String vid = "custom_" + slug.substring(0, Math.min(20, slug.length())) + "_" + (System.currentTimeMillis() % 10000);

        File dir = getVoiceDir(ctx, vid);
        if (!dir.exists()) dir.mkdirs();
        try (FileOutputStream fos = new FileOutputStream(new File(dir, "model.onnx"))) {
            fos.write(onnxBytes);
        }
        writeUtf8(new File(dir, "model.onnx.json"), configJsonText);

        String effGender = "female".equals(gender) ? "female" : "male";
        JSONObject meta = new JSONObject();
        meta.put("id", vid);
        meta.put("name", cleanName + " (ONNX)");
        meta.put("gender", effGender);
        meta.put("hint", "Импортированный пользовательский ONNX VITS голос.");
        meta.put("license", "User");
        writeUtf8(new File(dir, "meta.json"), meta.toString(2));
        return meta;
    }

    /** Удаляет установленный ONNX-голос и освобождает память, если он был загружен. */
    public synchronized boolean deleteVoice(Context ctx, String voiceId) {
        if (voiceId != null && voiceId.equals(loadedVoiceId)) {
            closeActiveSession();
        }
        File dir = getVoiceDir(ctx, voiceId);
        if (!dir.exists()) return false;
        File[] files = dir.listFiles();
        if (files != null) {
            for (File f : files) f.delete();
        }
        return dir.delete();
    }

    private void closeActiveSession() {
        if (activeSession != null) {
            try {
                activeSession.close();
            } catch (Exception ignored) {
            }
            activeSession = null;
        }
        loadedVoiceId = null;
        activePhonemeMap.clear();
    }

    private static void downloadToFile(String urlStr, File dst) throws IOException {
        File tmp = new File(dst.getParentFile(), dst.getName() + ".part");
        HttpURLConnection conn = (HttpURLConnection) new URL(urlStr).openConnection();
        conn.setConnectTimeout(20000);
        conn.setReadTimeout(120000);
        conn.setInstanceFollowRedirects(true);
        conn.setRequestProperty("User-Agent", "reederFB/1.1");
        int code = conn.getResponseCode();
        if (code >= 300 && code < 400) {
            String loc = conn.getHeaderField("Location");
            conn.disconnect();
            if (loc == null) throw new IOException("Пустой редирект при загрузке " + urlStr);
            downloadToFile(loc, dst);
            return;
        }
        if (code != 200) {
            conn.disconnect();
            throw new IOException("HTTP " + code + " при скачивании " + urlStr);
        }
        try (InputStream is = new BufferedInputStream(conn.getInputStream());
             FileOutputStream fos = new FileOutputStream(tmp)) {
            byte[] buf = new byte[65536];
            int n;
            while ((n = is.read(buf)) != -1) {
                fos.write(buf, 0, n);
            }
        } finally {
            conn.disconnect();
        }
        if (dst.exists()) dst.delete();
        if (!tmp.renameTo(dst)) {
            throw new IOException("Не удалось сохранить файл " + dst.getName());
        }
    }

    private synchronized void ensureLoaded(Context ctx, String voiceId) throws Exception {
        if (activeSession != null && voiceId.equals(loadedVoiceId)) {
            return;
        }
        closeActiveSession();

        File dir = getVoiceDir(ctx, voiceId);
        File onnxFile = new File(dir, "model.onnx");
        File cfgFile = new File(dir, "model.onnx.json");
        if (!onnxFile.isFile() || !cfgFile.isFile()) {
            throw new IOException("ONNX-голос '" + voiceId + "' не установлен. Скачайте его во вкладке «Эквалайзер / Тембр».");
        }

        JSONObject cfg = new JSONObject(readUtf8(cfgFile));
        JSONObject audioObj = cfg.optJSONObject("audio");
        activeNativeSr = audioObj != null ? audioObj.optInt("sample_rate", 22050) : 22050;
        JSONObject infObj = cfg.optJSONObject("inference");
        boolean isStockPiper = "ru_RU-dmitri-medium".equals(voiceId) || "ru_RU-denis-medium".equals(voiceId);
        String pType = cfg.optString("phoneme_type", "");
        activeLegacyPiperHacks = isStockPiper || !"reederfb_ru_ipa".equals(pType);
        float rawNoise = infObj != null ? (float) infObj.optDouble("noise_scale", isStockPiper ? 0.45 : 0.50) : (isStockPiper ? 0.45f : 0.50f);
        float rawNoiseW = infObj != null ? (float) infObj.optDouble("noise_w", isStockPiper ? 0.30 : 0.35) : (isStockPiper ? 0.30f : 0.35f);
        // Для каталожных Piper (dmitri/denis) ограничиваем шум <=0.45/0.30, для собственных моделей уважаем model.onnx.json.
        activeNoiseScale = isStockPiper
                ? Math.min(0.45f, rawNoise)
                : Math.max(0.20f, Math.min(0.667f, rawNoise));
        float rawLengthScale = infObj != null ? (float) infObj.optDouble("length_scale", 1.0) : 1.0f;
        // Калибруем базовый темп голосов каталога под естественный книжный ритм Silero v5:
        // ru_RU-dmitri-medium в исходной модели говорит на ~20% быстрее Silero и Дениса.
        float voiceTempoCal = 1.0f;
        if ("ru_RU-dmitri-medium".equals(voiceId)) {
            voiceTempoCal = 1.15f;
        } else if ("ru_RU-denis-medium".equals(voiceId)) {
            voiceTempoCal = 1.05f;
        }
        activeLengthScale = Math.max(0.65f, Math.min(1.85f, rawLengthScale * voiceTempoCal));
        activeNoiseW = isStockPiper
                ? Math.min(0.30f, rawNoiseW)
                : Math.max(0.10f, Math.min(0.50f, rawNoiseW));

        Map<String, long[]> pmap = new HashMap<>();
        JSONObject mapObj = cfg.getJSONObject("phoneme_id_map");
        Iterator<String> keys = mapObj.keys();
        while (keys.hasNext()) {
            String k = keys.next();
            JSONArray arr = mapObj.getJSONArray(k);
            long[] vals = new long[arr.length()];
            for (int i = 0; i < arr.length(); i++) {
                vals[i] = arr.getLong(i);
            }
            pmap.put(k, vals);
        }

        if (ortEnv == null) {
            ortEnv = OrtEnvironment.getEnvironment();
        }
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        // Оптимально для смартфонов: 2 потока не будят энергоёмкие Prime-ядра и не греют корпус.
        opts.setIntraOpNumThreads(2);
        opts.setInterOpNumThreads(1);
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);

        activeSession = ortEnv.createSession(onnxFile.getAbsolutePath(), opts);
        activeHasSid = activeSession.getInputNames().contains("sid");
        activePhonemeMap = pmap;
        loadedVoiceId = voiceId;
    }

    /** Синтезирует один акцентуированный сегмент (от RussianStressHelper) в моно float[] 48 кГц. */
    public synchronized float[] inferPreparedSegment48k(Context ctx, String speakerId, String accentedSegment) throws Exception {
        String voiceId = (speakerId != null && speakerId.startsWith("onnx:"))
                ? speakerId.substring(5)
                : speakerId;
        ensureLoaded(ctx, voiceId);

        long[] ids = RussianIpaG2p.textToPiperIds(accentedSegment, activePhonemeMap, activeLegacyPiperHacks);
        if (ids.length <= 3) return new float[0];

        Map<String, OnnxTensor> inputs = new HashMap<>();
        OnnxTensor inputTensor = null;
        OnnxTensor lengthsTensor = null;
        OnnxTensor scalesTensor = null;
        OnnxTensor sidTensor = null;
        OrtSession.Result result = null;
        try {
            inputTensor = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(ids), new long[]{1, ids.length});
            lengthsTensor = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(new long[]{ids.length}), new long[]{1});
            scalesTensor = OnnxTensor.createTensor(
                    ortEnv,
                    FloatBuffer.wrap(new float[]{activeNoiseScale, activeLengthScale, activeNoiseW}),
                    new long[]{3}
            );
            inputs.put("input", inputTensor);
            inputs.put("input_lengths", lengthsTensor);
            inputs.put("scales", scalesTensor);
            if (activeHasSid) {
                sidTensor = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(new long[]{0L}), new long[]{1});
                inputs.put("sid", sidTensor);
            }

            result = activeSession.run(inputs);
            float[] nativePcm = flattenFloatOutput(result.get(0).getValue());
            if (nativePcm.length == 0) return nativePcm;
            float[] pcm48 = resampleLinear(nativePcm, activeNativeSr, OUTPUT_SAMPLE_RATE);
            return enhanceOnnxClarity(pcm48, OUTPUT_SAMPLE_RATE, voiceId);
        } finally {
            if (result != null) result.close();
            if (inputTensor != null) inputTensor.close();
            if (lengthsTensor != null) lengthsTensor.close();
            if (scalesTensor != null) scalesTensor.close();
            if (sidTensor != null) sidTensor.close();
        }
    }

    private static float[] flattenFloatOutput(Object val) {
        if (val instanceof float[]) {
            return (float[]) val;
        }
        if (val instanceof float[][]) {
            float[][] m = (float[][]) val;
            return m.length > 0 ? m[0] : new float[0];
        }
        if (val instanceof float[][][]) {
            float[][][] m = (float[][][]) val;
            return (m.length > 0 && m[0].length > 0) ? m[0][0] : new float[0];
        }
        if (val instanceof float[][][][]) {
            float[][][][] m = (float[][][][]) val;
            return (m.length > 0 && m[0].length > 0 && m[0][0].length > 0) ? m[0][0][0] : new float[0];
        }
        return new float[0];
    }

    /**
     * Встроенный корректор чёткости и громкости для ONNX-голосов 22 кГц (синхронизирован с onnx_tts_engine.py):
     * восстанавливает разборчивость согласных у Дениса (-9 дБ в 3-9 кГц) и грудную плотность у Дмитрия.
     */
    private static float[] enhanceOnnxClarity(float[] wav, int sr, String voiceId) {
        if (wav.length == 0) return wav;
        float[] out = wav.clone();
        float gain;
        if ("ru_RU-denis-medium".equals(voiceId)) {
            applyBiquadPeakInPlace(out, sr, 3600.0, 4.5, 0.9);
            applyBiquadHighShelfInPlace(out, sr, 6000.0, 5.5, 0.707);
            applyBiquadPeakInPlace(out, sr, 240.0, -1.5, 1.0);
            gain = 1.12f;
        } else if ("ru_RU-dmitri-medium".equals(voiceId)) {
            applyBiquadPeakInPlace(out, sr, 180.0, 3.0, 0.85);
            applyBiquadPeakInPlace(out, sr, 3400.0, 2.0, 1.0);
            gain = 1.25f;
        } else {
            gain = 1.05f;
        }

        float peak = 0f;
        for (int i = 0; i < out.length; i++) {
            float v = out[i] * gain;
            out[i] = v;
            float a = Math.abs(v);
            if (a > peak) peak = a;
        }
        if (peak > 0.95f) {
            for (int i = 0; i < out.length; i++) {
                out[i] = (float) (Math.tanh(out[i] / 0.95) * 0.95);
            }
        }
        return out;
    }

    private static void applyBiquadInPlace(
            float[] x,
            double b0, double b1, double b2,
            double a0, double a1, double a2
    ) {
        double nb0 = b0 / a0, nb1 = b1 / a0, nb2 = b2 / a0;
        double na1 = a1 / a0, na2 = a2 / a0;
        double z1 = 0.0, z2 = 0.0;
        for (int i = 0; i < x.length; i++) {
            double in = x[i];
            double y = nb0 * in + z1;
            z1 = nb1 * in - na1 * y + z2;
            z2 = nb2 * in - na2 * y;
            x[i] = (float) y;
        }
    }

    private static void applyBiquadPeakInPlace(float[] x, int sr, double fc, double gainDb, double q) {
        if (Math.abs(gainDb) < 0.1) return;
        double aAmp = Math.pow(10.0, gainDb / 40.0);
        double w0 = 2.0 * Math.PI * fc / sr;
        double cw = Math.cos(w0), sw = Math.sin(w0);
        double alpha = sw / (2.0 * q);
        applyBiquadInPlace(
                x,
                1.0 + alpha * aAmp, -2.0 * cw, 1.0 - alpha * aAmp,
                1.0 + alpha / aAmp, -2.0 * cw, 1.0 - alpha / aAmp
        );
    }

    private static void applyBiquadHighShelfInPlace(float[] x, int sr, double fc, double gainDb, double q) {
        if (Math.abs(gainDb) < 0.1) return;
        double aAmp = Math.pow(10.0, gainDb / 40.0);
        double w0 = 2.0 * Math.PI * fc / sr;
        double cw = Math.cos(w0), sw = Math.sin(w0);
        double alpha = sw / (2.0 * q);
        double sqA = Math.sqrt(aAmp);
        applyBiquadInPlace(
                x,
                aAmp * ((aAmp + 1.0) + (aAmp - 1.0) * cw + 2.0 * sqA * alpha),
                -2.0 * aAmp * ((aAmp - 1.0) + (aAmp + 1.0) * cw),
                aAmp * ((aAmp + 1.0) + (aAmp - 1.0) * cw - 2.0 * sqA * alpha),
                (aAmp + 1.0) - (aAmp - 1.0) * cw + 2.0 * sqA * alpha,
                2.0 * ((aAmp - 1.0) - (aAmp + 1.0) * cw),
                (aAmp + 1.0) - (aAmp - 1.0) * cw - 2.0 * sqA * alpha
        );
    }

    /** Линейно-кубический ресемплинг (22050 -> 48000 Гц) для стыковки с общим AudioTrack 48 кГц. */
    private static float[] resampleLinear(float[] src, int origSr, int targetSr) {
        if (origSr == targetSr || src.length < 2) return src;
        int outLen = Math.max(1, (int) Math.round(src.length * ((double) targetSr / (double) origSr)));
        float[] out = new float[outLen];
        double ratio = (double) (src.length - 1) / Math.max(1, outLen - 1);
        for (int i = 0; i < outLen; i++) {
            double pos = i * ratio;
            int idx0 = (int) pos;
            int idx1 = Math.min(src.length - 1, idx0 + 1);
            float frac = (float) (pos - idx0);
            out[i] = src[idx0] * (1f - frac) + src[idx1] * frac;
        }
        return out;
    }
}
