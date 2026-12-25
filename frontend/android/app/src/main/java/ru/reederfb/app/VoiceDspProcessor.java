package ru.reederfb.app;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Нативный DSP-процессор голоса для Android (полный порт цепочки из audio_utils.py).
 * Реализует:
 * - 4-полосный параметрический RBJ-эквалайзер (180 Гц, 500 Гц, 2.8 кГц, 8 кГц);
 * - фильтр среза низов (High-Pass);
 * - мягкий голосовой компрессор с огибающей;
 * - эффект робота (двойной металлический гребенчатый резонатор + кольцевая модуляция);
 * - обрезку тишины по краям, пиковую нормализацию и запись PCM 16-bit WAV.
 */
public final class VoiceDspProcessor {

    /** Набор параметров эквалайзера и эффектов тембра, передаваемый из Angular UI. */
    public static final class DspConfig {
        public boolean enabled = false;
        public int highpassHz = 80;
        public float lowDb = 0f;
        public float midDb = 0f;
        public float presenceDb = 0f;
        public float airDb = 0f;
        public int compression = 0;
        public float pitchSemitones = 0f;
        public int robotAmount = 0;
    }

    private VoiceDspProcessor() {}

    /** Выполняет полную цепочку обработки синтезированного моно-сигнала (48 кГц) с LUFS-мастерингом. */
    public static float[] process(float[] input, int sampleRate, DspConfig cfg) {
        return process(input, sampleRate, cfg, "prose", false);
    }

    /**
     * Выполняет полную цепочку обработки синтезированного моно-сигнала (48 кГц):
     * DSP-эквалайзер -> художественный стиль блока (<poem>/<epigraph>/<cite>) -> обрезка тишины -> LUFS-нормализация.
     */
    public static float[] process(
            float[] input,
            int sampleRate,
            DspConfig cfg,
            String blockType,
            boolean stanzaEnd
    ) {
        if (input == null || input.length == 0) {
            return new float[0];
        }
        float[] buf = input.clone();

        if (cfg != null && cfg.enabled) {
            if (cfg.robotAmount > 0) {
                buf = applyRobotEffect(buf, sampleRate, cfg.robotAmount);
            }
            buf = applyEqualizer(buf, sampleRate, cfg);
            if (cfg.compression > 0) {
                buf = applyCompressor(buf, sampleRate, cfg.compression);
            }
        }

        String bt = blockType != null ? blockType.trim().toLowerCase(java.util.Locale.ROOT) : "prose";
        if (!"prose".equals(bt) && !"title".equals(bt)) {
            buf = applyBlockAcousticStyle(buf, sampleRate, bt, stanzaEnd);
        }

        buf = trimSilence(buf, sampleRate, -42.0f, 60);
        double targetLufs = -18.0;
        if ("epigraph".equals(bt) || "cite".equals(bt)) {
            targetLufs = -19.2;
        } else if ("title".equals(bt)) {
            targetLufs = -17.5;
        }
        return normalizeLufs(buf, sampleRate, targetLufs, -1.0);
    }

    /**
     * Применяет художественную подачу в зависимости от типа текстового блока FB2:
     * - poem: мягкое стихотворное замедление (WSOLA 0.93x + каденция конца строфы);
     * - epigraph / cite: лёгкий срез низов (125 Гц) и деликатный камерный оттенок.
     */
    public static float[] applyBlockAcousticStyle(
            float[] audio,
            int sr,
            String blockType,
            boolean stanzaEnd
    ) {
        if (audio == null || audio.length < 256 || blockType == null) {
            return audio != null ? audio : new float[0];
        }
        if ("poem".equals(blockType)) {
            if (stanzaEnd) {
                double[] px = {0.00, 0.72, 1.00};
                double[] py = {0.0, 0.0, -0.35};
                double[] tx = {0.00, 0.70, 1.00};
                double[] ty = {0.93, 0.92, 0.86};
                return applyWsolaPitchContour(audio, sr, px, py, tx, ty);
            }
            double[] px = {0.00, 0.80, 1.00};
            double[] py = {0.0, 0.0, 0.15};
            double[] tx = {0.00, 1.00};
            double[] ty = {0.93, 0.93};
            return applyWsolaPitchContour(audio, sr, px, py, tx, ty);
        }
        if ("epigraph".equals(blockType) || "cite".equals(blockType)) {
            float[] out = biquadHighpass(audio, 125.0, sr, 0.7071);
            return applySubtleChamberReverb(out, sr, 0.11);
        }
        return audio;
    }

    /**
     * Возвращает целевую громкость LUFS с учётом эмоциональной подачи реплики
     * (синхронизировано с backend/audio_utils.py).
     */
    public static double getEmotionTargetLufs(String emotion, double baseLufs) {
        if (emotion == null) return baseLufs;
        switch (emotion.trim().toLowerCase(java.util.Locale.ROOT)) {
            case "whisper": return baseLufs - 4.0;
            case "angry": return baseLufs + 1.6;
            case "sad": return baseLufs - 1.5;
            case "excited": return baseLufs + 0.8;
            case "thought": return baseLufs - 1.8;
            default: return baseLufs;
        }
    }

    /**
     * Применяет акустический профиль эмоции к отдельному сегменту реплики в «Аудиоспектакле»
     * (точный порт backend/audio_utils.py:apply_emotion_style).
     */
    public static float[] applyEmotionStyle(float[] audio, int sr, String emotion) {
        if (audio == null || audio.length < 256 || emotion == null) {
            return audio != null ? audio : new float[0];
        }
        String emo = emotion.trim().toLowerCase(java.util.Locale.ROOT);
        if ("neutral".equals(emo) || emo.isEmpty()) {
            return audio;
        }

        if ("whisper".equals(emo)) {
            double[] px = {0.0, 1.0};
            double[] py = {0.0, 0.0};
            double[] tx = {0.0, 1.0};
            double[] ty = {0.94, 0.94};
            float[] out = applyWsolaPitchContour(audio, sr, px, py, tx, ty);
            out = biquadHighpass(out, 240.0, sr, 0.7071);
            out = biquadLowShelf(out, 180.0, -5.0, sr, 0.85);
            out = biquadHighShelf(out, 5500.0, 4.5, sr, 0.85);

            // Лёгкое детерминированное придыхание, модулированное огибающей речи.
            double alpha = 1.0 - Math.exp(-1.0 / Math.max(1.0, sr * 0.015));
            float[] rawNoise = new float[out.length];
            long seed = 42L;
            for (int i = 0; i < out.length; i++) {
                seed = (seed * 6364136223846793005L + 1442695040888963407L);
                rawNoise[i] = ((seed >>> 33) / (float) (1L << 31)) - 1.0f;
            }
            float[] hpNoise = biquadHighpass(rawNoise, 2200.0, sr, 0.7071);
            double nSq = 0.0;
            for (float v : hpNoise) nSq += (double) v * v;
            double invStd = 1.0 / (Math.sqrt(nSq / Math.max(1, hpNoise.length)) + 1e-6);

            float[] res = new float[out.length];
            double env = 0.0;
            for (int i = 0; i < out.length; i++) {
                env = alpha * Math.abs(out[i]) + (1.0 - alpha) * env;
                res[i] = (float) (out[i] * 0.94 + (hpNoise[i] * invStd) * env * 0.14);
            }
            return res;
        }

        if ("angry".equals(emo)) {
            double[] px = {0.0, 0.35, 0.80, 1.0};
            double[] py = {0.35, 0.70, 0.60, 0.30};
            double[] tx = {0.0, 1.0};
            double[] ty = {1.06, 1.05};
            float[] out = applyWsolaPitchContour(audio, sr, px, py, tx, ty);
            out = biquadLowShelf(out, 180.0, 1.8, sr, 0.85);
            out = biquadPeaking(out, 2800.0, 3.2, sr, 1.0);
            double drive = 1.35;
            double invTanh = 1.0 / Math.tanh(drive);
            for (int i = 0; i < out.length; i++) {
                out[i] = (float) (Math.tanh(out[i] * drive) * invTanh);
            }
            return out;
        }

        if ("sad".equals(emo)) {
            double[] px = {0.0, 0.55, 1.0};
            double[] py = {-0.10, -0.30, -0.70};
            double[] tx = {0.0, 0.75, 1.0};
            double[] ty = {0.91, 0.89, 0.85};
            float[] out = applyWsolaPitchContour(audio, sr, px, py, tx, ty);
            return biquadHighShelf(out, 6000.0, -2.8, sr, 0.85);
        }

        if ("excited".equals(emo)) {
            double[] px = {0.0, 0.40, 0.80, 1.0};
            double[] py = {0.35, 0.85, 0.55, 0.30};
            double[] tx = {0.0, 1.0};
            double[] ty = {1.05, 1.04};
            float[] out = applyWsolaPitchContour(audio, sr, px, py, tx, ty);
            out = biquadPeaking(out, 2800.0, 1.8, sr, 1.05);
            return biquadHighShelf(out, 8000.0, 1.5, sr, 0.85);
        }

        if ("thought".equals(emo)) {
            float[] out = biquadHighpass(audio, 170.0, sr, 0.7071);
            out = biquadHighShelf(out, 7000.0, -2.0, sr, 0.85);
            int d1 = (int) Math.round(sr * 0.024);
            int d2 = (int) Math.round(sr * 0.043);
            int d3 = (int) Math.round(sr * 0.067);
            int d4 = (int) Math.round(sr * 0.095);
            float[] wet = new float[out.length];
            for (int i = 0; i < out.length; i++) {
                double acc = 0.0;
                if (i >= d1) acc += out[i - d1] * 0.42;
                if (i >= d2) acc += out[i - d2] * 0.32;
                if (i >= d3) acc += out[i - d3] * 0.22;
                if (i >= d4) acc += out[i - d4] * 0.14;
                wet[i] = (float) acc;
            }
            wet = biquadHighpass(wet, 220.0, sr, 0.7071);
            float[] res = new float[out.length];
            for (int i = 0; i < out.length; i++) {
                res[i] = (float) (0.76 * out[i] + 0.24 * wet[i]);
            }
            return res;
        }

        return audio;
    }

    /** Добавляет деликатные ранние отражения (19 / 33 / 51 мс) для эпиграфов и цитат. */
    private static float[] applySubtleChamberReverb(float[] x, int sr, double mix) {
        if (x.length < 256 || mix <= 0.0) return x;
        int d1 = (int) Math.round(sr * 0.019);
        int d2 = (int) Math.round(sr * 0.033);
        int d3 = (int) Math.round(sr * 0.051);
        float[] wet = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            double acc = 0.0;
            if (i >= d1) acc += x[i - d1] * 0.45;
            if (i >= d2) acc += x[i - d2] * 0.30;
            if (i >= d3) acc += x[i - d3] * 0.18;
            wet[i] = (float) acc;
        }
        wet = biquadHighpass(wet, 160.0, sr, 0.7071);
        float[] out = new float[x.length];
        double dryK = 1.0 - mix;
        for (int i = 0; i < x.length; i++) {
            out[i] = (float) (dryK * x[i] + mix * wet[i]);
        }
        return out;
    }

    /**
     * Вычисляет художественную паузу после абзаца по встроенной служебной метке [[b:type:mode]].
     * Полностью синхронизировано с backend/intonation.py и Angular app.ts.
     */
    public static int computeBlockPauseMs(String rawParagraph, int basePauseMs) {
        int base = Math.max(0, basePauseMs);
        if (rawParagraph == null || !rawParagraph.startsWith("[[b:")) {
            return base;
        }
        int end = rawParagraph.indexOf("]]");
        if (end <= 4) {
            return base;
        }
        String tag = rawParagraph.substring(4, end);
        String[] parts = tag.split(":");
        String bt = parts[0];
        String mode = parts.length >= 2 ? parts[1] : "end";

        if ("title".equals(bt)) {
            return Math.max((int) Math.round(base * 1.45), 560);
        }
        if ("poem".equals(bt)) {
            if ("cont".equals(mode)) {
                return Math.max(120, Math.min(210, (int) Math.round(base * 0.45)));
            }
            if ("stanza".equals(mode)) {
                return Math.max(base + 160, 480);
            }
            return Math.max((int) Math.round(base * 1.50), 580);
        }
        if ("epigraph".equals(bt) || "cite".equals(bt)) {
            if ("cont".equals(mode)) {
                return Math.max(180, (int) Math.round(base * 0.78));
            }
            return Math.max((int) Math.round(base * 1.50), 580);
        }
        return base;
    }

    /**
     * Накладывает контурное просодическое акцентирование на один сегмент речи
     * (точный порт backend/intonation.py).
     */
    public static float[] applySegmentIntonation(
            float[] audio,
            int sr,
            String intonation,
            int exclAmount,
            int questAmount,
            int wordCount,
            boolean reserveHeadroom
    ) {
        return applySegmentIntonation(audio, sr, intonation, exclAmount, questAmount, wordCount, reserveHeadroom, null, "narration", 0.16f, false);
    }

    /**
     * Перегрузка для обратной совместимости без параметров роли.
     */
    public static float[] applySegmentIntonation(
            float[] audio,
            int sr,
            String intonation,
            int exclAmount,
            int questAmount,
            int wordCount,
            boolean reserveHeadroom,
            float[] narrativeContourSt
    ) {
        return applySegmentIntonation(audio, sr, intonation, exclAmount, questAmount, wordCount, reserveHeadroom, narrativeContourSt, "narration", 0.16f, false);
    }

    /**
     * Накладывает ролевой (прямая речь / авторская ремарка / повествовательная каденция)
     * и просодический контур на сегмент за ОДИН проход WSOLA (синхронно с backend/intonation.py).
     */
    public static float[] applySegmentIntonation(
            float[] audio,
            int sr,
            String intonation,
            int exclAmount,
            int questAmount,
            int wordCount,
            boolean reserveHeadroom,
            float[] narrativeContourSt,
            String role,
            float whPosNorm,
            boolean isStandalone
    ) {
        if (audio == null || audio.length < 256) {
            return audio != null ? audio : new float[0];
        }
        double eLvl = Math.max(0.0, Math.min(1.0, exclAmount / 100.0));
        double qLvl = Math.max(0.0, Math.min(1.0, questAmount / 100.0));
        double exprLvl = Math.max(eLvl, qLvl);
        double ellLvl = exprLvl;
        double baseDb = (reserveHeadroom && eLvl > 0.05) ? (-2.2 * eLvl) : 0.0;

        boolean hasManualContour = false;
        if (narrativeContourSt != null && narrativeContourSt.length == 5) {
            double maxAbs = 0.0;
            for (float v : narrativeContourSt) {
                maxAbs = Math.max(maxAbs, Math.abs(v));
            }
            hasManualContour = maxAbs >= 0.08;
        }
        if (exprLvl < 0.02 && !hasManualContour) {
            return audio;
        }

        String safeRole = role != null ? role : "narration";
        double[] rolePx = {0.0, 1.0};
        double[] rolePy = {0.0, 0.0};
        double[] roleTx = {0.0, 1.0};
        double[] roleTy = {1.0, 1.0};
        double roleDb = 0.0;
        double presenceDb = 0.0;
        double warmthDb = 0.0;

        if ("speech".equals(safeRole)) {
            rolePx = new double[]{0.0, 0.35, 1.0};
            rolePy = new double[]{0.70 * exprLvl, 0.80 * exprLvl, 0.55 * exprLvl};
            roleDb = 0.8 * exprLvl;
            presenceDb += 1.1 * exprLvl;
        } else if ("remark".equals(safeRole)) {
            rolePx = new double[]{0.00, 0.65, 1.00};
            rolePy = new double[]{-1.25 * exprLvl, -1.45 * exprLvl, -1.70 * exprLvl};
            roleDb = (wordCount <= 4 ? -3.0 : -2.6) * exprLvl;
            presenceDb -= 1.6 * exprLvl;
            if (wordCount <= 4 && exprLvl >= 0.05) {
                double tFast = 1.0 + 0.04 * exprLvl;
                roleTy = new double[]{tFast, tFast};
            }
        } else if ("plain".equals(intonation)) {
            if (isStandalone) {
                rolePx = new double[]{0.00, 0.60, 1.00};
                rolePy = new double[]{-0.75 * exprLvl, -1.00 * exprLvl, -1.25 * exprLvl};
                double tSlow = 1.0 - 0.13 * exprLvl;
                double tTail = 1.0 - 0.16 * exprLvl;
                roleTx = new double[]{0.00, 0.65, 1.00};
                roleTy = new double[]{tSlow, tSlow, tTail};
                roleDb = -1.6 * exprLvl;
            } else if (hasManualContour && wordCount >= 3) {
                rolePx = new double[]{0.00, 0.25, 0.50, 0.75, 1.00};
                rolePy = new double[5];
                for (int i = 0; i < 5; i++) {
                    rolePy[i] = Math.max(-1.8, Math.min(1.8, narrativeContourSt[i]));
                }
            } else if (wordCount >= 5 && exprLvl >= 0.05) {
                rolePx = new double[]{0.00, 0.20, 0.55, 0.85, 1.00};
                rolePy = new double[]{0.20 * exprLvl, 0.35 * exprLvl, 0.00, -0.50 * exprLvl, -0.75 * exprLvl};
                roleTx = new double[]{0.00, 0.80, 1.00};
                roleTy = new double[]{1.0, 1.0, 1.0 - 0.08 * exprLvl};
            }
        }

        double[] intonPx = {0.0, 1.0};
        double[] intonPy = {0.0, 0.0};
        double[] intonTx = {0.0, 1.0};
        double[] intonTy = {1.0, 1.0};
        double[] gx = {0.0, 1.0};
        double[] gy = {baseDb + roleDb, baseDb + roleDb};

        if ("excl".equals(intonation) && eLvl >= 0.02) {
            intonPx = new double[]{0.00, 0.28, 0.62, 0.86, 1.00};
            intonPy = new double[]{0.40 * eLvl, 1.65 * eLvl, 1.25 * eLvl, 0.30 * eLvl, -0.10 * eLvl};
            if (wordCount >= 2) {
                intonTx = new double[]{0.00, 0.68, 1.00};
                intonTy = new double[]{1.0 - 0.09 * eLvl, 1.0 - 0.07 * eLvl, 1.0 - 0.09 * eLvl};
            }
            warmthDb += 1.8 * eLvl;
            presenceDb += 2.1 * eLvl;
            gx = new double[]{0.00, 0.35, 0.80, 1.00};
            gy = new double[]{baseDb + roleDb + 2.5 * eLvl, baseDb + roleDb + 3.0 * eLvl, baseDb + roleDb + 2.3 * eLvl, baseDb + roleDb + 1.2 * eLvl};
        } else if ("quest_yesno".equals(intonation) && qLvl >= 0.02) {
            if (wordCount <= 2) {
                intonPx = new double[]{0.00, 0.35, 0.62, 0.78, 1.00};
                intonPy = new double[]{0.10 * qLvl, 0.55 * qLvl, 1.55 * qLvl, 1.30 * qLvl, 0.65 * qLvl};
            } else {
                intonPx = new double[]{0.00, 0.35, 0.58, 0.74, 1.00};
                intonPy = new double[]{0.00, 0.25 * qLvl, 1.15 * qLvl, 1.05 * qLvl, 0.10 * qLvl};
            }
            intonTx = new double[]{0.00, 0.65, 1.00};
            intonTy = new double[]{1.0, 1.0, 1.0 - 0.05 * qLvl};
            presenceDb += 0.9 * qLvl;
            gx = new double[]{0.00, 0.52, 0.76, 1.00};
            gy = new double[]{baseDb + roleDb, baseDb + roleDb + 0.5 * qLvl, baseDb + roleDb + 1.1 * qLvl, baseDb + roleDb + 0.3 * qLvl};
        } else if ("quest_wh".equals(intonation) && qLvl >= 0.02) {
            double p = Math.max(0.10, Math.min(0.55, (double) whPosNorm));
            double pPre = Math.max(0.02, p - 0.10);
            double pPost = Math.min(0.78, p + 0.18);
            intonPx = new double[]{0.00, pPre, p, pPost, 0.84, 1.00};
            intonPy = new double[]{0.35 * qLvl, 0.70 * qLvl, 1.25 * qLvl, 0.40 * qLvl, -0.20 * qLvl, -0.45 * qLvl};
            presenceDb += 0.8 * qLvl;
            gx = new double[]{0.00, p, pPost, 1.00};
            gy = new double[]{baseDb + roleDb + 0.8 * qLvl, baseDb + roleDb + 1.4 * qLvl, baseDb + roleDb + 0.3 * qLvl, baseDb + roleDb - 0.2 * qLvl};
        } else if ("excl_quest".equals(intonation) && exprLvl >= 0.02) {
            double lvl = exprLvl;
            intonPx = new double[]{0.00, 0.28, 0.66, 0.82, 1.00};
            intonPy = new double[]{0.50 * lvl, 1.25 * lvl, 1.75 * lvl, 1.45 * lvl, 0.75 * lvl};
            intonTx = new double[]{0.00, 1.00};
            intonTy = new double[]{1.0 - 0.06 * lvl, 1.0 - 0.06 * lvl};
            warmthDb += 1.4 * lvl;
            presenceDb += 2.0 * lvl;
            gx = new double[]{0.00, 0.45, 0.85, 1.00};
            gy = new double[]{baseDb + roleDb + 1.8 * lvl, baseDb + roleDb + 2.6 * lvl, baseDb + roleDb + 2.2 * lvl, baseDb + roleDb + 1.2 * lvl};
        } else if ("ellipsis".equals(intonation) && ellLvl >= 0.02) {
            intonPx = new double[]{0.00, 0.42, 0.72, 1.00};
            intonPy = new double[]{0.00, 0.35 * ellLvl, -0.15 * ellLvl, -0.55 * ellLvl};
            double tempoBase = wordCount <= 3 ? (1.0 - 0.08 * ellLvl) : 1.0;
            intonTx = new double[]{0.00, 0.55, 0.82, 1.00};
            intonTy = new double[]{tempoBase, tempoBase, 1.0 - 0.14 * ellLvl, 1.0 - 0.20 * ellLvl};
            gx = new double[]{0.00, 0.62, 0.84, 1.00};
            gy = new double[]{baseDb + roleDb, baseDb + roleDb, baseDb + roleDb - 1.5 * ellLvl, baseDb + roleDb - 2.8 * ellLvl};
        }

        // Объединяем узлы двух слоёв на общей сетке для одного чистого прохода WSOLA.
        java.util.TreeSet<Double> gridSet = new java.util.TreeSet<>();
        gridSet.add(0.0);
        gridSet.add(1.0);
        for (double v : rolePx) gridSet.add(Math.max(0.0, Math.min(1.0, v)));
        for (double v : intonPx) gridSet.add(Math.max(0.0, Math.min(1.0, v)));
        for (double v : roleTx) gridSet.add(Math.max(0.0, Math.min(1.0, v)));
        for (double v : intonTx) gridSet.add(Math.max(0.0, Math.min(1.0, v)));

        double[] grid = new double[gridSet.size()];
        double[] combPitch = new double[grid.length];
        double[] combTempo = new double[grid.length];
        int gi = 0;
        double maxPitchAbs = 0.0;
        double maxTempoDev = 0.0;
        for (double u : gridSet) {
            grid[gi] = u;
            double p = evalPiecewiseCos(u, rolePx, rolePy) + evalPiecewiseCos(u, intonPx, intonPy);
            double t = evalPiecewiseCos(u, roleTx, roleTy) * evalPiecewiseCos(u, intonTx, intonTy);
            combPitch[gi] = Math.max(-2.2, Math.min(2.2, p));
            combTempo[gi] = Math.max(0.75, Math.min(1.22, t));
            maxPitchAbs = Math.max(maxPitchAbs, Math.abs(combPitch[gi]));
            maxTempoDev = Math.max(maxTempoDev, Math.abs(combTempo[gi] - 1.0));
            gi++;
        }

        float[] out = audio;
        if (maxPitchAbs >= 0.05 || maxTempoDev >= 0.015) {
            out = applyWsolaPitchContour(out, sr, grid, combPitch, grid, combTempo);
        }
        if (Math.abs(warmthDb) >= 0.1) {
            out = biquadLowShelf(out, 180.0, warmthDb, sr, 0.85);
        }
        if (Math.abs(presenceDb) >= 0.1) {
            out = biquadPeaking(out, 2800.0, presenceDb, sr, 1.0);
        }
        boolean hasGain = false;
        for (double v : gy) {
            if (Math.abs(v) >= 0.05) {
                hasGain = true;
                break;
            }
        }
        if (hasGain) {
            out = applyGainEnvelope(out, gx, gy);
        }
        return out;
    }

    /** Временной алгоритм WSOLA для плавной модуляции высоты тона (полутона) и темпа без артефактов. */
    private static float[] applyWsolaPitchContour(
            float[] src,
            int sr,
            double[] pitchX,
            double[] pitchY,
            double[] tempoX,
            double[] tempoY
    ) {
        int n = src.length;
        int winLen = Math.max(256, (int) Math.round(sr * 0.024));
        if ((winLen & 1) == 1) winLen++;
        int hop = winLen / 2;
        if (n < winLen * 2) return src;

        float[] hann = new float[winLen];
        double twoPiOverW = 2.0 * Math.PI / winLen;
        for (int i = 0; i < winLen; i++) {
            hann[i] = (float) (0.5 - 0.5 * Math.cos(twoPiOverW * i));
        }

        int searchRad = Math.max(32, (int) Math.round(sr * 0.006));
        int corrStride = 4;
        int candStep = 4;

        int outCap = (int) (n * 1.35) + winLen * 4;
        float[] out = new float[outCap];
        float[] norm = new float[outCap];

        double inPos = 0.0;
        int outPos = 0;

        while (inPos < n - 1 && outPos + winLen < outCap) {
            double u = Math.max(0.0, Math.min(1.0, inPos / Math.max(1, n - 1)));
            double semitones = (pitchX != null && pitchY != null) ? evalPiecewiseCos(u, pitchX, pitchY) : 0.0;
            double tempo = (tempoX != null && tempoY != null) ? evalPiecewiseCos(u, tempoX, tempoY) : 1.0;
            double pitchRatio = Math.pow(2.0, Math.max(-4.5, Math.min(4.5, semitones)) / 12.0);

            int bestOffset = 0;
            if (outPos >= hop) {
                double refEnergy = 0.0;
                for (int j = 0; j < hop; j += corrStride) {
                    float r = out[outPos + j];
                    refEnergy += r * r;
                }
                if (refEnergy > 1e-7) {
                    int lo = Math.max(0, (int) inPos - searchRad);
                    int hi = Math.min(n - (int) Math.ceil(hop * pitchRatio) - 2, (int) inPos + searchRad);
                    double bestScore = -1e18;
                    for (int cand = lo; cand <= hi; cand += candStep) {
                        double score = 0.0;
                        for (int j = 0; j < hop; j += corrStride) {
                            double idxF = cand + j * pitchRatio;
                            int idxI = (int) idxF;
                            float frac = (float) (idxF - idxI);
                            float sample = src[idxI] * (1f - frac) + src[idxI + 1] * frac;
                            score += out[outPos + j] * sample;
                        }
                        if (score > bestScore) {
                            bestScore = score;
                            bestOffset = cand - (int) inPos;
                        }
                    }
                }
            }

            double baseIn = Math.max(0.0, inPos + bestOffset);
            double maxIn = n - 2;
            for (int k = 0; k < winLen; k++) {
                double posF = baseIn + k * pitchRatio;
                if (posF > maxIn) posF = maxIn;
                int idx0 = (int) posF;
                float frac = (float) (posF - idx0);
                float g = src[idx0] * (1f - frac) + src[idx0 + 1] * frac;
                float w = hann[k];
                out[outPos + k] += g * w;
                norm[outPos + k] += w;
            }

            inPos += hop * Math.max(0.75, Math.min(1.30, tempo));
            outPos += hop;
        }

        int finalLen = Math.min(outCap, outPos + hop);
        float[] res = new float[finalLen];
        for (int i = 0; i < finalLen; i++) {
            res[i] = norm[i] > 1e-3f ? (out[i] / norm[i]) : out[i];
        }
        return res;
    }

    private static double evalPiecewiseCos(double u, double[] xs, double[] ys) {
        if (u <= xs[0]) return ys[0];
        int last = xs.length - 1;
        if (u >= xs[last]) return ys[last];
        for (int i = 0; i < last; i++) {
            if (u >= xs[i] && u <= xs[i + 1]) {
                double t = (u - xs[i]) / Math.max(1e-6, xs[i + 1] - xs[i]);
                double smooth = 0.5 - 0.5 * Math.cos(Math.PI * t);
                return ys[i] + (ys[i + 1] - ys[i]) * smooth;
            }
        }
        return ys[last];
    }

    private static float[] scaleLinear(float[] audio, float gain) {
        float[] out = new float[audio.length];
        for (int i = 0; i < audio.length; i++) {
            out[i] = audio[i] * gain;
        }
        return out;
    }

    private static float[] applyGainEnvelope(float[] audio, double[] gx, double[] gy) {
        int n = audio.length;
        float[] out = new float[n];
        float peak = 0f;
        double invN = n > 1 ? 1.0 / (n - 1) : 0.0;
        for (int i = 0; i < n; i++) {
            double u = i * invN;
            double db = evalPiecewiseCos(u, gx, gy);
            float v = (float) (audio[i] * Math.pow(10.0, db / 20.0));
            out[i] = v;
            float a = Math.abs(v);
            if (a > peak) peak = a;
        }
        if (peak > 0.94f) {
            double invTanh = 1.0 / Math.tanh(1.15);
            for (int i = 0; i < n; i++) {
                out[i] = (float) (Math.tanh(out[i] * 1.15) * invTanh);
            }
        }
        return out;
    }

    /** Применяет каскад RBJ-биквадратных фильтров (High-Pass + 4 полосы EQ). */
    private static float[] applyEqualizer(float[] x, int sr, DspConfig cfg) {
        float[] y = x;
        if (cfg.highpassHz >= 30) {
            y = biquadHighpass(y, cfg.highpassHz, sr, 0.7071);
        }
        if (Math.abs(cfg.lowDb) >= 0.1f) {
            y = biquadLowShelf(y, 180.0, cfg.lowDb, sr, 0.85);
        }
        if (Math.abs(cfg.midDb) >= 0.1f) {
            y = biquadPeaking(y, 500.0, cfg.midDb, sr, 1.15);
        }
        if (Math.abs(cfg.presenceDb) >= 0.1f) {
            y = biquadPeaking(y, 2800.0, cfg.presenceDb, sr, 1.05);
        }
        if (Math.abs(cfg.airDb) >= 0.1f) {
            y = biquadHighShelf(y, 8000.0, cfg.airDb, sr, 0.85);
        }
        return y;
    }

    /** Выполняет прямую фильтрацию биквадратной секцией (Direct Form II Transposed). */
    private static float[] runBiquad(float[] x, double b0, double b1, double b2, double a0, double a1, double a2) {
        double nb0 = b0 / a0, nb1 = b1 / a0, nb2 = b2 / a0;
        double na1 = a1 / a0, na2 = a2 / a0;
        float[] out = new float[x.length];
        double z1 = 0.0, z2 = 0.0;
        for (int i = 0; i < x.length; i++) {
            double in = x[i];
            double y = nb0 * in + z1;
            z1 = nb1 * in - na1 * y + z2;
            z2 = nb2 * in - na2 * y;
            out[i] = (float) y;
        }
        return out;
    }

    /** Формирует нормализованную 6-элементную SOS-секцию биквадратного фильтра {b0, b1, b2, 1.0, a1, a2}. */
    private static double[] makeNormalizedSos(double b0, double b1, double b2, double a0, double a1, double a2) {
        return new double[]{b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0};
    }

    private static double[] makeHighpassSos(double freq, int sr, double q) {
        double w0 = 2.0 * Math.PI * Math.min(Math.max(freq, 20.0), sr * 0.45) / sr;
        double cosW = Math.cos(w0);
        double alpha = Math.sin(w0) / (2.0 * q);
        return makeNormalizedSos((1 + cosW) / 2, -(1 + cosW), (1 + cosW) / 2, 1 + alpha, -2 * cosW, 1 - alpha);
    }

    private static double[] makeLowShelfSos(double freq, double gainDb, int sr, double slope) {
        double a = Math.pow(10.0, gainDb / 40.0);
        double w0 = 2.0 * Math.PI * Math.min(Math.max(freq, 30.0), sr * 0.45) / sr;
        double cosW = Math.cos(w0);
        double alpha = Math.sin(w0) / 2.0 * Math.sqrt((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0);
        double tsa = 2.0 * Math.sqrt(a) * alpha;
        return makeNormalizedSos(
                a * ((a + 1) - (a - 1) * cosW + tsa),
                2 * a * ((a - 1) - (a + 1) * cosW),
                a * ((a + 1) - (a - 1) * cosW - tsa),
                (a + 1) + (a - 1) * cosW + tsa,
                -2 * ((a - 1) + (a + 1) * cosW),
                (a + 1) + (a - 1) * cosW - tsa
        );
    }

    private static double[] makeHighShelfSos(double freq, double gainDb, int sr, double slope) {
        double a = Math.pow(10.0, gainDb / 40.0);
        double w0 = 2.0 * Math.PI * Math.min(Math.max(freq, 1000.0), sr * 0.45) / sr;
        double cosW = Math.cos(w0);
        double alpha = Math.sin(w0) / 2.0 * Math.sqrt((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0);
        double tsa = 2.0 * Math.sqrt(a) * alpha;
        return makeNormalizedSos(
                a * ((a + 1) + (a - 1) * cosW + tsa),
                -2 * a * ((a - 1) + (a + 1) * cosW),
                a * ((a + 1) + (a - 1) * cosW - tsa),
                (a + 1) - (a - 1) * cosW + tsa,
                2 * ((a - 1) - (a + 1) * cosW),
                (a + 1) - (a - 1) * cosW - tsa
        );
    }

    private static double[] makePeakingSos(double freq, double gainDb, int sr, double q) {
        double a = Math.pow(10.0, gainDb / 40.0);
        double w0 = 2.0 * Math.PI * Math.min(Math.max(freq, 40.0), sr * 0.45) / sr;
        double cosW = Math.cos(w0);
        double alpha = Math.sin(w0) / (2.0 * q);
        return makeNormalizedSos(1 + alpha * a, -2 * cosW, 1 - alpha * a, 1 + alpha / a, -2 * cosW, 1 - alpha / a);
    }

    private static double[] makeLowpassSos(double freq, int sr, double q) {
        double w0 = 2.0 * Math.PI * Math.min(Math.max(freq, 200.0), sr * 0.45) / sr;
        double cosW = Math.cos(w0);
        double alpha = Math.sin(w0) / (2.0 * q);
        return makeNormalizedSos((1.0 - cosW) / 2.0, 1.0 - cosW, (1.0 - cosW) / 2.0, 1.0 + alpha, -2.0 * cosW, 1.0 - alpha);
    }

    private static double[] makeBandpassSos(double freq, int sr, double q) {
        double w0 = 2.0 * Math.PI * Math.min(Math.max(freq, 200.0), sr * 0.45) / sr;
        double cosW = Math.cos(w0);
        double alpha = Math.sin(w0) / (2.0 * q);
        return makeNormalizedSos(alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * cosW, 1.0 - alpha);
    }

    private static float[] runSosBiquad(float[] x, double[] s) {
        return runBiquad(x, s[0], s[1], s[2], s[3], s[4], s[5]);
    }

    private static float[] biquadHighpass(float[] x, double freq, int sr, double q) {
        return runSosBiquad(x, makeHighpassSos(freq, sr, q));
    }

    private static float[] biquadLowShelf(float[] x, double freq, double gainDb, int sr, double slope) {
        return runSosBiquad(x, makeLowShelfSos(freq, gainDb, sr, slope));
    }

    private static float[] biquadHighShelf(float[] x, double freq, double gainDb, int sr, double slope) {
        return runSosBiquad(x, makeHighShelfSos(freq, gainDb, sr, slope));
    }

    private static float[] biquadPeaking(float[] x, double freq, double gainDb, int sr, double q) {
        return runSosBiquad(x, makePeakingSos(freq, gainDb, sr, q));
    }

    /** Прогоняет каскад нормализованных SOS-секций по массиву double на месте (Direct Form II Transposed). */
    private static void runSosInPlace(double[] buf, List<double[]> sections) {
        for (double[] s : sections) {
            double nb0 = s[0], nb1 = s[1], nb2 = s[2];
            double na1 = s[4], na2 = s[5];
            double z1 = 0.0, z2 = 0.0;
            for (int i = 0; i < buf.length; i++) {
                double in = buf[i];
                double y = nb0 * in + z1;
                z1 = nb1 * in - na1 * y + z2;
                z2 = nb2 * in - na2 * y;
                buf[i] = y;
            }
        }
    }

    /** Разворачивает массив double на месте для обратного прохода нуль-фазовой фильтрации. */
    private static void reverseInPlace(double[] buf) {
        int l = 0, r = buf.length - 1;
        while (l < r) {
            double tmp = buf[l];
            buf[l] = buf[r];
            buf[r] = tmp;
            l++;
            r--;
        }
    }

    /**
     * Нуль-фазовая фильтрация каскадом биквадратных SOS-секций (порт scipy.signal.sosfiltfilt):
     * прямой проход -> разворот -> обратный проход -> обратный разворот с нечётным отражением краёв.
     * Обеспечивает строго нулевую групповую задержку (0.0 мс) без фазового окрашивания согласных.
     */
    private static float[] runSosZeroPhase(float[] audio, List<double[]> sections) {
        if (audio == null || audio.length == 0 || sections == null || sections.isEmpty()) {
            return audio != null ? audio : new float[0];
        }
        int n = audio.length;
        if (n < 16) {
            double[] buf = new double[n];
            for (int i = 0; i < n; i++) buf[i] = audio[i];
            runSosInPlace(buf, sections);
            float[] out = new float[n];
            for (int i = 0; i < n; i++) out[i] = (float) buf[i];
            return out;
        }
        int pad = Math.min(128, Math.max(0, n - 2));
        double[] buf = new double[n + 2 * pad];
        double x0 = audio[0];
        double xLast = audio[n - 1];
        for (int i = 0; i < pad; i++) {
            buf[i] = 2.0 * x0 - audio[pad - i];
        }
        for (int i = 0; i < n; i++) {
            buf[pad + i] = audio[i];
        }
        for (int i = 0; i < pad; i++) {
            buf[pad + n + i] = 2.0 * xLast - audio[n - 2 - i];
        }

        runSosInPlace(buf, sections);
        reverseInPlace(buf);
        runSosInPlace(buf, sections);
        reverseInPlace(buf);

        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            out[i] = (float) buf[pad + i];
        }
        return out;
    }

    /** Индивидуальный профиль очистки одного встроенного голоса Silero v5 (синхронно с silero_voice_tuning.py). */
    private static final class SileroVoiceProfile {
        final double highpassHz;
        final double lowpassHz;
        final double[][] notches;
        final double shelfFreqHz;
        final double shelfGainDb;
        final double deessAmount;
        final double lowShelfFreqHz;
        final double lowShelfGainDb;

        SileroVoiceProfile(
                double highpassHz,
                double lowpassHz,
                double[][] notches,
                double shelfFreqHz,
                double shelfGainDb,
                double deessAmount
        ) {
            this(highpassHz, lowpassHz, notches, shelfFreqHz, shelfGainDb, deessAmount, 220.0, 0.0);
        }

        SileroVoiceProfile(
                double highpassHz,
                double lowpassHz,
                double[][] notches,
                double shelfFreqHz,
                double shelfGainDb,
                double deessAmount,
                double lowShelfFreqHz,
                double lowShelfGainDb
        ) {
            this.highpassHz = highpassHz;
            this.lowpassHz = lowpassHz;
            this.notches = notches;
            this.shelfFreqHz = shelfFreqHz;
            this.shelfGainDb = shelfGainDb;
            this.deessAmount = deessAmount;
            this.lowShelfFreqHz = lowShelfFreqHz;
            this.lowShelfGainDb = lowShelfGainDb;
        }
    }

    private static final Map<String, SileroVoiceProfile> SILERO_VOICE_PROFILES = new HashMap<>();
    private static final SileroVoiceProfile DEFAULT_SILERO_PROFILE = new SileroVoiceProfile(
            92.0, 12200.0, new double[][]{{5800.0, -4.0, 7.5}}, 7400.0, 0.0, 0.0
    );

    static {
        // --- Женские голоса (11) ---
        SILERO_VOICE_PROFILES.put("ru_ekaterina", new SileroVoiceProfile(
                102.0, 12600.0, new double[][]{{5824.0, -5.4, 8.1}, {3879.0, -2.1, 5.4}, {9398.0, -1.6, 8.5}}, 7400.0, 0.0, 0.0));
        SILERO_VOICE_PROFILES.put("ru_vika", new SileroVoiceProfile(
                100.0, 8600.0,
                new double[][]{{1289.0, -4.5, 3.8}, {3000.0, -5.8, 2.2}, {4750.0, -4.5, 1.6}, {5780.0, -6.8, 5.5}},
                6400.0, -3.6, 0.30, 220.0, 1.0));
        SILERO_VOICE_PROFILES.put("ru_oksana", new SileroVoiceProfile(
                102.0, 9800.0, new double[][]{{5789.0, -3.9, 8.0}, {6539.0, -1.7, 8.5}}, 7400.0, -4.8, 0.0));
        SILERO_VOICE_PROFILES.put("ru_karina", new SileroVoiceProfile(
                100.0, 8300.0,
                new double[][]{{1210.0, -4.2, 3.8}, {1750.0, -2.8, 2.6}, {2015.0, -3.6, 3.4}, {3110.0, -5.6, 5.2}, {4115.0, -6.6, 5.8}, {5790.0, -4.5, 5.5}, {6780.0, -4.5, 4.5}},
                6400.0, -3.4, 0.40, 230.0, 2.0));
        SILERO_VOICE_PROFILES.put("ru_albina", new SileroVoiceProfile(
                102.0, 11900.0, new double[][]{{5824.0, -5.5, 8.1}, {4008.0, -3.1, 5.6}, {3012.0, -1.9, 4.2}}, 7400.0, 0.0, 0.0));
        SILERO_VOICE_PROFILES.put("ru_alfia", new SileroVoiceProfile(
                102.0, 12600.0, new double[][]{{6620.0, -5.8, 6.6}, {4055.0, -4.0, 5.6}, {1805.0, -2.2, 3.2}}, 7400.0, 0.0, 0.0));
        SILERO_VOICE_PROFILES.put("ru_alfia2", new SileroVoiceProfile(
                102.0, 12600.0,
                new double[][]{{8550.0, -13.5, 8.8}, {8840.0, -5.8, 6.2}, {5812.0, -9.2, 8.0}, {7280.0, -4.8, 7.0}},
                7400.0, 0.0, 0.0));
        SILERO_VOICE_PROFILES.put("ru_aigul", new SileroVoiceProfile(
                102.0, 12200.0,
                new double[][]{{3996.0, -6.5, 6.2}, {4325.0, -4.8, 6.2}, {3100.0, -4.0, 4.4}, {5940.0, -9.2, 6.2}, {9305.0, -4.8, 8.5}, {7150.0, -2.5, 7.0}, {6540.0, -2.5, 7.5}},
                7400.0, -5.5, 0.65));
        SILERO_VOICE_PROFILES.put("ru_ramilia", new SileroVoiceProfile(
                98.0, 8800.0,
                new double[][]{{680.0, -2.5, 1.25}, {1688.0, -1.8, 3.2}, {2640.0, -3.0, 3.2}, {3545.0, -4.4, 3.6}, {5777.0, -3.2, 5.5}},
                6500.0, -2.4, 0.0, 215.0, 0.8));
        SILERO_VOICE_PROFILES.put("ru_zara", new SileroVoiceProfile(
                102.0, 12600.0,
                new double[][]{{8550.0, -13.8, 8.6}, {8820.0, -4.5, 7.0}, {5810.0, -10.8, 7.6}, {5450.0, -4.5, 7.2}, {5121.0, -5.2, 6.8}, {6586.0, -9.4, 6.8}, {7195.0, -6.8, 7.2}, {2953.0, -2.8, 4.8}},
                7400.0, 0.0, 0.0));
        SILERO_VOICE_PROFILES.put("ru_zinaida", new SileroVoiceProfile(
                102.0, 11900.0, new double[][]{{2906.0, -9.8, 6.0}, {5754.0, -10.2, 8.0}, {4312.0, -2.0, 6.3}}, 7400.0, 0.0, 0.0));
        // --- Мужские голоса (13) ---
        SILERO_VOICE_PROFILES.put("ru_alexandr", new SileroVoiceProfile(
                92.0, 12600.0, new double[][]{{2694.0, -4.3, 3.8}, {5791.0, -4.5, 8.0}, {7148.0, -1.6, 8.5}}, 7400.0, 0.0, 0.0));
        SILERO_VOICE_PROFILES.put("ru_dmitriy", new SileroVoiceProfile(
                90.0, 7300.0,
                new double[][]{{1455.0, -3.2, 3.2}, {3050.0, -4.4, 1.35}, {5824.0, -4.4, 6.0}, {6600.0, -3.6, 4.5}},
                6200.0, -5.0, 0.40, 200.0, 0.0));
        SILERO_VOICE_PROFILES.put("ru_igor", new SileroVoiceProfile(
                86.0, 12600.0, new double[][]{{1805.0, -5.8, 3.2}, {2238.0, -1.9, 3.2}}, 7400.0, 0.0, 0.0));
        SILERO_VOICE_PROFILES.put("ru_roman", new SileroVoiceProfile(
                108.0, 12600.0, new double[][]{{5836.0, -6.7, 8.1}, {4746.0, -2.9, 6.6}, {7336.0, -1.6, 8.5}}, 7400.0, 0.0, 0.0));
        SILERO_VOICE_PROFILES.put("ru_bogdan", new SileroVoiceProfile(
                92.0, 8400.0,
                new double[][]{{1400.0, -3.4, 3.0}, {1820.0, -2.8, 1.8}, {2620.0, -4.2, 2.6}, {3560.0, -7.6, 3.6}, {4810.0, -3.5, 3.2}, {5824.0, -7.2, 6.0}},
                6600.0, -3.6, 0.0, 210.0, 1.0));
        SILERO_VOICE_PROFILES.put("ru_eduard", new SileroVoiceProfile(
                86.0, 12600.0, new double[][]{{5789.0, -5.4, 8.0}, {2250.0, -3.6, 3.2}, {3844.0, -2.8, 5.3}, {4500.0, -1.8, 6.2}}, 7400.0, 0.0, 0.0));
        SILERO_VOICE_PROFILES.put("ru_safarhuja", new SileroVoiceProfile(
                94.0, 8000.0,
                new double[][]{{1850.0, -2.4, 1.8}, {2620.0, -5.6, 3.6}, {3590.0, -6.8, 4.2}, {4550.0, -3.8, 3.8}, {5836.0, -6.2, 6.0}},
                6400.0, -4.4, 0.0, 200.0, 0.8));
        SILERO_VOICE_PROFILES.put("ru_kejilgan", new SileroVoiceProfile(
                108.0, 12600.0, new double[][]{{2918.0, -7.8, 4.4}, {5801.0, -9.2, 7.8}, {2320.0, -2.6, 4.2}, {6516.0, -3.5, 8.0}}, 7400.0, 0.0, 0.0));
        SILERO_VOICE_PROFILES.put("ru_miyau", new SileroVoiceProfile(
                88.0, 12600.0, new double[][]{{5777.0, -5.4, 8.0}, {9316.0, -1.6, 8.5}}, 7400.0, 0.0, 0.0));
        SILERO_VOICE_PROFILES.put("bel_anatoliy", new SileroVoiceProfile(
                88.0, 9000.0,
                new double[][]{{1520.0, -2.6, 1.6}, {2440.0, -4.4, 2.8}, {3340.0, -5.5, 2.4}, {4820.0, -6.0, 2.2}, {5820.0, -7.4, 4.5}},
                6600.0, -2.6, 0.0, 210.0, 0.6));
        SILERO_VOICE_PROFILES.put("ru_marat", new SileroVoiceProfile(
                84.0, 9000.0,
                new double[][]{{1350.0, -4.4, 3.5}, {2710.0, -8.0, 1.7}, {4867.0, -3.6, 4.8}, {5820.0, -3.8, 5.5}, {6839.0, -5.2, 4.5}},
                6600.0, -2.4, 0.0, 230.0, 2.0));
        SILERO_VOICE_PROFILES.put("ru_sibday", new SileroVoiceProfile(
                88.0, 9200.0,
                new double[][]{{1494.0, -6.0, 4.4}, {2550.0, -3.2, 2.4}, {3350.0, -5.4, 1.7}, {5809.0, -4.2, 6.0}},
                6600.0, -2.0, 0.35, 200.0, -0.6));
        SILERO_VOICE_PROFILES.put("ru_gamat", new SileroVoiceProfile(
                96.0, 8200.0,
                new double[][]{{835.0, -4.2, 4.0}, {1410.0, -5.6, 3.2}, {2010.0, -2.6, 3.5}, {3700.0, -3.4, 3.4}, {5836.0, -4.2, 6.0}},
                6400.0, -4.8, 0.0, 200.0, -1.4));
    }

    /** Фазово-когерентный нуль-фазовый де-эссер в полосе ~7 кГц без АМ-дребезга и гребенчатого звона. */
    private static float[] applyDynamicDeesser(float[] audio, int sr, double amount) {
        double amt = Math.max(0.0, Math.min(1.0, amount));
        if (amt <= 0.01 || sr < 16000 || audio.length < 16) {
            return audio;
        }
        float[] sib = runSosZeroPhase(audio, Collections.singletonList(makeBandpassSos(7000.0, sr, 0.85)));

        // Нуль-фазовая огибающая 16 мс: прямой и обратный проход EMA гасят F0-пульсации без задержки атаки.
        double alpha = 1.0 - Math.exp(-1.0 / Math.max(1.0, sr * 0.016));
        int n = audio.length;
        int pad = Math.min(128, Math.max(0, n - 2));
        double[] envBuf = new double[n + 2 * pad];
        for (int i = 0; i < pad; i++) {
            envBuf[i] = Math.abs(sib[pad - i]);
        }
        for (int i = 0; i < n; i++) {
            envBuf[pad + i] = Math.abs(sib[i]);
        }
        for (int i = 0; i < pad; i++) {
            envBuf[pad + n + i] = Math.abs(sib[n - 2 - i]);
        }
        double state = envBuf[0];
        for (int i = 0; i < envBuf.length; i++) {
            state = alpha * envBuf[i] + (1.0 - alpha) * state;
            envBuf[i] = state;
        }
        state = envBuf[envBuf.length - 1];
        for (int i = envBuf.length - 1; i >= 0; i--) {
            state = alpha * envBuf[i] + (1.0 - alpha) * state;
            envBuf[i] = Math.max(0.0, state);
        }

        double sqSum = 0.0;
        for (float v : audio) {
            sqSum += (double) v * v;
        }
        double rmsSpeech = Math.sqrt(sqSum / n + 1e-12);
        double thr = Math.max(1e-4, rmsSpeech * 0.085);

        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            double env = envBuf[pad + i];
            double excess = Math.max(0.0, env - thr);
            double att = Math.min(0.75 * amt, (excess / (env + 1e-9)) * (0.95 * amt));
            out[i] = (float) (audio[i] - sib[i] * att);
        }
        return out;
    }

    /** Применяет нуль-фазовую индивидуальную очистку от звона, дребезжания и сибилянтов для голоса Silero v5. */
    public static float[] applySileroVoiceCleanup(float[] audio, int sr, String speakerKey) {
        if (audio == null || audio.length < 64 || sr <= 0) {
            return audio != null ? audio : new float[0];
        }
        float[] x = softTruePeakLimit(audio, -1.0);
        SileroVoiceProfile prof = (speakerKey != null && SILERO_VOICE_PROFILES.containsKey(speakerKey))
                ? SILERO_VOICE_PROFILES.get(speakerKey)
                : DEFAULT_SILERO_PROFILE;

        // В нуль-фазовой фильтрации сигнал проходит каждый биквад дважды, поэтому для HPF/LPF берётся
        // 1 секция Q=0.7071 (в сумме LR4), а для peaking и шельфов передаётся половина усиления (gainDb * 0.5).
        List<double[]> sections = new ArrayList<>();
        if (prof.highpassHz >= 30.0) {
            sections.add(makeHighpassSos(prof.highpassHz, sr, 0.7071));
        }
        if (Math.abs(prof.lowShelfGainDb) >= 0.1 && prof.lowShelfFreqHz >= 40.0 && prof.lowShelfFreqHz < sr * 0.45) {
            sections.add(makeLowShelfSos(prof.lowShelfFreqHz, prof.lowShelfGainDb * 0.5, sr, 0.85));
        }
        for (double[] notch : prof.notches) {
            double freqHz = notch[0];
            double gainDb = notch[1];
            double q = notch[2];
            if (Math.abs(gainDb) >= 0.1 && freqHz >= 100.0 && freqHz < sr * 0.45) {
                sections.add(makePeakingSos(freqHz, gainDb * 0.5, sr, q));
            }
        }
        if (Math.abs(prof.shelfGainDb) >= 0.1 && prof.shelfFreqHz < sr * 0.45) {
            sections.add(makeHighShelfSos(prof.shelfFreqHz, prof.shelfGainDb * 0.5, sr, 0.85));
        }
        if (prof.lowpassHz < sr * 0.44) {
            sections.add(makeLowpassSos(prof.lowpassHz, sr, 0.7071));
        }
        if (!sections.isEmpty()) {
            x = runSosZeroPhase(x, sections);
        }
        if (prof.deessAmount > 0.01) {
            x = applyDynamicDeesser(x, sr, prof.deessAmount);
        }
        return softTruePeakLimit(x, -1.0);
    }

    /** Мягкий голосовой компрессор с огибающей 12 мс и насыщением tanh. */
    private static float[] applyCompressor(float[] x, int sr, int amountPct) {
        double amount = Math.max(0.0, Math.min(100.0, amountPct)) / 100.0;
        double alpha = 1.0 - Math.exp(-1.0 / Math.max(1.0, sr * 0.012));
        double thresholdDb = -12.0 - 14.0 * amount;
        double ratio = 1.0 + 4.5 * amount;
        double drive = 1.0 + 0.5 * amount;
        double invTanhDrive = 1.0 / Math.tanh(drive);

        float[] out = new float[x.length];
        double env = 0.0;
        for (int i = 0; i < x.length; i++) {
            double rect = Math.abs(x[i]);
            env = alpha * rect + (1.0 - alpha) * env;
            double envDb = 20.0 * Math.log10(Math.max(env, 1e-6));
            double overDb = Math.max(0.0, envDb - thresholdDb);
            double gain = Math.pow(10.0, -(overDb * (1.0 - 1.0 / ratio)) / 20.0);
            out[i] = (float) (Math.tanh(x[i] * gain * drive) * invTanhDrive);
        }
        return out;
    }

    /** Роботизированный кибер-эффект: двойной гребенчатый резонатор + кольцевая модуляция 44 Гц. */
    private static float[] applyRobotEffect(float[] x, int sr, int amountPct) {
        double amount = Math.max(0.0, Math.min(100.0, amountPct)) / 100.0;
        int d1 = Math.max(8, (int) Math.round(sr * 0.0062));
        int d2 = Math.max(10, (int) Math.round(sr * 0.0089));
        double fb1 = 0.42 + 0.30 * amount;
        double fb2 = 0.35 + 0.25 * amount;
        double modDepth = 0.18 + 0.42 * amount;

        double[] c1 = new double[x.length];
        double[] c2 = new double[x.length];
        double[] wet = new double[x.length];
        double drySq = 0.0, wetSq = 0.0;

        for (int i = 0; i < x.length; i++) {
            double in = x[i];
            drySq += in * in;
            c1[i] = in + (i >= d1 ? fb1 * c1[i - d1] : 0.0);
            c2[i] = in + (i >= d2 ? fb2 * c2[i - d2] : 0.0);
            double carrier = (1.0 - modDepth) + modDepth * Math.sin(2.0 * Math.PI * 44.0 * i / sr);
            wet[i] = (0.55 * c1[i] + 0.45 * c2[i]) * carrier;
            wetSq += wet[i] * wet[i];
        }

        double rmsScale = Math.sqrt(drySq / x.length + 1e-8) / Math.sqrt(wetSq / x.length + 1e-8);
        double mix = 0.35 + 0.55 * amount;
        float[] out = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = (float) ((1.0 - mix) * x[i] + mix * wet[i] * rmsScale);
        }
        return out;
    }

    /** Удаляет длинную тишину по краям абзаца с плавным фейдом 5 мс. */
    private static float[] trimSilence(float[] x, int sr, float thresholdDb, int padMs) {
        float thr = (float) Math.pow(10.0, thresholdDb / 20.0);
        int first = -1, last = -1;
        for (int i = 0; i < x.length; i++) {
            if (Math.abs(x[i]) > thr) {
                if (first < 0) first = i;
                last = i;
            }
        }
        if (first < 0) return x;
        int pad = (int) (sr * Math.max(0, padMs) / 1000.0);
        int start = Math.max(0, first - pad);
        int end = Math.min(x.length, last + pad + 1);
        float[] out = new float[end - start];
        System.arraycopy(x, start, out, 0, out.length);

        int fade = Math.min((int) (sr * 0.005), out.length / 4);
        for (int i = 0; i < fade; i++) {
            float k = i / (float) fade;
            out[i] *= k;
            out[out.length - 1 - i] *= k;
        }
        return out;
    }

    /** Масштабирует пик сигнала к targetDbfs и ограничивает диапазон [-1, 1]. */
    private static void normalizePeak(float[] x, float targetDbfs) {
        float peak = 0f;
        for (float v : x) {
            float a = Math.abs(v);
            if (a > peak) peak = a;
        }
        if (peak < 1e-6f) return;
        float scale = (float) Math.pow(10.0, targetDbfs / 20.0) / peak;
        for (int i = 0; i < x.length; i++) {
            float v = x[i] * scale;
            x[i] = Math.max(-1f, Math.min(1f, v));
        }
    }

    /**
     * Измеряет интегральную воспринимаемую громкость моно-сигнала в LUFS (ITU-R BS.1770-4).
     * Использует 2-ступенчатый K-weighting фильтр и гейтирование блоками 400 мс (шаг 100 мс).
     */
    public static double measureLufs(float[] x, int sr) {
        if (x == null || x.length == 0 || sr <= 0) {
            return -70.0;
        }
        float[] weighted;
        if (sr == 48000) {
            // Точные табличные коэффициенты ITU-R BS.1770-4 для 48 кГц.
            weighted = runBiquad(x, 1.53512485958697, -2.69169618940638, 1.19839281085285,
                    1.0, -1.69065929318241, 0.73248077421585);
            weighted = runBiquad(weighted, 1.0, -2.0, 1.0,
                    1.0, -1.99004745483398, 0.99007225036621);
        } else {
            weighted = biquadHighShelf(x, 1681.97, 4.0, sr, 0.7071);
            weighted = biquadHighpass(weighted, 38.13, sr, 0.5003);
        }

        int blockLen = Math.max(1, (int) Math.round(sr * 0.40));
        int hopLen = Math.max(1, (int) Math.round(sr * 0.10));

        if (weighted.length < blockLen) {
            double activeSum = 0.0;
            int activeCount = 0;
            double allSum = 0.0;
            for (float v : weighted) {
                double sq = (double) v * v;
                allSum += sq;
                if (Math.abs(v) > 0.0056f) {
                    activeSum += sq;
                    activeCount++;
                }
            }
            double meanSq = activeCount >= 32 ? (activeSum / activeCount) : (allSum / weighted.length);
            if (meanSq <= 1e-12) return -70.0;
            return -0.691 + 10.0 * Math.log10(meanSq);
        }

        double[] csum = new double[weighted.length + 1];
        for (int i = 0; i < weighted.length; i++) {
            double v = weighted[i];
            csum[i + 1] = csum[i] + v * v;
        }

        int numBlocks = (weighted.length - blockLen) / hopLen + 1;
        double[] powers = new double[numBlocks];
        double absThr = Math.pow(10.0, (-70.0 + 0.691) / 10.0);
        double absSum = 0.0;
        int absCount = 0;
        for (int b = 0; b < numBlocks; b++) {
            int s = b * hopLen;
            double p = (csum[s + blockLen] - csum[s]) / blockLen;
            powers[b] = p;
            if (p > absThr) {
                absSum += p;
                absCount++;
            }
        }
        if (absCount == 0) return -70.0;

        double relThr = (absSum / absCount) * 0.1; // -10 LU
        double relSum = 0.0;
        int relCount = 0;
        for (double p : powers) {
            if (p > absThr && p > relThr) {
                relSum += p;
                relCount++;
            }
        }
        double finalPower = relCount > 0 ? (relSum / relCount) : (absSum / absCount);
        if (finalPower <= 1e-12) return -70.0;
        return -0.691 + 10.0 * Math.log10(finalPower);
    }

    /** Мягко ограничивает пики сигнала до ceilingDbfs с плавным tanh-коленом без клиппинга. */
    public static float[] softTruePeakLimit(float[] audio, double ceilingDbfs) {
        if (audio == null || audio.length == 0) return audio != null ? audio : new float[0];
        double ceiling = Math.pow(10.0, ceilingDbfs / 20.0);
        float peak = 0f;
        for (float v : audio) {
            float a = Math.abs(v);
            if (a > peak) peak = a;
        }
        if (peak <= ceiling) return audio;

        double knee = ceiling * 0.85;
        double headroom = Math.max(1e-4, ceiling - knee);
        float[] out = new float[audio.length];
        for (int i = 0; i < audio.length; i++) {
            double v = audio[i];
            double absV = Math.abs(v);
            if (absV <= knee) {
                out[i] = (float) v;
            } else {
                double limited = knee + headroom * Math.tanh((absV - knee) / headroom);
                limited = Math.min(limited, ceiling);
                out[i] = (float) (v >= 0.0 ? limited : -limited);
            }
        }
        return out;
    }

    /**
     * Выравнивает воспринимаемую громкость фрагмента до targetLufs (обычно -18.0 LUFS)
     * с мягким ограничением True Peak (обычно -1.0 dBFS).
     */
    public static float[] normalizeLufs(float[] audio, int sr, double targetLufs, double truePeakDbfs) {
        if (audio == null || audio.length == 0) return audio != null ? audio : new float[0];
        float peak = 0f;
        for (float v : audio) {
            float a = Math.abs(v);
            if (a > peak) peak = a;
        }
        if (peak < 1e-5f) return audio;

        double measured = measureLufs(audio, sr);
        if (measured <= -65.0) {
            float[] copy = audio.clone();
            normalizePeak(copy, -3.0f);
            return copy;
        }
        double gainDb = Math.max(-14.0, Math.min(14.0, targetLufs - measured));
        float gain = (float) Math.pow(10.0, gainDb / 20.0);
        float[] scaled = new float[audio.length];
        for (int i = 0; i < audio.length; i++) {
            scaled[i] = audio[i] * gain;
        }
        return softTruePeakLimit(scaled, truePeakDbfs);
    }

    /** Преобразует float[-1..1] в PCM 16-bit short[] для воспроизведения в AudioTrack. */
    public static short[] floatToPcm16(float[] audio) {
        short[] pcm = new short[audio.length];
        for (int i = 0; i < audio.length; i++) {
            float clamped = Math.max(-1f, Math.min(1f, audio[i]));
            pcm[i] = (short) Math.round(clamped * 32767f);
        }
        return pcm;
    }

    /** Записывает готовый массив PCM 16-bit моно в стандартный файл WAV на Android. */
    public static void writeWavFile(File dest, short[] pcm, int sampleRate) throws IOException {
        File parent = dest.getParentFile();
        if (parent != null && !parent.exists()) {
            parent.mkdirs();
        }
        int dataSize = pcm.length * 2;
        ByteBuffer header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN);
        header.put(new byte[]{'R', 'I', 'F', 'F'});
        header.putInt(36 + dataSize);
        header.put(new byte[]{'W', 'A', 'V', 'E', 'f', 'm', 't', ' '});
        header.putInt(16);
        header.putShort((short) 1);
        header.putShort((short) 1);
        header.putInt(sampleRate);
        header.putInt(sampleRate * 2);
        header.putShort((short) 2);
        header.putShort((short) 16);
        header.put(new byte[]{'d', 'a', 't', 'a'});
        header.putInt(dataSize);

        ByteBuffer body = ByteBuffer.allocate(dataSize).order(ByteOrder.LITTLE_ENDIAN);
        for (short s : pcm) {
            body.putShort(s);
        }

        try (FileOutputStream fos = new FileOutputStream(dest)) {
            fos.write(header.array());
            fos.write(body.array());
        }
    }
}
