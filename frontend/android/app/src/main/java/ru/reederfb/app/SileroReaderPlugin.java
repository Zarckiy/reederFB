package ru.reederfb.app;

import android.content.Context;
import android.content.Intent;
import android.os.Environment;
import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.json.JSONArray;
import org.json.JSONObject;

/**
 * Capacitor-плагин, связывающий Angular 22 интерфейс reederFB с нативным
 * Android Foreground Service (Silero v5 MIT + DSP EQ + экспорт WAV глав + персональный словарь фамилий).
 */
@CapacitorPlugin(name = "SileroReader")
public class SileroReaderPlugin extends Plugin {

    private static final Locale RU_LOCALE = new Locale("ru", "RU");
    private static final Set<String> VALID_DECLENSIONS = new HashSet<>(Arrays.asList(
            "ov", "in", "skiy", "oy", "masc", "fem", "none"
    ));

    private final ExecutorService exportExecutor = Executors.newSingleThreadExecutor();
    private final ExecutorService previewExecutor = Executors.newSingleThreadExecutor();
    private final Object exportPauseLock = new Object();
    private volatile boolean exportPaused = false;
    private volatile boolean exportCancelled = false;

    /** Блокируется на паузе экспорта и возвращает true, если пользователь запросил отмену. */
    private boolean checkExportPauseOrCancel() {
        synchronized (exportPauseLock) {
            while (exportPaused && !exportCancelled) {
                try {
                    exportPauseLock.wait(250L);
                } catch (InterruptedException ignored) {
                    Thread.currentThread().interrupt();
                    return true;
                }
            }
            return exportCancelled;
        }
    }

    /** Ставит нативный экспорт (WAV / M4B) на паузу. */
    @PluginMethod
    public void pauseExport(PluginCall call) {
        synchronized (exportPauseLock) {
            exportPaused = true;
        }
        JSObject res = new JSObject();
        res.put("ok", true);
        call.resolve(res);
    }

    /** Возобновляет приостановленный нативный экспорт. */
    @PluginMethod
    public void resumeExport(PluginCall call) {
        synchronized (exportPauseLock) {
            exportPaused = false;
            exportPauseLock.notifyAll();
        }
        JSObject res = new JSObject();
        res.put("ok", true);
        call.resolve(res);
    }

    /** Отменяет текущий нативный экспорт и пробуждает поток из паузы. */
    @PluginMethod
    public void cancelExport(PluginCall call) {
        synchronized (exportPauseLock) {
            exportCancelled = true;
            exportPaused = false;
            exportPauseLock.notifyAll();
        }
        JSObject res = new JSObject();
        res.put("ok", true);
        call.resolve(res);
    }

    @Override
    public void load() {
        super.load();
        ReaderAudioService.setListener((playing, currentIndex, sleepRemainingSec, error, isSample) -> {
            JSObject payload = new JSObject();
            payload.put("playing", playing);
            payload.put("currentIndex", currentIndex);
            payload.put("sleepRemainingSec", sleepRemainingSec);
            payload.put("isSample", isSample);
            if (error != null) {
                payload.put("error", error);
            }
            notifyListeners("playbackState", payload);
        });
    }

    @PluginMethod
    public void startPlayback(PluginCall call) {
        try {
            String bookTitle = call.getString("bookTitle", "reederFB");
            String chapterTitle = call.getString("chapterTitle", "");
            JSArray arr = call.getArray("paragraphs");
            List<String> paragraphs = new ArrayList<>();
            if (arr != null) {
                for (int i = 0; i < arr.length(); i++) {
                    paragraphs.add(arr.getString(i));
                }
            }
            int startIndex = call.getInt("startIndex", 0);
            String speaker = call.getString("speaker", "ru_ekaterina");
            float rate = call.getFloat("rate", 1.0f);
            int pauseMs = call.getInt("pauseMs", 380);
            RussianStressHelper.PauseConfig pauses = parsePauses(call.getObject("pauses"));

            Map<String, String> dict = parseDict(call.getObject("dictionary"));
            VoiceDspProcessor.DspConfig dsp = parseDsp(call.getObject("dsp"));
            boolean isSample = Boolean.TRUE.equals(call.getBoolean("isSample", false));

            ReaderAudioService.configurePlaylist(
                    bookTitle, chapterTitle, paragraphs, startIndex, speaker, rate, pauseMs, pauses, dict, dsp, isSample
            );

            Context ctx = getContext();
            Intent intent = new Intent(ctx, ReaderAudioService.class);
            intent.setAction(ReaderAudioService.ACTION_PLAY);
            ReaderAudioService.startForegroundCompat(ctx, intent);

            JSObject ret = new JSObject();
            ret.put("ok", true);
            call.resolve(ret);
        } catch (Exception ex) {
            call.reject("Не удалось запустить фоновую озвучку: " + ex.getMessage(), ex);
        }
    }

    @PluginMethod
    public void pausePlayback(PluginCall call) {
        sendServiceAction(ReaderAudioService.ACTION_PAUSE);
        call.resolve(new JSObject().put("ok", true));
    }

    @PluginMethod
    public void resumePlayback(PluginCall call) {
        sendServiceAction(ReaderAudioService.ACTION_RESUME);
        call.resolve(new JSObject().put("ok", true));
    }

    @PluginMethod
    public void stopPlayback(PluginCall call) {
        sendServiceAction(ReaderAudioService.ACTION_STOP);
        call.resolve(new JSObject().put("ok", true));
    }

    @PluginMethod
    public void seekParagraph(PluginCall call) {
        int index = call.getInt("index", 0);
        ReaderAudioService.seekTo(getContext(), index);
        call.resolve(new JSObject().put("ok", true));
    }

    @PluginMethod
    public void updateVoiceConfig(PluginCall call) {
        String speaker = call.getString("speaker", "ru_ekaterina");
        float rate = call.getFloat("rate", 1.0f);
        int pauseMs = call.getInt("pauseMs", 380);
        RussianStressHelper.PauseConfig pauses = parsePauses(call.getObject("pauses"));
        VoiceDspProcessor.DspConfig dsp = parseDsp(call.getObject("dsp"));
        ReaderAudioService.updateVoiceLive(speaker, rate, pauseMs, pauses, dsp);
        call.resolve(new JSObject().put("ok", true));
    }

    @PluginMethod
    public void setSleepTimer(PluginCall call) {
        int minutes = call.getInt("minutes", 0);
        int stopAfterParagraph = call.getInt("stopAfterParagraph", -1);
        ReaderAudioService.configureSleepTimer(minutes, stopAfterParagraph);
        call.resolve(new JSObject().put("ok", true));
    }

    @PluginMethod
    public void exportChapterWav(PluginCall call) {
        boolean resetFlags = call.getBoolean("resetFlags", false);
        if (resetFlags) {
            synchronized (exportPauseLock) {
                exportPaused = false;
                exportCancelled = false;
            }
        }
        exportExecutor.submit(() -> {
            try {
                String bookTitle = call.getString("bookTitle", "book");
                int chapterIndex = call.getInt("chapterIndex", 0);
                JSArray arr = call.getArray("paragraphs");
                String speaker = call.getString("speaker", "ru_ekaterina");
                int pauseMs = call.getInt("pauseMs", 380);
                RussianStressHelper.PauseConfig pauses = parsePauses(call.getObject("pauses"));
                Map<String, String> dict = parseDict(call.getObject("dictionary"));
                VoiceDspProcessor.DspConfig dsp = parseDsp(call.getObject("dsp"));

                List<short[]> parts = new ArrayList<>();
                List<Integer> partPauses = new ArrayList<>();
                int totalLen = 0;

                if (arr != null) {
                    for (int i = 0; i < arr.length(); i++) {
                        if (checkExportPauseOrCancel()) {
                            JSObject cancelledRes = new JSObject();
                            cancelledRes.put("ok", false);
                            cancelledRes.put("cancelled", true);
                            cancelledRes.put("path", "");
                            cancelledRes.put("duration", 0);
                            call.resolve(cancelledRes);
                            return;
                        }
                        String text = arr.getString(i);
                        float[] audio = SileroJitEngine.getInstance().synthesize(
                                getContext(), text, speaker, dict, dsp, pauses
                        );
                        if (checkExportPauseOrCancel()) {
                            JSObject cancelledRes = new JSObject();
                            cancelledRes.put("ok", false);
                            cancelledRes.put("cancelled", true);
                            cancelledRes.put("path", "");
                            cancelledRes.put("duration", 0);
                            call.resolve(cancelledRes);
                            return;
                        }
                        short[] pcm = VoiceDspProcessor.floatToPcm16(audio);
                        int effPauseMs = VoiceDspProcessor.computeBlockPauseMs(text, pauseMs);
                        int pauseSamples = (int) (SileroJitEngine.SAMPLE_RATE * Math.max(0, effPauseMs) / 1000.0);
                        parts.add(pcm);
                        partPauses.add(pauseSamples);
                        totalLen += pcm.length + pauseSamples;
                    }
                }

                short[] combined = new short[totalLen];
                int pos = 0;
                for (int i = 0; i < parts.size(); i++) {
                    short[] p = parts.get(i);
                    System.arraycopy(p, 0, combined, pos, p.length);
                    pos += p.length + partPauses.get(i);
                }

                File baseDir = getContext().getExternalFilesDir(Environment.DIRECTORY_MUSIC);
                File outDir = new File(baseDir != null ? baseDir : getContext().getFilesDir(), "reederFB");
                String safeBook = bookTitle.replaceAll("[^a-zA-Z0-9а-яА-ЯёЁ_-]+", "_");
                if (safeBook.length() > 32) safeBook = safeBook.substring(0, 32);
                File outFile = new File(outDir, String.format("%s_ch%03d.wav", safeBook, chapterIndex + 1));

                VoiceDspProcessor.writeWavFile(outFile, combined, SileroJitEngine.SAMPLE_RATE);
                double duration = Math.round((combined.length / (double) SileroJitEngine.SAMPLE_RATE) * 100.0) / 100.0;

                JSObject res = new JSObject();
                res.put("ok", true);
                res.put("cancelled", false);
                res.put("path", outFile.getAbsolutePath());
                res.put("duration", duration);
                call.resolve(res);
            } catch (Exception ex) {
                call.reject("Ошибка экспорта WAV на Android: " + ex.getMessage(), ex);
            }
        });
    }

    /**
     * Потоково экспортирует выбранные главы или всю книгу в единый файл аудиокниги M4B
     * (AAC-LC + оглавление глав chpl + метаданные + обложка FB2) на базе Android MediaCodec/MediaMuxer.
     */
    @PluginMethod
    public void exportBookM4b(PluginCall call) {
        synchronized (exportPauseLock) {
            exportPaused = false;
            exportCancelled = false;
        }
        exportExecutor.submit(() -> {
            File outFile = null;
            try {
                String bookTitle = call.getString("bookTitle", "reederFB Audiobook");
                String author = call.getString("author", "Неизвестный автор");
                String coverDataUrl = call.getString("coverDataUrl", null);
                JSArray chaptersArr = call.getArray("chapters");
                String speaker = call.getString("speaker", "ru_ekaterina");
                int pauseMs = call.getInt("pauseMs", 380);
                int bitrateKbps = call.getInt("bitrateKbps", 96);
                RussianStressHelper.PauseConfig pauses = parsePauses(call.getObject("pauses"));
                Map<String, String> dict = parseDict(call.getObject("dictionary"));
                VoiceDspProcessor.DspConfig dsp = parseDsp(call.getObject("dsp"));

                if (chaptersArr == null || chaptersArr.length() == 0) {
                    call.reject("Нет глав для экспорта в M4B.");
                    return;
                }

                int totalParagraphs = 0;
                for (int c = 0; c < chaptersArr.length(); c++) {
                    JSONObject chObj = chaptersArr.optJSONObject(c);
                    JSONArray pArr = chObj != null ? chObj.optJSONArray("paragraphs") : null;
                    if (pArr != null) totalParagraphs += pArr.length();
                }

                File baseDir = getContext().getExternalFilesDir(Environment.DIRECTORY_MUSIC);
                File outDir = new File(baseDir != null ? baseDir : getContext().getFilesDir(), "reederFB");
                String safeBook = bookTitle.replaceAll("[^a-zA-Z0-9а-яА-ЯёЁ_-]+", "_");
                if (safeBook.length() > 42) safeBook = safeBook.substring(0, 42);
                if (safeBook.isEmpty()) safeBook = "audiobook";
                outFile = new File(outDir, safeBook + ".m4b");

                int doneParagraphs = 0;
                double duration = 0;
                int chapterCount = 0;
                boolean wasCancelled = false;

                try (M4bExporter exporter = new M4bExporter(outFile, SileroJitEngine.SAMPLE_RATE, bitrateKbps)) {
                    for (int c = 0; c < chaptersArr.length(); c++) {
                        JSONObject chObj = chaptersArr.optJSONObject(c);
                        if (chObj == null) continue;
                        String chTitle = chObj.optString("title", "Глава " + (c + 1));
                        JSONArray pArr = chObj.optJSONArray("paragraphs");
                        if (pArr == null || pArr.length() == 0) continue;

                        exporter.beginChapter(chTitle);
                        for (int i = 0; i < pArr.length(); i++) {
                            if (checkExportPauseOrCancel()) {
                                wasCancelled = true;
                                break;
                            }
                            String text = pArr.optString(i, "");
                            float[] audio = SileroJitEngine.getInstance().synthesize(
                                    getContext(), text, speaker, dict, dsp, pauses
                            );
                            if (checkExportPauseOrCancel()) {
                                wasCancelled = true;
                                break;
                            }
                            if (audio.length > 0) {
                                short[] pcm = VoiceDspProcessor.floatToPcm16(audio);
                                exporter.writePcm(pcm);
                                int effPauseMs = VoiceDspProcessor.computeBlockPauseMs(text, pauseMs);
                                if (effPauseMs > 0) {
                                    exporter.writeSilenceMs(effPauseMs);
                                }
                            }
                            doneParagraphs++;
                            JSObject prog = new JSObject();
                            prog.put("done", doneParagraphs);
                            prog.put("total", totalParagraphs);
                            prog.put("currentChapter", chTitle);
                            notifyListeners("exportProgress", prog);
                        }
                        if (wasCancelled) {
                            break;
                        }
                    }

                    if (!wasCancelled) {
                        JSObject finalizing = new JSObject();
                        finalizing.put("done", doneParagraphs);
                        finalizing.put("total", totalParagraphs);
                        finalizing.put("currentChapter", "Сборка M4B с главами и обложкой...");
                        notifyListeners("exportProgress", finalizing);

                        duration = exporter.finish(bookTitle, author, coverDataUrl);
                        chapterCount = exporter.getChapterCount();
                    }
                }

                if (wasCancelled) {
                    if (outFile.exists()) {
                        outFile.delete();
                    }
                    JSObject res = new JSObject();
                    res.put("ok", false);
                    res.put("cancelled", true);
                    res.put("path", "");
                    res.put("duration", 0);
                    res.put("chapterCount", 0);
                    call.resolve(res);
                    return;
                }

                JSObject res = new JSObject();
                res.put("ok", true);
                res.put("cancelled", false);
                res.put("path", outFile.getAbsolutePath());
                res.put("duration", duration);
                res.put("chapterCount", chapterCount);
                call.resolve(res);
            } catch (Exception ex) {
                call.reject("Ошибка экспорта M4B на Android: " + ex.getMessage(), ex);
            }
        });
    }

    /** Возвращает персональный список фамилий из локального файла filesDir/models/user_surnames.tsv. */
    @PluginMethod
    public void getUserSurnames(PluginCall call) {
        try {
            File userFile = new File(getContext().getFilesDir(), RussianStressHelper.USER_SURNAMES_REL_PATH);
            JSArray arr = new JSArray();
            if (userFile.isFile()) {
                try (BufferedReader br = new BufferedReader(new InputStreamReader(
                        new FileInputStream(userFile), StandardCharsets.UTF_8
                ))) {
                    String line;
                    while ((line = br.readLine()) != null) {
                        if (line.isEmpty() || line.startsWith("#")) continue;
                        String[] parts = line.split("\t");
                        if (parts.length < 2) continue;
                        String lemma = parts[0].trim().toLowerCase(RU_LOCALE);
                        if (lemma.isEmpty()) continue;
                        int stressPos = Integer.parseInt(parts[1].trim());
                        int yoPos = parts.length >= 3 ? Integer.parseInt(parts[2].trim()) : -1;
                        String decl = parts.length >= 4 ? parts[3].trim().toLowerCase(Locale.ROOT) : "ov";
                        String mode = parts.length >= 5 ? parts[4].trim().toLowerCase(Locale.ROOT) : "any";
                        int[] ehPos = parts.length >= 6 ? RussianStressHelper.parseEhPositions(parts[5]) : null;
                        JSArray ehArr = new JSArray();
                        if (ehPos != null) {
                            for (int p : ehPos) ehArr.put(p);
                        }

                        JSObject obj = new JSObject();
                        obj.put("lemma", lemma);
                        obj.put("stress_pos", stressPos);
                        obj.put("yo_pos", yoPos);
                        obj.put("declension", VALID_DECLENSIONS.contains(decl) ? decl : "ov");
                        obj.put("case_mode", "cap".equals(mode) ? "cap" : "any");
                        obj.put("eh_positions", ehArr);
                        arr.put(obj);
                    }
                }
            }
            JSObject ret = new JSObject();
            ret.put("entries", arr);
            ret.put("count", arr.length());
            call.resolve(ret);
        } catch (Exception ex) {
            call.reject("Не удалось прочитать персональные фамилии: " + ex.getMessage(), ex);
        }
    }

    /** Атомарно сохраняет персональный список фамилий и мгновенно применяет его в озвучке Android. */
    @PluginMethod
    public void saveUserSurnames(PluginCall call) {
        try {
            JSArray inputArr = call.getArray("entries");
            Map<String, JSObject> dedup = new LinkedHashMap<>();
            if (inputArr != null) {
                for (int i = 0; i < inputArr.length(); i++) {
                    JSONObject item = inputArr.optJSONObject(i);
                    if (item == null) continue;
                    String lemma = item.optString("lemma", "").trim().toLowerCase(RU_LOCALE);
                    if (lemma.isEmpty() || !lemma.matches("[а-яё]+")) continue;

                    int stressPos = item.optInt("stress_pos", -1);
                    if (stressPos < -1 || stressPos >= lemma.length()) stressPos = -1;
                    int yoPos = item.optInt("yo_pos", -1);
                    if (yoPos < -1 || yoPos >= lemma.length()) yoPos = -1;
                    String decl = item.optString("declension", "ov").trim().toLowerCase(Locale.ROOT);
                    if (!VALID_DECLENSIONS.contains(decl)) decl = "ov";
                    String mode = "cap".equalsIgnoreCase(item.optString("case_mode", "any").trim()) ? "cap" : "any";

                    TreeSet<Integer> ehSet = new TreeSet<>();
                    JSONArray rawEh = item.optJSONArray("eh_positions");
                    if (rawEh != null) {
                        for (int j = 0; j < rawEh.length(); j++) {
                            int p = rawEh.optInt(j, -1);
                            if (p >= 0 && p < lemma.length() && p != yoPos
                                    && (lemma.charAt(p) == 'е' || lemma.charAt(p) == 'э')) {
                                ehSet.add(p);
                            }
                        }
                    }
                    JSArray ehArr = new JSArray();
                    for (int p : ehSet) ehArr.put(p);

                    JSObject norm = new JSObject();
                    norm.put("lemma", lemma);
                    norm.put("stress_pos", stressPos);
                    norm.put("yo_pos", yoPos);
                    norm.put("declension", decl);
                    norm.put("case_mode", mode);
                    norm.put("eh_positions", ehArr);
                    dedup.put(lemma, norm);
                }
            }

            File targetFile = new File(getContext().getFilesDir(), RussianStressHelper.USER_SURNAMES_REL_PATH);
            File parent = targetFile.getParentFile();
            if (parent != null && !parent.exists()) {
                parent.mkdirs();
            }
            File tmpFile = new File(parent, ".user_surnames.tmp");
            StringBuilder tsv = new StringBuilder();
            JSArray savedArr = new JSArray();
            for (JSObject norm : dedup.values()) {
                tsv.append(norm.getString("lemma")).append('\t')
                        .append(norm.getInt("stress_pos")).append('\t')
                        .append(norm.getInt("yo_pos")).append('\t')
                        .append(norm.getString("declension")).append('\t')
                        .append(norm.getString("case_mode"));
                JSONArray ehOut = norm.optJSONArray("eh_positions");
                if (ehOut != null && ehOut.length() > 0) {
                    tsv.append('\t');
                    for (int j = 0; j < ehOut.length(); j++) {
                        if (j > 0) tsv.append(',');
                        tsv.append(ehOut.optInt(j));
                    }
                }
                tsv.append('\n');
                savedArr.put(norm);
            }

            try (OutputStreamWriter writer = new OutputStreamWriter(
                    new FileOutputStream(tmpFile, false), StandardCharsets.UTF_8
            )) {
                writer.write(tsv.toString());
            }
            if (targetFile.exists()) {
                targetFile.delete();
            }
            if (!tmpFile.renameTo(targetFile)) {
                // Фолбэк для старых ФС Android: перезаписываем напрямую.
                try (OutputStreamWriter writer = new OutputStreamWriter(
                        new FileOutputStream(targetFile, false), StandardCharsets.UTF_8
                )) {
                    writer.write(tsv.toString());
                }
                tmpFile.delete();
            }

            // Мгновенно обновляем словарь в памяти акцентуатора и сбрасываем буфер предсинтеза.
            SileroJitEngine.getInstance().reloadUserSurnames(getContext());
            ReaderAudioService.invalidatePrefetchCache();

            JSObject ret = new JSObject();
            ret.put("ok", true);
            ret.put("entries", savedArr);
            ret.put("count", savedArr.length());
            call.resolve(ret);
        } catch (Exception ex) {
            call.reject("Не удалось сохранить персональные фамилии: " + ex.getMessage(), ex);
        }
    }

    /** Возвращает пакетный предпросмотр актуальных ударений Silero для слов из сканера книги. */
    @PluginMethod
    public void previewBookNames(PluginCall call) {
        previewExecutor.submit(() -> {
            try {
                JSArray wordsArr = call.getArray("words");
                Map<String, String> userDict = parseDict(call.getObject("dictionary"));
                JSObject items = new JSObject();
                if (wordsArr != null) {
                    int limit = Math.min(wordsArr.length(), 250);
                    Set<String> seen = new HashSet<>();
                    for (int i = 0; i < limit; i++) {
                        String raw = wordsArr.optString(i, "").trim().toLowerCase(RU_LOCALE);
                        if (raw.isEmpty() || !seen.add(raw)) continue;
                        RussianStressHelper.WordPreviewResult res =
                                SileroJitEngine.getInstance().previewWord(getContext(), raw, userDict);
                        JSObject item = new JSObject();
                        item.put("silero", res.silero);
                        item.put("in_base", res.inBase);
                        item.put("in_personal", res.inPersonal);
                        items.put(raw, item);
                    }
                }
                JSObject ret = new JSObject();
                ret.put("items", items);
                call.resolve(ret);
            } catch (Exception ex) {
                call.reject("Ошибка предпросмотра ударений: " + ex.getMessage(), ex);
            }
        });
    }

    /** Возвращает каталог CC0 и установленные локальные ONNX-голоса. */
    @PluginMethod
    public void listOnnxVoices(PluginCall call) {
        try {
            JSONArray items = OnnxVitsEngine.getInstance().listCatalogJson(getContext());
            JSObject ret = new JSObject();
            ret.put("items", items);
            call.resolve(ret);
        } catch (Exception ex) {
            call.reject("Не удалось получить список ONNX-голосов: " + ex.getMessage(), ex);
        }
    }

    /** Скачивает проверенный CC0 ONNX-голос из официального каталога в память приложения. */
    @PluginMethod
    public void installOnnxVoice(PluginCall call) {
        String voiceId = call.getString("voiceId", "");
        exportExecutor.submit(() -> {
            try {
                JSONObject meta = OnnxVitsEngine.getInstance().installCatalogVoice(getContext(), voiceId);
                JSONArray items = OnnxVitsEngine.getInstance().listCatalogJson(getContext());
                JSObject ret = new JSObject();
                ret.put("ok", true);
                ret.put("installed", meta);
                ret.put("items", items);
                call.resolve(ret);
            } catch (Exception ex) {
                call.reject("Не удалось скачать ONNX-голос: " + ex.getMessage(), ex);
            }
        });
    }

    /** Импортирует пользовательскую пару .onnx + .onnx.json с устройства. */
    @PluginMethod
    public void importOnnxVoice(PluginCall call) {
        String onnxBase64 = call.getString("onnxBase64", "");
        String configJson = call.getString("configJson", "");
        String name = call.getString("name", "Свой ONNX-голос");
        String gender = call.getString("gender", "male");
        exportExecutor.submit(() -> {
            try {
                JSONObject meta = OnnxVitsEngine.getInstance().importCustomVoice(
                        getContext(), onnxBase64, configJson, name, gender
                );
                JSONArray items = OnnxVitsEngine.getInstance().listCatalogJson(getContext());
                JSObject ret = new JSObject();
                ret.put("ok", true);
                ret.put("installed", meta);
                ret.put("items", items);
                call.resolve(ret);
            } catch (Exception ex) {
                call.reject("Ошибка импорта ONNX-голоса: " + ex.getMessage(), ex);
            }
        });
    }

    /** Удаляет установленный ONNX-голос с устройства. */
    @PluginMethod
    public void deleteOnnxVoice(PluginCall call) {
        String voiceId = call.getString("voiceId", "");
        try {
            OnnxVitsEngine.getInstance().deleteVoice(getContext(), voiceId);
            ReaderAudioService.invalidatePrefetchCache();
            JSONArray items = OnnxVitsEngine.getInstance().listCatalogJson(getContext());
            JSObject ret = new JSObject();
            ret.put("ok", true);
            ret.put("items", items);
            call.resolve(ret);
        } catch (Exception ex) {
            call.reject("Не удалось удалить ONNX-голос: " + ex.getMessage(), ex);
        }
    }

    private void sendServiceAction(String action) {
        Context ctx = getContext();
        Intent intent = new Intent(ctx, ReaderAudioService.class);
        intent.setAction(action);
        ctx.startService(intent);
    }

    private static Map<String, String> parseDict(JSObject obj) {
        Map<String, String> map = new HashMap<>();
        if (obj == null) return map;
        Iterator<String> it = obj.keys();
        while (it.hasNext()) {
            String k = it.next();
            String v = obj.optString(k, "");
            if (!v.isEmpty()) map.put(k, v);
        }
        return map;
    }

    private static RussianStressHelper.PauseConfig parsePauses(JSONObject obj) {
        RussianStressHelper.PauseConfig cfg = new RussianStressHelper.PauseConfig();
        if (obj == null) return cfg;
        cfg.periodPauseMs = Math.max(0, obj.optInt("period_pause_ms", 280));
        cfg.commaPauseMs = Math.max(0, obj.optInt("comma_pause_ms", 220));
        cfg.dashPauseMs = Math.max(0, obj.optInt("dash_pause_ms", 380));
        cfg.exclamationPauseMs = Math.max(0, obj.optInt("exclamation_pause_ms", 360));
        cfg.semicolonPauseMs = Math.max(0, obj.optInt("semicolon_pause_ms", 240));
        cfg.intonationExclAmount = Math.max(0, Math.min(100, obj.optInt("intonation_excl_amount", 60)));
        cfg.intonationQuestAmount = Math.max(0, Math.min(100, obj.optInt("intonation_quest_amount", 60)));
        JSONArray contourArr = obj.optJSONArray("narrative_contour_st");
        if (contourArr != null && contourArr.length() == 5) {
            cfg.narrativeContourSt = new float[5];
            for (int i = 0; i < 5; i++) {
                float v = (float) contourArr.optDouble(i, 0.0);
                cfg.narrativeContourSt[i] = Math.max(-1.8f, Math.min(1.8f, v));
            }
        }
        return cfg;
    }

    private static VoiceDspProcessor.DspConfig parseDsp(JSONObject obj) {
        VoiceDspProcessor.DspConfig cfg = new VoiceDspProcessor.DspConfig();
        if (obj == null) return cfg;
        cfg.enabled = obj.optBoolean("enabled", false);
        cfg.highpassHz = obj.optInt("highpass_hz", 80);
        cfg.lowDb = (float) obj.optDouble("low_db", 0.0);
        cfg.midDb = (float) obj.optDouble("mid_db", 0.0);
        cfg.presenceDb = (float) obj.optDouble("presence_db", 0.0);
        cfg.airDb = (float) obj.optDouble("air_db", 0.0);
        cfg.compression = obj.optInt("compression", 0);
        cfg.pitchSemitones = (float) obj.optDouble("pitch_semitones", 0.0);
        cfg.robotAmount = obj.optInt("robot_amount", 0);
        return cfg;
    }
}
