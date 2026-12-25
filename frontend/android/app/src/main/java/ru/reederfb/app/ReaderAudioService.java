package ru.reederfb.app;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.ServiceInfo;
import android.media.AudioAttributes;
import android.media.AudioFocusRequest;
import android.media.AudioFormat;
import android.media.AudioManager;
import android.media.AudioTrack;
import android.media.PlaybackParams;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;
import android.support.v4.media.MediaMetadataCompat;
import android.support.v4.media.session.MediaSessionCompat;
import android.support.v4.media.session.PlaybackStateCompat;
import androidx.annotation.Nullable;
import androidx.core.app.NotificationCompat;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Фоновый Android Foreground Service (mediaPlayback) для непрерывного чтения книг
 * при выключенном экране.
 *
 * Реализованные системные возможности:
 * - Foreground Service + PARTIAL_WAKE_LOCK (CPU не уходит в сон при гашении экрана);
 * - полноценная MediaSessionCompat (кнопки Bluetooth-гарнитуры, наушников и экрана блокировки);
 * - обработка AudioFocus (автопауза при входящем звонке или другом аудио и автовозобновление);
 * - обработка ACTION_AUDIO_BECOMING_NOISY (мгновенная пауза при отключении наушников);
 * - нативный таймер сна (по минутам или «до конца текущей главы»), работающий при погашенном экране;
 * - фоновая предзагрузка следующего абзаца в отдельном потоке.
 */
public class ReaderAudioService extends Service {

    public interface StateListener {
        void onStateChanged(
                boolean playing,
                int currentIndex,
                long sleepRemainingSec,
                @Nullable String error,
                boolean isSample
        );
    }

    public static final String ACTION_PLAY = "ru.reederfb.ACTION_PLAY";
    public static final String ACTION_PAUSE = "ru.reederfb.ACTION_PAUSE";
    public static final String ACTION_RESUME = "ru.reederfb.ACTION_RESUME";
    public static final String ACTION_STOP = "ru.reederfb.ACTION_STOP";
    public static final String ACTION_PREV = "ru.reederfb.ACTION_PREV";
    public static final String ACTION_NEXT = "ru.reederfb.ACTION_NEXT";

    private static final String CHANNEL_ID = "reederfb_playback_channel";
    private static final int NOTIFICATION_ID = 4201;
    // Глубина фоновой предзагрузки наперёд (убирает задержки между абзацами на ARM64 CPU).
    private static final int PREFETCH_AHEAD = 3;
    // Тишина-хвост при завершении сессии для полного доигрывания аппаратного буфера Android/Bluetooth.
    private static final int DRAIN_SILENCE_MS = 550;

    private static volatile StateListener listener;
    private static volatile List<String> playlist = new ArrayList<>();
    private static volatile String bookTitle = "reederFB";
    private static volatile String chapterTitle = "";
    private static volatile String speaker = "ru_ekaterina";
    private static volatile float playbackRate = 1.0f;
    private static volatile int pauseMs = 380;
    private static volatile RussianStressHelper.PauseConfig pauseConfig = new RussianStressHelper.PauseConfig();
    private static volatile Map<String, String> dictionary = new HashMap<>();
    private static volatile VoiceDspProcessor.DspConfig dspConfig = new VoiceDspProcessor.DspConfig();
    // Признак короткой пробной озвучки (тест голоса / проверка фамилии) — не сбрасывает позицию книги.
    private static volatile boolean sampleSession = false;

    // Настройки нативного таймера сна: deadlineMs > 0 (по минутам) или chapterEndIndex >= 0 (до конца главы).
    private static volatile long sleepDeadlineMs = 0L;
    private static volatile int sleepStopAfterParagraph = -1;

    private static final AtomicInteger currentIndex = new AtomicInteger(0);
    private static final AtomicBoolean isPlaying = new AtomicBoolean(false);
    private static final AtomicInteger sessionToken = new AtomicInteger(0);
    private static final AtomicInteger configVersion = new AtomicInteger(0);

    private ExecutorService playExecutor;
    private ExecutorService synthExecutor;
    private AudioTrack activeTrack;
    private PowerManager.WakeLock wakeLock;
    private MediaSessionCompat mediaSession;
    private AudioManager audioManager;
    private AudioFocusRequest audioFocusRequest;
    private boolean pausedByAudioFocus = false;
    private boolean noisyReceiverRegistered = false;

    /** Ресивер отключения наушников / Bluetooth-гарнитуры — ставит книгу на паузу. */
    private final BroadcastReceiver becomingNoisyReceiver = new BroadcastReceiver() {
        @Override
        public void onReceive(Context context, Intent intent) {
            if (AudioManager.ACTION_AUDIO_BECOMING_NOISY.equals(intent.getAction()) && isPlaying.get()) {
                pausedByAudioFocus = false;
                pauseReadingInternal();
                updateNotificationAndSession();
            }
        }
    };

    /** Обработчик потери/возврата аудиофокуса (звонки, навигатор, мессенджеры). */
    private final AudioManager.OnAudioFocusChangeListener focusChangeListener = focusChange -> {
        if (focusChange == AudioManager.AUDIOFOCUS_LOSS) {
            pausedByAudioFocus = false;
            if (isPlaying.get()) {
                pauseReadingInternal();
                updateNotificationAndSession();
            }
        } else if (focusChange == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT
                || focusChange == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK) {
            if (isPlaying.get()) {
                pausedByAudioFocus = true;
                pauseReadingInternal();
                updateNotificationAndSession();
            }
        } else if (focusChange == AudioManager.AUDIOFOCUS_GAIN) {
            if (pausedByAudioFocus && !isPlaying.get()) {
                pausedByAudioFocus = false;
                beginPlaybackLoop();
            }
        }
    };

    public static void setListener(StateListener l) {
        listener = l;
    }

    public static void configurePlaylist(
            String title,
            String chapter,
            List<String> paragraphs,
            int startIdx,
            String spk,
            float rate,
            int pause,
            RussianStressHelper.PauseConfig pauses,
            Map<String, String> dict,
            VoiceDspProcessor.DspConfig dsp,
            boolean isSample
    ) {
        sampleSession = isSample;
        bookTitle = title != null ? title : "reederFB";
        chapterTitle = chapter != null ? chapter : "";
        playlist = new ArrayList<>(paragraphs);
        currentIndex.set(Math.max(0, Math.min(startIdx, Math.max(0, paragraphs.size() - 1))));
        speaker = spk != null ? spk : "ru_ekaterina";
        playbackRate = Math.max(0.6f, Math.min(1.6f, rate));
        pauseMs = Math.max(0, pause);
        pauseConfig = pauses != null ? pauses.copy() : new RussianStressHelper.PauseConfig();
        dictionary = dict != null ? new HashMap<>(dict) : new HashMap<>();
        dspConfig = dsp != null ? dsp : new VoiceDspProcessor.DspConfig();
        configVersion.incrementAndGet();
    }

    public static void updateVoiceLive(
            String spk,
            float rate,
            int pause,
            RussianStressHelper.PauseConfig pauses,
            VoiceDspProcessor.DspConfig dsp
    ) {
        if (spk != null) speaker = spk;
        if (rate > 0f) playbackRate = Math.max(0.6f, Math.min(1.6f, rate));
        pauseMs = Math.max(0, pause);
        if (pauses != null) pauseConfig = pauses.copy();
        if (dsp != null) dspConfig = dsp;
        configVersion.incrementAndGet();
    }

    /** Инвалидирует предсинтезированный буфер абзацев после изменения словаря фамилий. */
    public static void invalidatePrefetchCache() {
        configVersion.incrementAndGet();
    }

    /** Устанавливает нативный таймер сна (minutes > 0 — по времени, stopAfterParagraph >= 0 — до конца главы). */
    public static void configureSleepTimer(int minutes, int stopAfterParagraph) {
        if (minutes > 0) {
            sleepDeadlineMs = System.currentTimeMillis() + minutes * 60_000L;
            sleepStopAfterParagraph = -1;
        } else if (stopAfterParagraph >= 0) {
            sleepDeadlineMs = 0L;
            sleepStopAfterParagraph = stopAfterParagraph;
        } else {
            sleepDeadlineMs = 0L;
            sleepStopAfterParagraph = -1;
        }
    }

    private static long getSleepRemainingSeconds() {
        if (sleepDeadlineMs <= 0L) return 0L;
        long diff = (sleepDeadlineMs - System.currentTimeMillis()) / 1000L;
        return Math.max(0L, diff);
    }

    public static void seekTo(Context ctx, int idx) {
        if (playlist.isEmpty()) return;
        currentIndex.set(Math.max(0, Math.min(idx, playlist.size() - 1)));
        if (isPlaying.get()) {
            Intent intent = new Intent(ctx, ReaderAudioService.class);
            intent.setAction(ACTION_PLAY);
            startForegroundCompat(ctx, intent);
        }
    }

    public static void startForegroundCompat(Context ctx, Intent intent) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            ctx.startForegroundService(intent);
        } else {
            ctx.startService(intent);
        }
    }

    @Override
    public void onCreate() {
        super.onCreate();
        createNotificationChannel();
        playExecutor = Executors.newSingleThreadExecutor();
        synthExecutor = Executors.newSingleThreadExecutor();
        audioManager = (AudioManager) getSystemService(AUDIO_SERVICE);

        PowerManager pm = (PowerManager) getSystemService(POWER_SERVICE);
        if (pm != null) {
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "reederFB::AudioWakeLock");
            wakeLock.setReferenceCounted(false);
        }

        // Создаём MediaSessionCompat для кнопок гарнитуры, Bluetooth-наушников и экрана блокировки.
        mediaSession = new MediaSessionCompat(this, "reederFB_MediaSession");
        mediaSession.setCallback(new MediaSessionCompat.Callback() {
            @Override
            public void onPlay() {
                pausedByAudioFocus = false;
                beginPlaybackLoop();
            }

            @Override
            public void onPause() {
                pausedByAudioFocus = false;
                pauseReadingInternal();
                updateNotificationAndSession();
            }

            @Override
            public void onSkipToNext() {
                if (!playlist.isEmpty()) {
                    currentIndex.set(Math.min(playlist.size() - 1, currentIndex.get() + 1));
                }
                beginPlaybackLoop();
            }

            @Override
            public void onSkipToPrevious() {
                currentIndex.set(Math.max(0, currentIndex.get() - 1));
                beginPlaybackLoop();
            }

            @Override
            public void onStop() {
                stopReadingInternal();
                stopForeground(STOP_FOREGROUND_REMOVE);
                stopSelf();
            }
        });
        mediaSession.setActive(true);
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String action = intent != null ? intent.getAction() : ACTION_PLAY;
        if (ACTION_STOP.equals(action)) {
            pausedByAudioFocus = false;
            stopReadingInternal();
            stopForeground(STOP_FOREGROUND_REMOVE);
            stopSelf();
            return START_NOT_STICKY;
        }
        if (ACTION_PAUSE.equals(action)) {
            pausedByAudioFocus = false;
            pauseReadingInternal();
            updateNotificationAndSession();
            return START_STICKY;
        }
        if (ACTION_PREV.equals(action)) {
            currentIndex.set(Math.max(0, currentIndex.get() - 1));
            beginPlaybackLoop();
            return START_STICKY;
        }
        if (ACTION_NEXT.equals(action)) {
            if (!playlist.isEmpty()) {
                currentIndex.set(Math.min(playlist.size() - 1, currentIndex.get() + 1));
            }
            beginPlaybackLoop();
            return START_STICKY;
        }

        pausedByAudioFocus = false;
        beginPlaybackLoop();
        return START_STICKY;
    }

    private void beginPlaybackLoop() {
        if (!requestAudioFocus()) {
            notifyState(false, currentIndex.get(), "Не удалось получить аудиофокус системы.");
            return;
        }
        registerNoisyReceiver();
        promoteToForeground();
        acquireWakeLock();

        final int token = sessionToken.incrementAndGet();
        stopActiveTrack();
        isPlaying.set(true);
        notifyState(true, currentIndex.get(), null);
        updateNotificationAndSession();

        playExecutor.submit(() -> {
            // Очередь предзагрузки на 3 абзаца вперёд исключает паузы ожидания CPU смартфона.
            Map<Integer, Future<short[]>> prefetchMap = new LinkedHashMap<>();
            int prefetchConfigVersion = configVersion.get();
            AudioTrack sessionTrack = null;
            long totalFramesWritten = 0L;
            float appliedSpeed = -1f;
            float appliedPitch = -999f;
            boolean finishedNaturally = false;

            try {
                while (token == sessionToken.get() && isPlaying.get()) {
                    // Проверяем истечение нативного таймера сна перед очередным абзацем.
                    if (sleepDeadlineMs > 0L && System.currentTimeMillis() >= sleepDeadlineMs) {
                        sleepDeadlineMs = 0L;
                        finishedNaturally = true;
                        break;
                    }

                    int idx = currentIndex.get();
                    if (idx < 0 || idx >= playlist.size()) {
                        finishedNaturally = true;
                        break;
                    }

                    notifyState(true, idx, null);
                    updateNotificationAndSession();

                    // Если пользователь изменил задержки/голос/EQ на лету — сбрасываем устаревший кэш предзагрузки.
                    int liveConfigVer = configVersion.get();
                    if (liveConfigVer != prefetchConfigVersion) {
                        for (Future<short[]> f : prefetchMap.values()) {
                            f.cancel(false);
                        }
                        prefetchMap.clear();
                        prefetchConfigVersion = liveConfigVer;
                    }

                    // Отменяем устаревшие предзагрузки (меньше текущего индекса).
                    Iterator<Map.Entry<Integer, Future<short[]>>> it = prefetchMap.entrySet().iterator();
                    while (it.hasNext()) {
                        Map.Entry<Integer, Future<short[]>> e = it.next();
                        if (e.getKey() < idx) {
                            e.getValue().cancel(false);
                            it.remove();
                        }
                    }

                    Future<short[]> readyFuture = prefetchMap.remove(idx);

                    if (readyFuture == null) {
                        // Если текущий абзац ещё не предзагружен и он длинный — проигрываем его потоково
                        // по предложениям, чтобы голос стартовал мгновенно без 3-секундной паузы.
                        List<String> firstChunks = SileroJitEngine.splitIntoChunks(playlist.get(idx), 220);
                        if (firstChunks.size() > 1) {
                            List<Future<short[]>> chunkFutures = new ArrayList<>(firstChunks.size());
                            for (int c = 1; c < firstChunks.size(); c++) {
                                final String chunkText = firstChunks.get(c);
                                chunkFutures.add(synthExecutor.submit(() -> synthesizePcm(chunkText)));
                            }
                            enqueuePrefetchWindow(prefetchMap, idx, token);

                            short[] firstPcm = synthesizePcm(firstChunks.get(0));
                            if (token != sessionToken.get() || !isPlaying.get()) break;

                            if (sessionTrack == null) {
                                sessionTrack = createStreamTrack();
                                activeTrack = sessionTrack;
                                sessionTrack.play();
                            }
                            appliedSpeed = applyTrackParamsIfChanged(sessionTrack, appliedSpeed, appliedPitch);
                            appliedPitch = getDesiredPitchFactor();

                            if (firstPcm != null && firstPcm.length > 0) {
                                totalFramesWritten += writePcmBlocking(sessionTrack, firstPcm, token);
                            }

                            for (int c = 0; c < chunkFutures.size(); c++) {
                                if (token != sessionToken.get() || !isPlaying.get()) break;
                                String prevRaw = firstChunks.get(c).trim();
                                char lastChar = prevRaw.isEmpty() ? '.' : prevRaw.charAt(prevRaw.length() - 1);
                                int interGapMs = (lastChar == '!' || lastChar == '?')
                                        ? Math.max(80, pauseConfig.exclamationPauseMs - 100)
                                        : 140;
                                totalFramesWritten += writeSilenceBlocking(sessionTrack, interGapMs, token);

                                short[] nextChunkPcm = chunkFutures.get(c).get();
                                if (token != sessionToken.get() || !isPlaying.get()) break;
                                if (nextChunkPcm != null && nextChunkPcm.length > 0) {
                                    totalFramesWritten += writePcmBlocking(sessionTrack, nextChunkPcm, token);
                                }
                            }
                        } else {
                            // Короткий абзац: сразу ставим предзагрузку следующих абзацев и синтезируем текущий.
                            enqueuePrefetchWindow(prefetchMap, idx, token);
                            short[] pcm = synthesizePcm(playlist.get(idx));
                            if (token != sessionToken.get() || !isPlaying.get()) break;
                            if (pcm != null && pcm.length > 0) {
                                if (sessionTrack == null) {
                                    sessionTrack = createStreamTrack();
                                    activeTrack = sessionTrack;
                                    sessionTrack.play();
                                }
                                appliedSpeed = applyTrackParamsIfChanged(sessionTrack, appliedSpeed, appliedPitch);
                                appliedPitch = getDesiredPitchFactor();
                                totalFramesWritten += writePcmBlocking(sessionTrack, pcm, token);
                            }
                        }
                    } else {
                        // Абзац уже готов в очереди предзагрузки — держим окно на 3 абзаца вперёд.
                        enqueuePrefetchWindow(prefetchMap, idx, token);
                        short[] pcm = readyFuture.get();
                        if (token != sessionToken.get() || !isPlaying.get()) break;
                        if (pcm != null && pcm.length > 0) {
                            if (sessionTrack == null) {
                                sessionTrack = createStreamTrack();
                                activeTrack = sessionTrack;
                                sessionTrack.play();
                            }
                            appliedSpeed = applyTrackParamsIfChanged(sessionTrack, appliedSpeed, appliedPitch);
                            appliedPitch = getDesiredPitchFactor();
                            totalFramesWritten += writePcmBlocking(sessionTrack, pcm, token);
                        }
                    }

                    if (token != sessionToken.get() || !isPlaying.get()) break;

                    // Если был активен режим сна «до конца главы» — мягко останавливаемся после финального абзаца.
                    if (sleepStopAfterParagraph >= 0 && idx >= sleepStopAfterParagraph) {
                        sleepStopAfterParagraph = -1;
                        currentIndex.incrementAndGet();
                        finishedNaturally = true;
                        break;
                    }

                    // Если есть следующий абзац — вставляем художественную межабзацную паузу с учётом
                    // поэтического ритма (<poem>/<stanza>) и заголовков прямо в открытый AudioTrack.
                    if (idx + 1 < playlist.size() && sessionTrack != null) {
                        int effPauseMs = VoiceDspProcessor.computeBlockPauseMs(playlist.get(idx), pauseMs);
                        if (effPauseMs > 0) {
                            totalFramesWritten += writeSilenceBlocking(sessionTrack, effPauseMs, token);
                        }
                    }

                    if (token == sessionToken.get() && isPlaying.get()) {
                        currentIndex.incrementAndGet();
                    }
                }

                // При естественном завершении (конец книги/теста/таймера) доигрываем аппаратный буфер до конца!
                if (sessionTrack != null) {
                    if (finishedNaturally && token == sessionToken.get()) {
                        drainTrackGracefully(sessionTrack, totalFramesWritten, token);
                    }
                    releaseTrackSafely(sessionTrack);
                }

                for (Future<short[]> f : prefetchMap.values()) {
                    f.cancel(false);
                }
                prefetchMap.clear();

                if (token == sessionToken.get()) {
                    isPlaying.set(false);
                    abandonAudioFocus();
                    unregisterNoisyReceiver();
                    releaseWakeLock();
                    notifyState(false, Math.min(currentIndex.get(), Math.max(0, playlist.size() - 1)), null);
                    updateNotificationAndSession();
                }
            } catch (Exception ex) {
                if (sessionTrack != null) {
                    releaseTrackSafely(sessionTrack);
                }
                for (Future<short[]> f : prefetchMap.values()) {
                    f.cancel(false);
                }
                prefetchMap.clear();

                if (token == sessionToken.get()) {
                    isPlaying.set(false);
                    abandonAudioFocus();
                    unregisterNoisyReceiver();
                    releaseWakeLock();
                    notifyState(false, currentIndex.get(), "Ошибка Silero Android: " + ex.getMessage());
                    updateNotificationAndSession();
                }
            }
        });
    }

    /** Пополняет фоновую очередь предзагрузки до PREFETCH_AHEAD абзацев вперёд. */
    private void enqueuePrefetchWindow(Map<Integer, Future<short[]>> prefetchMap, int currentIdx, int token) {
        for (int offset = 1; offset <= PREFETCH_AHEAD; offset++) {
            int nextIdx = currentIdx + offset;
            if (nextIdx >= playlist.size()) break;
            if (sleepStopAfterParagraph >= 0 && nextIdx > sleepStopAfterParagraph) break;
            if (token != sessionToken.get()) break;
            if (!prefetchMap.containsKey(nextIdx)) {
                final String nextText = playlist.get(nextIdx);
                prefetchMap.put(nextIdx, synthExecutor.submit(() -> synthesizePcm(nextText)));
            }
        }
    }

    private short[] synthesizePcm(String text) throws Exception {
        float[] audio = SileroJitEngine.getInstance().synthesize(
                getApplicationContext(),
                text,
                speaker,
                dictionary,
                dspConfig,
                pauseConfig
        );
        return VoiceDspProcessor.floatToPcm16(audio);
    }

    /** Создаёт единый потоковый AudioTrack на всю сессию воспроизведения. */
    private AudioTrack createStreamTrack() {
        int minBuf = AudioTrack.getMinBufferSize(
                SileroJitEngine.SAMPLE_RATE,
                AudioFormat.CHANNEL_OUT_MONO,
                AudioFormat.ENCODING_PCM_16BIT
        );
        int bufSize = Math.max(minBuf * 2, 16384);
        return new AudioTrack.Builder()
                .setAudioAttributes(new AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build())
                .setAudioFormat(new AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .setSampleRate(SileroJitEngine.SAMPLE_RATE)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .build())
                .setBufferSizeInBytes(bufSize)
                .setTransferMode(AudioTrack.MODE_STREAM)
                .build();
    }

    private float getDesiredPitchFactor() {
        if (dspConfig != null && dspConfig.enabled && Math.abs(dspConfig.pitchSemitones) >= 0.05f) {
            return Math.max(0.5f, Math.min(2.0f, (float) Math.pow(2.0, dspConfig.pitchSemitones / 12.0)));
        }
        return 1.0f;
    }

    private float applyTrackParamsIfChanged(AudioTrack track, float prevSpeed, float prevPitch) {
        float targetSpeed = playbackRate;
        float targetPitch = getDesiredPitchFactor();
        if (Math.abs(targetSpeed - prevSpeed) < 0.005f && Math.abs(targetPitch - prevPitch) < 0.005f) {
            return prevSpeed;
        }
        try {
            PlaybackParams params = new PlaybackParams();
            params.setSpeed(targetSpeed);
            params.setPitch(targetPitch);
            track.setPlaybackParams(params);
            return targetSpeed;
        } catch (Exception ignored) {
            return prevSpeed;
        }
    }

    /** Записывает PCM-аудио в открытый AudioTrack с возможностью мгновенной паузы. */
    private long writePcmBlocking(AudioTrack track, short[] pcm, int token) {
        int offset = 0;
        int chunk = 4096;
        long writtenTotal = 0L;
        while (offset < pcm.length && token == sessionToken.get() && isPlaying.get()) {
            int count = Math.min(chunk, pcm.length - offset);
            int written = track.write(pcm, offset, count);
            if (written <= 0) break;
            offset += written;
            writtenTotal += written;
        }
        return writtenTotal;
    }

    /** Записывает тишину указанной длительности (мс) в открытый AudioTrack с учётом playbackRate. */
    private long writeSilenceBlocking(AudioTrack track, int durationMs, int token) {
        if (durationMs <= 0) return 0L;
        int totalSamples = (int) (SileroJitEngine.SAMPLE_RATE * (durationMs / 1000.0) * playbackRate);
        if (totalSamples <= 0) return 0L;
        short[] zeroChunk = new short[2048];
        int remaining = totalSamples;
        long writtenTotal = 0L;
        while (remaining > 0 && token == sessionToken.get() && isPlaying.get()) {
            int count = Math.min(zeroChunk.length, remaining);
            int written = track.write(zeroChunk, 0, count);
            if (written <= 0) break;
            remaining -= written;
            writtenTotal += written;
        }
        return writtenTotal;
    }

    /**
     * Дописывает тишину-хвост и дожидается фактического воспроизведения всех записанных сэмплов
     * через аппаратный буфер Android HAL / Bluetooth, чтобы последнее слово никогда не обрезалось.
     */
    private void drainTrackGracefully(AudioTrack track, long targetAudioFrames, int token) {
        try {
            // Дописываем 550 мс тишины, выталкивая хвост речи из буфера AudioFlinger и Bluetooth A2DP.
            writeSilenceBlocking(track, DRAIN_SILENCE_MS, token);
            long deadline = System.currentTimeMillis() + 1800L;
            while (token == sessionToken.get() && isPlaying.get() && System.currentTimeMillis() < deadline) {
                long head = track.getPlaybackHeadPosition() & 0xFFFFFFFFL;
                if (head >= targetAudioFrames) {
                    // Даём ещё 180 мс на прохождение аппаратного DSP/Bluetooth-выхода.
                    Thread.sleep(180L);
                    break;
                }
                Thread.sleep(30L);
            }
        } catch (Exception ignored) {}
    }

    private void releaseTrackSafely(AudioTrack track) {
        try {
            track.stop();
        } catch (Exception ignored) {}
        try {
            track.release();
        } catch (Exception ignored) {}
        if (activeTrack == track) {
            activeTrack = null;
        }
    }

    private void pauseReadingInternal() {
        sessionToken.incrementAndGet();
        isPlaying.set(false);
        stopActiveTrack();
        unregisterNoisyReceiver();
        releaseWakeLock();
        notifyState(false, currentIndex.get(), null);
    }

    private void stopReadingInternal() {
        sessionToken.incrementAndGet();
        isPlaying.set(false);
        sleepDeadlineMs = 0L;
        sleepStopAfterParagraph = -1;
        stopActiveTrack();
        abandonAudioFocus();
        unregisterNoisyReceiver();
        releaseWakeLock();
        notifyState(false, currentIndex.get(), null);
    }

    private void stopActiveTrack() {
        AudioTrack t = activeTrack;
        if (t != null) {
            try {
                t.pause();
                t.flush();
            } catch (Exception ignored) {}
        }
    }

    private boolean requestAudioFocus() {
        if (audioManager == null) return true;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            AudioAttributes attrs = new AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build();
            audioFocusRequest = new AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
                    .setAudioAttributes(attrs)
                    .setOnAudioFocusChangeListener(focusChangeListener)
                    .build();
            return audioManager.requestAudioFocus(audioFocusRequest) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED;
        }
        return audioManager.requestAudioFocus(
                focusChangeListener, AudioManager.STREAM_MUSIC, AudioManager.AUDIOFOCUS_GAIN
        ) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED;
    }

    private void abandonAudioFocus() {
        if (audioManager == null) return;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && audioFocusRequest != null) {
            audioManager.abandonAudioFocusRequest(audioFocusRequest);
        } else {
            audioManager.abandonAudioFocus(focusChangeListener);
        }
    }

    private void registerNoisyReceiver() {
        if (!noisyReceiverRegistered) {
            registerReceiver(becomingNoisyReceiver, new IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY));
            noisyReceiverRegistered = true;
        }
    }

    private void unregisterNoisyReceiver() {
        if (noisyReceiverRegistered) {
            try {
                unregisterReceiver(becomingNoisyReceiver);
            } catch (Exception ignored) {}
            noisyReceiverRegistered = false;
        }
    }

    private void promoteToForeground() {
        Notification notification = buildNotification();
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK);
        } else {
            startForeground(NOTIFICATION_ID, notification);
        }
    }

    private void updateNotificationAndSession() {
        if (mediaSession != null) {
            long actions = PlaybackStateCompat.ACTION_PLAY
                    | PlaybackStateCompat.ACTION_PAUSE
                    | PlaybackStateCompat.ACTION_PLAY_PAUSE
                    | PlaybackStateCompat.ACTION_SKIP_TO_NEXT
                    | PlaybackStateCompat.ACTION_SKIP_TO_PREVIOUS
                    | PlaybackStateCompat.ACTION_STOP;
            int pbState = isPlaying.get() ? PlaybackStateCompat.STATE_PLAYING : PlaybackStateCompat.STATE_PAUSED;
            mediaSession.setPlaybackState(new PlaybackStateCompat.Builder()
                    .setActions(actions)
                    .setState(pbState, PlaybackStateCompat.PLAYBACK_POSITION_UNKNOWN, playbackRate)
                    .build());

            mediaSession.setMetadata(new MediaMetadataCompat.Builder()
                    .putString(MediaMetadataCompat.METADATA_KEY_TITLE, bookTitle)
                    .putString(MediaMetadataCompat.METADATA_KEY_ARTIST,
                            chapterTitle.isEmpty() ? "reederFB (Silero v5)" : chapterTitle)
                    .build());
        }

        NotificationManager nm = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
        if (nm != null) {
            nm.notify(NOTIFICATION_ID, buildNotification());
        }
    }

    private Notification buildNotification() {
        Intent openIntent = new Intent(this, MainActivity.class);
        PendingIntent contentPi = PendingIntent.getActivity(
                this, 0, openIntent, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE
        );

        PendingIntent prevPi = serviceActionPi(ACTION_PREV, 1);
        PendingIntent togglePi = serviceActionPi(isPlaying.get() ? ACTION_PAUSE : ACTION_RESUME, 2);
        PendingIntent nextPi = serviceActionPi(ACTION_NEXT, 3);
        PendingIntent stopPi = serviceActionPi(ACTION_STOP, 4);

        String sleepHint = "";
        long rem = getSleepRemainingSeconds();
        if (rem > 0) {
            sleepHint = " • Сон " + ((rem + 59) / 60) + " мин";
        } else if (sleepStopAfterParagraph >= 0) {
            sleepHint = " • До конца главы";
        }

        String sub = (chapterTitle.isEmpty() ? "" : chapterTitle + " • ")
                + "Абзац " + (currentIndex.get() + 1) + "/" + Math.max(1, playlist.size())
                + sleepHint;

        androidx.media.app.NotificationCompat.MediaStyle style =
                new androidx.media.app.NotificationCompat.MediaStyle()
                        .setShowActionsInCompactView(0, 1, 2);
        if (mediaSession != null) {
            style.setMediaSession(mediaSession.getSessionToken());
        }

        return new NotificationCompat.Builder(this, CHANNEL_ID)
                .setContentTitle(bookTitle)
                .setContentText(sub)
                .setSmallIcon(android.R.drawable.ic_lock_silent_mode_off)
                .setContentIntent(contentPi)
                .setOngoing(isPlaying.get())
                .setVisibility(NotificationCompat.VISIBILITY_PUBLIC)
                .addAction(android.R.drawable.ic_media_previous, "Назад", prevPi)
                .addAction(
                        isPlaying.get() ? android.R.drawable.ic_media_pause : android.R.drawable.ic_media_play,
                        isPlaying.get() ? "Пауза" : "Слушать",
                        togglePi
                )
                .addAction(android.R.drawable.ic_media_next, "Вперёд", nextPi)
                .addAction(android.R.drawable.ic_menu_close_clear_cancel, "Стоп", stopPi)
                .setStyle(style)
                .build();
    }

    private PendingIntent serviceActionPi(String action, int reqCode) {
        Intent i = new Intent(this, ReaderAudioService.class);
        i.setAction(action);
        return PendingIntent.getService(
                this, reqCode, i, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE
        );
    }

    private void createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            NotificationChannel ch = new NotificationChannel(
                    CHANNEL_ID,
                    "Озвучка книг reederFB",
                    NotificationManager.IMPORTANCE_LOW
            );
            ch.setDescription("Управление фоновым чтением книг с выключенным экраном и гарнитурой");
            NotificationManager nm = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
            if (nm != null) nm.createNotificationChannel(ch);
        }
    }

    private void acquireWakeLock() {
        if (wakeLock != null && !wakeLock.isHeld()) {
            wakeLock.acquire(4 * 60 * 60 * 1000L);
        }
    }

    private void releaseWakeLock() {
        if (wakeLock != null && wakeLock.isHeld()) {
            wakeLock.release();
        }
    }

    private void notifyState(boolean playing, int idx, @Nullable String err) {
        StateListener l = listener;
        if (l != null) {
            l.onStateChanged(playing, idx, getSleepRemainingSeconds(), err, sampleSession);
        }
    }

    @Override
    public void onDestroy() {
        stopReadingInternal();
        if (mediaSession != null) {
            mediaSession.setActive(false);
            mediaSession.release();
        }
        if (playExecutor != null) playExecutor.shutdownNow();
        if (synthExecutor != null) synthExecutor.shutdownNow();
        super.onDestroy();
    }

    @Nullable
    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
