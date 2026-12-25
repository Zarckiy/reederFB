package ru.reederfb.app;

import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.util.Base64;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/**
 * Потоковый офлайн-экспортёр аудиокниг в формат M4B для Android (100% Apache-2.0 Android SDK).
 *
 * Особенности реализации без сторонних GPL/LGPL-библиотек:
 * - кодирует PCM 16-bit моно (48 кГц) напрямую в AAC-LC через нативный MediaCodec + MediaMuxer,
 *   не удерживая всю аудиокнигу в оперативной памяти (подходит для книг на 10–20 часов);
 * - патчит результирующий MP4-контейнер в стандартный .m4b: бренд ftyp='M4B ',
 *   метаданные ilst (название, автор, альбом, встроенная обложка FB2 JPEG/PNG)
 *   и таблицу глав Nero chpl (поддерживается Smart AudioBook Player, Voice, Listen, VLC и др.).
 */
public final class M4bExporter implements AutoCloseable {

    /** Метаданные одной главы с точным временем старта в миллисекундах. */
    public static final class ChapterMark {
        public final String title;
        public final long startMs;

        public ChapterMark(String title, long startMs) {
            this.title = (title != null && !title.trim().isEmpty()) ? title.trim() : "Глава";
            this.startMs = Math.max(0L, startMs);
        }
    }

    private final File finalOutputFile;
    private final File tempRawFile;
    private final int sampleRate;
    private final MediaCodec codec;
    private final MediaMuxer muxer;
    private final MediaCodec.BufferInfo bufferInfo = new MediaCodec.BufferInfo();
    private final List<ChapterMark> chapters = new ArrayList<>();

    private int trackIndex = -1;
    private boolean muxerStarted = false;
    private boolean finished = false;
    private long totalSamplesFed = 0L;

    /** Открывает потоковый AAC-кодер и временный MP4-контейнер для последующей сборки M4B. */
    public M4bExporter(File outputFile, int sampleRate, int bitrateKbps) throws IOException {
        this.finalOutputFile = outputFile;
        File parent = outputFile.getParentFile();
        if (parent != null && !parent.exists()) {
            parent.mkdirs();
        }
        this.tempRawFile = new File(parent, "." + outputFile.getName() + ".tmp.m4a");
        if (tempRawFile.exists()) {
            tempRawFile.delete();
        }
        this.sampleRate = sampleRate;
        int safeBitrate = Math.max(48, Math.min(192, bitrateKbps)) * 1000;

        MediaFormat format = MediaFormat.createAudioFormat(MediaFormat.MIMETYPE_AUDIO_AAC, sampleRate, 1);
        format.setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC);
        format.setInteger(MediaFormat.KEY_BIT_RATE, safeBitrate);
        format.setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 32768);

        this.codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC);
        this.codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
        this.codec.start();
        this.muxer = new MediaMuxer(tempRawFile.getAbsolutePath(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
    }

    /** Фиксирует начало новой главы в текущей временной позиции аудиопотока. */
    public void beginChapter(String chapterTitle) {
        long currentMs = Math.round((totalSamplesFed * 1000.0) / sampleRate);
        chapters.add(new ChapterMark(chapterTitle, currentMs));
    }

    /** Подает очередной массив сэмплов PCM 16-bit моно в аппаратный AAC-кодер. */
    public void writePcm(short[] pcm) throws IOException {
        if (pcm == null || pcm.length == 0) {
            return;
        }
        int offset = 0;
        while (offset < pcm.length) {
            int inIdx = codec.dequeueInputBuffer(10_000L);
            if (inIdx >= 0) {
                ByteBuffer inBuf = codec.getInputBuffer(inIdx);
                if (inBuf != null) {
                    inBuf.clear();
                    int maxSamples = inBuf.remaining() / 2;
                    int count = Math.min(maxSamples, pcm.length - offset);
                    inBuf.order(ByteOrder.LITTLE_ENDIAN);
                    for (int i = 0; i < count; i++) {
                        inBuf.putShort(pcm[offset + i]);
                    }
                    long ptsUs = (totalSamplesFed * 1_000_000L) / sampleRate;
                    codec.queueInputBuffer(inIdx, 0, count * 2, ptsUs, 0);
                    offset += count;
                    totalSamplesFed += count;
                }
            }
            drainEncoder(false);
        }
    }

    /** Дописывает паузу тишины указанной длительности (мс) в аудиопоток. */
    public void writeSilenceMs(int durationMs) throws IOException {
        if (durationMs <= 0) return;
        int remaining = (int) Math.round(sampleRate * (durationMs / 1000.0));
        if (remaining <= 0) return;
        short[] zeros = new short[Math.min(4096, remaining)];
        while (remaining > 0) {
            int chunk = Math.min(zeros.length, remaining);
            if (chunk == zeros.length) {
                writePcm(zeros);
            } else {
                writePcm(new short[chunk]);
            }
            remaining -= chunk;
        }
    }

    /**
     * Завершает кодирование AAC, записывает теги M4B (название, автор, обложка, главы chpl)
     * в итоговый файл и возвращает длительность книги в секундах.
     */
    public double finish(String bookTitle, String author, String coverDataUrl) throws IOException {
        if (finished) {
            return getDurationSeconds();
        }
        // Отправляем маркер конца потока (EOS) в MediaCodec.
        boolean eosQueued = false;
        for (int attempt = 0; attempt < 200 && !eosQueued; attempt++) {
            int inIdx = codec.dequeueInputBuffer(10_000L);
            if (inIdx >= 0) {
                long ptsUs = (totalSamplesFed * 1_000_000L) / sampleRate;
                codec.queueInputBuffer(inIdx, 0, 0, ptsUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                eosQueued = true;
            }
            drainEncoder(false);
        }
        drainEncoder(true);

        codec.stop();
        codec.release();
        if (muxerStarted) {
            muxer.stop();
        }
        muxer.release();
        finished = true;

        byte[] udtaBox = buildUdtaBox(bookTitle, author, coverDataUrl, chapters);
        patchMp4ToM4b(tempRawFile, finalOutputFile, udtaBox);
        tempRawFile.delete();
        return getDurationSeconds();
    }

    public double getDurationSeconds() {
        return Math.round((totalSamplesFed / (double) sampleRate) * 100.0) / 100.0;
    }

    public int getChapterCount() {
        return chapters.size();
    }

    @Override
    public void close() {
        if (!finished) {
            try {
                codec.stop();
            } catch (Exception ignored) {}
            try {
                codec.release();
            } catch (Exception ignored) {}
            try {
                if (muxerStarted) muxer.stop();
            } catch (Exception ignored) {}
            try {
                muxer.release();
            } catch (Exception ignored) {}
            tempRawFile.delete();
            finished = true;
        }
    }

    /** Считывает готовые AAC-кадры из MediaCodec и передаёт их в MediaMuxer. */
    private void drainEncoder(boolean endOfStream) {
        while (true) {
            int outIdx = codec.dequeueOutputBuffer(bufferInfo, endOfStream ? 15_000L : 0L);
            if (outIdx == MediaCodec.INFO_TRY_AGAIN_LATER) {
                if (!endOfStream) break;
                // При EOS ждём завершения буфера, но избегаем бесконечного зависания.
                break;
            } else if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                if (!muxerStarted) {
                    trackIndex = muxer.addTrack(codec.getOutputFormat());
                    muxer.start();
                    muxerStarted = true;
                }
            } else if (outIdx >= 0) {
                ByteBuffer outBuf = codec.getOutputBuffer(outIdx);
                if (outBuf != null && (bufferInfo.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0
                        && bufferInfo.size > 0 && muxerStarted) {
                    outBuf.position(bufferInfo.offset);
                    outBuf.limit(bufferInfo.offset + bufferInfo.size);
                    muxer.writeSampleData(trackIndex, outBuf, bufferInfo);
                }
                boolean eos = (bufferInfo.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
                codec.releaseOutputBuffer(outIdx, false);
                if (eos) break;
            }
        }
    }

    // =========================================================================
    // Чистый Java-патчер MP4 -> M4B (ftyp='M4B ', ilst метаданные/обложка, chpl главы)
    // =========================================================================

    private static byte[] buildUdtaBox(
            String title,
            String author,
            String coverDataUrl,
            List<ChapterMark> chapterList
    ) throws IOException {
        String safeTitle = (title != null && !title.trim().isEmpty()) ? title.trim() : "reederFB Audiobook";
        String safeAuthor = (author != null && !author.trim().isEmpty()) ? author.trim() : "Неизвестный автор";

        // 1. Собираем ilst (метаданные iTunes/M4B: название, автор, альбом, жанр, обложка).
        ByteArrayOutputStream ilstBody = new ByteArrayOutputStream();
        ilstBody.write(buildTextMetaItem(new byte[]{(byte) 0xA9, 'n', 'a', 'm'}, safeTitle));
        ilstBody.write(buildTextMetaItem(new byte[]{(byte) 0xA9, 'a', 'l', 'b'}, safeTitle));
        ilstBody.write(buildTextMetaItem(new byte[]{(byte) 0xA9, 'A', 'R', 'T'}, safeAuthor));
        ilstBody.write(buildTextMetaItem(new byte[]{'a', 'A', 'R', 'T'}, safeAuthor));
        ilstBody.write(buildTextMetaItem(new byte[]{(byte) 0xA9, 'g', 'e', 'n'}, "Audiobook"));
        ilstBody.write(buildTextMetaItem(new byte[]{(byte) 0xA9, 't', 'o', 'o'}, "reederFB"));

        byte[] covrItem = buildCoverMetaItem(coverDataUrl);
        if (covrItem != null) {
            ilstBody.write(covrItem);
        }
        byte[] ilstBox = wrapBox("ilst", ilstBody.toByteArray());

        // 2. Собираем hdlr (mdir/appl) и оборачиваем вместе с ilst в full-box meta.
        ByteArrayOutputStream hdlrBody = new ByteArrayOutputStream();
        hdlrBody.write(new byte[4]); // version + flags
        hdlrBody.write(new byte[4]); // pre_defined
        hdlrBody.write("mdir".getBytes(StandardCharsets.US_ASCII));
        hdlrBody.write("appl".getBytes(StandardCharsets.US_ASCII));
        hdlrBody.write(new byte[8]); // reserved
        hdlrBody.write(0); // пустое имя обработчика (null-terminated)
        byte[] hdlrBox = wrapBox("hdlr", hdlrBody.toByteArray());

        ByteArrayOutputStream metaBody = new ByteArrayOutputStream();
        metaBody.write(new byte[4]); // version + flags
        metaBody.write(hdlrBox);
        metaBody.write(ilstBox);
        byte[] metaBox = wrapBox("meta", metaBody.toByteArray());

        // 3. Собираем таблицу глав Nero chpl (v1, таймкоды в 100-наносекундных интервалах).
        ByteArrayOutputStream udtaBody = new ByteArrayOutputStream();
        udtaBody.write(metaBox);
        if (chapterList != null && !chapterList.isEmpty()) {
            udtaBody.write(buildChplBox(chapterList));
        }
        return wrapBox("udta", udtaBody.toByteArray());
    }

    private static byte[] buildTextMetaItem(byte[] key4, String text) throws IOException {
        byte[] utf8 = text.getBytes(StandardCharsets.UTF_8);
        ByteArrayOutputStream dataBody = new ByteArrayOutputStream(8 + utf8.length);
        writeIntBE(dataBody, 1); // data type 1 = UTF-8
        writeIntBE(dataBody, 0); // locale
        dataBody.write(utf8);
        byte[] dataBox = wrapBox("data", dataBody.toByteArray());
        return wrapBoxRaw(key4, dataBox);
    }

    private static byte[] buildCoverMetaItem(String coverDataUrl) throws IOException {
        if (coverDataUrl == null || !coverDataUrl.startsWith("data:image/")) {
            return null;
        }
        int comma = coverDataUrl.indexOf(',');
        if (comma < 0) return null;
        String header = coverDataUrl.substring(0, comma).toLowerCase(java.util.Locale.ROOT);
        int imgType = header.contains("png") ? 14 : 13; // 13 = JPEG, 14 = PNG
        try {
            byte[] raw = Base64.decode(coverDataUrl.substring(comma + 1), Base64.DEFAULT);
            if (raw == null || raw.length < 64) return null;
            ByteArrayOutputStream dataBody = new ByteArrayOutputStream(8 + raw.length);
            writeIntBE(dataBody, imgType);
            writeIntBE(dataBody, 0);
            dataBody.write(raw);
            return wrapBox("covr", wrapBox("data", dataBody.toByteArray()));
        } catch (Exception ignored) {
            return null;
        }
    }

    private static byte[] buildChplBox(List<ChapterMark> chapterList) throws IOException {
        int count = Math.min(255, chapterList.size());
        ByteArrayOutputStream body = new ByteArrayOutputStream();
        body.write(1); // version = 1
        body.write(0);
        body.write(0);
        body.write(0); // flags = 0
        writeIntBE(body, 0); // reserved (4 bytes в chpl v1)
        body.write(count & 0xFF);

        for (int i = 0; i < count; i++) {
            ChapterMark mark = chapterList.get(i);
            long time100ns = mark.startMs * 10_000L;
            writeLongBE(body, time100ns);
            byte[] titleBytes = truncateUtf8(mark.title, 250);
            body.write(titleBytes.length & 0xFF);
            body.write(titleBytes);
        }
        return wrapBox("chpl", body.toByteArray());
    }

    private static byte[] truncateUtf8(String text, int maxBytes) {
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        if (bytes.length <= maxBytes) return bytes;
        int len = maxBytes;
        while (len > 0 && (bytes[len] & 0xC0) == 0x80) {
            len--;
        }
        byte[] out = new byte[len];
        System.arraycopy(bytes, 0, out, 0, len);
        return out;
    }

    private static byte[] wrapBox(String type4, byte[] body) throws IOException {
        return wrapBoxRaw(type4.getBytes(StandardCharsets.US_ASCII), body);
    }

    private static byte[] wrapBoxRaw(byte[] type4, byte[] body) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream(8 + body.length);
        writeIntBE(out, 8 + body.length);
        out.write(type4, 0, 4);
        out.write(body);
        return out.toByteArray();
    }

    private static void writeIntBE(ByteArrayOutputStream out, int v) {
        out.write((v >>> 24) & 0xFF);
        out.write((v >>> 16) & 0xFF);
        out.write((v >>> 8) & 0xFF);
        out.write(v & 0xFF);
    }

    private static void writeLongBE(ByteArrayOutputStream out, long v) {
        writeIntBE(out, (int) (v >>> 32));
        writeIntBE(out, (int) v);
    }

    /**
     * Потоково копирует исходный MP4 из MediaMuxer в итоговый .m4b:
     * меняет бренд ftyp на 'M4B ', встраивает udta (ilst + chpl) внутрь moov
     * и при необходимости сдвигает таблицы смещений stco/co64.
     */
    private static void patchMp4ToM4b(File srcFile, File dstFile, byte[] udtaBox) throws IOException {
        long fileLen = srcFile.length();
        long moovOffset = -1L;
        long moovSize = 0L;
        long mdatOffset = -1L;
        long ftypOffset = -1L;

        try (RandomAccessFile raf = new RandomAccessFile(srcFile, "r")) {
            long pos = 0L;
            byte[] hdr = new byte[16];
            while (pos + 8 <= fileLen) {
                raf.seek(pos);
                raf.readFully(hdr, 0, 8);
                long size = readUInt32BE(hdr, 0);
                String type = new String(hdr, 4, 4, StandardCharsets.US_ASCII);
                if (size == 1 && pos + 16 <= fileLen) {
                    raf.readFully(hdr, 8, 8);
                    size = readLongBE(hdr, 8);
                } else if (size == 0) {
                    size = fileLen - pos;
                }
                if (size < 8) break;
                if ("ftyp".equals(type) && ftypOffset < 0) ftypOffset = pos;
                if ("moov".equals(type)) {
                    moovOffset = pos;
                    moovSize = size;
                } else if ("mdat".equals(type) && mdatOffset < 0) {
                    mdatOffset = pos;
                }
                pos += size;
            }

            if (moovOffset < 0 || moovSize > 64L * 1024L * 1024L) {
                // Фолбэк: просто копируем файл как есть, если структура нестандартна.
                copyRange(srcFile, 0, fileLen, dstFile, false);
                return;
            }

            byte[] oldMoov = new byte[(int) moovSize];
            raf.seek(moovOffset);
            raf.readFully(oldMoov);

            // Пересобираем содержимое moov без старого udta + добавляем наш новый udta.
            ByteArrayOutputStream moovBody = new ByteArrayOutputStream(oldMoov.length + udtaBox.length);
            int cPos = 8;
            while (cPos + 8 <= oldMoov.length) {
                int cSize = (int) readUInt32BE(oldMoov, cPos);
                if (cSize < 8 || cPos + cSize > oldMoov.length) break;
                String cType = new String(oldMoov, cPos + 4, 4, StandardCharsets.US_ASCII);
                if (!"udta".equals(cType)) {
                    moovBody.write(oldMoov, cPos, cSize);
                }
                cPos += cSize;
            }
            moovBody.write(udtaBox);
            byte[] newMoov = wrapBox("moov", moovBody.toByteArray());

            // Если moov стоит перед mdat — корректируем все смещения чанков stco/co64 на дельту размера.
            if (mdatOffset >= 0 && moovOffset < mdatOffset) {
                long delta = (long) newMoov.length - moovSize;
                if (delta != 0L) {
                    shiftChunkOffsetsInContainer(newMoov, 8, newMoov.length, delta);
                }
            }

            try (FileInputStream fis = new FileInputStream(srcFile);
                 FileOutputStream fos = new FileOutputStream(dstFile)) {
                // 1. Копируем участок до moov (с заменой ftyp major brand на 'M4B ').
                copyStreamBytes(fis, fos, moovOffset, ftypOffset == 0L);
                // 2. Пропускаем старый moov и записываем новый.
                skipExact(fis, moovSize);
                fos.write(newMoov);
                // 3. Копируем остаток файла после moov (если есть).
                long tail = fileLen - (moovOffset + moovSize);
                if (tail > 0) {
                    copyStreamBytes(fis, fos, tail, false);
                }
            }
        }
    }

    /** Рекурсивно сдвигает смещения чанков stco (32-bit) и co64 (64-bit) внутри moov. */
    private static void shiftChunkOffsetsInContainer(byte[] buf, int start, int end, long delta) {
        int pos = start;
        while (pos + 8 <= end) {
            int size = (int) readUInt32BE(buf, pos);
            if (size < 8 || pos + size > end) break;
            String type = new String(buf, pos + 4, 4, StandardCharsets.US_ASCII);
            if ("trak".equals(type) || "mdia".equals(type) || "minf".equals(type) || "stbl".equals(type)) {
                shiftChunkOffsetsInContainer(buf, pos + 8, pos + size, delta);
            } else if ("stco".equals(type) && size >= 16) {
                int count = (int) readUInt32BE(buf, pos + 12);
                for (int i = 0; i < count; i++) {
                    int off = pos + 16 + i * 4;
                    if (off + 4 > pos + size) break;
                    long val = readUInt32BE(buf, off) + delta;
                    putUInt32BE(buf, off, val);
                }
            } else if ("co64".equals(type) && size >= 16) {
                int count = (int) readUInt32BE(buf, pos + 12);
                for (int i = 0; i < count; i++) {
                    int off = pos + 16 + i * 8;
                    if (off + 8 > pos + size) break;
                    long val = readLongBE(buf, off) + delta;
                    putLongBE(buf, off, val);
                }
            }
            pos += size;
        }
    }

    private static void copyStreamBytes(FileInputStream fis, FileOutputStream fos, long count, boolean patchFtyp)
            throws IOException {
        byte[] buf = new byte[65536];
        long remaining = count;
        boolean firstChunk = true;
        while (remaining > 0) {
            int toRead = (int) Math.min(buf.length, remaining);
            int read = fis.read(buf, 0, toRead);
            if (read <= 0) break;
            if (firstChunk && patchFtyp && read >= 12
                    && buf[4] == 'f' && buf[5] == 't' && buf[6] == 'y' && buf[7] == 'p') {
                buf[8] = 'M';
                buf[9] = '4';
                buf[10] = 'B';
                buf[11] = ' ';
            }
            firstChunk = false;
            fos.write(buf, 0, read);
            remaining -= read;
        }
    }

    private static void copyRange(File src, long offset, long len, File dst, boolean patchFtyp) throws IOException {
        try (FileInputStream fis = new FileInputStream(src);
             FileOutputStream fos = new FileOutputStream(dst)) {
            skipExact(fis, offset);
            copyStreamBytes(fis, fos, len, patchFtyp);
        }
    }

    private static void skipExact(FileInputStream fis, long bytes) throws IOException {
        long remaining = bytes;
        while (remaining > 0) {
            long skipped = fis.skip(remaining);
            if (skipped <= 0) {
                if (fis.read() < 0) break;
                remaining--;
            } else {
                remaining -= skipped;
            }
        }
    }

    private static long readUInt32BE(byte[] b, int o) {
        return ((long) (b[o] & 0xFF) << 24)
                | ((long) (b[o + 1] & 0xFF) << 16)
                | ((long) (b[o + 2] & 0xFF) << 8)
                | (long) (b[o + 3] & 0xFF);
    }

    private static long readLongBE(byte[] b, int o) {
        return (readUInt32BE(b, o) << 32) | readUInt32BE(b, o + 4);
    }

    private static void putUInt32BE(byte[] b, int o, long v) {
        b[o] = (byte) ((v >>> 24) & 0xFF);
        b[o + 1] = (byte) ((v >>> 16) & 0xFF);
        b[o + 2] = (byte) ((v >>> 8) & 0xFF);
        b[o + 3] = (byte) (v & 0xFF);
    }

    private static void putLongBE(byte[] b, int o, long v) {
        putUInt32BE(b, o, v >>> 32);
        putUInt32BE(b, o + 4, v & 0xFFFFFFFFL);
    }
}
