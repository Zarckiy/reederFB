package ru.reederfb.app;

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
 * Лицензионно чистый русский IPA G2P-конвертер для VITS/Piper ONNX-моделей на Android (без espeak-ng / GPLv3).
 * Побитово воспроизводит backend/ru_ipa_g2p.py: принимает акцентуированный русский текст
 * (с '+' перед ударной гласной, 'ё' и 'э' от RussianStressHelper) и строит массив phoneme_ids
 * по таблице phoneme_id_map из файла model.onnx.json.
 */
public final class RussianIpaG2p {

    private static final Locale RU_LOCALE = new Locale("ru", "RU");
    private static final String VOWELS = "аеёиоуыэюя";
    private static final String SOFTENING_VOWELS = "еёиюя";
    private static final String IOTATED_VOWELS = "еёюя";
    private static final String ALWAYS_HARD = "жшц";
    private static final String PAIRED_CONSONANTS = "пбтдкгфвсзмнлрх";
    private static final String VOICELESS_SET = "пфктшсхцчщ";
    private static final String TRUE_VOICED = "бгджз";

    private static final Map<Character, Character> VOICED_TO_VOICELESS = new HashMap<>();
    private static final Map<Character, Character> VOICELESS_TO_VOICED = new HashMap<>();
    private static final Map<Character, String> CONS_HARD_IPA = new HashMap<>();
    private static final Map<Character, String> CONS_SOFT_IPA = new HashMap<>();

    private static final Set<String> CHTO_WORDS = new HashSet<>(Arrays.asList(
            "что", "чтобы", "чтоб", "чтото", "ничто", "нечто", "коечто"
    ));
    private static final Set<String> SHN_WORDS = new HashSet<>(Arrays.asList(
            "конечно", "скучно", "нарочно", "яичница", "скворечник", "пустячный", "горчичник", "прачечная"
    ));
    private static final Set<String> OGO_EXCEPTIONS = new HashSet<>(Arrays.asList(
            "много", "немного", "строго", "дорого", "недорого", "убого", "полого", "лого"
    ));

    private static final Pattern TOKEN_PATTERN = Pattern.compile("([А-Яа-яЁё+]+|[A-Za-z]+|[,.;:!?—–\\-…]+|\\s+)");
    private static final Pattern OGO_RE = Pattern.compile("([ое])г(\\+?)о$");
    private static final Pattern TSYA_SOFT_RE = Pattern.compile("тьс(\\+?)я$");
    private static final Pattern TSYA_HARD_RE = Pattern.compile("тс(\\+?)я$");

    static {
        VOICED_TO_VOICELESS.put('б', 'п');
        VOICED_TO_VOICELESS.put('в', 'ф');
        VOICED_TO_VOICELESS.put('г', 'к');
        VOICED_TO_VOICELESS.put('д', 'т');
        VOICED_TO_VOICELESS.put('ж', 'ш');
        VOICED_TO_VOICELESS.put('з', 'с');

        VOICELESS_TO_VOICED.put('п', 'б');
        VOICELESS_TO_VOICED.put('ф', 'в');
        VOICELESS_TO_VOICED.put('к', 'г');
        VOICELESS_TO_VOICED.put('т', 'д');
        VOICELESS_TO_VOICED.put('ш', 'ж');
        VOICELESS_TO_VOICED.put('с', 'з');

        CONS_HARD_IPA.put('п', "p");
        CONS_HARD_IPA.put('б', "b");
        CONS_HARD_IPA.put('т', "t");
        CONS_HARD_IPA.put('д', "d");
        CONS_HARD_IPA.put('к', "k");
        CONS_HARD_IPA.put('г', "ɡ");
        CONS_HARD_IPA.put('ф', "f");
        CONS_HARD_IPA.put('в', "v");
        CONS_HARD_IPA.put('с', "s");
        CONS_HARD_IPA.put('з', "z");
        CONS_HARD_IPA.put('м', "m");
        CONS_HARD_IPA.put('н', "n");
        CONS_HARD_IPA.put('л', "ɭ");
        CONS_HARD_IPA.put('р', "r");
        CONS_HARD_IPA.put('х', "x");
        CONS_HARD_IPA.put('ж', "ʒ");
        CONS_HARD_IPA.put('ш', "ʃ");
        CONS_HARD_IPA.put('ц', "ts");
        CONS_HARD_IPA.put('ч', "tɕ");
        CONS_HARD_IPA.put('щ', "ɕ");
        CONS_HARD_IPA.put('й', "j");

        CONS_SOFT_IPA.put('п', "pʲ");
        CONS_SOFT_IPA.put('б', "bʲ");
        CONS_SOFT_IPA.put('т', "tʲ");
        CONS_SOFT_IPA.put('д', "dʲ");
        CONS_SOFT_IPA.put('к', "kʲ");
        CONS_SOFT_IPA.put('г', "ɡʲ");
        CONS_SOFT_IPA.put('ф', "fʲ");
        CONS_SOFT_IPA.put('в', "vʲ");
        CONS_SOFT_IPA.put('с', "sʲ");
        CONS_SOFT_IPA.put('з', "zʲ");
        CONS_SOFT_IPA.put('м', "mʲ");
        CONS_SOFT_IPA.put('н', "nʲ");
        CONS_SOFT_IPA.put('л', "ɭʲ");
        CONS_SOFT_IPA.put('р', "rʲ");
        CONS_SOFT_IPA.put('х', "xʲ");
    }

    private RussianIpaG2p() {}

    private static boolean isVowel(char c) {
        return VOWELS.indexOf(c) >= 0;
    }

    private static boolean hasCyrillic(String s) {
        for (int i = 0; i < s.length(); i++) {
            char c = Character.toLowerCase(s.charAt(i));
            if ((c >= 'а' && c <= 'я') || c == 'ё') return true;
        }
        return false;
    }

    private static final class WordOrthoepy {
        final String word;
        final int stressIdx;

        WordOrthoepy(String word, int stressIdx) {
            this.word = word;
            this.stressIdx = stressIdx;
        }
    }

    private static WordOrthoepy applyOrthoepy(String rawWord) {
        String lower = rawWord.toLowerCase(RU_LOCALE);
        StringBuilder letters = new StringBuilder(lower.length());
        int stressIdx = -1;
        boolean pending = false;

        for (int i = 0; i < lower.length(); i++) {
            char ch = lower.charAt(i);
            if (ch == '+') {
                pending = true;
                continue;
            }
            if (isVowel(ch) && pending) {
                stressIdx = letters.length();
                pending = false;
            } else if (ch == 'ё' && stressIdx < 0) {
                stressIdx = letters.length();
            }
            letters.append(ch);
        }

        String word = letters.toString();
        if (word.isEmpty()) return new WordOrthoepy("", -1);

        int vCount = 0;
        int onlyVowelPos = -1;
        for (int i = 0; i < word.length(); i++) {
            if (isVowel(word.charAt(i))) {
                vCount++;
                onlyVowelPos = i;
            }
        }
        if (stressIdx < 0 && vCount == 1) {
            stressIdx = onlyVowelPos;
        }

        String marked = (stressIdx >= 0 && stressIdx < word.length())
                ? word.substring(0, stressIdx) + "+" + word.substring(stressIdx)
                : word;

        if (CHTO_WORDS.contains(word)) {
            marked = marked.replaceFirst("чт", "шт");
        }
        if (SHN_WORDS.contains(word)) {
            marked = marked.replace("чн", "шн");
        }
        if (word.endsWith("ться")) {
            marked = TSYA_SOFT_RE.matcher(marked).replaceFirst("ц$1а");
        } else if (word.endsWith("тся")) {
            marked = TSYA_HARD_RE.matcher(marked).replaceFirst("ц$1а");
        }
        if (word.length() >= 3 && !OGO_EXCEPTIONS.contains(word)
                && (word.endsWith("ого") || word.endsWith("его") || "сегодня".equals(word))) {
            if ("сегодня".equals(word)) {
                marked = marked.replaceFirst("г", "в");
            } else {
                marked = OGO_RE.matcher(marked).replaceFirst("$1в$2о");
            }
        }
        marked = marked.replace("стн", "сн").replace("здн", "зн")
                .replace("лнц", "нц").replace("рдц", "рц")
                .replace("вств", "ств")
                .replace("сч", "щ").replace("зч", "щ");

        StringBuilder out = new StringBuilder(marked.length());
        int outStress = -1;
        boolean pend = false;
        for (int i = 0; i < marked.length(); i++) {
            char ch = marked.charAt(i);
            if (ch == '+') {
                pend = true;
                continue;
            }
            if (pend && isVowel(ch)) {
                outStress = out.length();
                pend = false;
            }
            out.append(ch);
        }
        return new WordOrthoepy(out.toString(), outStress);
    }

    private static final Set<String> UNSTRESSED_CLITICS = new HashSet<>(Arrays.asList(
            "в", "во", "с", "со", "к", "ко", "у", "о", "об", "обо", "от", "ото", "из", "изо",
            "на", "за", "по", "под", "подо", "над", "надо", "при", "про", "без", "безо",
            "для", "до", "и", "а", "да", "же", "ж", "бы", "б", "ли", "ль", "не", "ни"
    ));
    private static final Set<String> SYNTAGM_STARTERS = new HashSet<>(Arrays.asList(
            "за", "на", "под", "над", "перед", "через", "между", "после", "вокруг", "возле", "около",
            "против", "среди", "вместо", "ради", "кроме", "сквозь", "без", "для", "при", "про",
            "от", "из", "до", "по", "в", "во", "с", "со", "к", "ко", "у", "о", "об",
            "и", "а", "но", "что", "чтобы", "где", "когда", "как", "если", "пока", "хотя"
    ));
    private static final Set<String> SYNTAGM_NON_END = new HashSet<>(Arrays.asList(
            "в", "во", "с", "со", "к", "ко", "у", "о", "об", "обо", "от", "ото", "из", "изо",
            "на", "за", "по", "под", "подо", "над", "надо", "при", "про", "без", "безо",
            "для", "до", "и", "а", "но", "да", "же", "ж", "бы", "б", "ли", "ль", "не", "ни",
            "эту", "этот", "эта", "эти", "этого", "этой", "этим", "этих", "это",
            "мой", "моя", "моё", "мои", "моего", "моей", "твой", "твоя", "свой", "своя",
            "наш", "наша", "ваш", "ваша", "его", "её", "их",
            "тот", "та", "то", "те", "того", "той", "тем", "тех",
            "весь", "вся", "всё", "все", "всего", "всей", "всех", "каждый", "любой", "самый"
    ));
    private static final String[] ADJ_ENDINGS = {
            "ого", "его", "ому", "ему", "ыми", "ими", "ых", "их", "ым", "им",
            "ой", "ей", "ую", "юю", "ый", "ий", "ая", "яя", "ое", "ее", "ые", "ие"
    };
    private static final Set<String> ENCLITIC_PARTICLES = new HashSet<>(Arrays.asList(
            "же", "ж", "бы", "б", "ли", "ль"
    ));
    private static final String VOICED_BEFORE_R = "гбдвзж";

    private static String stripStressLower(String tok) {
        return tok.replace("+", "").toLowerCase(RU_LOCALE);
    }

    private static boolean looksLikeModifier(String wordLow) {
        if (SYNTAGM_NON_END.contains(wordLow)) return true;
        if (wordLow.length() >= 5) {
            for (String suf : ADJ_ENDINGS) {
                if (wordLow.endsWith(suf)) return true;
            }
        }
        return false;
    }

    private static boolean hasClausePunct(String tok) {
        for (int i = 0; i < tok.length(); i++) {
            char c = tok.charAt(i);
            if (",.!?;:—–".indexOf(c) >= 0) return true;
        }
        return false;
    }

    private static String wordToIpa(String rawWord, boolean isClitic, char nextWordFirstChar, boolean legacyPiperHacks) {
        WordOrthoepy ortho = applyOrthoepy(rawWord);
        String word = ortho.word;
        int stressIdx = isClitic ? -1 : ortho.stressIdx;
        if (word.isEmpty()) return "";

        char[] chars = word.toCharArray();
        int n = chars.length;

        int stressSyllPos = -1;
        int syllCount = 0;
        for (int i = 0; i < n; i++) {
            if (isVowel(chars[i])) {
                if (i == stressIdx) stressSyllPos = syllCount;
                syllCount++;
            }
        }

        char[] eff = chars.clone();
        // Однобуквенный предлог «в» оглушается в «ф» только перед глухим согласным следующего слова.
        if ("в".equals(word)) {
            if (nextWordFirstChar != '\0' && VOICELESS_SET.indexOf(nextWordFirstChar) >= 0) {
                eff[0] = 'ф';
            }
        } else {
            int lastCons = n - 1;
            if (lastCons > 0 && eff[lastCons] == 'ь') lastCons--;
            if (lastCons >= 0 && VOICED_TO_VOICELESS.containsKey(eff[lastCons])) {
                eff[lastCons] = VOICED_TO_VOICELESS.get(eff[lastCons]);
            }
        }

        for (int i = n - 2; i >= 0; i--) {
            char cur = eff[i];
            char nxt = eff[i + 1];
            if (nxt == 'ь' && i + 2 < n) nxt = eff[i + 2];
            if (VOICED_TO_VOICELESS.containsKey(cur) && VOICELESS_SET.indexOf(nxt) >= 0) {
                eff[i] = VOICED_TO_VOICELESS.get(cur);
            } else if (VOICELESS_TO_VOICED.containsKey(cur) && TRUE_VOICED.indexOf(nxt) >= 0) {
                eff[i] = VOICELESS_TO_VOICED.get(cur);
            }
        }

        StringBuilder ipa = new StringBuilder(n * 2);
        int syllCursor = 0;
        for (int i = 0; i < n; i++) {
            char ch = eff[i];
            if (ch == 'ь' || ch == 'ъ') continue;

            if (isVowel(ch)) {
                boolean isStressed = (i == stressIdx);
                boolean isPreStressed = (stressSyllPos > 0 && syllCursor == stressSyllPos - 1) || i == 0;
                syllCursor++;
                int curSyll = syllCursor - 1;
                boolean isPostStressed = stressSyllPos >= 0 && curSyll > stressSyllPos;
                boolean isWordEnd = (i == n - 1);
                // Заударные окончания вроде '-ям/-ях/-ят' произносятся ближе к 'ʌ', чем к 'ɪ'.
                boolean isPostStressedEnding = isPostStressed
                        && (isWordEnd || (i == n - 2 && (chars[n - 1] == 'м' || chars[n - 1] == 'х' || chars[n - 1] == 'т')));

                char prevOrig = i > 0 ? chars[i - 1] : '\0';
                boolean afterSepOrVowel = (i == 0) || isVowel(prevOrig) || prevOrig == 'ъ' || prevOrig == 'ь';
                boolean afterHardOnly = ALWAYS_HARD.indexOf(prevOrig) >= 0;

                if (IOTATED_VOWELS.indexOf(ch) >= 0 && afterSepOrVowel) {
                    ipa.append('j');
                } else if (ch == 'и' && prevOrig == 'ь') {
                    ipa.append('j');
                }

                if (isStressed) {
                    ipa.append('ˈ');
                    switch (ch) {
                        case 'а':
                            ipa.append((afterSepOrVowel || prevOrig == 'ч' || prevOrig == 'щ' || prevOrig == 'й') ? 'a' : 'ɑ');
                            break;
                        case 'я':
                            ipa.append('a');
                            break;
                        case 'о':
                            ipa.append('o');
                            break;
                        case 'ё':
                            ipa.append('ɵ');
                            break;
                        case 'у':
                            ipa.append('u');
                            break;
                        case 'ю':
                            ipa.append(afterSepOrVowel ? "u" : "u\"");
                            break;
                        case 'ы':
                            ipa.append('y');
                            break;
                        case 'и':
                            ipa.append(afterHardOnly ? 'y' : 'i');
                            break;
                        case 'е': {
                            // Ударное «е» перед твёрдой согласной («ослеп», «хлеб», «свет», «лес») -> открытое [ɛ],
                            // перед мягкой («день», «дети») и на конце слова («тебе», «мне») -> закрытое [e].
                            char nxtC = (i + 1 < n) ? chars[i + 1] : '\0';
                            char nxt2C = (i + 2 < n) ? chars[i + 2] : '\0';
                            boolean nextIsHardCons = nxtC != '\0'
                                    && !isVowel(nxtC)
                                    && nxtC != 'ь' && nxtC != 'ъ' && nxtC != 'ч' && nxtC != 'щ' && nxtC != 'й'
                                    && SOFTENING_VOWELS.indexOf(nxt2C) < 0
                                    && nxt2C != 'ь';
                            ipa.append((afterHardOnly || nextIsHardCons) ? 'ɛ' : 'e');
                            break;
                        }
                        case 'э':
                            ipa.append('ɛ');
                            break;
                        default:
                            break;
                    }
                } else {
                    switch (ch) {
                        case 'а':
                        case 'о':
                            ipa.append(isPreStressed ? 'a' : 'ʌ');
                            break;
                        case 'я':
                            // Конечная и заударная 'я' («разбрызгивая», «добрая», «синяя», «песня», «землям»)
                            // редуцируется в 'ʌ', а не в 'ɪ', чтобы не звучало как 'и/й'.
                            if (isWordEnd || isPostStressedEnding || (isPostStressed && afterSepOrVowel)) {
                                ipa.append('ʌ');
                            } else {
                                ipa.append(afterHardOnly ? 'y' : 'ɪ');
                            }
                            break;
                        case 'е':
                            // Конечное заударное 'е' после всегда твёрдых шипящих/ц («солнце», «тоже», «выше»)
                            // переходит в 'ʌ', тогда как в середине слова («жена», «цена») сохраняется 'y'.
                            if (afterHardOnly) {
                                ipa.append(isWordEnd ? 'ʌ' : 'y');
                            } else {
                                ipa.append('ɪ');
                            }
                            break;
                        case 'и':
                            // Безударная «и» в датасете Piper кодируется токеном 'i' (5628 раз),
                            // что сохраняет чёткость слов («хозяину», «гнилая», «в моли»).
                            ipa.append(afterHardOnly ? 'y' : 'i');
                            break;
                        case 'ё':
                            ipa.append('ɵ');
                            break;
                        case 'э':
                            ipa.append('ɛ');
                            break;
                        case 'у':
                            ipa.append('u');
                            break;
                        case 'ю':
                            ipa.append(afterSepOrVowel ? "u" : "u\"");
                            break;
                        case 'ы':
                            ipa.append('y');
                            break;
                        default:
                            break;
                    }
                }
                continue;
            }

            if (i > 0 && eff[i] == eff[i - 1] && chars[i - 1] != 'ь' && chars[i - 1] != 'ъ') {
                continue;
            }
            char nxt = (i + 1 < n) ? chars[i + 1] : '\0';
            if (PAIRED_CONSONANTS.indexOf(ch) >= 0) {
                boolean isSoft = (SOFTENING_VOWELS.indexOf(nxt) >= 0) || nxt == 'ь';
                if (legacyPiperHacks && ch == 'р' && !isSoft && i == 0 && i < n - 1) {
                    // Удвоение 'rr' только в начале слова («рвань», «рыба», «рука») устраняет картавость
                    // у базовых моделей Piper (dmitri/denis), а для собственных моделей отключается.
                    ipa.append("rr");
                } else {
                    ipa.append(isSoft ? CONS_SOFT_IPA.get(ch) : CONS_HARD_IPA.get(ch));
                }
            } else if (CONS_HARD_IPA.containsKey(ch)) {
                ipa.append(CONS_HARD_IPA.get(ch));
            }
        }
        return ipa.toString();
    }

    private static final Pattern INTRA_WORD_HYPHEN = Pattern.compile("(?<=[А-Яа-яЁё+])-(?=[А-Яа-яЁё+])");

    /** Преобразует акцентуированный русский текст в IPA-строку для Piper VITS (с костылями dmitri/denis по умолчанию). */
    public static String russianTextToIpa(String text) {
        return russianTextToIpa(text, true);
    }

    /**
     * Преобразует акцентуированный русский текст в IPA-строку для Piper VITS.
     * При legacyPiperHacks=true добавляет синтетические паузы в длинных фразах (>= 6 слов)
     * и удваивает начальный твёрдый 'р'; для собственных моделей следует передавать false.
     */
    public static String russianTextToIpa(String text, boolean legacyPiperHacks) {
        if (text == null || text.isEmpty()) return "";
        // Внутрисловный дефис («Да-да», «Гришка-Фонарь», «что-то») заменяем пробелом:
        // токен '-' не обучен в моделях Piper и искажает звучание соседних слов.
        String normalized = INTRA_WORD_HYPHEN.matcher(text).replaceAll(" ");
        List<String> rawTokens = new ArrayList<>();
        Matcher m = TOKEN_PATTERN.matcher(normalized);
        while (m.find()) {
            rawTokens.add(m.group(0));
        }

        List<Integer> wordPositions = new ArrayList<>();
        for (int i = 0; i < rawTokens.size(); i++) {
            if (hasCyrillic(rawTokens.get(i))) {
                wordPositions.add(i);
            }
        }

        // Расставляем лёгкие синтагматические микропаузы (',') в длинных безнаковых фразах (>= 6 слов) только в legacy-режиме.
        Set<Integer> commaAfterRawIdx = new HashSet<>();
        if (legacyPiperHacks && wordPositions.size() >= 6) {
            int sinceComma = 0;
            int totalW = wordPositions.size();
            for (int wi = 0; wi < totalW; wi++) {
                int rIdx = wordPositions.get(wi);
                String wLow = stripStressLower(rawTokens.get(rIdx));
                int rem = totalW - wi;
                boolean hasPunctBefore = false;
                if (wi > 0) {
                    int prevR = wordPositions.get(wi - 1);
                    for (int mid = prevR + 1; mid < rIdx; mid++) {
                        if (hasClausePunct(rawTokens.get(mid))) {
                            hasPunctBefore = true;
                            break;
                        }
                    }
                }
                if (hasPunctBefore) {
                    sinceComma = 0;
                }
                if (wi > 0 && !hasPunctBefore && rem >= 2) {
                    int prevR = wordPositions.get(wi - 1);
                    String prevLow = stripStressLower(rawTokens.get(prevR));
                    if (!looksLikeModifier(prevLow)) {
                        if (sinceComma >= 3 && SYNTAGM_STARTERS.contains(wLow)) {
                            commaAfterRawIdx.add(prevR);
                            sinceComma = 0;
                        } else if (sinceComma >= 4 && !ENCLITIC_PARTICLES.contains(wLow)) {
                            commaAfterRawIdx.add(prevR);
                            sinceComma = 0;
                        }
                    }
                }
                sinceComma++;
            }
        }

        Map<Integer, Character> nextWordFirst = new HashMap<>();
        int lastWordIdx = wordPositions.isEmpty() ? -1 : wordPositions.get(wordPositions.size() - 1);
        for (int wi = 0; wi < wordPositions.size() - 1; wi++) {
            int curR = wordPositions.get(wi);
            int nxtR = wordPositions.get(wi + 1);
            boolean sepPunct = false;
            for (int mid = curR + 1; mid < nxtR; mid++) {
                if (hasClausePunct(rawTokens.get(mid))) {
                    sepPunct = true;
                    break;
                }
            }
            if (!sepPunct) {
                String nxtLow = stripStressLower(rawTokens.get(nxtR));
                if (!nxtLow.isEmpty()) {
                    nextWordFirst.put(curR, nxtLow.charAt(0));
                }
            }
        }

        StringBuilder out = new StringBuilder(text.length() * 2);
        for (int idx = 0; idx < rawTokens.size(); idx++) {
            String tok = rawTokens.get(idx);
            if (tok.trim().isEmpty()) {
                if (out.length() > 0 && out.charAt(out.length() - 1) != ' ') {
                    out.append(' ');
                }
                continue;
            }
            if (hasCyrillic(tok)) {
                String wLow = stripStressLower(tok);
                boolean hasNextInClause = nextWordFirst.containsKey(idx) && !commaAfterRawIdx.contains(idx);
                boolean sameAsNext = false;
                if (hasNextInClause) {
                    for (int r : wordPositions) {
                        if (r > idx) {
                            if (stripStressLower(rawTokens.get(r)).equals(wLow)) {
                                sameAsNext = true;
                            }
                            break;
                        }
                    }
                }
                boolean isClitic = UNSTRESSED_CLITICS.contains(wLow)
                        && !sameAsNext
                        && idx != lastWordIdx
                        && (hasNextInClause || ENCLITIC_PARTICLES.contains(wLow));
                char nextFirst = nextWordFirst.containsKey(idx) ? nextWordFirst.get(idx) : '\0';
                out.append(wordToIpa(tok, isClitic, nextFirst, legacyPiperHacks));
                if (commaAfterRawIdx.contains(idx) || (sameAsNext && "да".equals(wLow))) {
                    out.append(',');
                }
            } else if (tok.charAt(0) < 128 && Character.isLetter(tok.charAt(0))) {
                out.append(tok.toLowerCase(Locale.ROOT));
            } else {
                // Ведущую пунктуацию (например, диалоговое тире «— Ослеп!») до первого слова отбрасываем.
                if (out.length() == 0) {
                    continue;
                }
                String cleanedP = tok.replace("…", ".").replace("—", ",").replace("–", ",").replace("-", "");
                if (cleanedP.isEmpty()) {
                    continue;
                }
                // Не дублируем запятую от диалогового тире сразу после «.», «!», «?» («? — гаркнул»).
                if (",".equals(cleanedP)) {
                    int endIdx = out.length() - 1;
                    while (endIdx >= 0 && out.charAt(endIdx) == ' ') endIdx--;
                    if (endIdx >= 0 && ".!?,;:".indexOf(out.charAt(endIdx)) >= 0) {
                        continue;
                    }
                }
                out.append(cleanedP);
            }
        }
        return out.toString().trim();
    }

    private static final String IPA_VOWEL_CHARS = "aɑeɛiɪoɵuʌy";
    private static final String IPA_PUNCT_END = ",.!?;:";

    private static int countIpaPhonemes(String tok) {
        int count = 0;
        for (int i = 0; i < tok.length(); i++) {
            char ch = tok.charAt(i);
            if (Character.isLetter(ch) && ch != 'ʲ') {
                count++;
            }
        }
        return count;
    }

    private static boolean hasIpaVowel(String tok) {
        for (int i = 0; i < tok.length(); i++) {
            if (IPA_VOWEL_CHARS.indexOf(tok.charAt(i)) >= 0) {
                return true;
            }
        }
        return false;
    }

    /**
     * Кодирует акцентуированный русский текст в массив phoneme_ids по таблице модели Piper
     * (с адаптивными микропаузами и legacy-правилами dmitri/denis по умолчанию).
     */
    public static long[] textToPiperIds(String accentedRuText, Map<String, long[]> phonemeIdMap) {
        return textToPiperIds(accentedRuText, phonemeIdMap, true);
    }

    /**
     * Кодирует акцентуированный русский текст в массив phoneme_ids по таблице модели Piper.
     * При legacyPiperHacks=true применяет костыли для dmitri/denis (усиленные PAD на пробелах, rr, авто-запятые);
     * для собственных обученных моделей (legacyPiperHacks=false) использует канонический 1 PAD.
     */
    public static long[] textToPiperIds(String accentedRuText, Map<String, long[]> phonemeIdMap, boolean legacyPiperHacks) {
        String ipa = russianTextToIpa(accentedRuText, legacyPiperHacks);
        if (ipa.isEmpty() || phonemeIdMap == null) return new long[0];

        long[] bos = phonemeIdMap.containsKey("^") ? phonemeIdMap.get("^") : new long[]{1L};
        long[] eos = phonemeIdMap.containsKey("$") ? phonemeIdMap.get("$") : new long[]{2L};
        long[] pad = phonemeIdMap.containsKey("_") ? phonemeIdMap.get("_") : new long[]{0L};
        long[] space = phonemeIdMap.get(" ");

        List<Long> ids = new ArrayList<>(ipa.length() * 2 + 12);
        for (long v : bos) ids.add(v);
        for (long v : pad) ids.add(v);

        // Ведущий пробел после BOS переводит первый согласный сегмента в естественный межсловный
        // контекст Piper, предотвращая затухание начальных глухих («с», «ф», «щ», «х») у Дениса.
        String stripped = ipa.trim();
        if (!stripped.isEmpty() && space != null) {
            for (long v : space) ids.add(v);
            for (long v : pad) ids.add(v);
        }

        String[] tokens = stripped.isEmpty() ? new String[0] : stripped.split(" ", -1);
        for (int ti = 0; ti < tokens.length; ti++) {
            String tok = tokens[ti];
            for (int i = 0; i < tok.length(); i++) {
                String key = String.valueOf(tok.charAt(i));
                long[] mapped = phonemeIdMap.get(key);
                if (mapped == null) continue;
                for (long v : mapped) ids.add(v);
                for (long v : pad) ids.add(v);
            }

            if (ti < tokens.length - 1 && space != null) {
                String nxt = tokens[ti + 1];
                for (long v : space) ids.add(v);

                int l1 = countIpaPhonemes(tok);
                boolean v1 = hasIpaVowel(tok);
                int l2 = countIpaPhonemes(nxt);
                boolean v2 = hasIpaVowel(nxt);
                boolean endsWithPunct = !tok.isEmpty() && IPA_PUNCT_END.indexOf(tok.charAt(tok.length() - 1)) >= 0;

                int padRepeats;
                if (!legacyPiperHacks) {
                    // Для собственных обученных моделей сохраняем канонический одиночный PAD после пробела.
                    padRepeats = 1;
                } else if (endsWithPunct || (l1 <= 1 && !v1)) {
                    // После пунктуации и однофонемных бесслоговых предлогов («в», «с», «к») — 1 PAD.
                    padRepeats = 1;
                } else if ((l1 <= 4 && l2 <= 4) || (l1 <= 2 && v1) || (l2 <= 2 && v2)) {
                    // Стык коротких слов: 3 PAD дают отчётливую микропаузу без искажения интонации.
                    padRepeats = 3;
                } else {
                    // Обычный межсловный пробел: 2 PAD для лёгкого разделения слов.
                    padRepeats = 2;
                }
                for (int r = 0; r < padRepeats; r++) {
                    for (long v : pad) ids.add(v);
                }
            }
        }
        for (long v : eos) ids.add(v);

        long[] res = new long[ids.size()];
        for (int i = 0; i < ids.size(); i++) {
            res[i] = ids.get(i);
        }
        return res;
    }
}
