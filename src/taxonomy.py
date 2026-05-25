from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple
import json
import math
import re

ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
NON_WORD_EN_RE = re.compile(r"[^a-z0-9\s']+")
SPACE_RE = re.compile(r"\s+")


def normalize_english(text: object) -> str:
    text = str(text or "").lower().strip()
    text = NON_WORD_EN_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def normalize_arabic(text: object) -> str:
    text = str(text or "")
    text = ARABIC_DIACRITICS_RE.sub("", text)
    # Normalize common Quranic/Arabic orthographic variants for matching only.
    replacements = {
        "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
        "ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه",
        "ـ": "",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return SPACE_RE.sub(" ", text).strip()


@dataclass(frozen=True)
class ThemeSpec:
    name: str
    icon: str
    description: str
    study_use: str
    caution: str
    keywords_en: Tuple[str, ...]
    keywords_ar: Tuple[str, ...]
    surah_boost: Tuple[int, ...] = ()
    color: str = "#0E5B43"


THEME_SPECS: Dict[str, ThemeSpec] = {
    "Tawhid & Faith": ThemeSpec(
        name="Tawhid & Faith",
        icon="🕋",
        color="#0E5B43",
        description="Allah's oneness, belief, iman, divine attributes, trust in Allah, and foundations of worship.",
        study_use="Use for verses centered on belief, Allah's names/attributes, iman, shirk, and certainty.",
        caution="Do not reduce creed to a keyword match; the tag is only an aid for navigation and review.",
        keywords_en=("allah", "lord", "god", "deity", "believe", "believers", "faith", "unseen", "one", "only", "worship", "trust", "rely", "names", "ever living", "sustainer"),
        keywords_ar=("الله", "رب", "اله", "ايمان", "امنوا", "يؤمن", "واحد", "احد", "توكل", "يعبد", "اعبد", "الحي", "القيوم", "سبح"),
        surah_boost=(1, 6, 13, 39, 53, 57, 59, 64, 109, 112),
    ),
    "Revelation & Guidance": ThemeSpec(
        name="Revelation & Guidance",
        icon="🧭",
        color="#1D6F5A",
        description="Quran, revelation, guidance, straight path, wisdom, reminders, signs, and clarity.",
        study_use="Use for verses about the Book, guidance, reminders, truth, wisdom, and the straight path.",
        caution="Guidance themes often overlap with faith, law, and stories; inspect the ayah context before presentation.",
        keywords_en=("quran", "book", "scripture", "revelation", "revealed", "sent down", "guidance", "guide", "straight path", "path", "truth", "clear", "signs", "reminder", "wisdom", "recite"),
        keywords_ar=("قران", "كتاب", "انزل", "نزل", "وحي", "هدى", "يهدي", "صراط", "حق", "بين", "ايات", "ذكر", "حكمه", "اتل"),
        surah_boost=(2, 3, 14, 17, 18, 25, 31, 41, 42, 46, 54, 96),
    ),
    "Worship & Devotion": ThemeSpec(
        name="Worship & Devotion",
        icon="🤲",
        color="#287A62",
        description="Salah, prayer, fasting, remembrance, gratitude, du'a, charity as worship, and devotional obedience.",
        study_use="Use for verses that command or describe direct acts of worship and remembrance.",
        caution="Legal rulings around worship require fiqh/tafsir review; the app only surfaces candidate verses.",
        keywords_en=("pray", "prayer", "salah", "fast", "fasting", "remember", "remembrance", "prostrate", "bow", "supplicate", "call upon", "gratitude", "thankful", "praise", "pilgrimage", "hajj", "zakah", "charity"),
        keywords_ar=("صل", "صلاه", "اقيموا", "سجد", "ركع", "صوم", "صيام", "اذكر", "ذكر", "ادع", "دعاء", "حمد", "شكر", "حج", "زكاه", "انفق"),
        surah_boost=(1, 2, 22, 73, 87, 108),
    ),
    "Mercy, Forgiveness & Hope": ThemeSpec(
        name="Mercy, Forgiveness & Hope",
        icon="🌿",
        color="#3B8F72",
        description="Allah's mercy, forgiveness, repentance, relief, ease, hope, blessings, and compassion.",
        study_use="Use for verses emphasizing rahmah, maghfirah, tawbah, ease after hardship, and divine generosity.",
        caution="Balance hope verses with their immediate context and conditions mentioned in the ayah.",
        keywords_en=("mercy", "merciful", "gracious", "forgive", "forgiveness", "oft forgiving", "repent", "repentance", "pardon", "compassion", "ease", "relief", "blessing", "bounty", "hope", "kind", "kindness"),
        keywords_ar=("رحمن", "رحيم", "رحمه", "غفور", "غفر", "توبه", "تاب", "عفو", "فضل", "يسر", "نعمه", "بركه", "رؤوف", "احسان"),
        surah_boost=(1, 12, 18, 39, 55, 93, 94, 108),
    ),
    "Prophets & Nations": ThemeSpec(
        name="Prophets & Nations",
        icon="📜",
        color="#4B8062",
        description="Stories of prophets, previous nations, messengers, trials, deliverance, and lessons from history.",
        study_use="Use for narrative passages involving prophets, communities, messengers, and historical warnings.",
        caution="Narrative lessons should not be detached from reliable tafsir and the surrounding passage.",
        keywords_en=("prophet", "messenger", "noah", "abraham", "ibrahim", "moses", "musa", "jesus", "isa", "mary", "mariam", "joseph", "yusuf", "lot", "luth", "hud", "saleh", "shuaib", "david", "dawud", "solomon", "sulayman", "pharaoh", "people of", "nation", "sent to"),
        keywords_ar=("نبي", "رسول", "نوح", "ابراهيم", "موسي", "عيسى", "مريم", "يوسف", "لوط", "هود", "صالح", "شعيب", "داود", "سليمان", "فرعون", "قوم", "امه", "ارسلنا"),
        surah_boost=(7, 10, 11, 12, 15, 19, 20, 21, 26, 27, 28, 37, 38, 71),
    ),
    "Hereafter & Accountability": ThemeSpec(
        name="Hereafter & Accountability",
        icon="⚖️",
        color="#755B2E",
        description="Resurrection, judgement, paradise, hellfire, reward, punishment, death, and accountability.",
        study_use="Use for verses focused on akhirah, judgement, recompense, jannah, jahannam, and human accountability.",
        caution="Descriptions of the unseen must be presented exactly as transmitted, without imaginative additions.",
        keywords_en=("day of judgment", "day of judgement", "resurrection", "raised", "account", "reckoning", "paradise", "garden", "gardens", "hell", "fire", "blazing", "punishment", "reward", "death", "soul", "hour", "akhirah", "hereafter", "grave", "scale", "deeds"),
        keywords_ar=("يوم الدين", "قيامه", "بعث", "حساب", "جنات", "جنه", "نار", "جهنم", "عذاب", "اجر", "ثواب", "موت", "نفس", "الساعه", "اخره", "ميزان", "اعمال"),
        surah_boost=(32, 36, 40, 44, 45, 50, 52, 56, 69, 75, 78, 81, 82, 83, 84, 88, 99, 101, 102),
    ),
    "Justice, Character & Ethics": ThemeSpec(
        name="Justice, Character & Ethics",
        icon="⚖",
        color="#8A6A35",
        description="Justice, honesty, patience, humility, contracts, oppression, fairness, social conduct, and moral character.",
        study_use="Use for verses dealing with rights, wrongdoing, fairness, manners, truthfulness, and personal ethics.",
        caution="Ethical tags can be broad; present the exact ayah and avoid over-generalized moral claims.",
        keywords_en=("justice", "just", "oppress", "oppression", "wrong", "wrongdoers", "fair", "measure", "weight", "truthful", "honest", "lie", "backbite", "mock", "arrogant", "humble", "patient", "patience", "good conduct", "evil", "righteousness", "command what is right"),
        keywords_ar=("عدل", "قسط", "ظلم", "ظالم", "حق", "ميزان", "كيل", "صدق", "كذب", "غيبه", "سخريه", "كبر", "صبر", "احسان", "بر", "منكر", "معروف", "فساد"),
        surah_boost=(4, 5, 16, 24, 49, 83, 103, 107),
    ),
    "Law, Family & Community": ThemeSpec(
        name="Law, Family & Community",
        icon="🏛️",
        color="#8B7043",
        description="Family law, inheritance, marriage, divorce, contracts, community obligations, and social order.",
        study_use="Use for verses with legal/community instruction, especially Madani passages.",
        caution="This category needs the strongest scholarly review; never present extracted tags as fiqh rulings.",
        keywords_en=("marry", "marriage", "wives", "husband", "divorce", "inheritance", "heirs", "orphan", "parents", "mother", "father", "children", "contract", "debt", "witness", "lawful", "forbidden", "permitted", "prescribed", "community", "believers when", "o you who believe"),
        keywords_ar=("نكاح", "زوج", "ازواج", "طلاق", "ميراث", "ورث", "يتيم", "والدين", "ام", "اب", "اولاد", "دين", "شهد", "حلال", "حرام", "كتب", "فرض", "يا ايها الذين امنوا"),
        surah_boost=(2, 4, 5, 24, 33, 58, 60, 65),
    ),
    "Patience, Trials & Resilience": ThemeSpec(
        name="Patience, Trials & Resilience",
        icon="⛰️",
        color="#5E7D73",
        description="Sabr, hardship, tests, perseverance, fear, grief, reliance, and relief.",
        study_use="Use for verses about trials, endurance, consolation, steadfastness, and reliance upon Allah.",
        caution="Pastoral use requires care; avoid using search results to dismiss someone's hardship.",
        keywords_en=("patient", "patience", "steadfast", "trial", "test", "hardship", "ease", "fear", "grief", "sorrow", "persevere", "endure", "calamity", "affliction", "help of allah", "trust in allah", "despair"),
        keywords_ar=("صبر", "اصبر", "ابتلا", "بلاء", "فتنه", "عسر", "يسر", "خوف", "حزن", "مصيبه", "ضر", "توكل", "قنط"),
        surah_boost=(2, 3, 12, 18, 29, 94, 103),
    ),
    "Creation, Signs & Reflection": ThemeSpec(
        name="Creation, Signs & Reflection",
        icon="🌙",
        color="#3F6B78",
        description="Signs in creation, heavens and earth, nature, human creation, reflection, and intellect.",
        study_use="Use for verses inviting reflection on the universe, life, creation, and divine signs.",
        caution="Do not force modern scientific claims into ayahs; keep reflection within responsible limits.",
        keywords_en=("heavens", "earth", "sun", "moon", "stars", "night", "day", "rain", "wind", "mountains", "sea", "rivers", "created", "creation", "sign", "signs", "reflect", "consider", "understand", "reason", "cattle", "plants", "fruit"),
        keywords_ar=("سموات", "سماء", "ارض", "شمس", "قمر", "نجوم", "ليل", "نهار", "مطر", "ريح", "جبال", "بحر", "انهار", "خلق", "ايات", "تفكر", "يعقل", "انعام", "نبات", "ثمر"),
        surah_boost=(6, 13, 16, 30, 34, 35, 51, 55, 67, 78, 86, 88),
    ),
    "Warning, Sin & Repentance": ThemeSpec(
        name="Warning, Sin & Repentance",
        icon="🛡️",
        color="#7B5140",
        description="Warnings against disbelief, hypocrisy, arrogance, sin, corruption, and the call to return to Allah.",
        study_use="Use for ayahs where warning, consequences, wrongdoing, and repentance are prominent.",
        caution="Warnings must be conveyed with adab, accuracy, and context, not as personal accusations.",
        keywords_en=("disbelieve", "disbelievers", "hypocrite", "hypocrites", "sin", "evil", "corruption", "arrogance", "deny", "reject", "warning", "warn", "punishment", "repent", "return", "transgress", "deviate", "shirk", "idol"),
        keywords_ar=("كفر", "كافر", "منافق", "نفاق", "ذنب", "سيئ", "فساد", "كبر", "كذبوا", "انذر", "عذاب", "تاب", "ارجع", "طغى", "اشرك", "صنم"),
        surah_boost=(2, 4, 9, 63, 66, 74, 104, 111),
    ),
    "Charity & Social Responsibility": ThemeSpec(
        name="Charity & Social Responsibility",
        icon="🤝",
        color="#43765F",
        description="Zakah, sadaqah, feeding, care for poor/orphans/travelers, generosity, and public welfare.",
        study_use="Use for verses about giving, spending in Allah's way, care for vulnerable people, and social responsibility.",
        caution="Practical obligations depend on juristic details; this tag is for discovery and study only.",
        keywords_en=("charity", "zakah", "spend", "spending", "give", "giving", "poor", "needy", "orphan", "orphans", "traveler", "wayfarer", "feed", "wealth", "loan", "generous", "miser", "alms"),
        keywords_ar=("زكاه", "صدقه", "انفق", "ينفق", "اعطى", "فقير", "مسكين", "يتيم", "ابن السبيل", "اطعام", "مال", "قرض", "بخل"),
        surah_boost=(2, 4, 9, 59, 76, 90, 92, 107),
    ),
    "Supplication & Personal Spirituality": ThemeSpec(
        name="Supplication & Personal Spirituality",
        icon="🕯️",
        color="#6E7355",
        description="Du'a, seeking help, repentance in the heart, gratitude, fear and hope, and intimate devotion.",
        study_use="Use for verses that sound like supplication, spiritual reflection, or direct personal turning to Allah.",
        caution="Do not fabricate supplications; display the verse exactly and preserve translation boundaries.",
        keywords_en=("our lord", "my lord", "lord forgive", "forgive us", "guide us", "grant us", "protect us", "we ask", "call upon", "supplicate", "fear", "hope", "hearts", "remembrance", "near"),
        keywords_ar=("ربنا", "ربي", "اغفر", "اهدنا", "اتنا", "نجنا", "اعوذ", "ادعوني", "دعاء", "خوف", "رجاء", "قلوب", "قريب"),
        surah_boost=(1, 2, 3, 7, 14, 23, 25, 26, 40, 59, 113, 114),
    ),
    "Knowledge & Learning": ThemeSpec(
        name="Knowledge & Learning",
        icon="📚",
        color="#386A83",
        description="Knowledge, reading, teaching, wisdom, reflection, understanding, and learning from revelation.",
        study_use="Use for verses about knowledge, scholars, reading, teaching, reflection, and understanding.",
        caution="Educational use should distinguish Quranic text, translation, tafsir, and human notes.",
        keywords_en=("knowledge", "know", "knows", "learn", "teach", "taught", "read", "recite", "wisdom", "understand", "reason", "reflect", "remember", "signs for those", "people of knowledge"),
        keywords_ar=("علم", "يعلم", "تعلم", "اقرا", "اتل", "حكمه", "يعقل", "تفكر", "تذكر", "اولي العلم", "ايات لقوم"),
        surah_boost=(2, 18, 20, 31, 39, 58, 96),
    ),
    "Community Defense & Struggle": ThemeSpec(
        name="Community Defense & Struggle",
        icon="🛡",
        color="#6B5E4A",
        description="Community trials, defense, struggle, treaty, persecution, migration, and conflict-context passages.",
        study_use="Use to separate conflict-context verses so they receive extra care, context, and scholarly review.",
        caution="This theme is highly context-sensitive and must never be used to generate rulings, incitement, or decontextualized claims.",
        keywords_en=("fight", "fighting", "battle", "enemy", "enemies", "defend", "defense", "persecution", "expelled", "migration", "migrate", "treaty", "peace", "war", "captives", "strive", "struggle", "hypocrites"),
        keywords_ar=("قاتل", "قتال", "عدو", "اعداء", "دفع", "اخرجوا", "هاجر", "هجره", "عهد", "صلح", "حرب", "اسرى", "جاهد", "منافق"),
        surah_boost=(2, 3, 4, 8, 9, 22, 47, 48, 60, 61),
    ),
    "General Guidance & Reflection": ThemeSpec(
        name="General Guidance & Reflection",
        icon="✨",
        color="#71746C",
        description="Fallback for verses where no narrow theme is confident enough. It invites human review rather than pretending certainty.",
        study_use="Use when the pipeline is unsure or the ayah has broad guidance that should be reviewed manually.",
        caution="Low-confidence results should be displayed as 'review needed', not as a finished theme decision.",
        keywords_en=(),
        keywords_ar=(),
        surah_boost=(),
    ),
}

THEME_ORDER = tuple(THEME_SPECS.keys())
DEFAULT_THEME = "General Guidance & Reflection"


def _keyword_score(text: str, keywords: Iterable[str], phrase_weight: float = 2.2, word_weight: float = 1.0) -> Tuple[float, List[str]]:
    score = 0.0
    hits: List[str] = []
    padded = f" {text} "
    for raw_kw in keywords:
        kw = str(raw_kw).strip().lower()
        if not kw:
            continue
        # phrase search for multi-token terms; boundary-ish search for one token.
        if " " in kw or "'" in kw:
            if kw in text:
                score += phrase_weight
                hits.append(raw_kw)
        else:
            if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", padded):
                score += word_weight
                hits.append(raw_kw)
    return score, hits


def score_ayah(english_text: object, arabic_text: object = "", surah_no: int | str | None = None) -> Dict[str, Dict[str, object]]:
    en = normalize_english(english_text)
    ar = normalize_arabic(arabic_text)
    try:
        surah_int = int(surah_no) if surah_no is not None else None
    except Exception:
        surah_int = None

    payload: Dict[str, Dict[str, object]] = {}
    for name, spec in THEME_SPECS.items():
        if name == DEFAULT_THEME:
            continue
        en_score, en_hits = _keyword_score(en, spec.keywords_en)
        ar_score, ar_hits = _keyword_score(ar, spec.keywords_ar, phrase_weight=2.4, word_weight=1.25)
        boost = 0.35 if surah_int in spec.surah_boost else 0.0
        # Short ayahs need a bit of protection from overconfident one-word matches.
        text_len = max(1, len(en.split()))
        short_penalty = 0.86 if text_len <= 5 else 1.0
        raw = (en_score + ar_score + boost) * short_penalty
        payload[name] = {
            "score": round(float(raw), 4),
            "english_hits": en_hits[:8],
            "arabic_hits": ar_hits[:8],
            "surah_boost": boost,
        }
    return payload


def tag_ayah(english_text: object, arabic_text: object = "", surah_no: int | str | None = None, top_k: int = 4) -> Dict[str, object]:
    scores = score_ayah(english_text, arabic_text, surah_no)
    ranked = sorted(scores.items(), key=lambda kv: kv[1]["score"], reverse=True)
    positive = [(name, data) for name, data in ranked if float(data["score"]) > 0]

    if not positive:
        return {
            "primary_theme": DEFAULT_THEME,
            "confidence": 0.0,
            "needs_review": True,
            "tags": [DEFAULT_THEME],
            "scores": {DEFAULT_THEME: {"score": 0.0, "english_hits": [], "arabic_hits": [], "surah_boost": 0.0}},
        }

    total = sum(float(data["score"]) for _, data in positive)
    top_name, top_data = positive[0]
    top_score = float(top_data["score"])
    confidence = top_score / total if total > 0 else 0.0

    # Rule-based confidence is intentionally conservative.
    if top_score < 1.5:
        confidence *= 0.45
    elif top_score < 2.5:
        confidence *= 0.70
    confidence = max(0.0, min(0.92, confidence))

    tags = [name for name, data in positive[:top_k] if float(data["score"]) >= max(0.75, top_score * 0.35)]
    if top_name not in tags:
        tags.insert(0, top_name)
    needs_review = confidence < 0.42 or top_score < 1.0
    return {
        "primary_theme": top_name,
        "confidence": round(float(confidence), 4),
        "needs_review": bool(needs_review),
        "tags": tags,
        "scores": {name: data for name, data in positive[:top_k]},
    }


def tags_to_string(tags: Iterable[str]) -> str:
    return " | ".join(tags)


def scores_to_json(scores: Dict[str, Dict[str, object]]) -> str:
    return json.dumps(scores, ensure_ascii=False)


def explain_theme_result(result: Dict[str, object]) -> str:
    primary = str(result.get("primary_theme", DEFAULT_THEME))
    confidence = float(result.get("confidence", 0.0))
    review = bool(result.get("needs_review", True))
    if review:
        return f"{primary} · low-confidence assistive tag · review recommended"
    return f"{primary} · assistive confidence {confidence:.0%}"
