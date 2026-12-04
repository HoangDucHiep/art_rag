"""Query understanding: phát hiện ngôn ngữ, phân loại QType, tạo clip_text.

SYSTEM_DESIGN 5.2. File này gồm:
1. ``detect_language`` - nhận biết tiếng Việt / tiếng Anh.
2. ``QType`` + ``classify_qtype`` - phân loại câu hỏi theo rule khóa (VI+EN).
3. ``strip_question_words`` - bỏ cụm nhoi vấn trên bản dịch tiếng Anh.
4. ``extract_quoted_title`` / ``extract_italic_title`` / ``extract_title_hint`` -
   trích tiêu đề trong ngoặc kép hoặc viết in nghiêng.
5. ``build_translator`` - dựng bộ dịch theo khóa config ``query.translator``.
6. ``build_query_plan`` - ghép tất cả thành ``QueryPlan`` cho pipeline.

Các hàm phân loại/ strip / trích tiêu đều là **hàm thuần** (không cần GPU,
không cần model) -> test được ngay. Chỉ ``build_query_plan`` cần giả dịch
(không cần model thật).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

from artrag.config import REPO_ROOT, Config
from artrag.errors import ConfigError
from artrag.models.templates import DEFAULT_CLIP_TEMPLATE, render_clip_text
from artrag.utils.text import normalize_text

QTYPE_RULES_PATH = REPO_ROOT / "configs" / "qtype_rules.yaml"

#: Ngôn ngữ nhận biết được.
LANG_VI = "vi"
LANG_EN = "en"

#: Độ tương đối để so sánh nội dung câu hỏi với tiêu đề trong KB.
DEFAULT_TITLE_THRESHOLD = 90.0

#: Giá trị mặc định của mức tăng điều chỉnh khi trích được tiêu đề.
DEFAULT_TITLE_BOOST = 0.15


# ---------------------------------------------------------------------------
# QType
# ---------------------------------------------------------------------------


class QType:
    """Các loại câu hỏi (SYSTEM_DESIGN 1.2).

    Dùng class có hằng số thay vì ``enum.Enum`` để ``QType.ARTIST`` mà vẫn
    là chuỗi để ghi ra JSON/trace và so sánh dễ dàng.
    """

    ARTIST = "ARTIST"
    DATE = "DATE"
    LOCATION = "LOCATION"
    PROVENANCE = "PROVENANCE"
    MEDIUM = "MEDIUM"
    CULTURE = "CULTURE"
    ARTIST_BIO = "ARTIST_BIO"
    VISUAL = "VISUAL"
    CONTENT = "CONTENT"
    RELATED = "RELATED"
    IDENTIFY = "IDENTIFY"
    GENERAL = "GENERAL"

    ALL: tuple[str, ...] = (
        ARTIST,
        DATE,
        LOCATION,
        PROVENANCE,
        MEDIUM,
        CULTURE,
        ARTIST_BIO,
        VISUAL,
        CONTENT,
        RELATED,
        IDENTIFY,
        GENERAL,
    )


#: Các QType cần một tác phẩm duy nhất (dùng cho luật R2 AMBIGUOUS, 5.5).
SINGLE_ARTWORK_QTYPES: frozenset[str] = frozenset(
    {
        QType.ARTIST,
        QType.DATE,
        QType.MEDIUM,
        QType.LOCATION,
        QType.PROVENANCE,
    }
)


# ---------------------------------------------------------------------------
# Phát hiện ngôn ngữ
# ---------------------------------------------------------------------------


def detect_language(text: str) -> str:
    """Nhận biết câu hỏi là tiếng Việt hay tiếng Anh.

    - Có ký tự có dấu tiếng Việt -> ``"vi"``.
    - Không dấu -> so với danh sách từ tiếng Việt thường gặp.
    - Không khớp -> ``"en"``.
    """
    from artrag.pipeline.translate import looks_vietnamese  # noqa: PLC0415

    if not (text or "").strip():
        return LANG_EN
    return LANG_VI if looks_vietnamese(text) else LANG_EN


# ---------------------------------------------------------------------------
# Nap rule QType
# ---------------------------------------------------------------------------


class QTypeRules:
    """Rule phân loại QType nạp từ ``configs/qtype_rules.yaml``.

    Rule được viết bằng tiếng Việt KHÔNG dấu để khớp cả câu hỏi có dấu
    (vì so khớp chạy trên văn bản đã bỏ dấu).
    """

    __slots__ = ("order", "keywords", "strip_patterns")

    def __init__(
        self,
        order: Iterable[str],
        keywords: dict[str, dict[str, list[str]]],
        strip_patterns: list[str],
    ) -> None:
        self.order = tuple(order)
        self.keywords = keywords
        self.strip_patterns = tuple(strip_patterns)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "QTypeRules":
        """Nạp rule từ YAML; ném ``ConfigError`` nếu file hỏng hoặc sai cú pháp."""
        import yaml  # noqa: PLC0415

        target = Path(path) if path is not None else QTYPE_RULES_PATH
        if not target.exists():
            raise ConfigError(
                f"Khong tim thay file rule QType: {target}",
                hint="khoi phuc configs/qtype_rules.yaml tu git",
            )
        with target.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ConfigError(f"File rule QType phai la mapping: {target}")

        order = [str(item) for item in (data.get("qtype_order") or [])]
        raw_rules = data.get("qtype_rules") or {}
        keywords: dict[str, dict[str, list[str]]] = {}
        for qtype, spec in raw_rules.items():
            if not isinstance(spec, dict):
                continue
            entry = {
                lang: [str(k).strip() for k in (spec.get(lang) or []) if str(k).strip()]
                for lang in ("vi", "en")
            }
            keywords[str(qtype)] = entry

        strip_patterns = [
            str(item).strip()
            for item in (data.get("strip_patterns") or [])
            if str(item).strip()
        ]
        # QType không có trong danh sách ưu tiên vẫn được dùng.
        for qtype in keywords:
            if qtype not in order:
                order.append(qtype)
        return cls(order=order, keywords=keywords, strip_patterns=strip_patterns)


def _word_pattern(phrase: str) -> re.Pattern[str]:
    """Biến một cụm từ khóa thành regex khớp theo ranh giới từ.

    Khóa được viết không dấu nên khớp cả văn bản có dấu.
    """
    words = [re.escape(w) for w in phrase.split() if w]
    if not words:
        return re.compile(r"(?!x)x")
    return re.compile(r"(?<!\w)" + r"\s+".join(words) + r"(?!\w)")


def classify_qtype(
    text: str,
    rules: QTypeRules | None = None,
    has_image: bool = False,
) -> str:
    """Phân loại QType theo từ khóa VI + EN, theo thứ tự ưu tiên trong rule.

    - Có ảnh đính kèm và câu hỏi rỗng -> ``IDENTIFY``.
    - Không khớp rule nào -> ``GENERAL``.
    """
    if rules is None:
        rules = QTypeRules.load()

    raw = (text or "").strip()
    haystack = normalize_text(raw)
    if not haystack:
        # Câu hỏi rỗng (hoặc chỉ toàn dấu câu) + có ảnh đính kèm -> IDENTIFY.
        # Không có ảnh -> GENERAL (fallback).
        return QType.IDENTIFY if has_image else QType.GENERAL

    for qtype in rules.order:
        spec = rules.keywords.get(qtype)
        if not spec:
            continue
        for phrase in spec.get("en", []) + spec.get("vi", []):
            if _word_pattern(normalize_text(phrase)).search(haystack):
                return qtype
    return QType.GENERAL


# ---------------------------------------------------------------------------
# Strip cụm nhoi vấn
# ---------------------------------------------------------------------------


def strip_question_words(
    text: str,
    rules: QTypeRules | None = None,
) -> str:
    """Bỏ cụm nhoi vấn khỏi bản dịch tiếng Anh (SYSTEM_DESIGN 5.2 bước 4).

    Các cụm bị bỏ lấy theo danh sách `strip_patterns` trong
    ``configs/qtype_rules.yaml`` (đầu `where` nhận hơn `where is` nên
    danh sách được sắp xếp từ dài đến ngắn).

    Kết quả được chuẩn hóa whitespace; chuỗi rỗng -> trả về chuỗi rỗng.
    """
    if rules is None:
        rules = QTypeRules.load()

    out = (text or "").strip()
    if not out:
        return ""

    # Sắp xếp theo độ dài giảm dần để cụm dài được bỏ trước.
    patterns = sorted(rules.strip_patterns, key=len, reverse=True)
    for phrase in patterns:
        pattern = re.compile(_word_pattern(phrase).pattern, re.IGNORECASE)
        out = pattern.sub(" ", out)
    return re.sub(r"\s+", " ", out).strip(" ,.?!;:")


# ---------------------------------------------------------------------------
# Trích tiêu đề trong ngoặc kép
# ---------------------------------------------------------------------------


#: Ngoặc kép "điện" (double quote) và ngoặc đơn.
_DOUBLE_QUOTE_RE = re.compile(r"[\"“”]([^\"“”]{2,120})[\"“”]")

#: Ngoặc đơn: chấp nhận cặp đôi, và nội dung **không** chứa dấu nháy đơn
#: (apostrophe) — "Don't" là từ rút gọn, không phải dấu trích tiêu đề.
#:
#: Ngoặc đơn trong tiếng Anh thường là dấu rút gọn ("don't", "it's"), nên
#: dấu nháy phải **không** dính chiều với chữ cái (trái) và **không** theo
#: sau chữ cái (phải). Như vậy "Don't tell me who's" không bị nhầm sai.
_SINGLE_QUOTE_RE = re.compile(r"(?<![A-Za-z])'([^'\n]{2,120})'(?![A-Za-z])")

#: Tên in nghiêng (markdown): `*tên*` hoặc `_tên_` (SYSTEM_DESIGN 5.2 bước 5).
#: Loại trừ `**` (in đậm) bằng lookbehind/lookahead để `**tên**` không match.
_ITALIC_RE = re.compile(
    r"(?<!\*)\*([^*\n]{2,120})\*(?!\*)"
    r"|(?<![\w_])_([^_\n]{2,120})_(?![\w_])"
)

#: Ký tự hay gặp trong tên tác phẩm -> dùng để loại bỏ khi so sánh tiêu đề.
_TITLE_TRIM_CHARS = " \t\r\n.,;:!?\"“”'’"


def extract_quoted_title(text: str) -> str | None:
    """Trích chuỗi trong ngoặc kép (hoặc ngoặc kép cong) lâu đầu tiên.

    Trả ``None`` nếu không có chuỗi nào hợp lệ. Kết quả giữ nguyên
    chính tả (không bỏ dấu) vì dùng để so sánh với `title` trong KB.

    Ngoặc đơn (``'``) chỉ được nhận khi dấu nháy **không** dính chiều với
    chữ cái ở cả hai phía — ngược lại dấu nháy rút gọn tiếng Anh ("don't",
    "it's") sẽ bị nhầm sai thành dấu trích tiêu đề. Vì vậy ``'The Biglin
    Brothers'`` được nhận, còn ``Don't tell me who's here`` thì không.
    """
    match = _DOUBLE_QUOTE_RE.search(text or "")
    if match:
        candidate = match.group(1).strip(_TITLE_TRIM_CHARS)
        if candidate:
            return candidate

    match = _SINGLE_QUOTE_RE.search(text or "")
    if match:
        candidate = match.group(1).strip(_TITLE_TRIM_CHARS)
        # "Don't" -> nội dung "Don" + "t" bị cắt sai; bỏ qua nếu chuỗi bên
        # trong chứa dấu nháy đơn (dấu nháy rút gọn trong tiếng Anh).
        if candidate and "'" not in candidate:
            return candidate

    return None


def extract_italic_title(text: str) -> str | None:
    """Trích tiêu đề viết **in nghiêng** (``*tên*`` hoặc ``_tên_``).

    SYSTEM_DESIGN §5.2 bước 5 nói câu hỏi có thể chứa tiêu đề "trong ngoặc
    kép **hoặc tên in nghiêng**". Hàm này là biến thể của
    :func:`extract_quoted_title` cho trường hợp in nghiêng.

    Ưu tiên ngoặc kép: nếu câu có cả hai thì lấy ngoặc kép (tín hiệu mạnh hơn).
    """
    match = _ITALIC_RE.search(text or "")
    if not match:
        return None
    candidate = (match.group(1) or match.group(2) or "").strip(_TITLE_TRIM_CHARS)
    return candidate or None


def extract_title_hint(text: str) -> str | None:
    """Trích tiêu đề từ câu hỏi: ngoặc kép trước, rồi tên in nghiêng.

    Hàm này là API chính cho bước 5 của §5.2.
    """
    return extract_quoted_title(text) or extract_italic_title(text)


def match_title(
    hint: str,
    titles: Iterable[str],
    threshold: float = DEFAULT_TITLE_THRESHOLD,
) -> tuple[str | None, float]:
    """So `hint` với danh sách `title` trong KB bằng rapidfuzz.

    Trả ``(title_khớp, điểm)``; ``(None, 0.0)`` nếu không có title nào
    đạt ngưỡng `threshold`.
    """
    from rapidfuzz import fuzz  # noqa: PLC0415

    if not hint:
        return None, 0.0
    needle = normalize_text(hint)
    if not needle:
        return None, 0.0

    best_title: str | None = None
    best_score = 0.0
    for title in titles:
        candidate = normalize_text(title)
        if not candidate:
            continue
        score = float(fuzz.ratio(needle, candidate))
        if score > best_score:
            best_title = title
            best_score = score
    if best_title is None or best_score < threshold:
        return None, best_score
    return best_title, best_score


# ---------------------------------------------------------------------------
# QueryPlan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QueryPlan:
    """Kết quả phân tích câu hỏi, đưa vào pipeline T4.2/T4.3.

    - ``raw``: câu hỏi gốc của người dùng.
    - ``lang``: ``"vi"`` hoặc ``"en"``.
    - ``qtype``: xem ``QType``.
    - ``translated_en``: câu hỏi dịch sang tiếng Anh (bằng nguyên bản nếu
      đã là tiếng Anh).
    - ``clip_text``: văn bản đã bỏ cụm nhoi vấn + áp template CLIP.
    - ``title_hint``: chuỗi trích từ trong ngoặc kép (nếu có).
    - ``matched_title``: tiêu đề trong KB khớp với ``title_hint``.
    - ``title_boost``: mức tăng điều chỉnh cho tác phẩm khớp tiêu đề.
    """

    raw: str
    lang: str
    qtype: str
    translated_en: str
    clip_text: str
    title_hint: str | None = None
    matched_title: str | None = None
    title_score: float = 0.0
    title_boost: float = 0.0
    description_vi: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Chuyển sang dict để ghi vào trace / JSON."""
        return {
            "raw": self.raw,
            "lang": self.lang,
            "qtype": self.qtype,
            "translated_en": self.translated_en,
            "clip_text": self.clip_text,
            "title_hint": self.title_hint,
            "matched_title": self.matched_title,
            "title_score": self.title_score,
            "title_boost": self.title_boost,
            "description_vi": self.description_vi,
        }


# ---------------------------------------------------------------------------
# Ghep thanh QueryPlan
# ---------------------------------------------------------------------------


class TranslatorLike(Protocol):
    """Interface tối thiểu cho bộ dịch mà pipeline cần."""

    def vi_to_en(self, text: str) -> str:  # pragma: no cover - protocol
        ...


#: Giá trị hợp lệ cho khóa config `query.translator` (SYSTEM_DESIGN 5.2 bước 2).
TRANSLATOR_VINAI = "vinai"
TRANSLATOR_LLM = "llm"
TRANSLATOR_NONE = "none"

#: Các giá trị hợp lệ của `query.translator`.
TRANSLATOR_CHOICES: tuple[str, ...] = (
    TRANSLATOR_VINAI,
    TRANSLATOR_LLM,
    TRANSLATOR_NONE,
)


class LLMTranslator:
    """Dịch VI -> EN bằng một backend LLM (khóa config `query.translator: llm`).

    Dùng khi không muốn nạp model dịch `seq2seq` (vinai) — ví dụ profile `api`,
    nơi backend LLM (Groq/NIM) đã được nạp sẵn.

    Có hai điểm cần giữ:

    - **Đoạn có citation**: đoạn chứa nhãn `[IMG-xx]` giữ nguyên, dùng
      cơ chế chia đoạn của `translate_segments` (T2.5) — nhãn citation
      không bao giờ bị "dịch" hỏng.
    - **Bảo vệ danh tính**: cụm danh tính trong câu hỏi (vd. "Eakins")
      được thay bằng placeholder trước khi dịch và khôi phục sau, vì
      backend LLM cũng hay sai tên riêng (cùng lỗi dạng gặp ở `en2vi`).

    Kết quả được cache trên đĩa (`data/cache/translate`) theo khóa
    `sha256(backend|model|văn bản)`, giống cơ chế của `Translator`.
    """

    def __init__(
        self,
        backend: Any,
        model: str = "",
        cache_dir: str | Path | None = None,
        use_cache: bool = True,
        instruction: str = "",
    ) -> None:
        self.backend = backend
        self.model = model
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.use_cache = bool(use_cache)
        self.instruction = instruction or DEFAULT_LLM_TRANSLATE_INSTRUCTION
        self._cache: Any = None
        #: Số lần gọi backend thật (dùng để test cache).
        self.model_calls = 0

    # -- cache -----------------------------------------------------------
    @property
    def cache(self) -> Any:
        """Cache đĩa; None nếu tắt hoặc chưa có thư mục."""
        if not self.use_cache or self.cache_dir is None:
            return None
        if self._cache is None:
            import diskcache  # noqa: PLC0415

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._cache = diskcache.Cache(str(self.cache_dir))
        return self._cache

    def _cache_key(self, text: str) -> str:
        from artrag.utils.hashing import sha256_text  # noqa: PLC0415

        backend_name = str(getattr(self.backend, "name", "llm"))
        return sha256_text(f"{backend_name}|{self.model}|{self.instruction}|{text}")

    # -- interface --------------------------------------------------------
    def vi_to_en(self, text: str) -> str:
        """Dịch tiếng Việt sang tiếng Anh, giữ nguyên mọi citation."""
        if not text:
            return ""
        from artrag.pipeline.translate import (  # noqa: PLC0415
            protect_names,
            restore_names,
            translate_segments,
        )

        def translate_core(core: str) -> str:
            protected, names = protect_names(core)
            payload = protected if names else core
            cached = self.cache
            key = self._cache_key(payload)
            if cached is not None:
                hit = cached.get(key)
                if hit is not None:
                    return restore_names(str(hit), names) if names else str(hit)
            result = self.backend.generate(
                [
                    {"role": "system", "content": self.instruction},
                    {"role": "user", "content": payload},
                ]
            )
            self.model_calls += 1
            translated = str(getattr(result, "text", "") or "").strip()
            if cached is not None:
                cached.set(key, translated)
            return restore_names(translated, names) if names else translated

        return translate_segments(text, translate_core)

    def en_to_vi(self, text: str) -> str:
        """Không hỗ trợ EN -> VI (chỉ cần VI -> EN cho nhánh CLIP/ITM)."""
        raise NotImplementedError(
            "LLMTranslator chỉ hỗ trợ VI -> EN; "
            "dùng `Translator` (vinai) nếu cần cả hai hướng."
        )

    def close(self) -> None:
        """Đóng cache đĩa."""
        if self._cache is not None:
            self._cache.close()
            self._cache = None


#: Chỉ dẫn mặc định cho LLMTranslator.
DEFAULT_LLM_TRANSLATE_INSTRUCTION = (
    "Translate the following Vietnamese question into English. "
    "Reply with the translation only, without any explanation."
)


def build_translator(
    cfg: Config | None = None,
    registry: Any = None,
    backend: Any = None,
) -> TranslatorLike | None:
    """Dựng bộ dịch theo khóa config `query.translator` (SYSTEM_DESIGN 5.2 bước 2).

    - ``vinai`` (mặc định): dùng `Translator` của T2.5 (model `seq2seq` trong
      registry, nạp lazy, có cache đĩa).
    - ``llm``: dùng backend LLM đã cấu hình (`llm.backend`), bỏ qua model dịch.
    - ``none``: không dịch (dùng cho CLI không nạp model).

    Trả ``None`` khi ``query.translator`` là ``none``.
    """
    if cfg is None:
        from artrag.config import load_config  # noqa: PLC0415

        cfg = load_config()

    choice = str(_config_value(cfg, "query.translator", TRANSLATOR_VINAI)).strip().lower()
    if choice in ("", TRANSLATOR_NONE, "off", "false"):
        return None
    if choice not in TRANSLATOR_CHOICES:
        raise ConfigError(
            f"Khóa config `query.translator` không hợp lệ: {choice!r}.",
            hint=f"giá trị hợp lệ: {', '.join(TRANSLATOR_CHOICES)}.",
        )

    if choice == TRANSLATOR_LLM:
        from artrag.llm import get_backend  # noqa: PLC0415

        llm_backend = backend if backend is not None else get_backend(cfg)
        model = str(_config_value(cfg, "llm.model", "") or "")
        instruction = str(
            _config_value(cfg, "query.translator_instruction", DEFAULT_LLM_TRANSLATE_INSTRUCTION)
        )
        cache_dir = None
        try:
            from artrag.config import paths  # noqa: PLC0415

            cache_dir = paths(cfg).cache / "translate"
        except Exception:  # noqa: BLE001 - config lỗi -> bỏ cache, không chặn
            cache_dir = None
        return LLMTranslator(
            backend=llm_backend,
            model=model,
            cache_dir=cache_dir,
            instruction=instruction,
        )

    # choice == TRANSLATOR_VINAI
    from artrag.pipeline.translate import (  # noqa: PLC0415
        DEFAULT_CACHE_DIR,
        Translator,
    )

    if registry is None:
        from artrag.models import loaders  # noqa: PLC0415,F401 - dang ky loader
        from artrag.registry import create_registry  # noqa: PLC0415

        registry = create_registry(cfg)

    cache_dir = None
    try:
        from artrag.config import paths  # noqa: PLC0415

        cache_dir = paths(cfg).cache / DEFAULT_CACHE_DIR
    except Exception:  # noqa: BLE001 - config lỗi -> bỏ cache, không chặn
        cache_dir = None

    return Translator(registry=registry, cache_dir=cache_dir)


def _config_value(cfg: Config | None, key: str, default: Any) -> Any:
    if cfg is None:
        return default
    value = cfg.get(key, default)
    return default if value is None else value


def build_query_plan(
    text: str,
    cfg: Config | None = None,
    translator: TranslatorLike | None = None,
    rules: QTypeRules | None = None,
    has_image: bool = False,
    kb_titles: Iterable[str] | None = None,
) -> QueryPlan:
    """Phân tích câu hỏi và trả về ``QueryPlan``.

    - ``translator``: đối tượng có ``vi_to_en(text)``. Nếu ``None`` và câu
      hỏi là tiếng Việt thì không dịch (dùng cho test và cho CLI không
      nạp model).
    - ``kb_titles``: danh sách ``title`` trong KB, dùng để khớp tiêu đề
      trích trong ngoặc kép.
    """
    raw = (text or "").strip()
    if rules is None:
        rules = QTypeRules.load(_config_value(cfg, "query.rules_path", None))

    lang = detect_language(raw)
    qtype = classify_qtype(raw, rules=rules, has_image=has_image)

    description_vi = ""
    if lang == LANG_VI and bool(_config_value(cfg, "query.vi_frame_strip", False)):  # T10
        from artrag.pipeline.frame import strip_vi_frame  # noqa: PLC0415

        stripped_vi = strip_vi_frame(raw)
        if stripped_vi != raw:
            description_vi = stripped_vi

    if lang == LANG_VI and translator is not None:
        translated = (translator.vi_to_en(description_vi or raw) or "").strip() or (description_vi or raw)
    else:
        translated = raw

    stripped = strip_question_words(translated, rules=rules)
    template = str(_config_value(cfg, "query.clip_template", DEFAULT_CLIP_TEMPLATE))
    clip_text = render_clip_text(stripped or translated, template)

    title_hint = extract_title_hint(raw)
    matched_title: str | None = None
    title_score = 0.0
    title_boost = 0.0

    enable_title_boost = bool(_config_value(cfg, "query.enable_title_boost", True))
    threshold = float(
        _config_value(cfg, "query.title_threshold", DEFAULT_TITLE_THRESHOLD)
    )
    if title_hint and enable_title_boost and kb_titles is not None:
        matched_title, title_score = match_title(title_hint, kb_titles, threshold)
        if matched_title:
            title_boost = float(
                _config_value(cfg, "query.title_boost", DEFAULT_TITLE_BOOST)
            )

    return QueryPlan(
        raw=raw,
        lang=lang,
        qtype=qtype,
        translated_en=translated,
        clip_text=clip_text,
        title_hint=title_hint,
        matched_title=matched_title,
        title_score=title_score,
        title_boost=title_boost,
        description_vi=description_vi,
    )


def load_kb_titles(cfg: Config | None = None) -> list[str]:
    """Đọc danh sách `title` trong KB để dùng cho việc khớp tiêu đề.

    Trả về danh sách rỗng nếu không tìm thấy `kb/artworks.parquet`.
    """
    from artrag.config import paths  # noqa: PLC0415

    if cfg is None:
        from artrag.config import load_config  # noqa: PLC0415

        cfg = load_config()
    kb_path = paths(cfg).kb / "artworks.parquet"
    if not kb_path.exists():
        return []
    try:
        import pandas as pd  # noqa: PLC0415

        frame = pd.read_parquet(kb_path, columns=["title"])
    except Exception:  # noqa: BLE001 - parquet hỏng -> không có tiêu đề để so
        return []
    titles = [str(value) for value in frame["title"].tolist() if value]
    return titles
