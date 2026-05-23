"""RunPod serverless handler for multilingual translation.

Supports three engines:
  * NLLB-200 (Meta's No-Language-Left-Behind) -- 200+ languages, FLORES-200 codes
  * M2M-100 (Many-to-Many) -- ISO 639-1 codes, get_lang_id forced BOS
  * MarianMT (Helsinki-NLP/opus-mt-{src}-{tgt}) -- one model per language pair

Optional `langid` is used for source-language auto-detect when source_lang
is "auto" (or unset). All heavy imports are lazy/optional so the handler
module can be imported in CPU test environments via sys.modules mocking.
"""
import os
import re
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import runpod
except Exception:
    runpod = None

try:
    import requests
except Exception:
    requests = None

try:
    import torch
except Exception:
    torch = None

try:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
except Exception as e:
    AutoModelForSeq2SeqLM = None
    AutoTokenizer = None
    pipeline = None
    _TRANSFORMERS_IMPORT_ERROR: Optional[Exception] = e
else:
    _TRANSFORMERS_IMPORT_ERROR = None

try:
    import langid as _langid
except Exception:
    _langid = None



FLORES_200: Dict[str, str] = {
    "en": "eng_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "nl": "nld_Latn",
    "sv": "swe_Latn",
    "da": "dan_Latn",
    "no": "nob_Latn",
    "fi": "fin_Latn",
    "is": "isl_Latn",
    "ru": "rus_Cyrl",
    "uk": "ukr_Cyrl",
    "pl": "pol_Latn",
    "cs": "ces_Latn",
    "sk": "slk_Latn",
    "ro": "ron_Latn",
    "hu": "hun_Latn",
    "bg": "bul_Cyrl",
    "sr": "srp_Cyrl",
    "hr": "hrv_Latn",
    "el": "ell_Grek",
    "ar": "arb_Arab",
    "he": "heb_Hebr",
    "tr": "tur_Latn",
    "fa": "pes_Arab",
    "ur": "urd_Arab",
    "ps": "pbt_Arab",
    "hi": "hin_Deva",
    "bn": "ben_Beng",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "mr": "mar_Deva",
    "gu": "guj_Gujr",
    "pa": "pan_Guru",
    "ne": "npi_Deva",
    "zh": "zho_Hans",
    "zh-cn": "zho_Hans",
    "zh-tw": "zho_Hant",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "vi": "vie_Latn",
    "th": "tha_Thai",
    "id": "ind_Latn",
    "ms": "zsm_Latn",
    "tl": "tgl_Latn",
    "my": "mya_Mymr",
    "km": "khm_Khmr",
    "sw": "swh_Latn",
    "am": "amh_Ethi",
    "ha": "hau_Latn",
    "yo": "yor_Latn",
    "zu": "zul_Latn",
    "so": "som_Latn",
    "ig": "ibo_Latn",
    "ca": "cat_Latn",
    "gl": "glg_Latn",
    "eu": "eus_Latn",
    "lt": "lit_Latn",
    "lv": "lvs_Latn",
    "et": "est_Latn",
    "sl": "slv_Latn",
    "mt": "mlt_Latn",
    "ga": "gle_Latn",
    "cy": "cym_Latn",
    "sq": "als_Latn",
    "mk": "mkd_Cyrl",
    "be": "bel_Cyrl",
    "ka": "kat_Geor",
    "hy": "hye_Armn",
    "az": "azj_Latn",
    "kk": "kaz_Cyrl",
    "uz": "uzn_Latn",
    "mn": "khk_Cyrl",
}

FLORES_200_INV: Dict[str, str] = {v: k for k, v in FLORES_200.items()}


def to_flores(code: str) -> Optional[str]:
    """Resolve an input language code to a FLORES-200 code.

    Accepts short ISO codes (`en`, `fa`, `zh-cn`), already-FLORES codes,
    and a tolerant lowercase form. Returns None if unmappable.
    """
    if not code or not isinstance(code, str):
        return None
    c = code.strip()
    if not c:
        return None
    if c in FLORES_200_INV:
        return c
    lc = c.lower()
    if lc in FLORES_200:
        return FLORES_200[lc]
    base = re.split(r"[-_]", lc, 1)[0]
    if base in FLORES_200:
        return FLORES_200[base]
    return None


def from_flores(code: str) -> Optional[str]:
    """Inverse: FLORES-200 -> short ISO if known."""
    if not code:
        return None
    return FLORES_200_INV.get(code)



ALLOWED_MODELS: Dict[str, str] = {
    "facebook/nllb-200-distilled-600M": "nllb",
    "facebook/nllb-200-1.3B": "nllb",
    "facebook/nllb-200-distilled-1.3B": "nllb",
    "facebook/nllb-200-3.3B": "nllb",
    "facebook/m2m100_418M": "m2m",
    "facebook/m2m100_1.2B": "m2m",
}

DEFAULT_NLLB_MODEL = "facebook/nllb-200-distilled-600M"
DEFAULT_M2M_MODEL = "facebook/m2m100_418M"

VALID_TASKS = {"translate", "detect", "document", "align"}
VALID_ENGINES = {"nllb", "m2m", "marian"}



_MODEL_CACHE: Dict[Tuple[str, str, str], Dict[str, Any]] = {}


def _resolve_device(device: Optional[str]) -> str:
    if device:
        return device
    if torch is not None and getattr(torch, "cuda", None) is not None:
        try:
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
    return "cpu"


def _resolve_dtype(dtype: Optional[str], device: str) -> str:
    if dtype:
        return dtype
    if device == "cuda":
        return "fp16"
    return "fp32"


def _torch_dtype(dtype_str: str):
    if torch is None:
        return None
    return {
        "fp16": getattr(torch, "float16", None),
        "half": getattr(torch, "float16", None),
        "bf16": getattr(torch, "bfloat16", None),
        "bfloat16": getattr(torch, "bfloat16", None),
        "fp32": getattr(torch, "float32", None),
        "float32": getattr(torch, "float32", None),
    }.get(dtype_str, getattr(torch, "float32", None))


def marian_model_name(src: Optional[str], tgt: Optional[str]) -> str:
    """Build Helsinki-NLP/opus-mt-{src}-{tgt} from short codes."""
    if not src or src == "auto":
        raise ValueError("MarianMT requires an explicit source_lang (not 'auto').")
    if not tgt:
        raise ValueError("MarianMT requires an explicit target_lang.")
    s = src.lower().split("-", 1)[0]
    t = tgt.lower().split("-", 1)[0]
    return f"Helsinki-NLP/opus-mt-{s}-{t}"


def get_translator(
    model_name: str,
    engine: str,
    device: Optional[str] = None,
    dtype: Optional[str] = None,
) -> Dict[str, Any]:
    """Load (or fetch from cache) a translator bundle.

    Returned dict has: ``{"model", "tokenizer", "pipeline", "engine", "model_name"}``.
    Tests inject fake `transformers.pipeline` + `AutoModel*` via sys.modules.
    """
    if pipeline is None or AutoModelForSeq2SeqLM is None or AutoTokenizer is None:
        raise RuntimeError(
            f"transformers is required but not importable: {_TRANSFORMERS_IMPORT_ERROR!r}"
        )

    dev = _resolve_device(device)
    dt = _resolve_dtype(dtype, dev)
    key = (model_name, dev, dt)
    bundle = _MODEL_CACHE.get(key)
    if bundle is not None:
        return bundle

    tk_kwargs: Dict[str, Any] = {}
    md_kwargs: Dict[str, Any] = {}
    torch_dtype = _torch_dtype(dt)
    if torch_dtype is not None:
        md_kwargs["torch_dtype"] = torch_dtype

    tokenizer = AutoTokenizer.from_pretrained(model_name, **tk_kwargs)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **md_kwargs)
    try:
        model = model.to(dev)
    except Exception:
        pass

    pipe = pipeline(
        "translation",
        model=model,
        tokenizer=tokenizer,
        device=0 if dev == "cuda" else -1,
    )

    bundle = {
        "model": model,
        "tokenizer": tokenizer,
        "pipeline": pipe,
        "engine": engine,
        "model_name": model_name,
        "device": dev,
        "dtype": dt,
    }
    _MODEL_CACHE[key] = bundle
    return bundle




def detect_language(text: str) -> Dict[str, Any]:
    """Return ``{"lang": short_code, "confidence": float}`` or error info.

    Uses `langid` when available. Falls back to a graceful error stub so
    handler doesn't crash if langid is missing.
    """
    if not text or not str(text).strip():
        return {"lang": None, "confidence": 0.0}
    if _langid is None:
        return {"lang": None, "confidence": 0.0, "error": "langid not installed"}
    try:
        result = _langid.classify(str(text))
        lang = result[0] if isinstance(result, (list, tuple)) and len(result) >= 1 else None
        conf = (
            float(result[1])
            if isinstance(result, (list, tuple)) and len(result) >= 2
            else 0.0
        )
        return {"lang": str(lang) if lang else None, "confidence": conf}
    except Exception as e:
        return {"lang": None, "confidence": 0.0, "error": str(e)}


def _resolve_source(
    text: str, source_lang: Optional[str]
) -> Tuple[Optional[str], Optional[str]]:
    """Return (resolved_short_code, detected_short_code_or_None).

    If `source_lang` is None/'auto', run langid. Otherwise use the user's code.
    """
    if not source_lang or str(source_lang).lower() == "auto":
        det = detect_language(text)
        lang = det.get("lang") if isinstance(det, dict) else None
        return (lang or None), (lang or None)
    return source_lang, None




def _call_nllb(
    bundle: Dict[str, Any],
    texts: List[str],
    src_short: str,
    tgt_short: str,
    *,
    max_length: int,
    num_beams: int,
    length_penalty: float,
) -> List[str]:
    """Translate via NLLB using FLORES-200 codes on the pipeline."""
    src_code = to_flores(src_short)
    tgt_code = to_flores(tgt_short)
    if src_code is None:
        raise ValueError(f"Unsupported source_lang for NLLB: {src_short!r}")
    if tgt_code is None:
        raise ValueError(f"Unsupported target_lang for NLLB: {tgt_short!r}")
    pipe = bundle["pipeline"]
    out = pipe(
        list(texts),
        src_lang=src_code,
        tgt_lang=tgt_code,
        max_length=int(max_length),
        num_beams=int(num_beams),
        length_penalty=float(length_penalty),
    )
    return _extract_translation_texts(out, expected=len(texts))


def _call_m2m(
    bundle: Dict[str, Any],
    texts: List[str],
    src_short: str,
    tgt_short: str,
    *,
    max_length: int,
    num_beams: int,
    length_penalty: float,
) -> List[str]:
    """Translate via M2M-100 using ISO codes + forced_bos_token_id."""
    pipe = bundle["pipeline"]
    tokenizer = bundle["tokenizer"]
    src_iso = (src_short or "").lower().split("-", 1)[0]
    tgt_iso = (tgt_short or "").lower().split("-", 1)[0]

    try:
        tokenizer.src_lang = src_iso
    except Exception:
        pass
    forced_bos = None
    get_lang_id = getattr(tokenizer, "get_lang_id", None)
    if callable(get_lang_id):
        try:
            forced_bos = get_lang_id(tgt_iso)
        except Exception:
            forced_bos = None

    kwargs: Dict[str, Any] = {
        "max_length": int(max_length),
        "num_beams": int(num_beams),
        "length_penalty": float(length_penalty),
    }
    if forced_bos is not None:
        kwargs["forced_bos_token_id"] = forced_bos
    kwargs["src_lang"] = src_iso
    kwargs["tgt_lang"] = tgt_iso

    out = pipe(list(texts), **kwargs)
    return _extract_translation_texts(out, expected=len(texts))


def _call_marian(
    bundle: Dict[str, Any],
    texts: List[str],
    *,
    max_length: int,
    num_beams: int,
    length_penalty: float,
) -> List[str]:
    """MarianMT models are language-pair specific; no src/tgt kwargs."""
    pipe = bundle["pipeline"]
    out = pipe(
        list(texts),
        max_length=int(max_length),
        num_beams=int(num_beams),
        length_penalty=float(length_penalty),
    )
    return _extract_translation_texts(out, expected=len(texts))


def _extract_translation_texts(
    out: Any, expected: int
) -> List[str]:
    """HF translation pipeline returns ``[{"translation_text": "..."}, ...]``.

    Also tolerate alternative shapes that mocks might emit.
    """
    if out is None:
        return [""] * expected
    if isinstance(out, dict):
        out = [out]
    if not isinstance(out, list):
        if isinstance(out, str):
            return [out] + [""] * max(0, expected - 1)
        return [str(out)] + [""] * max(0, expected - 1)
    results: List[str] = []
    for item in out:
        if isinstance(item, dict):
            results.append(
                str(
                    item.get("translation_text")
                    or item.get("generated_text")
                    or ""
                )
            )
        elif isinstance(item, str):
            results.append(item)
        else:
            results.append(str(item))
    while len(results) < expected:
        results.append("")
    return results[:expected]




def _select_model_for_engine(engine: str, requested: Optional[str]) -> str:
    """Resolve the model name to load for a given engine.

    - For nllb/m2m, the requested name (if any) must be in ALLOWED_MODELS.
    - For marian, requested is ignored (built per call from src/tgt).
    """
    if engine == "marian":
        return ""
    if requested:
        if requested not in ALLOWED_MODELS:
            raise ValueError(
                f"Model {requested!r} is not in the allow-list. "
                f"Allowed: {sorted(ALLOWED_MODELS)} (or marian opus-mt-{{src}}-{{tgt}})."
            )
        declared = ALLOWED_MODELS[requested]
        if declared != engine:
            raise ValueError(
                f"Model {requested!r} is for engine {declared!r}, not {engine!r}."
            )
        return requested
    if engine == "nllb":
        return DEFAULT_NLLB_MODEL
    if engine == "m2m":
        return DEFAULT_M2M_MODEL
    raise ValueError(f"Unknown engine: {engine}")


def translate_batch(
    texts: List[str],
    source_lang: Optional[str],
    target_lang: str,
    *,
    engine: str,
    model_name: Optional[str],
    device: Optional[str],
    dtype: Optional[str],
    max_length: int,
    num_beams: int,
    length_penalty: float,
) -> Dict[str, Any]:
    """Translate a batch of texts; return per-item rows with model metadata."""
    if engine not in VALID_ENGINES:
        return {
            "translations": [],
            "engine": engine,
            "model": None,
            "error": f"Unknown engine: {engine!r}. Valid: {sorted(VALID_ENGINES)}",
        }
    if not target_lang:
        return {
            "translations": [],
            "engine": engine,
            "model": None,
            "error": "target_lang is required",
        }

    texts = [str(t) if t is not None else "" for t in (texts or [])]
    if not texts:
        return {"translations": [], "engine": engine, "model": None}

    resolved_sources: List[Tuple[str, Optional[str]]] = []
    for t in texts:
        s, det = _resolve_source(t, source_lang)
        if not s:
            s = "en"
        resolved_sources.append((s, det))

    if engine == "nllb" and to_flores(target_lang) is None:
        return {
            "translations": [],
            "engine": engine,
            "model": None,
            "error": f"Unsupported target_lang for NLLB: {target_lang!r}",
        }

    rows: List[Dict[str, Any]] = []
    chosen_model: Optional[str] = None

    if engine == "marian":
        marian_groups: Dict[Tuple[str, str], List[int]] = {}
        for i, (src, _) in enumerate(resolved_sources):
            marian_groups.setdefault((src, target_lang), []).append(i)
        outputs: List[Optional[str]] = [None] * len(texts)
        errors: List[Optional[str]] = [None] * len(texts)
        for (src, tgt), idxs in marian_groups.items():
            try:
                mname = marian_model_name(src, tgt)
                bundle = get_translator(mname, engine="marian", device=device, dtype=dtype)
                batch_texts = [texts[i] for i in idxs]
                results = _call_marian(
                    bundle,
                    batch_texts,
                    max_length=max_length,
                    num_beams=num_beams,
                    length_penalty=length_penalty,
                )
                for off, i in enumerate(idxs):
                    outputs[i] = results[off] if off < len(results) else ""
                chosen_model = mname
            except Exception as e:
                for i in idxs:
                    errors[i] = str(e)
        for i, t in enumerate(texts):
            src, det = resolved_sources[i]
            row: Dict[str, Any] = {
                "source": t,
                "target": outputs[i] or "",
                "source_lang": src,
                "target_lang": target_lang,
                "source_lang_detected": det,
                "model": (
                    marian_model_name(src, target_lang)
                    if src and target_lang and errors[i] is None
                    else None
                ),
            }
            if errors[i]:
                row["error"] = errors[i]
            rows.append(row)
        return {
            "translations": rows,
            "engine": "marian",
            "model": chosen_model,
        }

    try:
        mname = _select_model_for_engine(engine, model_name)
    except Exception as e:
        return {
            "translations": [],
            "engine": engine,
            "model": None,
            "error": str(e),
        }
    chosen_model = mname

    try:
        bundle = get_translator(mname, engine=engine, device=device, dtype=dtype)
    except Exception as e:
        return {
            "translations": [],
            "engine": engine,
            "model": mname,
            "error": f"failed to load model: {e}",
        }

    groups: Dict[str, List[int]] = {}
    for i, (src, _) in enumerate(resolved_sources):
        groups.setdefault(src, []).append(i)

    outputs: List[Optional[str]] = [None] * len(texts)
    errors: List[Optional[str]] = [None] * len(texts)
    for src, idxs in groups.items():
        try:
            batch_texts = [texts[i] for i in idxs]
            if engine == "nllb":
                results = _call_nllb(
                    bundle,
                    batch_texts,
                    src,
                    target_lang,
                    max_length=max_length,
                    num_beams=num_beams,
                    length_penalty=length_penalty,
                )
            else:
                results = _call_m2m(
                    bundle,
                    batch_texts,
                    src,
                    target_lang,
                    max_length=max_length,
                    num_beams=num_beams,
                    length_penalty=length_penalty,
                )
            for off, i in enumerate(idxs):
                outputs[i] = results[off] if off < len(results) else ""
        except Exception as e:
            for i in idxs:
                errors[i] = str(e)

    for i, t in enumerate(texts):
        src, det = resolved_sources[i]
        row: Dict[str, Any] = {
            "source": t,
            "target": outputs[i] or "",
            "source_lang": src,
            "target_lang": target_lang,
            "source_lang_detected": det,
            "model": mname,
        }
        if errors[i]:
            row["error"] = errors[i]
        rows.append(row)

    return {"translations": rows, "engine": engine, "model": mname}



_PARA_SPLIT_RE = re.compile(r"(\n\s*\n)")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?؟。！？])\s+")


def _split_paragraphs(text: str) -> List[str]:
    """Split on blank lines, KEEPING the separators so blanks round-trip."""
    return _PARA_SPLIT_RE.split(text or "")


def _split_sentences(paragraph: str) -> List[str]:
    return _SENT_SPLIT_RE.split(paragraph)


def task_document(
    text: str,
    source_lang: Optional[str],
    target_lang: str,
    *,
    engine: str,
    model_name: Optional[str],
    device: Optional[str],
    dtype: Optional[str],
    max_length: int,
    num_beams: int,
    length_penalty: float,
    sentence_split: bool = False,
) -> Dict[str, Any]:
    """Document mode: paragraph-aware translation preserving blank lines."""
    if not text:
        return {
            "translations": [],
            "engine": engine,
            "model": None,
            "translated_text": "",
        }

    pieces = _split_paragraphs(text)
    para_indices: List[int] = []
    para_texts: List[str] = []
    for i, p in enumerate(pieces):
        if i % 2 == 0 and p.strip():
            para_indices.append(i)
            para_texts.append(p)

    if sentence_split:
        sub_indices: List[Tuple[int, int]] = []
        sub_texts: List[str] = []
        for pidx, ptxt in zip(para_indices, para_texts):
            sents = _split_sentences(ptxt)
            for j, s in enumerate(sents):
                if s.strip():
                    sub_indices.append((pidx, j))
                    sub_texts.append(s)
        batch = sub_texts
    else:
        batch = para_texts

    result = translate_batch(
        batch,
        source_lang,
        target_lang,
        engine=engine,
        model_name=model_name,
        device=device,
        dtype=dtype,
        max_length=max_length,
        num_beams=num_beams,
        length_penalty=length_penalty,
    )
    translations = result.get("translations", [])

    out_pieces = list(pieces)
    if sentence_split:
        per_para: Dict[int, List[Tuple[int, str]]] = {}
        for (pidx, sidx), tr in zip(sub_indices, translations):
            per_para.setdefault(pidx, []).append((sidx, tr.get("target", "")))
        for pidx, parts in per_para.items():
            parts.sort(key=lambda p: p[0])
            out_pieces[pidx] = " ".join(p[1] for p in parts)
    else:
        for pidx, tr in zip(para_indices, translations):
            out_pieces[pidx] = tr.get("target", "")

    return {
        "translations": translations,
        "engine": result.get("engine", engine),
        "model": result.get("model"),
        "translated_text": "".join(out_pieces),
        "paragraph_count": len(para_indices),
    }




def task_align(source_text: str, target_text: str) -> Dict[str, Any]:
    """Crude alignment: split both by sentence, pair them by index if counts match."""
    s_sents = [s for s in _split_sentences(source_text or "") if s.strip()]
    t_sents = [s for s in _split_sentences(target_text or "") if s.strip()]
    aligned: List[Dict[str, str]] = []
    n = min(len(s_sents), len(t_sents))
    for i in range(n):
        aligned.append({"source": s_sents[i], "target": t_sents[i]})
    return {
        "alignments": aligned,
        "source_sentence_count": len(s_sents),
        "target_sentence_count": len(t_sents),
        "matched": n,
        "counts_equal": len(s_sents) == len(t_sents),
    }




def _list_or_str(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    if isinstance(x, list):
        return [str(t) for t in x]
    return [str(x)]


def _normalize_engine(engine: Optional[str], model_name: Optional[str]) -> str:
    if engine:
        e = str(engine).strip().lower()
        if e in VALID_ENGINES:
            return e
    if model_name:
        if model_name in ALLOWED_MODELS:
            return ALLOWED_MODELS[model_name]
        if model_name.startswith("Helsinki-NLP/opus-mt-"):
            return "marian"
    return "nllb"




def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    inp = event.get("input") or {}

    tasks = inp.get("tasks") or ["translate"]
    if isinstance(tasks, str):
        tasks = [tasks]
    bad = [t for t in tasks if t not in VALID_TASKS]
    if bad:
        return {
            "error": f"Unknown task(s): {bad}. Valid: {sorted(VALID_TASKS)}"
        }

    text = inp.get("text")
    texts = inp.get("texts")
    if texts is None:
        texts_list = _list_or_str(text)
    else:
        texts_list = _list_or_str(texts)

    source_lang = inp.get("source_lang")
    target_lang = inp.get("target_lang")
    model_name = inp.get("model") or os.getenv("TRANSLATE_MODEL")
    engine = _normalize_engine(inp.get("engine"), model_name)
    device = inp.get("device")
    dtype = inp.get("dtype")

    max_length = int(inp.get("max_length", 512))
    num_beams = int(inp.get("num_beams", 5))
    length_penalty = float(inp.get("length_penalty", 1.0))

    response: Dict[str, Any] = {
        "tasks": tasks,
        "engine": engine,
        "model": model_name,
        "outputs": {},
    }

    if "translate" in tasks:
        if not target_lang:
            response["outputs"]["translate"] = {
                "error": "target_lang is required for translate task"
            }
        elif not texts_list:
            response["outputs"]["translate"] = {
                "translations": [],
                "engine": engine,
                "model": model_name,
            }
        else:
            response["outputs"]["translate"] = translate_batch(
                texts_list,
                source_lang,
                target_lang,
                engine=engine,
                model_name=model_name,
                device=device,
                dtype=dtype,
                max_length=max_length,
                num_beams=num_beams,
                length_penalty=length_penalty,
            )

    if "detect" in tasks:
        if not texts_list:
            response["outputs"]["detect"] = {"detections": []}
        else:
            detections = [detect_language(t) for t in texts_list]
            response["outputs"]["detect"] = {"detections": detections}

    if "document" in tasks:
        doc_text = inp.get("document") or inp.get("text") or ""
        if isinstance(doc_text, list):
            doc_text = "\n\n".join(str(p) for p in doc_text)
        if not target_lang:
            response["outputs"]["document"] = {
                "error": "target_lang is required for document task"
            }
        else:
            response["outputs"]["document"] = task_document(
                str(doc_text),
                source_lang,
                target_lang,
                engine=engine,
                model_name=model_name,
                device=device,
                dtype=dtype,
                max_length=max_length,
                num_beams=num_beams,
                length_penalty=length_penalty,
                sentence_split=bool(inp.get("sentence_split", False)),
            )

    if "align" in tasks:
        src = inp.get("align_source") or (texts_list[0] if texts_list else "")
        tgt = inp.get("align_target") or ""
        response["outputs"]["align"] = task_align(str(src), str(tgt))

    if tasks == ["translate"] and "translate" in response["outputs"]:
        tr_out = response["outputs"]["translate"]
        if isinstance(tr_out, dict) and "translations" in tr_out:
            response["translations"] = tr_out["translations"]
            response["engine"] = tr_out.get("engine", engine)
            response["model"] = tr_out.get("model", model_name)

    response["max_length"] = max_length
    response["num_beams"] = num_beams
    response["length_penalty"] = length_penalty
    return response




if runpod is not None:
    runpod.serverless.start({"handler": handler})
