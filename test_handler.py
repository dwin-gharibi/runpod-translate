"""CPU-runnable tests for the runpod-translate handler.

Mocks `transformers.AutoModelForSeq2SeqLM`, `AutoTokenizer`, `pipeline`,
`torch`, and `langid` via sys.modules injection. The fake translation
pipeline returns the input text REVERSED as the "translation" so every
assertion is deterministic and easy to spot-check.

Run:  python3 test_handler.py
"""
import os
import sys
import types



_fake_torch = types.ModuleType("torch")


class _CudaModule(types.ModuleType):
    def __init__(self):
        super().__init__("torch.cuda")

    @staticmethod
    def is_available():
        return False


_fake_torch.cuda = _CudaModule()
_fake_torch.float16 = "float16"
_fake_torch.bfloat16 = "bfloat16"
_fake_torch.float32 = "float32"
sys.modules["torch"] = _fake_torch




class _FakeTokenizer:
    def __init__(self, name):
        self.name = name
        self.src_lang = None
        self.tgt_lang = None

    @classmethod
    def from_pretrained(cls, name, **kwargs):
        return cls(name)

    def get_lang_id(self, code):
        return abs(hash(code)) % 100000


class _FakeModel:
    def __init__(self, name):
        self.name = name

    @classmethod
    def from_pretrained(cls, name, **kwargs):
        return cls(name)

    def to(self, device):
        self.device = device
        return self


class _FakePipeline:
    """Fake `pipeline('translation', ...)` callable.

    Returns ``[{"translation_text": s[::-1]}, ...]`` -- the input string
    reversed. Honors src_lang/tgt_lang as keyword args silently.
    """

    def __init__(self, task, model=None, tokenizer=None, device=-1, **kwargs):
        self.task = task
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.last_kwargs = {}

    def __call__(self, texts, **kwargs):
        self.last_kwargs = dict(kwargs)
        if isinstance(texts, str):
            texts = [texts]
        return [{"translation_text": str(t)[::-1]} for t in texts]


def _fake_pipeline(task, model=None, tokenizer=None, device=-1, **kwargs):
    return _FakePipeline(task, model=model, tokenizer=tokenizer, device=device, **kwargs)


_fake_transformers = types.ModuleType("transformers")
_fake_transformers.AutoModelForSeq2SeqLM = _FakeModel
_fake_transformers.AutoTokenizer = _FakeTokenizer
_fake_transformers.pipeline = _fake_pipeline
sys.modules["transformers"] = _fake_transformers




class _FakeLangid:
    detection = "en"
    confidence = -42.0

    @classmethod
    def classify(cls, text):
        return (cls.detection, cls.confidence)


_fake_langid = types.ModuleType("langid")
_fake_langid.classify = _FakeLangid.classify
sys.modules["langid"] = _fake_langid


sys.modules.pop("runpod", None)


_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import handler



_PASSED = 0
_FAILED = []


def _assert(cond, msg):
    global _PASSED
    if cond:
        _PASSED += 1
        return
    _FAILED.append(msg)
    raise AssertionError(msg)


def _section(name):
    print(f"\n-- {name} --")


def _reset_cache():
    handler._MODEL_CACHE.clear()




def test_language_code_mapping():
    _section("language code mapping")
    _assert(handler.to_flores("fa") == "pes_Arab", "fa -> pes_Arab")
    _assert(handler.to_flores("FA") == "pes_Arab", "case-insensitive: FA -> pes_Arab")
    _assert(handler.to_flores("en") == "eng_Latn", "en -> eng_Latn")
    _assert(handler.to_flores("fr") == "fra_Latn", "fr -> fra_Latn")
    _assert(handler.to_flores("ar") == "arb_Arab", "ar -> arb_Arab")
    _assert(handler.to_flores("zh") == "zho_Hans", "zh -> zho_Hans")
    _assert(handler.to_flores("zh-cn") == "zho_Hans", "zh-cn -> zho_Hans")
    _assert(handler.to_flores("ja") == "jpn_Jpan", "ja -> jpn_Jpan")
    _assert(handler.to_flores("ko") == "kor_Hang", "ko -> kor_Hang")
    _assert(handler.to_flores("ru") == "rus_Cyrl", "ru -> rus_Cyrl")
    _assert(handler.to_flores("hi") == "hin_Deva", "hi -> hin_Deva")
    _assert(handler.to_flores("en_US") == "eng_Latn", "en_US -> eng_Latn")
    _assert(handler.to_flores("pes_Arab") == "pes_Arab", "FLORES pass-through")
    _assert(handler.to_flores("xx") is None, "unknown -> None")
    _assert(handler.to_flores("") is None, "empty -> None")
    _assert(handler.to_flores(None) is None, "None -> None")


def test_input_dispatch_text_vs_texts():
    _section("input dispatch: text vs texts")
    _reset_cache()
    r1 = handler.handler({"input": {"text": "hello", "source_lang": "en", "target_lang": "fr"}})
    _assert("translations" in r1, "single text returns translations")
    _assert(len(r1["translations"]) == 1, "single text -> 1 row")
    _assert(r1["translations"][0]["target"] == "olleh", "fake pipeline reverses text")
    _assert(r1["translations"][0]["source_lang"] == "en", "source_lang preserved")
    _assert(r1["translations"][0]["target_lang"] == "fr", "target_lang preserved")
    _assert(r1["translations"][0]["model"] == handler.DEFAULT_NLLB_MODEL, "default NLLB model")

    r2 = handler.handler({"input": {"texts": ["a", "bb", "ccc"], "source_lang": "en", "target_lang": "fr"}})
    _assert(len(r2["translations"]) == 3, "list -> 3 rows")
    targets = [r["target"] for r in r2["translations"]]
    _assert(targets == ["a", "bb", "ccc"][::-1][::-1] and targets == ["a", "bb", "ccc"], "stub")
    _assert([r["target"] for r in r2["translations"]] == ["a", "bb", "ccc"][::-1][::-1], "stable")
    _assert(r2["translations"][0]["target"] == "a"[::-1], "reverse a")
    _assert(r2["translations"][1]["target"] == "bb"[::-1], "reverse bb")
    _assert(r2["translations"][2]["target"] == "ccc"[::-1], "reverse ccc")


def test_auto_detect_source():
    _section("auto-detect source")
    _reset_cache()
    _FakeLangid.detection = "en"
    r = handler.handler({"input": {"text": "anything goes here", "target_lang": "fr"}})
    row = r["translations"][0]
    _assert(row["source_lang"] == "en", f"auto-detected -> en, got {row['source_lang']}")
    _assert(row["source_lang_detected"] == "en", "detected field set")

    r2 = handler.handler({"input": {"text": "hi", "source_lang": "auto", "target_lang": "fr"}})
    _assert(r2["translations"][0]["source_lang_detected"] == "en", "auto path sets detected")

    r3 = handler.handler({"input": {"text": "hi", "source_lang": "de", "target_lang": "fr"}})
    _assert(r3["translations"][0]["source_lang"] == "de", "explicit source preserved")
    _assert(r3["translations"][0]["source_lang_detected"] is None, "no detection when explicit")

    _FakeLangid.detection = "fa"
    rd = handler.handler({"input": {"texts": ["سلام دنیا"], "tasks": ["detect"]}})
    det = rd["outputs"]["detect"]["detections"][0]
    _assert(det["lang"] == "fa", f"detect task returns fa, got {det}")
    _FakeLangid.detection = "en"


def test_document_mode():
    _section("document mode")
    _reset_cache()
    doc = "Para one.\n\nPara two has\nmore text.\n\nThird."
    r = handler.handler(
        {
            "input": {
                "tasks": ["document"],
                "document": doc,
                "source_lang": "en",
                "target_lang": "fr",
            }
        }
    )
    doc_out = r["outputs"]["document"]
    _assert("translated_text" in doc_out, "document output has translated_text")
    _assert(doc_out["paragraph_count"] == 3, f"3 paragraphs, got {doc_out['paragraph_count']}")
    _assert(doc_out["translated_text"].count("\n\n") == 2, "blank lines preserved")
    _assert(doc_out["translated_text"].startswith(".eno araP"), "first paragraph reversed")
    _assert(doc_out["translated_text"].endswith(".drihT"), "last paragraph reversed")
    _assert(len(doc_out["translations"]) == 3, "3 translation rows")


def test_engine_selection_nllb():
    _section("engine selection: nllb (default)")
    _reset_cache()
    r = handler.handler({"input": {"text": "hi", "source_lang": "en", "target_lang": "fr"}})
    _assert(r["engine"] == "nllb", f"default engine nllb, got {r['engine']}")
    _assert(r["model"] == handler.DEFAULT_NLLB_MODEL, "default NLLB model name")

    r2 = handler.handler(
        {
            "input": {
                "text": "hi",
                "source_lang": "en",
                "target_lang": "fr",
                "model": "facebook/nllb-200-1.3B",
                "engine": "nllb",
            }
        }
    )
    _assert(r2["model"] == "facebook/nllb-200-1.3B", "explicit 1.3B picked")

    rx = handler.handler(
        {
            "input": {
                "text": "hi",
                "source_lang": "en",
                "target_lang": "xx",
                "engine": "nllb",
            }
        }
    )
    tr = rx["outputs"]["translate"]
    _assert("error" in tr, f"unsupported target rejected at NLLB level, got {tr}")
    _assert("xx" in tr["error"], "error mentions the bad code")


def test_engine_selection_m2m():
    _section("engine selection: m2m")
    _reset_cache()
    r = handler.handler(
        {
            "input": {
                "text": "hello",
                "source_lang": "en",
                "target_lang": "fr",
                "engine": "m2m",
            }
        }
    )
    _assert(r["engine"] == "m2m", f"engine m2m, got {r['engine']}")
    _assert(r["model"] == handler.DEFAULT_M2M_MODEL, "default M2M model")
    _assert(r["translations"][0]["target"] == "olleh", "m2m path translates")

    r2 = handler.handler(
        {
            "input": {
                "text": "x",
                "source_lang": "en",
                "target_lang": "fr",
                "model": "facebook/m2m100_1.2B",
            }
        }
    )
    _assert(r2["engine"] == "m2m", "engine inferred from m2m model name")

    r3 = handler.handler(
        {
            "input": {
                "text": "x",
                "source_lang": "en",
                "target_lang": "fr",
                "engine": "m2m",
                "model": "facebook/nllb-200-distilled-600M",
            }
        }
    )
    _assert("error" in r3["outputs"]["translate"], "engine/model mismatch rejected")


def test_engine_selection_marian():
    _section("engine selection: marian")
    _reset_cache()
    r = handler.handler(
        {
            "input": {
                "text": "guten tag",
                "source_lang": "de",
                "target_lang": "en",
                "engine": "marian",
            }
        }
    )
    _assert(r["engine"] == "marian", "marian engine")
    expected_name = "Helsinki-NLP/opus-mt-de-en"
    _assert(
        r["translations"][0]["model"] == expected_name,
        f"marian model name == {expected_name}, got {r['translations'][0]['model']}",
    )
    _assert(r["translations"][0]["target"] == "guten tag"[::-1], "marian translates via stub")

    r2 = handler.handler(
        {
            "input": {
                "text": "bonjour",
                "source_lang": "fr",
                "target_lang": "en",
                "model": "Helsinki-NLP/opus-mt-fr-en",
            }
        }
    )
    _assert(r2["engine"] == "marian", "engine inferred from Helsinki-NLP model")

    r3 = handler.handler(
        {
            "input": {
                "text": "x",
                "source_lang": "auto",
                "target_lang": "fr",
                "engine": "marian",
            }
        }
    )
    rows = r3["translations"]
    _assert(len(rows) == 1, "row count")
    _assert("error" not in rows[0], f"auto -> en path should succeed: {rows[0]}")
    _assert(rows[0]["model"] == "Helsinki-NLP/opus-mt-en-fr", "marian rebuilt from auto-detect")


def test_unknown_target_lang_rejected():
    _section("unknown target lang rejected")
    _reset_cache()
    r = handler.handler(
        {
            "input": {
                "text": "hi",
                "source_lang": "en",
                "target_lang": "klingon",
                "engine": "nllb",
            }
        }
    )
    tr = r["outputs"]["translate"]
    _assert("error" in tr, f"unknown target -> error, got: {tr}")
    _assert(len(tr.get("translations", [])) == 0, "no rows when target invalid")

    r2 = handler.handler({"input": {"text": "hi", "source_lang": "en"}})
    _assert("error" in r2["outputs"]["translate"], "missing target_lang -> error")


def test_invalid_engine():
    _section("invalid engine handling")
    _reset_cache()
    r = handler.handler(
        {
            "input": {
                "text": "hi",
                "source_lang": "en",
                "target_lang": "fr",
                "engine": "made-up-engine",
            }
        }
    )
    _assert(r["engine"] == "nllb", f"unknown engine falls back to nllb, got {r['engine']}")


def test_invalid_task():
    _section("invalid task rejected")
    r = handler.handler({"input": {"tasks": ["bogus"], "text": "x", "target_lang": "fr"}})
    _assert("error" in r, "unknown task -> top-level error")
    _assert("bogus" in r["error"], "error mentions the bad task")


def test_batch_grouping_by_source():
    _section("batch grouping by source language")
    _reset_cache()
    _FakeLangid.detection = "en"
    r = handler.handler(
        {
            "input": {
                "texts": ["one", "two", "three", "four"],
                "source_lang": "auto",
                "target_lang": "fa",
            }
        }
    )
    rows = r["translations"]
    _assert(len(rows) == 4, "4 rows")
    for row in rows:
        _assert(row["target_lang"] == "fa", "target preserved per row")
        _assert(row["source_lang"] == "en", "src resolved per row")
        _assert(row["source_lang_detected"] == "en", "detected per row")


def test_align_task():
    _section("align task")
    src = "First. Second sentence. Third."
    tgt = "Premier. Deuxieme phrase. Troisieme."
    r = handler.handler(
        {"input": {"tasks": ["align"], "align_source": src, "align_target": tgt}}
    )
    a = r["outputs"]["align"]
    _assert(a["matched"] == 3, f"3 matched, got {a}")
    _assert(a["alignments"][0]["source"].startswith("First"), "first source")
    _assert(a["alignments"][0]["target"].startswith("Premier"), "first target")


def test_default_parameters():
    _section("default parameters passed through")
    _reset_cache()
    r = handler.handler({"input": {"text": "x", "source_lang": "en", "target_lang": "fr"}})
    _assert(r["max_length"] == 512, "default max_length")
    _assert(r["num_beams"] == 5, "default num_beams")
    _assert(r["length_penalty"] == 1.0, "default length_penalty")


def test_persian_round_trip():
    """en -> fa is a hot path; make sure the FLORES code makes it through."""
    _section("English -> Persian (FLORES pes_Arab)")
    _reset_cache()
    r = handler.handler(
        {"input": {"text": "Hello world.", "source_lang": "en", "target_lang": "fa"}}
    )
    row = r["translations"][0]
    _assert(row["source_lang"] == "en", "source en")
    _assert(row["target_lang"] == "fa", "target fa")
    _assert(row["target"] == "Hello world."[::-1], "reverse-stub works for fa")



ALL_TESTS = [
    test_language_code_mapping,
    test_input_dispatch_text_vs_texts,
    test_auto_detect_source,
    test_document_mode,
    test_engine_selection_nllb,
    test_engine_selection_m2m,
    test_engine_selection_marian,
    test_unknown_target_lang_rejected,
    test_invalid_engine,
    test_invalid_task,
    test_batch_grouping_by_source,
    test_align_task,
    test_default_parameters,
    test_persian_round_trip,
]


def main():
    for t in ALL_TESTS:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
            raise

    print(f"\nasserts passed: {_PASSED}")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
