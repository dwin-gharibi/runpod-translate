# Runpod Translate (NLLB-200 · M2M-100 · MarianMT)

Serverless multilingual translation on RunPod. Defaults to Meta's
[NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M) (No
Language Left Behind, 200+ languages) and additionally supports
[M2M-100](https://huggingface.co/facebook/m2m100_418M) and
[Helsinki-NLP MarianMT](https://huggingface.co/Helsinki-NLP) opus-mt
pairs.

## Features

- Three translation engines selectable per-request: `nllb`, `m2m`, `marian`.
- 200+ target languages via NLLB FLORES-200 codes.
- Batch translation: pass `texts: [...]` and get one row per item.
- Auto source-language detection via `langid` (set `source_lang: "auto"`).
- Document mode: paragraph-aware translation that preserves blank lines.
- Naive sentence alignment task for parallel source/target pairs.
- Per-item error capture: one bad row doesn't fail the batch.
- Model caching keyed by `(model_name, device, dtype)` so warm calls are fast.

## Supported engines

| Engine   | Model(s)                                                                                                                                          | Notes                                                              |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `nllb`   | `facebook/nllb-200-distilled-600M` (default), `facebook/nllb-200-1.3B`, `facebook/nllb-200-distilled-1.3B`, `facebook/nllb-200-3.3B`               | FLORES-200 codes; widest language coverage. Best general default.  |
| `m2m`    | `facebook/m2m100_418M`, `facebook/m2m100_1.2B`                                                                                                    | ISO 639-1 codes; many-to-many without an English pivot.            |
| `marian` | `Helsinki-NLP/opus-mt-{src}-{tgt}` (auto-selected per call)                                                                                       | One small model per pair. Fastest cold start for a known pair.     |

## Language code map (subset)

Short ISO codes accepted on input; they're translated to FLORES-200 for NLLB.

| ISO   | Language            | FLORES-200   |
| ----- | ------------------- | ------------ |
| en    | English             | eng_Latn     |
| fr    | French              | fra_Latn     |
| es    | Spanish             | spa_Latn     |
| de    | German              | deu_Latn     |
| it    | Italian             | ita_Latn     |
| pt    | Portuguese          | por_Latn     |
| nl    | Dutch               | nld_Latn     |
| ru    | Russian             | rus_Cyrl     |
| uk    | Ukrainian           | ukr_Cyrl     |
| pl    | Polish              | pol_Latn     |
| **fa**| **Persian (Farsi)** | **pes_Arab** |
| ar    | Arabic              | arb_Arab     |
| he    | Hebrew              | heb_Hebr     |
| tr    | Turkish             | tur_Latn     |
| ur    | Urdu                | urd_Arab     |
| hi    | Hindi               | hin_Deva     |
| bn    | Bengali             | ben_Beng     |
| ta    | Tamil               | tam_Taml     |
| te    | Telugu              | tel_Telu     |
| zh    | Chinese (Simpl.)    | zho_Hans     |
| zh-tw | Chinese (Trad.)     | zho_Hant     |
| ja    | Japanese            | jpn_Jpan     |
| ko    | Korean              | kor_Hang     |
| vi    | Vietnamese          | vie_Latn     |
| th    | Thai                | tha_Thai     |
| id    | Indonesian          | ind_Latn     |
| sw    | Swahili             | swh_Latn     |
| am    | Amharic             | amh_Ethi     |
| ha    | Hausa               | hau_Latn     |
| yo    | Yoruba              | yor_Latn     |

See `handler.py:FLORES_200` for the full table (60+ languages).

## Input schema

```jsonc
{
  "input": {
    "tasks": ["translate"],               // or any subset of ["translate", "detect", "document", "align"]
    "text":  "single string",             // either text or texts
    "texts": ["batch", "of", "strings"],
    "source_lang": "auto",                // ISO short code or FLORES-200; "auto" enables langid detection
    "target_lang": "fa",                  // required for translate/document
    "engine": "nllb",                     // "nllb" (default), "m2m", or "marian"
    "model":  "facebook/nllb-200-1.3B",   // optional override; must match engine
    "max_length": 512,
    "num_beams": 5,
    "length_penalty": 1.0,
    "device": null,                       // auto-detected; "cuda" or "cpu"
    "dtype":  null,                       // "fp16" (GPU default), "bf16", "fp32"
    "document": "Long text...\n\nWith paragraphs.",  // for the document task
    "sentence_split": false,                          // document: split inside paragraphs too
    "align_source": "...",                            // for the align task
    "align_target": "..."
  }
}
```

## Output schema

```jsonc
{
  "tasks": ["translate"],
  "engine": "nllb",
  "model":  "facebook/nllb-200-distilled-600M",
  "translations": [                         // present when tasks == ["translate"]
    {
      "source": "Hello world.",
      "target": "...",
      "source_lang": "en",
      "target_lang": "fa",
      "source_lang_detected": null,         // set when source_lang was "auto"
      "model": "facebook/nllb-200-distilled-600M",
      "error": "...optional, per-row..."
    }
  ],
  "outputs": {                              // per-task structured output
    "translate": { ... },
    "detect":    { "detections": [{"lang": "en", "confidence": -42.0}] },
    "document":  { "translated_text": "...", "translations": [...], "paragraph_count": 3 },
    "align":     { "alignments": [...], "matched": 3, "counts_equal": true }
  },
  "max_length": 512,
  "num_beams": 5,
  "length_penalty": 1.0
}
```

## Example payloads

### 1. Basic translation (en → fr)

```json
{ "input": { "text": "Hello world.", "source_lang": "en", "target_lang": "fr" } }
```

### 2. Batch translation

```json
{
  "input": {
    "texts": ["Good morning.", "Two coffees please.", "Where is the station?"],
    "source_lang": "en",
    "target_lang": "es"
  }
}
```

### 3. Auto-detect source

```json
{
  "input": {
    "text": "Bonjour, comment allez-vous?",
    "source_lang": "auto",
    "target_lang": "en"
  }
}
```

### 4. Document mode (paragraph-preserving)

```json
{
  "input": {
    "tasks": ["document"],
    "document": "Introduction.\n\nFirst paragraph. With multiple sentences.\n\nSecond paragraph.",
    "source_lang": "en",
    "target_lang": "fa"
  }
}
```

### 5. English to Persian (NLLB 1.3B)

```json
{
  "input": {
    "text": "Knowledge is power.",
    "source_lang": "en",
    "target_lang": "fa",
    "engine": "nllb",
    "model": "facebook/nllb-200-1.3B"
  }
}
```

### 6. M2M-100 (Chinese → English)

```json
{
  "input": {
    "text": "你好，世界",
    "source_lang": "zh",
    "target_lang": "en",
    "engine": "m2m"
  }
}
```

### 7. MarianMT (German → English)

```json
{
  "input": {
    "text": "Guten Morgen, wie geht es Ihnen?",
    "source_lang": "de",
    "target_lang": "en",
    "engine": "marian"
  }
}
```

### 8. Multi-task (translate + detect on the same batch)

```json
{
  "input": {
    "tasks": ["translate", "detect"],
    "texts": ["Hola mundo.", "Bonjour le monde."],
    "source_lang": "auto",
    "target_lang": "en"
  }
}
```

## Engine comparison

| Engine + model                            | Size  | Speed   | Quality   | Best for                                  |
| ----------------------------------------- | ----- | ------- | --------- | ----------------------------------------- |
| `nllb` distilled-600M (default)           | ~2GB  | Fast    | Good      | Most production traffic                   |
| `nllb` distilled-1.3B                     | ~5GB  | Medium  | Better    | Higher-stakes batches                     |
| `nllb` 1.3B (non-distilled)               | ~5GB  | Medium  | Better    | Slightly stronger but slower than distill |
| `nllb` 3.3B                               | ~13GB | Slow    | Best      | When quality > latency                    |
| `m2m` 418M                                | ~2GB  | Fast    | Good      | Many-to-many without English pivot        |
| `m2m` 1.2B                                | ~5GB  | Medium  | Better    | M2M with stronger results                 |
| `marian` opus-mt pair                     | ~300MB| Fastest | Pair-dep. | Hot known pair (e.g. en-de in prod)       |

## Deployment

```bash
# Build (host)
docker build -t runpod-translate .

# Local smoke test (CPU)
python3 test_handler.py

# Deploy via RunPod Hub
runpodctl hub release   # uses .runpod/hub.json + .runpod/tests.json
```

The image base is `nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04`. PyTorch
2.3.1 + cu121 wheels are pinned. The `TRANSLATE_MODEL` env var picks the
default model; it can always be overridden per request via the `model`
field on the input.

### Run locally without Docker (macOS / Apple Silicon)

The pinned cu121 wheels don't build on Apple Silicon. To run the same handler
contract locally, serve `handler.py` behind a small Flask shim — see
[`local_server.py`](./local_server.py). Same payload and response shapes as the
RunPod endpoint (`POST /runsync`, `/run` + `/status/<id>`, `/health`):

```bash
pip install 'transformers>=4.40,<5' torch sentencepiece sacremoses flask flask-cors
python3 local_server.py            # serves on http://127.0.0.1:8000
curl -sS -X POST http://127.0.0.1:8000/runsync \
  -H "Content-Type: application/json" \
  -d '{"input":{"text":"Hello world.","source_lang":"en","target_lang":"th"}}'
```

Note: pin `transformers<5` — the translation pipeline task was removed in 5.x.
`langid` (auto-detect) requires Python ≤3.11; without it, `source_lang: "auto"`
falls back to `"en"` gracefully. First call downloads the model (~2.5 GB for
NLLB-200-distilled-600M) and pays a ~20-30 s cold start; later calls reuse the
in-process model cache.

## Caching

Models are cached in-process per `(model_name, device, dtype)`. The first
call to a new model pays a cold-start; subsequent calls reuse the loaded
weights. Hugging Face downloads live at `HF_HOME=/root/.cache/huggingface`.

## Testing

```bash
python3 test_handler.py
```

The test suite mocks `transformers.pipeline`, `AutoModelForSeq2SeqLM`,
`AutoTokenizer`, `torch`, and `langid` via `sys.modules` injection. The
fake pipeline returns the input reversed (`s[::-1]`) as the "translation",
which gives deterministic, easy-to-eyeball assertions without GPU or any
downloaded models. The suite covers FLORES-200 mapping, input dispatch,
auto-detect, document mode, all three engines, error rejection, and
batch grouping.
