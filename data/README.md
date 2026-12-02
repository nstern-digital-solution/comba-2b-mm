# Data preparation

comba-2b-mm was trained on a **pretokenized** corpus: flat streams of `uint32` token ids in `.bin` shards with per-document
index sidecars. The training loaders (`src/custom_models/permuted_doc_shards.py` and flame's `PretokenizedShards`, added by
`train/flame_mm.patch`) read exactly this format. **The corpus itself is not released** (it mixes a web crawl with
third-party datasets under different licences); this folder contains the code that produced it so the pipeline can be
reproduced on your own data.

## Shard format

```
<name>.bin           raw uint32 little-endian token ids, no header
<name>.index.jsonl   one JSON object per document, in stored order; offsets and lengths are in TOKENS, not bytes
```

```json
{"doc": "<sha or session id>", "offset": 0,    "length": 1096}
{"doc": "<...>",               "offset": 1096, "length": 842}
```

* Document *d* = `np.frombuffer(bytes[offset*4:(offset+length)*4], dtype=np.uint32)`; offsets are contiguous and gap-free.
* Every document ends with `EOT = 0`. `BOS = 9` is not stored (the loaders do not prepend it either).
* Two sidecar spellings exist, and `PermutedDocShards` understands both: `<hex>/index.jsonl` entries carrying a `bin`
  field (the `pretokenize_fast.py --fleet` output, `fleet.py`) and `<name>.index.jsonl` next to a same-named `.bin`
  (the `worker_*.py` output). A loader root is a directory that contains such shards anywhere below it.
* Pass several roots to the trainer as a comma-separated `DATA_ROOTS`. The 2B run used six roots: `dev` (31.25 B tokens,
  mixed web: text, images, audio, video), `dev2/obelics` (11.50 B), `dev2/mls` (1.73 B), `dev2/voxpopuli_asr` (1.00 B),
  `dev2/voxpopuli_s2s` (5.15 B) and `dev2/fleurs` (0.39 B). Exactly **50,351,875,377** tokens were on disk and trained
  (two of the twelve VoxPopuli speech-to-speech shards, about 0.7 B tokens, were never on the training disk).

## Token space (single source of truth: `src/mmcodec/spec.py`)

| range | size | content |
|---|---|---|
| `[0, 131072)` | 131,072 | text: BPE (`assets/tokenizer.json`) + 67 specials; `EOT = 0`, `BOS = 9`, structural tokens reuse `<|reserved_N|>` = id `3 + N` |
| `[131072, 196608)` | 65,536 | image codes (FLUX.2 1D image tokenizer, 1024 codes per image, tail-droppable) |
| `[196608, 200704)` | 4,096 | audio codes (WavTokenizer large-speech, 75 codes/s, 24 kHz) |

```
image  BOI <res token> <quality token> k image-codes EOI     res: 9 sizes {256,512,768}^2; k in {8,16,32,128,1024}
audio  BOA audio-codes EOA                                    text-before-audio = TTS, audio-before-text = ASR (hash-balanced)
video  BOV ... EOV                                            present in `dev` only; not used by the released inference code
```

`assets/quality_levels.json` holds the quality ladder (k values) found by `pretokenizer/calibrate_image.py`; the quality of each
image occurrence was drawn uniformly at random from it at pretokenization time.

## Scripts (`pretokenizer/`)

| script | role |
|---|---|
| `pretokenize.py` | reference single-process pretokenizer: web-document markers `[IMG:sha]`, `[AUDIO:sha]`, `[VIDEO:sha]` -> unified token stream + shards + `index.jsonl` |
| `pretokenize_fast.py` + `fleet.py` | the concurrent, resumable multi-GPU version; `--fleet` makes many nodes claim 2-hex doc prefixes through S3 (source of the `dev` root) |
| `index_obelics.py` | OBELICS -> self-contained docs `{"text", "media": {sha: url}}` (metadata only; images are fetched at tokenization time) |
| `indexers.py` | audio-dataset document construction (Common Voice / VoxPopuli / CoVoST style); stable STT/TTS direction hashing |
| `worker_stream.py` | OBELICS shards -> `dev2/obelics` tokens (producer threads + GPU consumer) |
| `worker_audio.py` | MLS, VoxPopuli-ASR, FLEURS -> `dev2/{mls,voxpopuli_asr,fleurs}` |
| `worker_s2s.py` | VoxPopuli speech-to-speech (n-way interpretation hubs) -> `dev2/voxpopuli_s2s` |
| `stage_voxpopuli_s2s.py` | earlier staging variant for the S2S data (superseded by `worker_s2s.py`) |
| `calibrate_image.py` | rate-distortion sweep that picks the quality ladder |
| `verify_decode.py` | decode a shard slice back to media as a sanity check |
| `setup_workdir.sh` | builds the flat working directory the scripts expect (symlinks into `src/` and `assets/`) |

All of them read S3 credentials from the environment (`S3_ENDPOINT`, `S3_BUCKET`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`);
nothing is hard-coded. Run them in a region close to your bucket.

## Not included

* The web crawler that produced the raw `dev/docs` corpus (a separate project) and the raw data.
* The scripts that computed the exact per-root token census (`census_datamix` style); `50,351,875,377` is the recorded total.
* The pretokenizer was developed in its own repository; this folder is a copy of the scripts as they ran, with the S3
  endpoint, bucket and key-file defaults removed (see `CHANGES` in the top-level README).

## Third-party datasets used by the `dev2` roots

OBELICS (HuggingFaceM4/OBELICS), Multilingual LibriSpeech (MLS), VoxPopuli (ASR and S2S) and FLEURS. Check each dataset's
own licence before reusing data derived from it.
