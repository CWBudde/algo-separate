# PLAN

Roadmap for `algo-separate`. This file lists open work only. Each checkbox is
one pull request and is written to be picked up by a headless session
(ccbatch): the task text is the whole first paragraph of the item, so it stays
self-contained. Everything technical refers to
[docs/port-spec.md](docs/port-spec.md).

When an item is done, tick it and append a one-line note: what was covered, the
resulting numbers (tolerances reached, benchmark figures), and any deliberate
gap.

## Dependencies and sequencing

```
B1: 1.1, 1.2, 1.3          (independent, run in parallel; 1.3 needs only algo-tensor v0.5.0)
    1.1's mirror upload waits for the user's licence decision (see 1.1)
B2: 2.1                    (needs 1.2)
    2.2, 2.3               (need 1.2 and algo-tensor v0.6.0, its Phase 3: GroupNorm, GELU/GLU,
                            cross-attention, safetensors)
    2.4                    (needs 2.2, 2.3 and 1.1's converter)
    2.5                    (needs 2.1 and 2.4)
B3: 3.1                    (needs B2 and 1.1's published mirror)
P:  4.1, 4.2               (optional, after 3.1; driven by 1.3's numbers)
→ tag v0.1.0, then the editor integrates it (algo-audio-editor PLAN Phase 36)
```

## Phase 1: Foundations (B1)

- [ ] 1.1 `weights` — Convert Meta's `htdemucs` checkpoint into a byte-reproducible safetensors file and prepare its mirror. Create `scripts/weights/` as a `uv` project with exact pins (Python 3.12, numpy; **no torch**). Its `convert.py`, run via a new `just weights` recipe:
  - downloads `https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th` into a cache and verifies size 84,141,911 and SHA-256 `8726e21a…faa8b4` (docs/port-spec.md header);
  - reads `archive/data.pkl` with a restricted `pickle.Unpickler` whose `find_class` admits only `collections.OrderedDict`, `fractions.Fraction` and `torch._utils._rebuild_tensor_v2` (returned as a plain tuple) and stubs everything else, so no checkpoint code ever runs;
  - checks the `kwargs` against port-spec §1 and fails on any difference;
  - copies each of the 533 `torch.HalfStorage` tensors from `archive/data/<key>` (contiguous, offset 0; assert it) into a safetensors file `htdemucs-955717e8.safetensors` with dtype `F16`, upstream state-dict names, the header keys sorted, and metadata `{"source_sha256", "demucs_version": "4.0.1", "segment": "39/5", "sources": "drums,bass,other,vocals"}`.
  - Two runs must give identical bytes; record the output SHA-256 and size in `scripts/weights/README.md`. Add a Go test in a new `internal/weights` package that opens the file through `github.com/cwbudde/algo-tensor/safetensors` (algo-tensor PLAN 3.4, once tagged; until then the test is skipped with a TODO naming the item) and checks every name and shape against a manifest generated from port-spec §3–§4 (533 tensors, 41,984,456 parameters). The test is opt-in through `ALGO_SEPARATE_WEIGHTS`.
  - **Licence gate.** Write `docs/weights-licence.md` with what is known:
    - Demucs is MIT ("Demucs is released under the MIT license", README §License), and the weights carry no separate licence statement.
    - The weights were trained on MUSDB18-HQ plus 800 further songs (README). MUSDB18 is distributed for non-commercial research.
    - Meta serves the file without CORS headers, so browsers need a mirror.
  - Then stop and ask the user to decide whether a mirror may be published and where: proposed is a Hugging Face model repository under the user's account, pinned by commit revision, the same pattern go-pocket-tts' catalog uses for Kyutai's weights. Publishing is outward-facing, so do not create or upload anything without that decision. After approval:
    - upload the file;
    - record the pinned revision URL, size and SHA-256 in `catalog/catalog.json`, the embedded catalog of item 3.1, created here as data only;
    - state the decision in this item's done note.
- [ ] 1.2 `fixtures` — Create the golden-data generator `scripts/fixtures/` as a `uv` project, run via `just fixtures`. Pin exact versions: demucs 4.0.1 (sdist SHA-256 in port-spec), torch and torchaudio CPU builds, numpy and einops, plus a `uv.lock`. It loads the real checkpoint with demucs' own `get_model("htdemucs")` from a local file verified against port-spec's SHA-256. This is the only place upstream code runs. It writes two fixture kinds (port-spec §6) as little-endian `.f32` files (gzip where it helps) plus one `manifest.json` per case: shapes, dtypes, options and versions.
  - (a) **Module fixtures.** Seeded random weights at reduced sizes run every upstream module class on full inputs and outputs:
    - `HEncLayer` and `HDecLayer`, frequency and time, each with DConv;
    - `DConv` alone;
    - `ScaledEmbedding`;
    - `create_sin_embedding` and `create_2d_sin_embedding`;
    - `MyTransformerEncoderLayer` and `CrossTransformerEncoderLayer` with `norm_first`, `norm_out` and `layer_scale`;
    - `CrossTransformerEncoder` (width 32, 4 heads, 3×8 and 12 tokens);
    - `_spec`/`_ispec` on a real-length signal;
    - `apply_model` with a tiny stand-in model, to pin the chunking, centred padding and weighting of port-spec §5.3 on a 3-chunk input.
  - (b) **Model fixtures** with the real weights on two deterministic synthetic stereo clips at 44.1 kHz. Clip A is 2.0 s (one chunk); clip B is 6.5 s (two overlapping chunks). Both are mixes of a drum-like noise-burst pattern, a bass line, a chord pad and a formant "voice". Dump for clip A:
    - the `_spec` output;
    - every encoder, transformer and decoder stage output, as a strided sample (a prime stride with a recorded offset) to stay small;
    - the full final stems.
  - For clip B, dump the full vocals stem plus strided samples of the other stems. Run with `shifts=0` and `split=True` (the stand-in for upstream's random default is documented in port-spec §5.5). Also dump the track-normalisation statistics of `separate.py` (§5.2).
  - Keep `testdata/fixtures` under about 12 MB. Add the Go loader `internal/fixture`, with tests that load every file and check shapes and SHA-256s natively and under `just test-wasm`. Document regeneration and the size decisions in `scripts/fixtures/README.md`. Regeneration must be byte-identical; record any upstream behaviour that differs from port-spec in port-spec, in the same PR.
- [ ] 1.3 `feasibility` — Measure, before the port starts, whether HTDemucs is usable in the editor's single-threaded js/wasm worker. Use `github.com/cwbudde/algo-tensor` v0.5.0 at the exact shapes of port-spec §3–§4 with random weights (no parity). Write `internal/bench/segment_bench_test.go` with:
  - the `encoder.0`, `encoder.3`, `decoder.0` and `decoder.3` convolutions (the [8,1] layers as Conv1D over frequency with time folded into the batch, the 3×3 rewrites as Conv2D);
  - one time-branch layer;
  - one frequency self-attention layer (2688 tokens, 512 wide, 8 heads, per-head attention);
  - one cross layer (2688 × 1344);
  - the feed-forward.
  - Extrapolate a full segment from the per-part MACs in port-spec §8. Missing ops (GroupNorm, GELU, GLU) may be naive Go here, since they are a small share. Measure natively (`-tags purego` and with SIMD) and under js/wasm in Node, plus peak RSS / wasm memory. Write `docs/benchmarks/<date>-feasibility.md` with:
    - GMAC/s per part, the extrapolated seconds per segment and the realtime factor at overlap 0.25;
    - memory;
    - a recommendation for the editor, chosen among: (a) one wasm worker is acceptable with progress and cancel; (b) N parallel workers, each with its own 168 MB of weights, at the measured memory cost; (c) Electron runs separation through the native `aae` binary, and the browser accepts the slow path or offers export-only.
  - State the recommendation and its numbers in this item's done note; algo-audio-editor Phase 36 reads it.

## Phase 2: Port (B2)

- [ ] 2.1 `stft` — Implement port-spec §2 in package `htdemucs`: `_spec` (two reflect paddings, `torch.stft` with periodic Hann, `normalized=True`, reflect centring, Nyquist bin dropped, frames `[2, 2+le)`), the CaC channel layout (§2.2), the input normalisation with unbiased std and epsilon on the std (§2.3), and `_mask` plus `_ispec` (§2.4). Build on `github.com/cwbudde/algo-dsp/dsp/stft` at its latest tag (no pseudo-versions). Reconcile its `ceil(n/hop)` frame count with torch's `n/hop + 1` explicitly, and test the trailing frame. If algo-dsp cannot reproduce torch within tolerance, fix it upstream in algo-dsp with tests and a tag rather than copying DSP here (AGENTS.md rule 6), and say so in the PR. Parity: the 1.2 `_spec`/`_ispec` fixtures and the clip A `_spec` output, at port-spec §6 tolerances. Make the front and back end resumable in bounded units, a few frames per step. Benchmarks natively and under js/wasm.
- [ ] 2.2 `encoder-decoder` — Implement the convolutional branches of port-spec §3 in package `htdemucs`, on `github.com/cwbudde/algo-tensor` v0.6.0 (its Phase 3 adds GroupNorm, exact GELU and GLU; use its decision item 3.5 on folding the [8,1] layers):
  - `HEncLayer` and `HDecLayer` for frequency and time, with the right zero padding of time inputs and the `conv_tr` crops;
  - `DConv` with dilations 1 and 2, `GroupNorm(1, n)` and LayerScale, run along time with frequency folded into the batch;
  - the frequency embedding after `encoder.0`, with `10 * W` then `* 0.2` in float32;
  - the 3×3 decoder rewrites as true 2D convolutions.
  - Convert PyTorch layouts once at load: `[out, in, k…]` for convolutions, `[in, out, k…]` for transposed ones. Weights come in through a small `weightSource` interface keyed by upstream state-dict names, so the module fixtures of 1.2 (random weights) and the real file (2.4) feed the same code. Parity: every module fixture at port-spec §6, natively and under js/wasm. Each layer exposes a row-steppable forward (output rows or frequency bins per step) with zero allocations after setup. Benchmark every layer shape of §3.1.
- [ ] 2.3 `transformer` — Implement port-spec §4 in package `htdemucs`:
  - the bottom 1×1 convolutions with their `(f t)` layout;
  - the token layouts `(t1 fr)`;
  - `LayerNorm` input norms;
  - the 1D (`half_dim - 1` quirk) and 2D sinusoidal embeddings in float32, precomputed once per shape;
  - the norm-first self-attention and cross-attention layers with LayerScale, an exact-GELU feed-forward (`Linear` → GELU → `Linear`; algo-tensor's `ops.MLP` uses SiLU and does not fit);
  - the sequence-wide `norm_out` GroupNorm(1);
  - the alternating layer schedule in which both cross layers read the pre-layer state of the other branch.
  - Use algo-tensor v0.6.0's non-causal attention and its MultiheadAttention helper if item 3.3 added one. Compute attention per head or in query blocks so the score matrix stays bounded (§4.6). Parity: the 1.2 transformer module fixtures, natively and under js/wasm. Make each layer resumable in bounded units (projection row blocks, one head or query block of attention, feed-forward row blocks). Benchmark at 2688/1344 tokens and record GMAC/s against 1.3's estimate.
- [ ] 2.4 `model` — Assemble `htdemucs.Model`:
  - `Load` reads the converted safetensors (item 1.1) through `github.com/cwbudde/algo-tensor/safetensors`, F16 to float32, checking every name and shape against the manifest.
  - `Model.Forward(mix [2][]float32 of 343980 samples) (stems [4][2][]float32, err error)` runs one segment: §2 front end, both encoders (§3), bottom convolutions and transformer (§4), both decoders, de-normalisation and the sum of the time and frequency branches (§5.4).
  - A resumable `ForwardJob` advances layer by layer and row block by row block with every step bounded (target ≤ 5 ms native on an Apple M-series or comparable laptop; report the wasm figure). It is bit-identical to `Forward` for any step size. It reuses all activation buffers (zero allocations after the first segment). Peak memory is measured and reported.
  - Parity, opt-in through `ALGO_SEPARATE_WEIGHTS`: the strided stage samples and final stems of clip A (1.2) at port-spec §6. Benchmarks: a full segment natively (one and several algo-tensor workers) and under js/wasm, plus the largest single step. Record them in `docs/benchmarks/` with date, CPU, Go version and method, compared with 1.3.
- [ ] 2.5 `apply` — Implement port-spec §5 as `htdemucs.Job`:
  - channel conversion: mono duplicated, more than two channels rejected with an error (the caller chooses), §5.1;
  - the whole-track normalisation with unbiased std, computed in a first bounded pass, and the silent-track deviation of port-spec §7.2;
  - `apply_model` with `split`: offsets at stride 257,985, centred chunk padding from real neighbouring samples, `center_trim`, the float32 triangle weight with `transition_power`, the weighted overlap-add and the final division, all in upstream's order;
  - opt-in `Shifts` with an explicit `Seed` (port-spec §5.5).
  - The `Job` accepts a stem selection, so a caller that needs only one stem or "all but one" (§5.6) keeps only those accumulators. Parity, opt-in: clip B end to end (two chunks) at port-spec §6, and the 1.2 stand-in `apply_model` fixture without weights. Tests: chunk boundaries, inputs shorter than one segment, exactly one stride, determinism across step sizes and worker counts, cancellation.

## Phase 3: Public API (B3)

- [ ] 3.1 `api` — Assemble the public API and tag v0.1.0.
  - `htdemucs.Options`: `Overlap` (default 0.25), `Shifts`, `Seed`, `Stems` (a subset), `Mode` (`All`, `Isolate`, `Remove`; Remove sums the other stems as in port-spec §5.6).
  - `Separate(ctx, model, planar [][]float32, sampleRate float64, opts) (*Result, error)`. Input at any rate is resampled to 44,100 Hz with `github.com/cwbudde/algo-dsp/dsp/resample`, and output is resampled back to the input rate.
  - `NewJob(...)` with `Step() (done bool, err error)`, `Progress() (done, total int)` (in model steps, so progress moves smoothly), `Result()` and `Close()`.
  - Package `catalog`: the embedded `catalog.json` of 1.1 (model id, display name, stems, URL at a pinned revision, size, SHA-256, licence text and credit) and `Download(ctx, entry, dir)` with streamed size and SHA-256 verification, temp-file-then-rename and resume-safe behaviour. It mirrors go-pocket-tts' `download` package, which the editor's `aae speech download` uses.
  - `cmd/algo-separate`: WAV in via `github.com/cwbudde/wav`, one float WAV per stem in `--out-dir`, flags for every option, `--model-dir`, `download` and `list` subcommands.
  - Tests: end to end on the fixture clips (opt-in), a 48 kHz input checked by SNR, context cancellation, `Job` vs `Separate` equivalence, catalog verification failures (size, hash, truncated file). Update the README with usage and `Example`s, write the CHANGELOG section for v0.1.0, and record native and wasm realtime factors in `docs/benchmarks/`. Tag with `just tag-release v0.1.0`.

## Phase 4: Performance (P, optional)

- [ ] 4.1 `parallel-segments` — If 1.3 and 2.4 show one wasm worker is too slow, let a caller run segments on several independent `Model` instances and merge the overlap-add exactly as one `Job` would. The result must be bit-identical to sequential processing: each chunk's output is independent, and the accumulation stays in offset order. Document the memory per instance. The editor can then use N `separate.wasm` workers.
- [ ] 4.2 `half-weights` — Keep the weights as float16 in memory (84 MB instead of 168 MB) and widen per layer into a reused scratch buffer, if 2.4's memory figures show the browser needs it. Measure the speed cost; output must stay bit-identical, since widening F16 to float32 is exact.

## Later (not planned)

`htdemucs_6s` (6 stems: adds guitar and piano; same architecture, other weights), `htdemucs_ft` (a bag of four fine-tuned models, 4× the cost), Wiener filtering, and the older Demucs v2/v3 models (LSTM-based).
