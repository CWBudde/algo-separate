# AGENTS.md

Guidance for coding agents (Claude Code and others) working in this repository.

## Project overview

`algo-separate` is a pure-Go library for music source separation: a stereo mix
in, stems out. The first model is a faithful port of Meta's
[Demucs](https://github.com/facebookresearch/demucs) v4, the pretrained
Hybrid Transformer model `htdemucs` (MIT). It runs natively and under
`GOOS=js GOARCH=wasm` without any Python or PyTorch runtime. Its first consumer
is [algo-audio-editor](https://github.com/cwbudde/algo-audio-editor), which
runs it in a lazily loaded `separate.wasm` worker and natively in `aae` and
`aae-mcp` (its PLAN Phase 36).

**Module**: `github.com/cwbudde/algo-separate`

The roadmap and its state live in [PLAN.md](PLAN.md). What the port must
reproduce, with every constant, shape and upstream quirk, is in
[docs/port-spec.md](docs/port-spec.md). Read it before touching `htdemucs`.

## Layout (target)

| Path                 | What                                                                                 |
| -------------------- | ------------------------------------------------------------------------------------ |
| `htdemucs/`          | Model: weight loading, STFT front and back end, encoder/decoder, cross-transformer   |
| `htdemucs/apply.go`  | `apply_model`: track normalisation, segmenting, overlap-add, resumable `Job`         |
| `catalog/`           | Embedded model catalog (URL, pinned revision, size, SHA-256) and a verified download |
| `cmd/algo-separate/` | CLI: WAV in, one WAV per stem out                                                    |
| `internal/fixture/`  | Loader for the golden fixtures in `testdata/`                                        |
| `scripts/weights/`   | Pinned `uv` project: `.th` checkpoint → byte-reproducible safetensors (no torch)     |
| `scripts/fixtures/`  | Pinned `uv` project that produces golden data from upstream Python                   |
| `docs/benchmarks/`   | Dated benchmark evidence                                                             |

## Commands

```bash
just test         # go test ./...
just lint         # golangci-lint
just fmt          # treefmt: gofumpt, gci, shfmt, prettier
just wasm-check   # GOOS=js GOARCH=wasm build + vet
just test-wasm    # tests under js/wasm in Node
just bench        # benchmarks
just fixtures     # regenerate golden data (needs uv; never in tests)
just ci           # everything CI runs
```

## Rules

1. **Upstream Python is the reference.** Port behaviour verbatim, including
   quirks such as the unbiased standard deviations, the two reflect paddings
   around the STFT and the centred chunk padding in `apply_model`. Write each
   quirk down where it is implemented and in `docs/port-spec.md`. If upstream
   and the spec disagree, upstream wins: fix the spec in the same PR.
2. **Parity is tested against committed fixtures.** Go tests never run Python
   and never download weights. Tests that need the real weights are opt-in
   through `ALGO_SEPARATE_WEIGHTS=<path>` and skip without it; CI provides it
   from a cached download. Use the tolerances of `docs/port-spec.md` §6. Do not
   loosen a tolerance to make a test pass; find the divergence.
3. **Deterministic output.** Upstream's CLI defaults to one random time shift
   (`--shifts 1`). The port runs with shifts = 0 unless a caller asks for
   shifts and passes a seed. The same input, options and weights give the same
   bits on one platform.
4. **Everything must build for js/wasm.** No cgo, no `unsafe` tricks that break
   wasm, no OS-specific code outside `cmd/`.
5. **Bounded work per step.** The editor drives separation from a worker that
   must stay cancellable, and the CLI and MCP server cancel through a context.
   One segment is about 168 GMAC (port-spec §8), so a `Job` steps through
   layers and row blocks, never a whole segment at once. Guard the unit cost
   with benchmarks.
6. **Generic code goes upstream.** STFT/iSTFT and resampling come from
   `github.com/cwbudde/algo-dsp`. Tensor ops (GroupNorm, GELU, GLU, attention,
   convolutions) and the safetensors reader come from
   `github.com/cwbudde/algo-tensor` (its PLAN Phase 3). Model-specific code
   (graph, weight names, `apply_model`) stays here.
7. **Memory is a budget.** The model weighs 168 MB as float32. Activations per
   segment and the output accumulators are sized up front and reused; a caller
   can request only the stems it needs.

## Conventions

- Concrete constructors with functional options: `New…(…, opts ...Option) (*T, error)`.
- Errors are wrapped as `fmt.Errorf("pkg: context: %w", err)`.
- Use table-driven tests, golden vectors and runnable `Example`s for every
  exported symbol.
- Files stay under 1500 lines (revive `file-length-limit`).
- Conventional commits; technical writing in English.
- PLAN.md holds open work. When an item is done, tick it and add a one-line note
  (what was covered, numbers, deliberate gaps).
- Benchmark numbers in docs come from real runs, with date, CPU and method.

## Licensing

The repository is MIT because it is a derivative of Demucs (MIT, © Meta
Platforms, Inc. and affiliates). Keep both copyright lines in `LICENSE` and
keep `NOTICE` current. Meta's checkpoint and any converted weights are never
committed; only their URLs and hashes are.

## Releasing, and not drifting

This module is part of the `github.com/cwbudde/algo-*` family and follows its
anti-drift rules (the history behind them is in algo-dsp's AGENTS.md):

```bash
just check-deps        # all github.com/cwbudde/* deps at their latest tags?
just check-unreleased  # untagged work piling up on main?
just tag-release vX.Y.Z  # the only way to tag; runs scripts/release-guard.sh
```

- Tag finished work promptly; consumers cannot take untagged work.
- Keep siblings at their latest tags, or write down in PLAN.md why a bump is
  deferred.
- Any incompatible API change needs a **minor** bump, even on v0.x. Describe it
  in CHANGELOG.md as old signature → new signature → call-site rewrite.
- Releases flow up the graph. Never pin pseudo-versions:

```
algo-fft ──→ algo-dsp ───┐
algo-tensor ─────────────┼─→ algo-separate ──→ algo-audio-editor
wav ─────────────────────┘
```
