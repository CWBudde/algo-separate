# algo-separate

Pure-Go music source separation. A stereo mix goes in; drums, bass, other and
vocals come out. The first model is a faithful port of Meta's
[Demucs](https://github.com/facebookresearch/demucs) v4 (Hybrid Transformer
Demucs, the pretrained `htdemucs` checkpoint). It runs natively and under
`GOOS=js GOARCH=wasm` without Python or PyTorch, on the float32 kernels of
[algo-tensor](https://github.com/cwbudde/algo-tensor) and the STFT of
[algo-dsp](https://github.com/cwbudde/algo-dsp).

> **Status: planning.** Nothing is implemented yet. The roadmap is in
> [PLAN.md](PLAN.md), and the behaviour the port has to reproduce is in
> [docs/port-spec.md](docs/port-spec.md).

Its first consumer is
[algo-audio-editor](https://github.com/cwbudde/algo-audio-editor) (Phase 36,
Stem Separation). There it isolates or removes a stem in the browser, in
Electron, in the `aae` CLI and through the MCP server.

## Model weights

The weights are not embedded. `htdemucs` has 41,984,456 parameters, stored by
Meta as float16 (84 MB). They are converted once, reproducibly, from Meta's
checkpoint into a safetensors file that is downloaded at run time and checked
against a pinned SHA-256 (PLAN item 1.1). The licence review of the weights
comes before any mirror is published.

## Licence

MIT, like Demucs. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
