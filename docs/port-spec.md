# HTDemucs port specification

This document pins what the Go port of
[facebookresearch/demucs](https://github.com/facebookresearch/demucs) has to
reproduce. The reference is **demucs 4.0.1** from PyPI
(`demucs-4.0.1.tar.gz`, SHA-256
`e45a5a788bae79767c37bbf6e69aae03862ddcca05550fb79b926346a177d713`), and the
model is the pretrained `htdemucs` checkpoint:

| Field      | Value                                                                                |
| ---------- | ------------------------------------------------------------------------------------ |
| URL        | `https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th`      |
| Size       | 84,141,911 bytes (`Last-Modified: Wed, 26 Oct 2022 12:36:24 GMT`)                    |
| SHA-256    | `8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4`                   |
| Format     | PyTorch zip: `archive/data.pkl` plus 533 raw storages; `torch.HalfStorage` (float16) |
| Parameters | 41,984,456 in 533 tensors                                                            |
| CORS       | none, so browsers cannot fetch it directly (PLAN 1.1 mirrors a converted file)       |

The file name ends in the first 8 hex digits of its SHA-256; upstream checks
that prefix (`repo.py` `check_checksum`).

**The upstream source wins.** The facts below were extracted from the 4.0.1
source and from disassembling `data.pkl` without executing it. Before you
implement a section, read the cited upstream file. If it disagrees with this
document, follow upstream, fix this document in the same PR, and say so in the
PR body.

Upstream files, all under `demucs/` in the sdist:

- `htdemucs.py`: `HTDemucs` (`_spec`, `_ispec`, `_magnitude`, `_mask`, `forward`)
- `hdemucs.py`: `pad1d`, `ScaledEmbedding`, `HEncLayer`, `HDecLayer`
- `demucs.py`: `DConv`
- `transformer.py`: sinusoidal embeddings, `LayerScale`, `MyGroupNorm`,
  `MyTransformerEncoderLayer`, `CrossTransformerEncoderLayer`,
  `CrossTransformerEncoder`
- `spec.py`: `spectro`, `ispectro` (`torch.stft`/`torch.istft` wrappers)
- `apply.py`: `TensorChunk`, `apply_model`
- `separate.py`: track normalisation, `--two-stems`
- `audio.py`: `convert_audio_channels`; `utils.py`: `center_trim`
- `states.py`: checkpoint layout (`klass`, `args`, `kwargs`, `state`)

## 1. Constants

The constructor arguments are not in `remote/htdemucs.yaml` (it only names the
signature `955717e8`). They are stored in the checkpoint's `kwargs` and differ
from the `HTDemucs.__init__` defaults in places (marked ★).

| Argument                                    | Value                        | Note                                                     |
| ------------------------------------------- | ---------------------------- | -------------------------------------------------------- |
| `sources`                                   | `drums, bass, other, vocals` | Output order; index 3 is vocals                          |
| `audio_channels`                            | 2                            |                                                          |
| `samplerate`                                | 44100                        |                                                          |
| `segment` ★                                 | `Fraction(39, 5)` = 7.8 s    | Training length `int(7.8*44100)` = **343,980** samples   |
| `use_train_segment`                         | True (default)               | Every forward runs on exactly 343,980 samples            |
| `channels`, `growth`                        | 48, 2                        | Encoder widths 48, 96, 192, 384                          |
| `nfft`                                      | 4096                         | `hop_length = nfft // 4` = 1024                          |
| `cac`                                       | True                         | Complex as channels; no Wiener filter (`wiener_iters` 0) |
| `depth`                                     | 4                            |                                                          |
| `rewrite`                                   | True                         |                                                          |
| `multi_freqs`                               | `[]`                         | No `MultiWrap`                                           |
| `freq_emb`, `emb_scale`                     | 0.2, 10                      | `emb_smooth` only affects initialisation                 |
| `kernel_size`, `stride`                     | 8, 4                         | `time_stride` 2 is unused (no layer reaches 1 bin)       |
| `context`, `context_enc`                    | 1, 0                         | Decoder rewrite kernel 3, encoder rewrite kernel 1       |
| `norm_starts`                               | 4                            | `depth` is 4, so **no GroupNorm in any HEnc/HDec layer** |
| `dconv_mode` ★                              | 3                            | DConv in encoder **and** decoder                         |
| `dconv_depth`, `dconv_comp`                 | 2, 8                         |                                                          |
| `bottom_channels` ★                         | 512                          | 1×1 convs 384 → 512 → 384 around the transformer         |
| `t_layers`, `t_heads`                       | 5, 8                         | Head dimension 64                                        |
| `t_hidden_scale`                            | 4.0                          | Feed-forward width 2048                                  |
| `t_emb`                                     | `"sin"`                      | `t_sin_random_shift` 0, so no randomness                 |
| `t_max_period`                              | 10000.0                      |                                                          |
| `t_norm_in`, `t_norm_first`, `t_norm_out`   | True, True, True             |                                                          |
| `t_group_norm`, `t_norm_in_group`           | False, False                 | Inner norms are `LayerNorm`                              |
| `t_layer_scale`, `t_gelu`                   | True, True                   |                                                          |
| `t_cross_first`                             | False                        | Layers 0, 2, 4 self-attention; 1, 3 cross-attention      |
| `t_sparse_self_attn`, `t_sparse_cross_attn` | False, False                 | Dense attention                                          |
| `t_dropout` ★                               | 0.02                         | Inactive in eval mode                                    |

Unused at inference: `t_weight_decay`, `t_lr`, every `t_cape_*` and sparse
mask argument, and `rescale` (initialisation only).

## 2. Spectrogram front and back end (`htdemucs.py`, `spec.py`)

### 2.1 `_spec`

For an input `x` of shape `[B, 2, L]` with `L = 343980`:

1. `le = ceil(L / 1024)` = 336.
2. `pad = 1024 // 2 * 3` = 1536. Reflect-pad by `(1536, 1536 + le*1024 - L)` =
   `(1536, 1620)` with `pad1d`. It inserts zeros first only when the input is
   shorter than the padding, which never happens for 343,980 samples. The
   result is 347,136 = 339 × 1024 samples long.
3. `spectro` calls `torch.stft` with:
   - `n_fft=4096`, `hop=1024`, `win_length=4096`;
   - `window=hann_window(4096)` (periodic);
   - `normalized=True`, which scales by `1/sqrt(4096)`;
   - `center=True` with `pad_mode="reflect"`, which pads 2048 more on each side;
   - `return_complex=True`.

   That gives `1 + 347136 // 1024` = **340 frames** of 2049 bins.

4. Drop the last (Nyquist) bin: 2048 bins. Assert 340 frames = `le + 4`, then
   keep frames `[2, 2 + le)`: **`z` is `[B, 2, 2048, 336]` complex**.

**algo-dsp.** `dsp/stft` supports reflect centring (`PadReflect`, torch
semantics) and `WithNormalized`. Its `FrameCount` is `ceil(n/hop)` (339 here)
where torch has `n/hop + 1` (340); `FrameInto` accepts the extra trailing
frame. Item 2.1 reconciles this explicitly and tests frame 339 against torch.
Only the 336 frames `[2, 338)` are used, so the port may compute just those.

### 2.2 `_magnitude` (CaC)

`view_as_real(z).permute(0, 1, 4, 2, 3).reshape(B, 4, 2048, 336)`: channel
`2*c + k` holds audio channel `c`, real (`k = 0`) or imaginary (`k = 1`). So
the order is `[L.re, L.im, R.re, R.im]`.

### 2.3 Input normalisation inside `forward`

- Frequency branch: `x = (mag - mean) / (1e-5 + std)`, mean and std over
  `(C, F, T)` per batch item. **`std` is torch's default unbiased estimate
  (divide by N − 1)**, and the epsilon is added to the standard deviation, not
  the variance.
- Time branch: the same on the raw mix, `xt = (mix - meant) / (1e-5 + stdt)`
  over `(C, L)`.
- Both statistics are kept to undo the normalisation at the output (§5.4).

### 2.4 `_mask` and `_ispec`

- `_mask` with `cac`: the decoder output `[B, 16, 2048, 336]` is viewed as
  `[B, S=4, C=2, 2, 2048, 336]` and turned into complex numbers with the last
  pair as (real, imag). Same channel order as §2.2, per source.
- `_ispec(z, length=343980)`:
  1. Pad one zero bin at the top, giving 2049 bins.
  2. Pad 2 zero frames on each side, giving 340 frames.
  3. Call `torch.istft(n_fft=4096, hop=1024, window=hann(4096),
normalized=True, center=True, length=le)` with
     `le = 1024 * ceil(343980/1024) + 2*1536` = 347,136.
  4. Crop `[1536, 1536 + 343980)`.

## 3. Encoder and decoder (`hdemucs.py`, `demucs.py`)

### 3.1 Shapes for one segment

Batch 1, `L = 343980`. Frequency layers convolve along F with kernel `[8, 1]`,
stride `[4, 1]` and padding `[2, 0]` (`pad = kernel_size // 4`), so T stays 336. Time layers pad their input on the right with zeros to a multiple of 4,
then apply `Conv1d(k=8, s=4, p=2)`.

| Layer        | Input               | Output          | Weights (`state` key prefix)                     |
| ------------ | ------------------- | --------------- | ------------------------------------------------ |
| `encoder.0`  | 4 × 2048 × 336      | 48 × 512 × 336  | `conv` (48,4,8,1), `rewrite` (96,48,1,1)         |
| `encoder.1`  | 48 × 512 × 336      | 96 × 128 × 336  | `conv` (96,48,8,1), `rewrite` (192,96,1,1)       |
| `encoder.2`  | 96 × 128 × 336      | 192 × 32 × 336  | `conv` (192,96,8,1), `rewrite` (384,192,1,1)     |
| `encoder.3`  | 192 × 32 × 336      | 384 × 8 × 336   | `conv` (384,192,8,1), `rewrite` (768,384,1,1)    |
| `tencoder.0` | 2 × 343980          | 48 × 85995      | `conv` (48,2,8), `rewrite` (96,48,1)             |
| `tencoder.1` | 48 × 85995 (→85996) | 96 × 21499      | `conv` (96,48,8), `rewrite` (192,96,1)           |
| `tencoder.2` | 96 × 21499 (→21500) | 192 × 5375      | `conv` (192,96,8), `rewrite` (384,192,1)         |
| `tencoder.3` | 192 × 5375 (→5376)  | 384 × 1344      | `conv` (384,192,8), `rewrite` (768,384,1)        |
| `decoder.0`  | 384 × 8 × 336       | 192 × 32 × 336  | `rewrite` (768,384,3,3), `conv_tr` (384,192,8,1) |
| `decoder.1`  | 192 × 32 × 336      | 96 × 128 × 336  | `rewrite` (384,192,3,3), `conv_tr` (192,96,8,1)  |
| `decoder.2`  | 96 × 128 × 336      | 48 × 512 × 336  | `rewrite` (192,96,3,3), `conv_tr` (96,48,8,1)    |
| `decoder.3`  | 48 × 512 × 336      | 16 × 2048 × 336 | `rewrite` (96,48,3,3), `conv_tr` (48,16,8,1)     |
| `tdecoder.0` | 384 × 1344          | 192 × 5375      | `rewrite` (768,384,3), `conv_tr` (384,192,8)     |
| `tdecoder.1` | 192 × 5375          | 96 × 21499      | `rewrite` (384,192,3), `conv_tr` (192,96,8)      |
| `tdecoder.2` | 96 × 21499          | 48 × 85995      | `rewrite` (192,96,3), `conv_tr` (96,48,8)        |
| `tdecoder.3` | 48 × 85995          | 8 × 343980      | `rewrite` (96,48,3), `conv_tr` (48,8,8)          |

Every layer also has `dconv.layers.{0,1}.*` (§3.4).

- PyTorch weight layouts: `Conv1d`/`Conv2d` weights are `[out, in, k…]`;
  `ConvTranspose1d`/`2d` weights are `[in, out, k…]`.
- All tensors have a bias.
- No layer has `norm1`/`norm2` parameters (`norm_starts = 4`).

The four frequency layers never reach a single bin (2048 → 8), so no time
layer is `empty`. The branches are therefore **never merged by `inject`**;
they only exchange information in the cross-transformer. `MultiWrap`,
`inject` and the `empty` paths are dead code for this checkpoint.

### 3.2 `HEncLayer.forward`

1. Time layers only: right-pad with zeros to a multiple of the stride.
2. `y = conv(x)`.
3. `y = gelu(norm1(y))`, where `norm1` is the identity.
4. DConv (§3.4). For frequency layers the frequency axis is folded into the
   batch: `[B, C, F, T] → [B*F, C, T]`, DConv runs **along time**, then the
   shape is restored.
5. `z = glu(rewrite(y), dim=1)`: a 1×1 convolution to `2C` channels, then
   `GLU` (first half × sigmoid(second half)).

### 3.3 `HDecLayer.forward(x, skip, length)`

1. `x = x + skip` (the matching encoder output).
2. `y = glu(rewrite(x), dim=1)`.
   - Frequency layers: `Conv2d(C, 2C, 3, 1, 1)`, a **true 3×3 convolution over
     (F, T)**.
   - Time layers: `Conv1d(C, 2C, 3, 1, 1)`.
3. DConv, folded like in §3.2.
4. `z = conv_tr(y)`.
   - Frequency: `ConvTranspose2d(k=[8,1], s=[4,1])` gives `4F + 4` bins; crop
     `[2 : -2]` → `4F`.
   - Time: `ConvTranspose1d(k=8, s=4)` gives `4T + 4`; crop `[2 : 2 + length]`.
     Here `length` is the input length of the matching `tencoder` layer,
     recorded on the way down (85995, 21499, 5375 or 343980).
5. `gelu(z)` except for the last layer (`decoder.3`, `tdecoder.3`).

### 3.4 `DConv` (`demucs.py`)

Two residual layers `d = 0, 1` with dilation `2**d` and `hidden = C // 8`:

```
x = x + LayerScale(GLU(GroupNorm(1, 2C)(Conv1d(hidden, 2C, 1)(
          GELU(GroupNorm(1, hidden)(Conv1d(C, hidden, 3, dilation=2**d, padding=2**d)(x)))))))
```

Weight keys `dconv.layers.{d}.{0,1,3,4,6}`:

| Index | Module     | Shape           |
| ----- | ---------- | --------------- |
| 0     | conv       | (hidden, C, 3)  |
| 1     | GroupNorm  | (hidden)        |
| 3     | conv       | (2C, hidden, 1) |
| 4     | GroupNorm  | (2C)            |
| 6     | LayerScale | `scale` (C)     |

`GroupNorm(1, n)` normalises each batch item over all channels and time
together (biased variance, eps 1e-5), then applies per-channel weight and bias.
`LayerScale` multiplies channel `c` by `scale[c]`.

### 3.5 Frequency embedding

After `encoder.0` only: `x += 0.2 * (10 * W)[f, c]`, broadcast over time.

- `W = freq_emb.embedding.weight` has shape `[512, 48]`, indexed by frequency
  bin `f` and channel `c`.
- `ScaledEmbedding.forward` multiplies by `scale = 10`; `freq_emb_scale` is 0.2.
- Compute `10 * W` first and then multiply by 0.2, both in float32, as torch
  does.

### 3.6 Activations

- `F.gelu` and `nn.GELU()` are the **exact erf GELU** (`approximate='none'`),
  not the tanh approximation.
- `F.glu(x, dim=1)` splits the channel axis into halves `a, b` and returns
  `a * sigmoid(b)`.

## 4. Cross-transformer (`transformer.py`, `htdemucs.py`)

### 4.1 Around the transformer

- `x`: `[1, 384, 8, 336]` → `[1, 384, 2688]` (index `f*336 + t`) →
  `channel_upsampler` (1×1 conv 384 → 512) → `[1, 512, 8, 336]`.
- `xt`: `[1, 384, 1344]` → `channel_upsampler_t` → `[1, 512, 1344]`.
- After the transformer, `channel_downsampler`/`channel_downsampler_t` map
  back to 384 with the same reshapes.

### 4.2 `CrossTransformerEncoder.forward`

1. Frequency branch tokens: `rearrange(x, "b c fr t1 -> b (t1 fr) c")`, so
   **token `t*8 + f`**: 2688 tokens of width 512. This order differs from the
   `(f t)` flattening of the 1×1 convolutions in §4.1.
2. `x = LayerNorm(norm_in)(x) + 1.0 * pos2d`. `pos2d` comes from
   `create_2d_sin_embedding(512, height=8, width=336, max_period=10000)`,
   rearranged the same way.
3. Time branch tokens: `xt` as `[1, 1344, 512]`;
   `xt = LayerNorm(norm_in_t)(xt) + 1.0 * pos1d`. `pos1d` comes from
   `create_sin_embedding(1344, 512, shift=0, max_period=10000)`.
4. For `idx` in 0..4:
   - even `idx`: self-attention layers run on each branch independently;
   - odd `idx`: cross layers run as `x' = layers[idx](x, xt)` and
     `xt' = layers_t[idx](xt, x)`, **both using the values from before this
     layer** (`old_x`).
5. Undo the token layouts.

### 4.3 Sinusoidal embeddings (computed in float32, as torch does)

- `create_sin_embedding(length, dim=512)`:
  - `half = 256` and `phase[t, i] = t / 10000 ** (i / (half - 1))` for `i` in
    0..255. **The denominator is `half - 1 = 255`, not 256.**
  - Channels 0..255 are `cos(phase)`; channels 256..511 are `sin(phase)`.
- `create_2d_sin_embedding(512, H=8, W=336)`:
  - `d = 256` and `div[j] = exp(2j * -(ln 10000 / 256))` for `j` in 0..127.
  - Width (time) `w`: channel `2j` is `sin(w * div[j])`, channel `2j+1` is
    `cos(w * div[j])`.
  - Height (frequency) `h`: channel `256 + 2j` is `sin(h * div[j])`, channel
    `257 + 2j` is `cos(h * div[j])`.

### 4.4 Self-attention layer (`MyTransformerEncoderLayer`, norm first)

```
x = x + gamma_1 * SA(norm1(x))
x = x + gamma_2 * linear2(gelu(linear1(norm2(x))))
x = norm_out(x)
```

- `norm1`, `norm2`: `LayerNorm(512, eps=1e-5)`.
- `SA` is `nn.MultiheadAttention(512, 8, batch_first=True)`:
  - packed `in_proj_weight` `[1536, 512]` (rows Q, K, V) and `in_proj_bias`;
  - softmax over keys with scale `1/sqrt(64)`, no mask;
  - then `out_proj`.
- `gamma_*`: LayerScale over the channel (last) axis.
- `norm_out` is `MyGroupNorm(num_groups=1, num_channels=512)`. The tokens are
  transposed to `[B, C, T]` and normalised **over all tokens and channels of
  the batch item together**, then given a per-channel affine. This is a
  sequence-wide reduction, unlike `LayerNorm`.
- Weight keys:
  - `self_attn.{in_proj_weight, in_proj_bias, out_proj.weight, out_proj.bias}`;
  - `linear1` (2048, 512), `linear2` (512, 2048);
  - `norm1`, `norm2`, `norm_out`;
  - `gamma_1.scale`, `gamma_2.scale`.

### 4.5 Cross-attention layer (`CrossTransformerEncoderLayer`, norm first)

```
x = q + gamma_1 * CA(norm1(q), norm2(k))   # keys and values are both norm2(k)
x = x + gamma_2 * linear2(gelu(linear1(norm3(x))))
x = norm_out(x)
```

`CA` is `nn.MultiheadAttention` with queries from the own branch and keys and
values from the other branch: 2688 queries × 1344 keys for the frequency
branch, 1344 × 2688 for the time branch. Weight keys are as in §4.4, with
`cross_attn.*` and an extra `norm3`.

### 4.6 Memory note

Full score matrices are large: 8 heads × 2688 × 2688 float32 is 231 MB for one
frequency self-attention. The port computes attention per head (29 MB) or in
query blocks; this only changes the summation order.

## 5. Applying the model (`separate.py`, `apply.py`)

### 5.1 Channels and sample rate

- `convert_audio_channels` duplicates mono to two channels and keeps the first
  two of more than two channels.
- Upstream resamples other sample rates to 44100 with
  `julius.resample_frac`. The port uses algo-dsp `dsp/resample`, which is not
  bit-identical (§6).

### 5.2 Track normalisation (`separate.py`)

1. `ref = wav.mean(0)` (mono mean over channels).
2. `wav = (wav - ref.mean()) / ref.std()` over the **whole track** (unbiased
   std, no epsilon).
3. Separate.
4. `sources * ref.std() + ref.mean()`.

A `Job` therefore needs a statistics pass over the full input before the first
segment.

### 5.3 `apply_model` with `split=True`, `shifts=0`, `overlap=0.25`

- Segments and offsets:
  - `segment_length = int(44100 * 39/5)` = 343,980;
  - `stride = int(0.75 * 343980)` = 257,985;
  - chunk offsets are `0, stride, 2·stride, …` while `< length`.
- Weight: `cat(arange(1, 171991), arange(171990, 0, -1))`, divided by its
  maximum (171,990) and raised to `transition_power = 1`. This is a float32
  triangle.
- Each chunk is `TensorChunk(mix, offset, segment_length)` (shorter at the
  end), then `padded(343980)`:
  - The padding is **centred and takes real neighbouring samples where they
    exist**: `start = offset - delta // 2` with
    `delta = 343980 - chunk_length`.
  - Zeros are used only outside the track.
  - The model output is `center_trim`med back to the chunk length; the extra
    sample of an odd `delta` is removed on the right.
- Accumulation: `out[..., offset : offset + n] += weight[:n] * chunk_out` and
  `sum_weight[...] += weight[:n]`, then `out /= sum_weight`. It is float32, in
  offset order.

### 5.4 Output de-normalisation inside `forward`

- Frequency branch: `x.view(1, 4, 4, 2048, 336) * std + mean`, then `_mask`
  and `_ispec` (§2.4).
- Time branch: `xt.view(1, 4, 2, 343980) * stdt + meant`.
- **Output = time branch + frequency branch**, per source.

### 5.5 Shifts (deliberate deviation)

With `shifts > 0`, upstream pads the mix by 0.5 s on both sides, draws a
random offset in `[0, 22050]` per shift, runs the split path and averages.
The upstream CLI default is `--shifts 1`.

**The port defaults to `shifts = 0`**, which is deterministic. Shifts are an
opt-in option with an explicit seed; they can never be bit-identical to
upstream, which uses Python's `random`.

### 5.6 Two stems

`--two-stems vocals` writes `vocals` and `no_vocals`, where `no_vocals` is the
**sum of the other three stems** (not mix − vocals). The editor's "remove
stem" mode uses the same definition.

### 5.7 Output range

Stems are float32 and unclipped. Upstream's `save_audio` rescales or clamps
only when writing integer PCM; that is the caller's concern.

## 6. Parity policy

**Fixtures.** Golden data comes from `scripts/fixtures`, a pinned `uv`
project (demucs 4.0.1, torch and torchaudio at exact versions, numpy). It is
committed under `testdata/fixtures/` and loaded with `internal/fixture`. Go
tests never run Python. There are two kinds:

- **Module fixtures** use seeded random weights at reduced sizes, for example
  8 channels, 16 bins and 12 frames, or a transformer width of 32 with 4 heads
  and 24 and 12 tokens. They run every upstream module class on full inputs
  and outputs and need no real weights.
- **Model fixtures** use the real checkpoint on short clips: strided samples
  of every stage's output plus full final stems. Tests using them are opt-in
  through `ALGO_SEPARATE_WEIGHTS`.

**Tolerances.** These are initial values. A PR may tighten them. It may
change one only by stating the measured float32 noise floor and the reason in
its body.

| Stage                                               | Tolerance                                      |
| --------------------------------------------------- | ---------------------------------------------- |
| STFT / iSTFT round trip and `_spec`/`_ispec`        | ≤ 1e-5 absolute, input normalised to unit peak |
| Each module, given the fixture input                | ≤ 1e-4 × max(1, max\|ref\|) absolute           |
| Model forward of one segment, given the fixture mix | per stem SNR ≥ 60 dB against the reference     |
| `apply_model` end to end at 44.1 kHz, `shifts = 0`  | per stem SNR ≥ 60 dB against the reference     |
| Other sample rates                                  | per stem SNR ≥ 30 dB (the resampler differs)   |

**Determinism.** The same input, options and weights must give bit-identical
output on one platform, independent of worker count and step size.

## 7. Known upstream quirks to keep

1. Standard deviations are unbiased (N − 1) everywhere: in the model input
   (§2.3) and in the track normalisation (§5.2). The model input adds the
   epsilon to the std (§2.3); the track normalisation has no epsilon.
2. A digitally silent track makes `ref.std()` zero, and upstream returns NaN.
   **Deviation:** the port returns silent stems and documents it.
3. There are two reflect paddings: `_spec`'s own `(1536, 1536 + …)` and
   `torch.stft`'s `center` padding of 2048. Then 2 frames are cropped on each
   side.
4. The dropped Nyquist bin is re-inserted as zeros before the iSTFT.
5. The 1D sinusoidal embedding divides by `half_dim - 1` (§4.3).
6. The frequency tokens are ordered `(t1 fr)` in the transformer but `(f t)`
   for the 1×1 bottom convolutions (§4.1, §4.2).
7. `norm_out` is a sequence-wide GroupNorm(1), not a per-token LayerNorm
   (§4.4).
8. The cross layers of both branches read the pre-layer state of the other
   branch (§4.2).
9. `apply_model` pads short chunks with real neighbouring audio, centred
   (§5.3).
10. The frequency embedding is applied once, after `encoder.0` (§3.5).

## 8. Cost

Multiply-accumulates for one 343,980-sample segment, counted from the shapes
above. Convolutions, projections and attention are counted; normalisations and
activations are not. These are estimates; item 1.3 measures real numbers.

| Part                                      | GMAC      |
| ----------------------------------------- | --------- |
| Frequency encoder                         | 10.2      |
| Frequency decoder (3×3 rewrites dominate) | 36.3      |
| Time encoder                              | 5.0       |
| Time decoder                              | 8.4       |
| Bottom 1×1 convolutions                   | 1.6       |
| Cross-transformer                         | 106.0     |
| **Total**                                 | **167.5** |

At the default overlap a segment covers `0.75 × 7.8 = 5.85` s of new audio, so
separation costs about **29 GMAC per second of audio**.

For comparison, algo-transcribe measured its convolutions at about 5 GMAC/s
under js/wasm and up to 45 GMAC/s with NEON on one core (Apple M5 Pro,
2026-10-10/11). That suggests separation runs roughly 6× slower than realtime
in one wasm worker and faster than realtime natively. Item 1.3 checks this
before the full port starts.

**Memory.**

- Weights: 168 MB as float32, 84 MB as float16.
- Largest activations in one segment: 66 MB, the `encoder.0` rewrite output
  and the `decoder.3` rewrite input (96 × 512 × 336 floats).
- Attention scores on top of that (§4.6).
