// Package separate is the root of algo-separate, a pure-Go library for music
// source separation: a stereo mix in, stems (drums, bass, other, vocals) out.
//
// The first model is a faithful port of Meta's Hybrid Transformer Demucs v4
// (the pretrained "htdemucs" checkpoint). The upstream Python implementation
// is the reference; see docs/port-spec.md for the constants and quirks the
// port reproduces.
package separate
