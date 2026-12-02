"""Audio codec: WavTokenizer wrapper.

Both LARGE checkpoints are trained on the SAME 80k-hour general corpus
(speech+audio+music) per the official README -- the "speech" in the repo name is
misleading. Single quantizer, codebook 4096, 24 kHz. Single-codebook is exactly
what a flat unified token space wants (no RVQ). Local code space is [0, 4096);
the unified layer adds the audio offset and BOA/EOA.

Recommended (quality-first, multilingual): `WavTokenizer-large-speech-75token`
v2 -- general-domain, 75 tok/s (better resolution for tones/dense phonetics).
Efficiency option: `WavTokenizer-large-unify-40token` (~half the audio tokens).
Codebook is 4096 for both, so switching only re-tokenizes audio (MMSpec
unchanged). Settle 40 vs 75 empirically: reconstruct a multilingual sample and
listen.

WavTokenizer is a repo, not a pip package: clone it and download the config +
checkpoint, then pass their paths to `from_pretrained`. The repo modules
(`decoder.pretrained`, `encoder.utils`) must be importable.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AudioConfig:
    codebook_size: int = 4096          # MUST match spec.audio_codebook
    sample_rate: int = 24000           # WavTokenizer input rate
    token_rate: float = 75.0           # tokens/sec (large-speech-75token; set 40 for large-unify-40token)
    bandwidth_id: int = 0
    max_encode_seconds: float = 30.0   # chunk longer audio so the encoder LSTM stays bounded


class AudioCodec:
    name = "audio"

    def __init__(self, model=None, config: AudioConfig | None = None, device=None):
        self.model = model
        self.config = config or AudioConfig()
        self.codebook_size = self.config.codebook_size
        self.device = device

    @classmethod
    def from_pretrained(cls, config_path: str, model_path: str,
                        config: AudioConfig | None = None, device=None):
        import torch
        from decoder.pretrained import WavTokenizer
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model = WavTokenizer.from_pretrained0802(config_path, model_path).to(dev).eval()
        return cls(model, config or AudioConfig(), device=dev)

    def _load_wav(self, path):
        """Decode any format -> mono float @ config.sample_rate via ffmpeg (robust
        across mp3/ogg/m4a/aac/flac/opus; avoids torchaudio's backend gaps).
        -> (1, samples) on device."""
        import subprocess
        import numpy as np
        import torch
        sr = self.config.sample_rate
        cmd = ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        wav = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy()).view(1, -1)
        return wav.to(self.device) if self.device is not None else wav

    def encode(self, audio) -> list[int]:
        """path | (1,samples) waveform -> list of local code ids (single quantizer).
        Long audio is encoded in aligned time chunks so the encoder LSTM's memory
        stays bounded for any duration (boundaries cost a few codes; negligible)."""
        import torch
        wav = self._load_wav(audio) if isinstance(audio, str) else audio
        if self.device is not None:
            wav = wav.to(self.device)                    # waveform inputs (e.g. video audio)
        hop = max(1, round(self.config.sample_rate / self.config.token_rate))
        step = int(self.config.max_encode_seconds * self.config.sample_rate)
        step = max(hop, (step // hop) * hop) if step else wav.shape[-1]   # align chunk to hop
        if wav.shape[-1] <= step:
            return self._encode_one(wav)
        out = []
        for i in range(0, wav.shape[-1], step):
            try:
                out.extend(self._encode_one(wav[..., i:i + step]))
            except Exception:
                pass                                     # too-short trailing chunk -> drop
        return out

    def _encode_one(self, wav) -> list[int]:
        import torch
        bw = torch.tensor([self.config.bandwidth_id], device=wav.device)
        _, codes = self.model.encode_infer(wav, bandwidth_id=bw)    # codes: (n_q=1, B, T)
        return codes.reshape(-1).tolist()

    def free_decoder(self):
        """Encode-only: drop the WavTokenizer decoder (backbone + head) to free
        VRAM. encode_infer uses only feature_extractor; `decode` breaks after this."""
        import gc
        import torch
        for a in ["backbone", "head"]:
            if getattr(self.model, a, None) is not None:
                setattr(self.model, a, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def encode_batch(self, waveforms) -> list[list[int]]:
        """waveforms: (B, samples) SAME length -> list of B code-lists. Batches the
        WavTokenizer forward (e.g. a video's equal-length 1/fps windows in one call
        instead of hundreds)."""
        import torch
        wav = waveforms.to(self.device)
        bw = torch.tensor([self.config.bandwidth_id], device=wav.device)
        _, codes = self.model.encode_infer(wav, bandwidth_id=bw)   # (n_q=1, B, T)
        codes = codes.reshape(codes.shape[-2], codes.shape[-1])    # (B, T)
        return [row.tolist() for row in codes]

    def decode(self, local_ids):
        """list of local code ids -> (1, samples) waveform at config.sample_rate."""
        import torch
        dev = self.device or "cpu"
        codes = torch.as_tensor(list(local_ids), device=dev).view(1, 1, -1)  # (n_q, B, T)
        feats = self.model.codes_to_features(codes)
        bw = torch.tensor([self.config.bandwidth_id], device=dev)
        return self.model.decode(feats, bandwidth_id=bw)
