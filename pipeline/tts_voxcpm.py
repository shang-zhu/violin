"""VoxCPM TTS backend — runs the model in-process, so no API key and no
per-character cost. Opt-in install: `pip install voxcpm` pulls in torch.

VoxCPM ships no preset speakers, so a voice here is a natural-language Voice
Design prompt (``_VOICES``) and an unrecognized name is passed through as a
prompt of its own. Design is stochastic per call, so each job designs the voice
once into a throwaway anchor clip and clones every segment from it — otherwise
every sentence would be a different speaker. ``tts.voxcpm.reference_wav`` clones
a real recording instead. Synthesis is serialized: ``tts.workers`` sizes
parallel *API* calls, which one local model on one device gains nothing from.
"""

from __future__ import annotations

import re
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf

from . import config as _conf
from .costs import CostTracker
from .ffmpeg_utils import FFMPEG_EXE
from .transcriber import Segment

# Voice name → Voice Design prompt. Ordered: index 0 = primary male, 1 =
# primary female. Names are self-describing so the LLM voice picker has
# something to match a free-text request against.
_VOICES: dict[str, str] = {
    "narrator man":         "a middle-aged man with a warm, steady narrator voice, clear articulation and an even pace",
    "narrator woman":       "a middle-aged woman with a warm, steady narrator voice, clear articulation and an even pace",
    "conversational man":   "a young adult man speaking casually and naturally, relaxed and friendly",
    "conversational woman": "a young adult woman speaking casually and naturally, relaxed and friendly",
    "broadcast man":        "a male news anchor, crisp and authoritative, with a measured broadcast delivery",
    "broadcast woman":      "a female news anchor, crisp and authoritative, with a measured broadcast delivery",
    "storyteller man":      "an older man telling a story, expressive and vivid, with dramatic pacing",
    "storyteller woman":    "an older woman telling a story, expressive and vivid, with dramatic pacing",
    "deep man":             "a man with a deep, resonant voice, calm and reassuring",
    "bright woman":         "a young woman with a bright, energetic voice, upbeat and engaging",
}

# VoxCPM needs no language tag, so one catalog serves every target language.
# catalog.py renders this key as "All voices (multilingual)".
_CATALOG_KEY = "multi"

_ANCHOR_FILENAME = "_voice_anchor.wav"

# Anchor length window: a two-word clip is a weak cloning reference, an
# overlong one only makes the extra pass slower.
_MIN_ANCHOR_CHARS = 20
_MAX_ANCHOR_CHARS = 200

_MIN_SILENCE_MS = 60  # a zero-length WAV breaks the merger

_WORDISH = re.compile(r"[^\W_]", re.UNICODE)  # alphanumeric incl. CJK


def native_voices_for(language_code: str) -> list[str]:
    """Return [primary_male, primary_female]. VoxCPM voices are multilingual,
    so the language code does not select a different catalog."""
    names = list(_VOICES)
    return [names[0], names[1]]


def all_voices() -> dict[str, list[str]]:
    return {_CATALOG_KEY: list(_VOICES)}


def voice_descriptions() -> dict[str, str]:
    return dict(_VOICES)


_model: Any = None
_load_lock = threading.Lock()
_generate_lock = threading.Lock()


def _voxcpm_cfg() -> dict[str, Any]:
    return _conf.get().get("tts", {}).get("voxcpm") or {}


def load_model() -> Any:
    """Load (once) and return the process-wide model — for a local backend the
    loaded model *is* the client ``pipeline.tts._make_client`` hands out."""
    global _model
    with _load_lock:
        if _model is not None:
            return _model

        try:
            from voxcpm import VoxCPM
        except ImportError as exc:
            raise RuntimeError(
                "TTS provider 'voxcpm' needs the voxcpm package, which is not "
                "installed. It is an opt-in install because it pulls in torch:\n"
                "    pip install voxcpm\n"
                "  or, in a uv checkout:  uv pip install voxcpm"
            ) from exc

        vcfg = _voxcpm_cfg()
        model_id = _conf.get()["models"]["tts"]["model"]
        kwargs: dict[str, Any] = {
            # The denoiser only cleans reference audio — skip its download
            # unless the user asked for it.
            "load_denoiser": bool(vcfg.get("denoise", False)),
            "optimize": vcfg.get("optimize", True),
        }
        if vcfg.get("device"):
            kwargs["device"] = vcfg["device"]

        device = vcfg.get("device") or "auto"
        if Path(model_id).is_dir():
            print(f"      Loading VoxCPM from {model_id} (device: {device})…")
        else:
            print(f"      Loading VoxCPM {model_id} locally (device: {device}) — "
                  f"the first run downloads weights and can take several minutes…")
        _model = VoxCPM.from_pretrained(model_id, **kwargs)
        return _model


def _sample_rate(model: Any) -> int:
    """Read the output rate off the model — it differs between VoxCPM releases,
    and guessing wrong would silently pitch-shift the whole dub."""
    for owner in (getattr(model, "tts_model", None), model):
        rate = getattr(owner, "sample_rate", None)
        if rate:
            return int(rate)
    raise RuntimeError(
        "Could not read the output sample rate from the VoxCPM model "
        "(expected model.tts_model.sample_rate). Your voxcpm version may be "
        "incompatible — please report it with the version you installed."
    )


def _style_hint(speed: float | None, emotion: str | None) -> str:
    """Render a style profile's knobs as Voice Design wording, for the anchor's
    prompt — applying them per segment would make the timbre drift."""
    parts: list[str] = []
    if emotion:
        parts.append(f"{emotion} tone")
    if speed is not None:
        if speed > 1.02:
            parts.append("slightly faster pace")
        elif speed < 0.98:
            parts.append("slightly slower pace")
    return ", ".join(parts)


def _design_prompt(voice: str, speed: float | None, emotion: str | None) -> str:
    """Build the Voice Design instruction for a voice name, or for free text."""
    described = _VOICES.get(voice, voice)
    hint = _style_hint(speed, emotion)
    return f"{described}, {hint}" if hint else described


@dataclass(frozen=True)
class _VoiceAnchor:
    """The clip that locks one job's timbre. ``text`` is its exact transcript
    when we have one; ``denoise`` only applies to a user recording."""

    wav_path: str
    text: str | None
    denoise: bool = False

    def clone_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"reference_wav_path": self.wav_path}
        if self.text:
            # Continuation-based cloning; VoxCPM's docs note that also passing
            # the clip as the style reference (above) improves similarity.
            kwargs["prompt_wav_path"] = self.wav_path
            kwargs["prompt_text"] = self.text
        if self.denoise:
            kwargs["denoise"] = True
        return kwargs


def _is_silent_text(text: str) -> bool:
    """True for empty or punctuation-only segments — VoxCPM rejects them."""
    return not _WORDISH.search(text or "")


def _tail_silence_ms(text: str) -> int:
    tcfg = _conf.get().get("tts", {})
    if re.search(r'[.!?。！？]\s*$', text):
        return tcfg.get("sentence_tail_silence_ms", tcfg.get("tail_silence_ms", 0))
    return tcfg.get("tail_silence_ms", 0)


def _to_output_wav(src_path: str, wav_path: str, tail_ms: int) -> None:
    af = []
    if tail_ms > 0:
        af = ["-af", f"apad=pad_dur={tail_ms / 1000:.3f}"]
    subprocess.run(
        [FFMPEG_EXE, "-y", "-i", src_path,
         *af,
         "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "1",
         wav_path],
        check=True, capture_output=True,
    )


def _write_silence(path: str, ms: int) -> None:
    subprocess.run(
        [FFMPEG_EXE, "-y",
         "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=mono:d={max(ms, _MIN_SILENCE_MS) / 1000:.3f}",
         "-c:a", "pcm_s16le", path],
        check=True, capture_output=True,
    )


def _generate(model: Any, text: str, **overrides: Any) -> Any:
    vcfg = _voxcpm_cfg()
    params: dict[str, Any] = {
        "cfg_value": vcfg.get("cfg_value", 2.0),
        "inference_timesteps": vcfg.get("inference_timesteps", 10),
        "normalize": vcfg.get("normalize", False),
    }
    params.update(overrides)
    with _generate_lock:
        return model.generate(text=text, **params)


def _write_generated(model: Any, wav: Any, output_path: str, tail_ms: int) -> None:
    raw_path = output_path + ".raw.wav"
    try:
        sf.write(raw_path, wav, _sample_rate(model))
        _to_output_wav(raw_path, output_path, tail_ms)
    finally:
        Path(raw_path).unlink(missing_ok=True)


def _pick_anchor_text(segments: list[Segment]) -> str:
    """Pick the line the anchor clip speaks — real dialogue from the video, so
    the prosody the segments clone from is in the target language."""
    texts = [s.text.strip() for s in segments if not _is_silent_text(s.text)]
    if not texts:
        return ""
    for text in texts:
        if _MIN_ANCHOR_CHARS <= len(text) <= _MAX_ANCHOR_CHARS:
            return text
    return max(texts, key=len)[:_MAX_ANCHOR_CHARS]


def _build_anchor(
    model: Any,
    segments: list[Segment],
    voice: str,
    output_dir: str,
    speed: float | None,
    emotion: str | None,
) -> _VoiceAnchor | None:
    """Return the reference clip every segment is cloned from, or None when the
    job has nothing worth speaking."""
    vcfg = _voxcpm_cfg()
    reference = vcfg.get("reference_wav")
    if reference:
        ref_path = Path(str(reference)).expanduser()
        if not ref_path.is_file():
            raise RuntimeError(f"tts.voxcpm.reference_wav not found: {ref_path}")
        print(f"      Cloning voice from {ref_path}")
        return _VoiceAnchor(
            str(ref_path),
            vcfg.get("reference_text") or None,
            denoise=bool(vcfg.get("denoise", False)),
        )

    anchor_text = _pick_anchor_text(segments)
    if not anchor_text:
        return None

    prompt = _design_prompt(voice, speed, emotion)
    print(f"      Designing voice: ({prompt})")
    anchor_path = str(Path(output_dir) / _ANCHOR_FILENAME)
    wav = _generate(model, f"({prompt}){anchor_text}")
    # Normalized like a segment so prompt and output share one format; the clip
    # never reaches the output, only its timbre does.
    _write_generated(model, wav, anchor_path, 0)
    return _VoiceAnchor(anchor_path, anchor_text)


def synthesize_segment(
    text: str,
    voice: str,
    output_path: str,
    client: Any,
    language: str = "en",
    speed: float | None = None,
    emotion: str | None = None,
    *,
    anchor: _VoiceAnchor | None = None,
) -> str:
    """``client`` is the loaded model; ``language`` is unused — VoxCPM infers it
    from the text. Without an ``anchor`` the voice is designed on this call."""
    if _is_silent_text(text):
        _write_silence(output_path, _tail_silence_ms(text))
        return output_path

    if anchor is not None:
        wav = _generate(client, text, **anchor.clone_kwargs())
    else:
        wav = _generate(client, f"({_design_prompt(voice, speed, emotion)}){text}")

    _write_generated(client, wav, output_path, _tail_silence_ms(text))
    return output_path


def synthesize_segments(
    segments: list[Segment],
    voice: str,
    output_dir: str,
    client: Any,
    language: str = "en",
    voice_map: dict[str, str] | None = None,
    tracker: CostTracker | None = None,
    speed: float | None = None,
    emotion: str | None = None,
) -> list[str]:
    """Synthesize every segment serially, each from its voice's locked anchor —
    one anchor per distinct voice, so a ``voice_map`` still works."""
    total = len(segments)
    paths = [""] * total
    if total == 0:
        return paths

    vm = voice_map or {}
    anchors: dict[str, _VoiceAnchor | None] = {}

    def _anchor_for(name: str) -> _VoiceAnchor | None:
        if name not in anchors:
            anchors[name] = _build_anchor(client, segments, name, output_dir, speed, emotion)
        return anchors[name]

    for idx, seg in enumerate(segments):
        seg_voice = vm.get(seg.speaker, voice)
        path = str(Path(output_dir) / f"seg_{seg.id:05d}.wav")
        synthesize_segment(
            seg.text, seg_voice, path, client, language, speed, emotion,
            anchor=_anchor_for(seg_voice),
        )
        paths[idx] = path
        if tracker:
            tracker.add_tts_usage(len(seg.text))
        done = idx + 1
        if done % 10 == 0 or done == total:
            print(f"      TTS progress: {done}/{total} segments done")

    return paths
