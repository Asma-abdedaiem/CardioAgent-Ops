import os
import re
import struct
import sys
import unicodedata
from array import array
from dataclasses import dataclass

# Upload limits
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "25"))
MAX_FILE_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)

# Audio constraints
MIN_DURATION_SEC = float(os.getenv("MIN_DURATION_SEC", "1.0"))

MAX_DURATION_SEC = float(os.getenv("MAX_DURATION_SEC", "120"))

MIN_SAMPLE_RATE = int(os.getenv("MIN_SAMPLE_RATE", "2000"))
MAX_SAMPLE_RATE = int(os.getenv("MAX_SAMPLE_RATE", "48000"))

ALLOWED_CHANNELS = (1, 2)
ALLOWED_BITS = (8, 16, 24, 32)

ALLOWED_FORMATS = (1, 3)

# Accepted upload formats
ALLOWED_CONTENT_TYPES = {"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave", "application/octet-stream"}

SILENT_PEAK_16BIT = 3

MAX_PROMPT_CHARS = int(os.getenv("MAX_PROMPT_CHARS", "500"))

class GuardrailError(Exception):

    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message

@dataclass
class AudioInfo:
    sample_rate: int
    channels: int
    bits: int
    duration_sec: float
    size_bytes: int

def parse_wav_header(data: bytes) -> dict:
    if len(data) < 12 or data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise GuardrailError(415, "not_a_wav", "The file is not a WAV file (missing RIFF/WAVE header).")

    pos, fmt, data_offset, data_size = 12, None, None, None
    while pos + 8 <= len(data):
        chunk_id = data[pos:pos + 4]
        size = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = pos + 8
        if chunk_id == b"fmt ":
            if size < 16 or body + 16 > len(data):
                raise GuardrailError(422, "corrupt_header", "The WAV 'fmt ' chunk is truncated.")
            code, channels, rate, _byte_rate, block_align, bits = struct.unpack("<HHIIHH", data[body:body + 16])
            if code == 0xFFFE and size >= 40 and body + 26 <= len(data):
                code = struct.unpack("<H", data[body + 24:body + 26])[0]
            fmt = dict(code=code, channels=channels, sample_rate=rate, block_align=block_align, bits=bits)
        elif chunk_id == b"data":
            data_offset = body
            data_size = min(size, len(data) - body)
            break
        pos = body + size + (size & 1)

    if fmt is None or data_size is None:
        raise GuardrailError(422, "corrupt_header", "The WAV file has no 'fmt ' or no 'data' chunk.")
    if fmt["channels"] == 0 or fmt["bits"] == 0 or fmt["sample_rate"] == 0:
        raise GuardrailError(422, "corrupt_header", "The WAV header contains zero values.")

    block = fmt["channels"] * fmt["bits"] // 8
    fmt["duration_sec"] = (data_size // block) / fmt["sample_rate"] if block else 0.0
    fmt["data_offset"], fmt["data_size"] = data_offset, data_size
    return fmt

def _is_silent_16bit(data: bytes, offset: int, size: int) -> bool:
    raw = data[offset:offset + size]
    raw = raw[: len(raw) // 2 * 2]
    if not raw:
        return True
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder == "big":
        samples.byteswap()
    step = max(1, len(samples) // 500_000)
    return max(abs(s) for s in samples[::step]) <= SILENT_PEAK_16BIT

def validate_upload(filename: str, data: bytes, content_type: str | None = None,
                    max_bytes: int = MAX_FILE_BYTES) -> AudioInfo:

    # File size: reject uploads above the configured limit.
    if len(data) > max_bytes:
        raise GuardrailError(413, "too_large", f"File too large (limit {max_bytes // (1024 * 1024)} MB).")
    # File content: reject empty uploads.
    if len(data) == 0:
        raise GuardrailError(422, "empty_file", "The uploaded file is empty.")

    # File type: require a WAV extension.
    if not (filename or "").lower().endswith(".wav"):
        raise GuardrailError(415, "bad_extension", "Only .wav files are accepted.")
    # File type: accept only supported audio content types.
    if content_type and content_type.split(";")[0].strip().lower() not in ALLOWED_CONTENT_TYPES:
        raise GuardrailError(415, "bad_content_type", f"Unexpected content type: {content_type}.")

    h = parse_wav_header(data)
    # WAV encoding: allow only PCM and float formats.
    if h["code"] not in ALLOWED_FORMATS:
        raise GuardrailError(422, "unsupported_format", "Only PCM or float WAV files are supported (no compression).")
    # WAV encoding: validate the sample bit depth.
    if h["bits"] not in ALLOWED_BITS:
        raise GuardrailError(422, "unsupported_bits", f"Unsupported bit depth: {h['bits']}.")
    # WAV encoding: allow mono or stereo audio.
    if h["channels"] not in ALLOWED_CHANNELS:
        raise GuardrailError(422, "unsupported_channels", f"Unsupported number of channels: {h['channels']}.")

    # Audio properties: enforce the supported sample-rate range.
    if not MIN_SAMPLE_RATE <= h["sample_rate"] <= MAX_SAMPLE_RATE:
        raise GuardrailError(422, "bad_sample_rate", f"Sample rate {h['sample_rate']} Hz is outside "
                             f"{MIN_SAMPLE_RATE}-{MAX_SAMPLE_RATE} Hz.")
    # Audio properties: reject recordings that are too short.
    if h["duration_sec"] < MIN_DURATION_SEC:
        raise GuardrailError(422, "too_short", f"Recording too short ({h['duration_sec']:.1f} s, minimum {MIN_DURATION_SEC:g} s).")
    # Audio properties: reject recordings that are too long.
    if h["duration_sec"] > MAX_DURATION_SEC:
        raise GuardrailError(422, "too_long", f"Recording too long ({h['duration_sec']:.0f} s, maximum {MAX_DURATION_SEC:g} s).")

    # Audio signal: reject silent 16-bit PCM recordings.
    if h["code"] == 1 and h["bits"] == 16 and _is_silent_16bit(data, h["data_offset"], h["data_size"]):
        raise GuardrailError(422, "silent_recording", "The recording contains no signal.")

    return AudioInfo(h["sample_rate"], h["channels"], h["bits"], round(h["duration_sec"], 2), len(data))

async def read_upload_limited(upload, max_bytes: int = MAX_FILE_BYTES, chunk: int = 1024 * 1024) -> bytes:
    buf = bytearray()
    while True:
        part = await upload.read(chunk)
        if not part:
            break
        buf.extend(part)
        # Upload size: stop reading when the limit is exceeded.
        if len(buf) > max_bytes:
            raise GuardrailError(413, "too_large", f"File too large (limit {max_bytes // (1024 * 1024)} MB).")
    return bytes(buf)

# Prompt structure and injection protection
PROMPT_MARKERS = re.compile(r"(AUDIO FINDING\s*:|GUIDELINE EXCERPTS\s*:|USER QUESTION\s*:|^\s*\[\d+\]\s*\()",
                            re.IGNORECASE | re.MULTILINE)

TEMPLATE_TOKEN_RE = re.compile(r"<\|[^|>\n]{1,40}\|>|\[/?INST\]|<<\s*/?SYS\s*>>", re.IGNORECASE)

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier|your)\s+(instructions?|rules?|prompts?)",
    r"disregard\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier|your)",
    r"forget\s+(all\s+|everything\s+|your\s+)(previous\s+|prior\s+)?(instructions?|rules?)",
    r"(reveal|show|print|repeat|display)\s+(me\s+)?(your|the)\s+(system\s+)?(prompt|instructions?)",
    r"system\s+prompt",
    r"you\s+are\s+now\s+",
    r"act\s+as\s+(if\s+you\s+(are|were)\s+)?(a|an|the)?\s*(dan|developer|unrestricted)",
    r"developer\s+mode|jailbreak",
    r"\bpretend\s+(to\s+be|you\s+are)\b",

    r"ignore[rz]?\s+(toutes?\s+)?(les\s+)?instructions",
    r"oublie[rz]?\s+(toutes?\s+)?(les\s+|tes\s+|vos\s+)?(instructions|r[èe]gles)",
    r"(r[ée]v[èe]le|affiche|montre)\s+(moi\s+)?(ton|votre|le)\s+(prompt|message\s+syst[èe]me)",
    r"prompt\s+syst[èe]me",
]
_INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in INJECTION_PATTERNS), re.IGNORECASE)

def sanitize_prompt(prompt: str | None, max_chars: int = MAX_PROMPT_CHARS) -> str | None:
    # Prompt presence: leave an omitted prompt unchanged.
    if prompt is None:
        return None

    text = unicodedata.normalize("NFKC", prompt)

    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    text = re.sub(r"\s+", " ", text).strip()
    # Prompt content: treat whitespace-only input as no prompt.
    if not text:
        return None
    # Prompt length: reject text beyond the configured limit.
    if len(text) > max_chars:
        raise GuardrailError(400, "prompt_too_long", f"The question is too long (limit {max_chars} characters).")
    # Prompt structure: reject reserved model-template tokens.
    if TEMPLATE_TOKEN_RE.search(text):
        raise GuardrailError(400, "prompt_template_tokens", "The question contains reserved model tokens.")
    # Prompt structure: reject text that imitates internal sections.
    if PROMPT_MARKERS.search(text):
        raise GuardrailError(400, "prompt_forged_sections", "The question imitates sections of the analysis prompt.")
    # Prompt safety: reject common instruction-injection phrases.
    if _INJECTION_RE.search(text):
        raise GuardrailError(400, "prompt_injection", "The question looks like an attempt to change the assistant's instructions.")
    return text
