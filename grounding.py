"""Local Grounding DINO Tiny inference. Only setup() accesses the network."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "local-models" / "grounding-dino-tiny"
REPO = "onnx-community/grounding-dino-tiny-ONNX"
REVISION = "ff690b0a8050566c290287545bd059350f3e9096"
WEIGHTS = "onnx/model_quantized.onnx"
DIGEST = "70bf2d3310d1ae73769c96a71e00cbf2861eb33a1f4d97d84a108a7bf02c03c9"
PROMPTS = {"mask": "grinch mask", "person": "person", "head": "human head"}


def setup():
    from huggingface_hub import hf_hub_download

    for filename in ("vocab.txt", WEIGHTS):
        try:
            hf_hub_download(
                REPO,
                filename,
                revision=REVISION,
                token=False,
                local_dir=MODEL_DIR,
                cache_dir=ROOT / "local-models" / "hub",
            )
        except Exception as error:
            raise RuntimeError(
                f"Could not download {filename} from Hugging Face. Check network access "
                f"and retry setup. Details: {error}"
            ) from error


def tokenize(prompt, vocab):
    """BERT WordPiece for our fixed lowercase ASCII nouns and final period."""
    ids = [vocab["[CLS]"]]
    spans = []
    for word in prompt.split():
        start = len(ids)
        pos = 0
        while pos < len(word):
            for end in range(len(word), pos, -1):
                piece = ("##" if pos else "") + word[pos:end]
                if piece in vocab:
                    ids.append(vocab[piece])
                    pos = end
                    break
            else:
                raise ValueError(f"Cannot encode {word} with downloaded vocabulary")
        spans.append(slice(start, len(ids)))
    ids.extend([vocab["."], vocab["[SEP]"]])
    return np.array([ids], np.int64), spans


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float
    score: float = 1.0

    @property
    def center(self):
        return self.x + self.w / 2, self.y + self.h / 2

    def overlap(self, other):
        w = min(self.x + self.w, other.x + other.w) - max(self.x, other.x)
        h = min(self.y + self.h, other.y + other.h) - max(self.y, other.y)
        return max(0.0, w) * max(0.0, h)

    def iou(self, other):
        area = self.overlap(other)
        return area / max(1e-9, self.w * self.h + other.w * other.h - area)

    def pixels(self, frame):
        height, width = frame.shape[:2]
        return (
            int(self.x * width),
            int(self.y * height),
            int((self.x + self.w) * width),
            int((self.y + self.h) * height),
        )


def decode(logits, boxes, spans, threshold):
    # Score the target words, excluding punctuation and BERT special tokens.
    # Require evidence for both "grinch" and "mask", not just one token.
    word_logits = [logits[0, :, s].max(axis=-1) for s in spans]
    scores = 1 / (1 + np.exp(-np.clip(np.minimum.reduce(word_logits), -60, 60)))
    found = []
    for score, (cx, cy, w, h) in zip(scores, boxes[0], strict=True):
        if not score >= threshold or not np.isfinite([cx, cy, w, h]).all():
            continue
        x, y = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
        right, bottom = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
        if right > x and bottom > y:
            found.append(
                Box(
                    float(x),
                    float(y),
                    float(right - x),
                    float(bottom - y),
                    float(score),
                )
            )
    kept = []
    for box in sorted(found, key=lambda b: -b.score):
        if all(box.iou(prev) < 0.5 for prev in kept):
            kept.append(box)
    return kept


class Detector:
    def __init__(self, threshold=0.23):
        import onnxruntime as ort

        model = MODEL_DIR / WEIGHTS
        vocab_file = MODEL_DIR / "vocab.txt"
        if not model.is_file() or not vocab_file.is_file():
            raise RuntimeError(
                "Missing Grounding DINO files. Run .venv/bin/python watch.py setup online."
            )
        with model.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
                raise RuntimeError(
                    "Model checksum mismatch. Restore the pinned weights before use."
                )
        vocab = {word: i for i, word in enumerate(vocab_file.read_text(encoding="utf-8").splitlines())}
        self.tokens = {k: tokenize(prompt, vocab) for k, prompt in PROMPTS.items()}
        self.threshold = threshold
        self.session = ort.InferenceSession(
            str(model), providers=["CPUExecutionProvider"]
        )
        self.inputs = self.session.get_inputs()

    def query(self, pixels, label):
        ids, spans = self.tokens[label]
        data = {
            "pixel_values": pixels,
            "pixel_mask": np.ones((1, 800, 800), np.int64),
            "input_ids": ids,
            "attention_mask": np.ones_like(ids),
            "token_type_ids": np.zeros_like(ids),
        }
        types = {
            "tensor(float)": np.float32,
            "tensor(int64)": np.int64,
            "tensor(int32)": np.int32,
            "tensor(bool)": np.bool_,
        }
        feed = {
            arg.name: data[arg.name].astype(types[arg.type], copy=False)
            for arg in self.inputs
        }
        logits, boxes = self.session.run(["logits", "pred_boxes"], feed)
        return decode(logits, boxes, spans, self.threshold if label == "mask" else 0.25)

    def detect(self, frame, *, all_queries=False):
        rgb = cv2.cvtColor(cv2.resize(frame, (800, 800)), cv2.COLOR_BGR2RGB)
        image = rgb.astype(np.float32) / 255.0
        image -= np.array([0.485, 0.456, 0.406], np.float32)
        image /= np.array([0.229, 0.224, 0.225], np.float32)
        pixels = np.ascontiguousarray(image.transpose(2, 0, 1)[None])
        # Single-phrase calls avoid relying on multi-phrase ONNX export behavior.
        masks = self.query(pixels, "mask")
        people = self.query(pixels, "person") if masks or all_queries else []
        heads = self.query(pixels, "head") if people or all_queries else []
        return {"mask": masks, "person": people, "head": heads}
