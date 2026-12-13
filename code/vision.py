"""Local zero-shot image/text retrieval. No asset IDs, brand labels or precomputed features."""

from __future__ import annotations

import io
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np
import onnxruntime as ort
from intent import verified
from PIL import Image, ImageOps
from tokenizers import Tokenizer

FILES = {
    "clip_text_model_quantized.onnx": (
        "onnx/text_model_quantized.onnx",
        "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    ),
    "clip_vision_model_quantized.onnx": (
        "onnx/vision_model_quantized.onnx",
        "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    ),
    "clip_tokenizer.json": (
        "tokenizer.json",
        "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    ),
}


def model(name: str) -> str:
    return verified("clip_" + name, FILES, "Xenova/clip-vit-base-patch32")


@lru_cache(None)
def encoder(kind: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    return ort.InferenceSession(
        model(kind + "_model_quantized.onnx"), opts, providers=["CPUExecutionProvider"]
    )


@lru_cache(None)
def tokenizer() -> Tokenizer:
    t = Tokenizer.from_file(model("tokenizer.json"))
    t.enable_truncation(max_length=77)
    return t


def unit(x: np.ndarray) -> np.ndarray:
    return x / max(float(np.linalg.norm(x)), 1e-10)


usage = {"tokens": 0}


@lru_cache(None)
def words(text: str) -> tuple:
    ids = tokenizer().encode(text).ids
    usage["tokens"] += len(ids)
    return unit(encoder("text").run(None, {"input_ids": np.array([ids], dtype=np.int64)})[0][0]), len(
        ids
    )


def read_text(im: Image.Image) -> list[str]:
    stream = io.BytesIO()
    im.thumbnail((1280, 1280))
    im.save(stream, format="PNG")
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", "eng", "--oem", "1", "--psm", "11", "tsv"],
        input=stream.getvalue(),
        capture_output=True,
        check=True,
        timeout=20,
        env=dict(os.environ, OMP_THREAD_LIMIT="1"),
    )
    tokens = []
    for line in result.stdout.decode(errors="replace").splitlines()[1:]:
        fields = line.split("\t", 11)
        if len(fields) != 12 or float(fields[10]) < 60:
            continue
        term = fields[11].strip(".,:;?!()[]“”").lower()
        if re.fullmatch(r"[\w$][\w$%./’-]{1,25}", term) and len(term) >= 2:
            tokens.append(term)
    return tokens


def load_frame(path: Path, ms: int | None) -> Image.Image:
    if ms is None:
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    blob = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-ss",
            str(ms / 1000),
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ],
        timeout=15,
    )
    return Image.open(io.BytesIO(blob)).convert("RGB")


@lru_cache(None)
def inspect(path: Path, ms: int | None, crop: bool = False) -> tuple:
    im = load_frame(path, ms)
    w, h = im.size
    if crop:
        im = im.crop((w // 2, h // 3, w, h * 3 // 4)).resize((1100, 850))
    square = ImageOps.pad(im, (224, 224), method=Image.Resampling.BICUBIC, color=(122, 116, 104))
    tensor = (np.asarray(square) / 255 - [0.48145466, 0.4578275, 0.40821073]) / [
        0.26862954,
        0.26130258,
        0.27577711,
    ]
    emb = encoder("vision").run(
        None, {"pixel_values": tensor.transpose(2, 0, 1)[None].astype("float32")}
    )[0][0]
    return unit(emb), dict(file=path.name, ms=ms, size=[w, h], ocr=read_text(im), crop=crop)


def media_file(root: Path, relative: str) -> Path:
    media = (Path(root) / "media").resolve()
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(media) or not path.is_file():
        raise ValueError("Missing or out-of-scope media asset")
    return path


def frames(c: dict, root: Path, detail: bool = False) -> Iterator[tuple]:
    windows = sorted(
        set(
            (s["segment_start_ms"], s["segment_end_ms"]) for d in c["deliveries"] for s in d["segments"]
        )
    )
    paths = c["ad"]["media_path"].splitlines()
    for rel in paths:
        path = media_file(root, rel)
        if path.suffix.lower() == ".mp4":
            for a, b in windows or [(0, 1000)]:
                if b <= a or a < 0:
                    raise ValueError("Invalid video interval")
                yield inspect(path, (a + b) // 2)
        else:
            yield inspect(path, None)
            if detail:
                yield inspect(path, None, True)
