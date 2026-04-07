import os
import math
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageEnhance
from config import MODELS, TILE_SIZE, TILE_PAD

# ── Correção de cor ──────────────────────────────────────
# Saturação: compensa wash-out do modelo ONNX
SATURATION_FACTOR = 1.20

COLOR_FILTERS = {
    "natural": {
        "brightness": 1.02,
        "saturation": SATURATION_FACTOR,
        "contrast":   1.05,
        "gamma":      0.95,
    },
}

DEFAULT_FILTER = "natural"


def apply_color_correction(img: np.ndarray) -> np.ndarray:
    """Correção de cor pós-upscale: saturação + contraste + gamma."""
    preset = COLOR_FILTERS[DEFAULT_FILTER]
    im = Image.fromarray(img)

    # Gamma: abre sombras (valor < 1)
    gamma = preset["gamma"]
    if gamma != 1.0:
        data = np.array(im, dtype=np.float32)
        data = np.clip(255.0 * (data / 255.0) ** gamma, 0, 255).astype(np.uint8)
        im = Image.fromarray(data)

    # Brightness
    b = preset["brightness"]
    if b != 1.0:
        im = ImageEnhance.Brightness(im).enhance(b)

    # Saturation
    s = preset["saturation"]
    if s != 1.0:
        im = ImageEnhance.Color(im).enhance(s)

    # Contrast
    c = preset["contrast"]
    if c != 1.0:
        im = ImageEnhance.Contrast(im).enhance(c)

    return np.array(im)


class RealESRGANONNX:
    """Upscaler RealESRGAN via ONNX com tiling para baixo consumo de RAM."""

    def __init__(self, scale: int = 2):
        if scale not in MODELS:
            raise ValueError(f"Scale {scale}x não suportado. Modelos: {list(MODELS.keys())}")

        onnx_path = MODELS[scale]
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"Modelo ONNX não encontrado: {onnx_path}")

        self.scale = scale
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.sess = ort.InferenceSession(
            onnx_path, sess_options=opts,
            providers=['CPUExecutionProvider']
        )

    def _upscale_tile(self, tile_rgb: np.ndarray) -> np.ndarray:
        inp = tile_rgb.astype(np.float32) / 255.0
        inp = np.transpose(inp, (2, 0, 1))[None]
        out = self.sess.run(None, {'input': inp})[0]
        out = np.clip(out[0], 0, 1)
        out = np.transpose(out, (1, 2, 0))
        return (out * 255).round().astype(np.uint8)

    def upscale(self, img: np.ndarray) -> np.ndarray:
        """Upscala imagem com tiling para economizar RAM."""
        h, w = img.shape[:2]
        s = self.scale

        # Tile pequeno para notebook fraco
        tile_h, tile_w = TILE_SIZE, TILE_SIZE
        pad = TILE_PAD

        out_h, out_w = h * s, w * s
        output = np.zeros((out_h, out_w, 3), dtype=np.uint8)

        tiles_y = max(1, math.ceil(h * s / (tile_h * s)))
        tiles_x = max(1, math.ceil(w * s / (tile_w * s)))

        # Simplifica: tile_size é medido na entrada
        tiles_x = math.ceil(w / tile_w)
        tiles_y = math.ceil(h / tile_h)

        for ty in range(tiles_y):
            for tx in range(tiles_x):
                x1 = max(tx * tile_w - pad, 0)
                y1 = max(ty * tile_h - pad, 0)
                x2 = min((tx + 1) * tile_w + pad, w)
                y2 = min((ty + 1) * tile_h + pad, h)

                upscaled = self._upscale_tile(img[y1:y2, x1:x2])

                # Região válida no output
                sx1 = (0 if tx == 0 else pad * s)
                sy1 = (0 if ty == 0 else pad * s)
                sx2 = upscaled.shape[1] if tx == tiles_x - 1 else (tile_w + pad) * s
                sy2 = upscaled.shape[0] if ty == tiles_y - 1 else (tile_h + pad) * s

                ox1 = x1 * s + sx1
                oy1 = y1 * s + sy1
                ow = sx2 - sx1
                oh = sy2 - sy1
                ox2 = min(ox1 + ow, out_w)
                oy2 = min(oy1 + oh, out_h)

                cw = ox2 - ox1
                ch = oy2 - oy1
                output[oy1:oy2, ox1:ox2] = upscaled[sy1:sy1+ch, sx1:sx1+cw]

        return output
