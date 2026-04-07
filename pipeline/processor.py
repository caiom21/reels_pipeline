import os
import uuid
import shutil
import logging
import subprocess
import json
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np

from config import FRAMES_DIR, OUTPUT_DIR, MAX_VIDEO_DURATION, MAX_FILE_SIZE_MB
from config import FHD_W, FHD_H, FPS_TARGET

logger = logging.getLogger(__name__)


class ProcessingError(Exception):
    pass


def _target_resolution(w, h):
    if h > w:
        return 1080, 1920
    return FHD_W, FHD_H


def _run(cmd, label="FFmpeg"):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        lines = [l for l in r.stderr.strip().split("\n")
                 if any(k in l.lower() for k in ["error", "invalid", "failed", "unsupported", "unrecognized"])]
        err = "\n".join(lines[-3:]) if lines else r.stderr[-300:]
        logger.error("ERR %s cmd: %s", label, " ".join(cmd))
        logger.error("ERR %s: %s", label, err)
        raise ProcessingError(label + ": " + err[:200])
    return r


def _get_info(vp):
    from pipeline.video import get_video_info
    return get_video_info(vp)


def process_image(img_array):
    """Upscale lanczos bicubico + nitidez + cor."""
    h, w = img_array.shape[:2]
    tw, th = _target_resolution(w, h)

    pil = Image.fromarray(img_array).convert("RGB")

    # Resize com LANCZOS (melhor qualidade) + filtro adicional
    ratio = min(tw / w, th / h)
    nw = (int(w * ratio) // 2) * 2
    nh = (int(h * ratio) // 2) * 2
    img = pil.resize((nw, nh), Image.LANCZOS)

    # Nitidez mais forte (nitidez profissional)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=120, threshold=2))

    # Cor equilibrada
    img = ImageEnhance.Color(img).enhance(1.15)
    img = ImageEnhance.Contrast(img).enhance(1.08)
    img = ImageEnhance.Brightness(img).enhance(1.02)

    # Letterbox
    px = np.array(img.resize((8, 8)))
    bg = (max(5, int(px.mean(axis=(0,1))[0]*0.08)),
          max(5, int(px.mean(axis=(0,1))[1]*0.08)),
          max(5, int(px.mean(axis=(0,1))[2]*0.08)))
    c = Image.new("RGB", (tw, th), bg)
    c.paste(img, ((tw-nw)//2, (th-nh)//2))

    return np.array(c), {
        "input_size": f"{w}x{h}",
        "after_upscale": f"{nw}x{nh}",
        "final_size": f"{tw}x{th}",
        "letterbox": nw<tw or nh<th,
        "color_filter": "natural",
        "action": "lanczos_resize",
        "orientation": "vertical" if tw==1080 else "horizontal",
    }


def process_video(input_path, progress_cb=None):
    """
    Pipeline 3 passes:
      1. vidstabdetect (detecta tremor)
      2. stabilize + upscale + cor + nitidez + audio (sem reencode desnecessario)
      3. FPS 60 + audio noise reduction suave
    """
    job_id = uuid.uuid4().hex[:8]

    def report(c, t, m):
        logger.info("[%s] %s (%s/%s)", job_id, m, c, t)
        if progress_cb:
            try: progress_cb(c, t, m)
            except: pass

    try:
        report(0, 100, "Analise...")
        info = _get_info(input_path)
        logger.info("[%s] %s", job_id, info)

        dur = info["duration"]
        if dur > MAX_VIDEO_DURATION:
            raise ProcessingError("Video longo: %0.fs (max %ss)" % (dur, MAX_VIDEO_DURATION))
        if info["size_mb"] > MAX_FILE_SIZE_MB:
            raise ProcessingError("Arquivo grande: %.1fMB" % info["size_mb"])

        w, h = info["width"], info["height"]
        tw, th = _target_resolution(w, h)
        orient = "vertical" if tw == 1080 else "horizontal"
        has_audio = info.get("has_audio", False)

        report(5, 100, "%dx%d -> %dx%d | %s | audio=%s" % (w, h, tw, th, orient, has_audio))

        jdir = os.path.join(FRAMES_DIR, job_id)
        os.makedirs(jdir, exist_ok=True)
        trf = os.path.join(jdir, "transforms.trf")
        stab = os.path.join(jdir, "stab.mp4")

        # ══════ PASS 1: detect shake ══════
        report(10, 100, "Detect tremor...")
        _run(["ffmpeg","-y","-i",input_path,"-vf",
              "vidstabdetect=shakiness=5:accuracy=9:result="+trf,
              "-f","null","-"], "vidstabdetect")
        report(20, 100, "Tremor OK")

        # ══════ PASS 2: stabilize + upscale + cor + nitidez + audio ══════
        report(30, 100, "Estabiliza + upscale + cor...")

        vf = "vidstabtransform=input="+trf+":smoothing=15:optalgo=gauss:zoom=1.05:crop=black,setsar=1"
        vf += ",scale=%d:%d:force_original_aspect_ratio=decrease:flags=lanczos" % (tw, th)
        vf += ",pad=%d:%d:(ow-iw)/2:(oh-ih)/2:black" % (tw, th)
        vf += ",unsharp=3:3:0.5:3:3:0.5"
        vf += ",eq=contrast=1.10:saturation=1.15:brightness=0.02"

        cmd2 = ["ffmpeg","-y","-i",input_path,
                "-vf", vf,
                "-c:v","libx264","-crf","16","-preset","medium","-pix_fmt","yuv420p"]

        if has_audio:
            cmd2 += ["-c:a","aac","-b:a","192k","-ar","48000"]
        else:
            cmd2 += ["-an"]

        cmd2.append(stab)
        _run(cmd2, "stabilize")
        report(50, 100, "Estabilizado")

        # ══════ PASS 3: FPS 60 + reencode final ══════
        report(60, 100, "FPS 60 + final...")
        out = os.path.join(OUTPUT_DIR, "upscaled_%s.mp4" % job_id)

        vf3 = "minterpolate=fps=%d:mi_mode=dup" % FPS_TARGET

        cmd3 = ["ffmpeg","-y","-i",stab,"-vf",vf3,
                "-c:v","libx264","-crf","15","-preset","medium","-pix_fmt","yuv420p",
                "-movflags","+faststart",
                out]

        if has_audio:
            # Audio: copy direto do stab (ja foi tratado no pass 2)
            # OU apply noise reduction leve
            af = "afftdn=nf=-20:dyn=0.5"
            cmd3 += ["-af", af]
            cmd3 += ["-c:a","aac","-b:a","192k","-ar","48000"]
        else:
            cmd3 += ["-an"]

        _run(cmd3, "fps+final")
        report(100, 100, "Concluido!")

        # cleanup
        try:
            os.remove(trf)
            os.remove(stab)
            os.rmdir(jdir)
        except: pass

        oi = _get_info(out)
        return {
            "output_path": out,
            "input_info": info,
            "output_info": oi,
            "scale": "lanczos+estabilizado",
            "n_frames": 0,
            "effective_fps": FPS_TARGET,
            "fps_interpolated": True,
            "job_id": job_id,
            "orientation": orient,
        }

    except ProcessingError:
        raise
    except Exception as e:
        logger.exception("[%s] Erro", job_id)
        raise ProcessingError("Erro: %s" % e) from e
