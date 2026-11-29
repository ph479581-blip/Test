"""Motores de geração do H3 Studio.

DemoEngine  -> gera arquivos de teste (ffmpeg/PIL) sem GPU.
H3Engine    -> executa MiniMax-H3 via diffusers (ModularPipeline) para vídeo e imagem.
"""
import gc
import math
import os
import random
import subprocess
import time
from pathlib import Path

FPS = 24


def snap_frames(seconds: float) -> int:
    """O H3 aceita num_frames = 17*n + 5 (124 frames ~ 5s a 24 fps)."""
    target = max(1, round(seconds * FPS))
    n = max(0, math.ceil((target - 5) / 17))
    return 17 * n + 5


def snap32(v) -> int:
    """Largura e altura precisam ser múltiplos de 32."""
    return max(32, int(round(float(v) / 32)) * 32)


def pick_seed(seed) -> int:
    seed = int(seed) if seed not in (None, "", -1, "-1") else -1
    return seed if seed >= 0 else random.randint(0, 2**31 - 1)


class DemoEngine:
    name = "demo"
    description = "Modo demo (sem GPU): gera arquivos de teste para validar o fluxo."

    def run(self, job, out_dir: Path, progress):
        p = job["params"]
        seed = pick_seed(p.get("seed"))
        p["seed_used"] = seed
        out_dir.mkdir(parents=True, exist_ok=True)

        if p["mode"] == "image":
            from PIL import Image, ImageDraw

            w, h = snap32(p.get("width") or 768), snap32(p.get("height") or 768)
            p["width"], p["height"] = w, h
            rnd = random.Random(seed)
            c1 = tuple(rnd.randint(25, 220) for _ in range(3))
            c2 = tuple(rnd.randint(25, 220) for _ in range(3))
            img = Image.new("RGB", (w, h))
            d = ImageDraw.Draw(img)
            for y in range(h):
                t = y / max(1, h - 1)
                d.line([(0, y), (w, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(c1, c2)))
            for i in range(8):
                progress(i / 8, "gerando imagem (demo)…")
                time.sleep(0.15)
            name = f"{job['id']}.png"
            img.save(out_dir / name)
            return {"file": name, "kind": "image"}

        w = snap32(p.get("width") or 480)
        h = snap32(p.get("height") or 288)
        secs = max(1, min(15, float(p.get("seconds") or 5)))
        p["width"], p["height"] = w, h
        p["frames"] = snap_frames(secs)

        for i in range(10):
            progress(i / 10, "gerando vídeo (demo)…")
            time.sleep(0.2)
        name = f"{job['id']}.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={w}x{h}:rate={FPS}:duration={secs}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={300 + seed % 400}:duration={secs}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(out_dir / name),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("ffmpeg falhou: " + r.stderr[-400:])
        return {"file": name, "kind": "video"}


class H3Engine:
    name = "h3"
    description = "MiniMax-H3 via diffusers (ModularPipeline)."

    def __init__(self):
        self.repo = os.environ.get("H3_REPO", "MiniMaxAI/MiniMax-H3")
        self.image_repo = os.environ.get("H3_IMAGE_REPO", "")
        self.offload = os.environ.get("H3_OFFLOAD", "group")
        self.pipe = None
        self.manager = None
        self.loaded = None

    def _unload(self):
        self.pipe = None
        self.manager = None
        self.loaded = None
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

    def _ensure(self, workflow, progress):
        if self.loaded == workflow:
            return
        progress(0.0, f"carregando modelo ({workflow})… a primeira vez demora")
        self._unload()
        import torch
        from diffusers import ComponentsManager, ModularPipeline

        kw = {}
        if self.offload == "auto":
            self.manager = ComponentsManager()
            kw["components_manager"] = self.manager

        if workflow == "image":
            target_repo = self.image_repo or self.repo
            pipe = ModularPipeline.from_pretrained(target_repo, **kw)
            pipe.load_components(dtype=torch.bfloat16)
        elif workflow == "ref2va":
            pipe = ModularPipeline.from_pretrained(self.repo, workflow="ref2va", **kw)
            pipe.load_components(dtype=torch.bfloat16)
        else:
            pipe = ModularPipeline.from_pretrained(self.repo, **kw)
            pipe.load_components(workflow=workflow, dtype=torch.bfloat16)

        if self.offload == "auto":
            self.manager.enable_auto_cpu_offload(device="cuda", memory_reserve_margin="12GB")
        elif self.offload == "group":
            from diffusers.hooks import apply_group_offloading

            dev = dict(
                onload_device=torch.device("cuda"),
                offload_device=torch.device("cpu"),
                use_stream=True,
            )
            tr = getattr(pipe, "transformer_ref", None) if workflow == "ref2va" else None
            tr = tr if tr is not None else getattr(pipe, "transformer", None)
            if tr is not None:
                tr.requires_grad_(False)
                tr.enable_group_offload(offload_type="block_level", num_blocks_per_group=1, **dev)
            if hasattr(pipe, "text_encoder"):
                pipe.text_encoder.requires_grad_(False)
                apply_group_offloading(pipe.text_encoder.model, offload_type="leaf_level", **dev)
            if hasattr(pipe, "vae"):
                pipe.vae.to("cuda")
            if hasattr(pipe, "audio_vae"):
                pipe.audio_vae.to("cuda")
        else:
            pipe.to("cuda")

        self.pipe, self.loaded = pipe, workflow

    def run(self, job, out_dir: Path, progress):
        import torch

        p = job["params"]
        mode = p["mode"]
        seed = pick_seed(p.get("seed"))
        p["seed_used"] = seed

        if mode == "image":
            if not self.image_repo:
                raise RuntimeError(
                    "Defina H3_IMAGE_REPO com um repositório compatível para imagens ou use os modos de vídeo do MiniMax-H3."
                )
            self._ensure("image", progress)
            w, h = snap32(p.get("width") or 768), snap32(p.get("height") or 768)
            p["width"], p["height"] = w, h
            kwargs = dict(
                prompt=p["prompt"],
                width=w,
                height=h,
                generator=torch.Generator().manual_seed(seed),
            )
            if p.get("steps"):
                kwargs["num_inference_steps"] = int(p["steps"])
            progress(0.1, "gerando imagem…")
            result = self.pipe(**kwargs)
            img = result.images[0] if hasattr(result, "images") else result["images"][0]
            out_dir.mkdir(parents=True, exist_ok=True)
            name = f"{job['id']}.png"
            img.save(out_dir / name)
            return {"file": name, "kind": "image"}

        workflow = {"t2va": "t2va", "fl2va": "fl2va", "ref2va": "ref2va"}[mode]
        self._ensure(workflow, progress)

        frames = snap_frames(p.get("seconds") or 5)
        p["frames"] = frames
        kwargs = dict(
            prompt=p["prompt"],
            num_frames=frames,
            generator=torch.Generator().manual_seed(seed),
            output=["videos", "audio", "sampling_rate"],
        )
        if p.get("width") and p.get("height"):
            w, h = snap32(p["width"]), snap32(p["height"])
            p["width"], p["height"] = w, h
            kwargs["width"], kwargs["height"] = w, h
        if p.get("steps"):
            kwargs["num_inference_steps"] = int(p["steps"])

        files = job["files"]
        if mode == "fl2va":
            from diffusers.utils import load_image

            if files.get("image"):
                kwargs["image"] = load_image(files["image"])
            if files.get("last_image"):
                kwargs["last_image"] = load_image(files["last_image"])
            if "image" not in kwargs and "last_image" not in kwargs:
                raise RuntimeError("Envie ao menos o primeiro ou o último quadro.")
        elif mode == "ref2va":
            from diffusers.modular_pipelines.minimax_h3 import (
                MiniMaxH3AudioReference,
                MiniMaxH3ImageReference,
                MiniMaxH3VideoReference,
            )

            cls = {
                "image": MiniMaxH3ImageReference,
                "video": MiniMaxH3VideoReference,
                "audio": MiniMaxH3AudioReference,
            }
            refs = [cls[r["kind"]].from_file(r["path"]) for r in files.get("refs", [])]
            if not refs:
                raise RuntimeError("Envie ao menos uma referência (imagem, vídeo ou áudio).")
            kwargs["references"] = refs

        progress(0.05, "gerando… (o H3 não informa progresso por passo)")
        results = self.pipe(**kwargs)

        progress(0.97, "salvando mp4…")
        from diffusers.utils.export_utils import encode_video

        out_dir.mkdir(parents=True, exist_ok=True)
        name = f"{job['id']}.mp4"
        encode_video(
            results["videos"][0],
            fps=FPS,
            output_path=str(out_dir / name),
            audio=results["audio"][0],
            audio_sample_rate=results["sampling_rate"],
        )
        return {"file": name, "kind": "video"}


def make_engine():
    want = os.environ.get("H3_ENGINE", "auto").lower()
    if want == "demo":
        return DemoEngine()
    if want == "h3":
        return H3Engine()
    try:
        import diffusers  # noqa: F401
        import torch

        if torch.cuda.is_available():
            return H3Engine()
    except Exception:
        pass
    return DemoEngine()
