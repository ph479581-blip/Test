"""Motores de geração do H3 Studio.

DemoEngine  -> gera arquivos de teste (ffmpeg/PIL) sem GPU.
H3Engine    -> executa MiniMax-H3 / 10Eros-Max via diffusers (ModularPipeline).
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


def pick_dtype():
    import torch

    want = os.environ.get("H3_DTYPE", "auto").lower()
    if want == "bf16":
        return torch.bfloat16
    if want == "fp16":
        return torch.float16
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def load_single_transformer_weights(transformer, file_path: str, dtype):
    """Carrega checkpoint .safetensors único (incl. ComfyUI hybrid-int8/fp8) no transformer."""
    import torch
    from safetensors.torch import load_file

    raw = load_file(file_path, device="cpu")
    prefixes = ("model.diffusion_model.", "diffusion_model.", "transformer.")
    normalized = {}
    for k, v in raw.items():
        nk = k
        for p in prefixes:
            if nk.startswith(p):
                nk = nk[len(p) :]
                break
        normalized[nk] = v
    raw.clear()

    skip_suffixes = (".comfy_quant", ".input_scale", ".scale_input", ".weight_scale", ".scale_weight")
    clean = {}
    for k, v in normalized.items():
        if k.endswith(skip_suffixes):
            continue
        if k.endswith(".weight"):
            base = k[:-7]
            scale = normalized.get(f"{base}.weight_scale")
            if scale is None:
                scale = normalized.get(f"{base}.scale_weight")
            if scale is not None:
                clean[k] = (v.to(torch.float32) * scale.to(torch.float32)).to(dtype)
                continue
        clean[k] = v.to(dtype) if v.is_floating_point() else v
    normalized.clear()

    missing, unexpected = transformer.load_state_dict(clean, strict=False, assign=True)
    print(
        f"[H3Engine] Checkpoint único carregado: {Path(file_path).name} "
        f"(faltando={len(missing)}, extras={len(unexpected)})"
    )
    clean.clear()
    gc.collect()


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

    def __init__(self):
        self.base_repo = os.environ.get("H3_REPO", "MiniMaxAI/MiniMax-H3")
        self.transformer_file = os.environ.get("H3_TRANSFORMER_FILE", "").strip()
        self.image_repo = os.environ.get("H3_IMAGE_REPO", "").strip()
        self.offload = os.environ.get("H3_OFFLOAD", "group")
        default_steps_env = os.environ.get("H3_DEFAULT_STEPS", "").strip()
        self.default_steps = int(default_steps_env) if default_steps_env else (8 if self.transformer_file else None)
        default_guid_env = os.environ.get("H3_GUIDANCE", "").strip()
        self.default_guidance = float(default_guid_env) if default_guid_env else (1.0 if self.transformer_file else None)
        self.repo = Path(self.transformer_file).name if self.transformer_file else self.base_repo
        self.description = (
            f"10Eros-Max 8stepTurbo ({self.repo})"
            if self.transformer_file
            else f"MiniMax-H3 ({self.base_repo}) via diffusers."
        )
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

        dtype = pick_dtype()
        kw = {}
        if self.offload == "auto":
            self.manager = ComponentsManager()
            kw["components_manager"] = self.manager

        if workflow == "image":
            target_repo = self.image_repo or self.base_repo
            pipe = ModularPipeline.from_pretrained(target_repo, **kw)
            pipe.load_components(dtype=dtype)
        elif workflow == "ref2va":
            pipe = ModularPipeline.from_pretrained(self.base_repo, workflow="ref2va", **kw)
            pipe.load_components(dtype=dtype)
        else:
            pipe = ModularPipeline.from_pretrained(self.base_repo, **kw)
            if self.transformer_file and os.path.isfile(self.transformer_file):
                progress(0.02, "carregando componentes base e 10Eros-Max int8…")
                comp_names = getattr(pipe, "component_names", None)
                if comp_names:
                    support_names = [n for n in comp_names if n not in ("transformer", "transformer_ref")]
                    pipe.load_components(names=support_names, workflow=workflow, dtype=dtype)
                else:
                    pipe.load_components(workflow=workflow, dtype=dtype)

                from diffusers import MiniMaxH3Transformer3DModel

                cfg = MiniMaxH3Transformer3DModel.load_config(self.base_repo, subfolder="transformer")
                tr = MiniMaxH3Transformer3DModel.from_config(cfg).to(dtype)
                load_single_transformer_weights(tr, self.transformer_file, dtype)
                if hasattr(pipe, "update_components"):
                    pipe.update_components(transformer=tr)
                else:
                    pipe.transformer = tr
            else:
                pipe.load_components(workflow=workflow, dtype=dtype)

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
                if hasattr(pipe.vae, "enable_tiling"):
                    pipe.vae.enable_tiling()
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
            elif self.default_steps:
                kwargs["num_inference_steps"] = self.default_steps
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
        elif self.default_steps:
            kwargs["num_inference_steps"] = self.default_steps

        if p.get("guidance") is not None:
            kwargs["guidance_scale"] = float(p["guidance"])
        elif self.default_guidance is not None:
            kwargs["guidance_scale"] = self.default_guidance

        lora_loaded = False
        if p.get("lora") and hasattr(self.pipe, "load_lora_weights"):
            progress(0.04, "aplicando LoRA…")
            lora_scale = float(p.get("lora_scale") or 1.0)
            self.pipe.load_lora_weights(p["lora"])
            if hasattr(self.pipe, "fuse_lora"):
                self.pipe.fuse_lora(lora_scale=lora_scale)
            lora_loaded = True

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
        try:
            results = self.pipe(**kwargs)
        finally:
            if lora_loaded:
                try:
                    if hasattr(self.pipe, "unfuse_lora"):
                        self.pipe.unfuse_lora()
                    if hasattr(self.pipe, "unload_lora_weights"):
                        self.pipe.unload_lora_weights()
                except Exception:
                    pass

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
