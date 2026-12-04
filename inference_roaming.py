"""SPARC infinite roaming inference.

Every scene ({data_dir}/{scene}: image.png, intrinsics.npy [N, 4], poses.npy [N, 4, 4] OpenCV C2W, prompts.txt with
alternating "<num_frames>" / "<caption>" lines) is generated chunk by chunk:

* chunk 0: the input image is the only history frame; MoGe-2 depth -> warp correspondence of the 9 identical conditions
* chunk k >= 1: the previous chunk's keyframes join the history bank, Depth Anything 3 re-estimates their depth together
  with related bank frames, and 9 condition frames [first, 4 best, last 4] are selected from the bank
* the DiT generates the target frames from the frame-level latents of the conditions (sparse correspondence attention);
  every generated frame is re-encoded as a frame-level latent for the history bank

The DiT runs sequence-parallel (Ulysses) on all GPUs; the geometry models and the history bank live on rank 0. Sampling
is the 50-step teacher with CFG, or with --use_dmd the 4-step DMD student (LoRA, no CFG). Finished chunks are loaded from
disk, so an interrupted run resumes where it stopped.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from diffusers import FlowMatchEulerDiscreteScheduler  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from modules.inference.first_chunk_processing import build_first_chunk_inputs  # noqa: E402
from modules.inference.second_chunk_processing import (HistoryGeometry, build_subsequent_chunk_inputs,  # noqa: E402
                                                        load_da3_model)
from modules.inference.visualization import (render_condition_warp_frames, render_count_frames,  # noqa: E402
                                             render_geo_filter_frames, save_warp_corres_images, write_video)
from modules.utils.moge_utils import load_moge_model  # noqa: E402
from videox_fun.models import AutoencoderKLWan, CLIPModel, WanT5EncoderModel, WanTransformer3DModel  # noqa: E402
from videox_fun.models.wan_sparc_attention import SPARCMaskConfig, enable_sparc_attention  # noqa: E402
from videox_fun.models.wan_sparc_lora import attach_lora_for_inference  # noqa: E402
from videox_fun.pipeline import WanSPARCDMDPipeline, WanSPARCPipeline  # noqa: E402
from videox_fun.utils.dmd_scheduler import DEFAULT_DENOISING_STEP_INDICES, dmd_denoising_timesteps  # noqa: E402
from videox_fun.utils.utils import filter_kwargs  # noqa: E402

CONFIG_PATH = ROOT / "config" / "wan2.1" / "wan_civitai.yaml"
WAN_SUBDIR = "Wan2.1-I2V-14B-480P"
SPARC_SUBDIR = "SPARC"
MOGE_SUBDIR = "moge-2-vitl-normal"
DA3_SUBDIR = "depth-anything-3"

HEIGHT, WIDTH, FPS = 480, 832, 16
NUM_CONDITION, NUM_LAST = 9, 4     # condition = [first frame, 4 best history frames, last 4 frames of the previous chunk]
DOWNSAMPLE_FACTOR = 16             # pixels per DiT token side (VAE 8 x patch 2)
TEMPORAL_FACTOR = 4                # frames per target latent
NUM_ATTENTION_HEADS = 40           # Ulysses splits the heads of Wan2.1-14B across the GPUs
VAE_BATCH = 8
NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, "
    "paintings, images, static, overall gray, worst quality, low quality, JPEG "
    "compression residue, ugly, incomplete, extra fingers, poorly drawn hands, "
    "poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, "
    "still picture, messy background, three legs, many people in the background, "
    "walking backwards, "
    "sun flare, halation, overexposure, hazy highlights"
)


def parse_args():
    parser = argparse.ArgumentParser(description="SPARC infinite roaming inference.")
    parser.add_argument("--data_dir", default="data/demo")
    parser.add_argument("--scene_dir", default="*", help="scene folder under data_dir; '*' runs every scene (quote it in the shell)")
    parser.add_argument("--max_chunk", type=int, default=-1, help="chunks to generate per scene; -1 for all of them")
    parser.add_argument("--checkpoint_dir", default="models_weight",
                        help=f"holds {WAN_SUBDIR}, {SPARC_SUBDIR}, {MOGE_SUBDIR} and {DA3_SUBDIR}")
    parser.add_argument("--output_dir", default="outputs/demo")
    parser.add_argument("--gpu_ids", type=int, nargs="+", default=[0], help=f"one Ulysses group; the GPU count must divide {NUM_ATTENTION_HEADS}")
    parser.add_argument("--guidance_scale", type=float, default=5.0, help="> 1 enables CFG (forced to 1 with --use_dmd)")
    parser.add_argument("--shift", type=float, default=5.0, help="sampling shift of the 50-step scheduler")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="denoising steps (4 with --use_dmd)")
    parser.add_argument("--use_dmd", action="store_true",
                        help=f"4-step DMD student: {SPARC_SUBDIR}/dmd_lora.safetensors on top of the SPARC DiT, without CFG")
    parser.add_argument("--seed", type=int, default=42, help="chunk k samples with seed + k")
    parser.add_argument("--geo_filter", action=argparse.BooleanOptionalAction, default=None,
                        help="drop the warp correspondences the other condition frames contradict (default: on for the "
                             "50-step teacher, off with --use_dmd)")
    parser.add_argument("--save_vis", action="store_true",
                        help="also save the diagnostics (condition meshes, warp correspondences, DA3 point clouds, ...)")
    parser.add_argument("--overwrite", action="store_true", help="regenerate finished chunks instead of resuming")
    args = parser.parse_args()
    if args.geo_filter is None:
        args.geo_filter = not args.use_dmd
    return args


# * Distributed

def launch_workers(gpu_ids) -> bool:
    """Re-launch this script under torchrun with one process per GPU; True in the launcher process."""
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"duplicate gpu_ids: {gpu_ids}")
    if NUM_ATTENTION_HEADS % len(gpu_ids):
        raise ValueError(f"Ulysses splits {NUM_ATTENTION_HEADS} heads; {len(gpu_ids)} GPUs do not divide them")
    if "WORLD_SIZE" in os.environ:
        return False
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in gpu_ids)
    if len(gpu_ids) == 1:
        return False
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={len(gpu_ids)}",
               __file__, *sys.argv[1:]]
    subprocess.run(command, check=True)
    return True


def init_parallel() -> SimpleNamespace:
    """All GPUs form one Ulysses group; a gloo group carries rank 0's chunk inputs (and waits out its preprocessing)."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1:
        torch.cuda.set_device(0)
        return SimpleNamespace(device=torch.device("cuda", 0), rank=0, world_size=1, cpu_group=None)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(hours=2))
    cpu_group = dist.new_group(backend="gloo", timeout=timedelta(hours=12))

    from videox_fun.dist import init_distributed_environment, initialize_model_parallel

    init_distributed_environment(rank=dist.get_rank(), world_size=world_size)
    initialize_model_parallel(data_parallel_degree=1, sequence_parallel_degree=world_size, ulysses_degree=world_size)
    return SimpleNamespace(device=torch.device("cuda", local_rank), rank=dist.get_rank(), world_size=world_size,
                           cpu_group=cpu_group)


def from_main(par: SimpleNamespace, value=None):
    """Every rank returns rank 0's value."""
    if par.cpu_group is None:
        return value
    payload = [value]
    dist.broadcast_object_list(payload, src=0, group=par.cpu_group)
    return payload[0]


class Tee:
    """stdout -> stdout + the current scene's log (the run log outside of scenes), every line prefixed with
    [month-day hour:minute:second]."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "a", encoding="utf-8")
        self.scene_file = None
        self.stdout = sys.stdout
        self.line_start = True

    def set_scene_log(self, path: Path | None) -> None:
        if self.scene_file is not None:
            self.scene_file.close()
        self.scene_file = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.scene_file = open(path, "a", encoding="utf-8")

    def write(self, text):
        lines = []
        for line in text.splitlines(keepends=True):
            if self.line_start and line != "\n":
                line = time.strftime("[%m-%d %H:%M:%S] ") + line
            self.line_start = line.endswith("\n")
            lines.append(line)
        text = "".join(lines)
        self.stdout.write(text)
        (self.scene_file or self.file).write(text)

    def flush(self):
        self.stdout.flush()
        (self.scene_file or self.file).flush()

    def __getattr__(self, name):
        return getattr(self.stdout, name)


# * Models

def load_pipeline(checkpoint_dir: Path, use_dmd: bool, par: SimpleNamespace) -> WanSPARCPipeline:
    """Wan2.1-I2V-14B with the SPARC self-attention (+ the DMD student LoRA), SPARC attention enabled, on par.device."""
    config = OmegaConf.load(CONFIG_PATH)
    wan_dir, sparc_dir = checkpoint_dir / WAN_SUBDIR, checkpoint_dir / SPARC_SUBDIR
    dtype = torch.bfloat16

    transformer = WanTransformer3DModel.from_pretrained(
        str(wan_dir / config["transformer_additional_kwargs"].get("transformer_subpath", "transformer")),
        transformer_additional_kwargs=OmegaConf.to_container(config["transformer_additional_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
    )
    _, unexpected = transformer.load_state_dict(load_file(str(sparc_dir / "self_attn.safetensors")), strict=False)
    if unexpected:
        raise RuntimeError(f"self_attn.safetensors: unexpected keys {unexpected[:5]}")
    vae = AutoencoderKLWan.from_pretrained(
        str(wan_dir / config["vae_kwargs"].get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
    ).to(dtype)
    tokenizer = AutoTokenizer.from_pretrained(str(wan_dir / config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer")))
    text_encoder = WanT5EncoderModel.from_pretrained(
        str(wan_dir / config["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder")),
        additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
    ).eval()
    clip_image_encoder = CLIPModel.from_pretrained(
        str(wan_dir / config["image_encoder_kwargs"].get("image_encoder_subpath", "image_encoder"))
    ).to(dtype).eval()
    scheduler = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(config["scheduler_kwargs"]))
    )
    pipeline = WanSPARCPipeline(transformer=transformer, vae=vae, tokenizer=tokenizer, text_encoder=text_encoder,
                                scheduler=scheduler, clip_image_encoder=clip_image_encoder)

    if use_dmd:
        lora_path = sparc_dir / "dmd_lora.safetensors"
        with safe_open(str(lora_path), framework="pt") as f:
            step_indices = (f.metadata() or {}).get("denoising_step_indices")
        step_indices = json.loads(step_indices) if step_indices else list(DEFAULT_DENOISING_STEP_INDICES)
        attach_lora_for_inference(transformer, lora_path)
        pipeline = WanSPARCDMDPipeline.from_pipeline(pipeline, dmd_denoising_timesteps(scheduler, step_indices))

    if par.world_size > 1:
        transformer.enable_multi_gpus_inference()
    enable_sparc_attention(transformer).mask_config = SPARCMaskConfig()
    pipeline.to(par.device)
    pipeline.set_progress_bar_config(disable=par.rank != 0)
    return pipeline


@torch.no_grad()
def encode_frame_latents(pipeline: WanSPARCPipeline, frames: np.ndarray) -> torch.Tensor:
    """[F, H, W, 3] uint8 -> [C, F, h, w] bf16 on CPU, every frame encoded as its own 1-frame video."""
    latents = []
    for s in range(0, len(frames), VAE_BATCH):
        video = torch.from_numpy(frames[s:s + VAE_BATCH]).permute(3, 0, 1, 2)[None].float() / 255.0
        latents.append(pipeline.encode_frame_latents(video, HEIGHT, WIDTH)[0].to(torch.bfloat16).cpu())
    return torch.cat(latents, dim=1)


# * Scene

def read_scene(scene_dir: Path) -> SimpleNamespace:
    image = np.array(Image.open(scene_dir / "image.png").convert("RGB"))
    intrinsics = np.load(scene_dir / "intrinsics.npy").astype(np.float32)  # [N, 4] in the image pixel grid
    poses = np.load(scene_dir / "poses.npy").astype(np.float64)  # [N, 4, 4] OpenCV C2W
    if image.shape[:2] != (HEIGHT, WIDTH):
        intrinsics[:, [0, 2]] *= WIDTH / image.shape[1]
        intrinsics[:, [1, 3]] *= HEIGHT / image.shape[0]
        image = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)

    lines = [line.strip() for line in (scene_dir / "prompts.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) % 2:
        raise ValueError(f"{scene_dir}/prompts.txt: expected (num_frames, prompt) line pairs, got {len(lines)} lines")
    chunks, start = [], 0
    for index in range(len(lines) // 2):
        length, prompt = int(lines[2 * index]), lines[2 * index + 1]
        # Chunk 0 starts at the input image itself, which is not generated.
        target = list(range(start + (index == 0), start + length))
        if len(target) % TEMPORAL_FACTOR:
            raise ValueError(f"{scene_dir} chunk {index}: {len(target)} target frames is not a multiple of {TEMPORAL_FACTOR}")
        chunks.append(SimpleNamespace(index=index, start=start, end=start + length, target=target, prompt=prompt))
        start += length
    if start > min(len(poses), len(intrinsics)):
        raise ValueError(f"{scene_dir}: prompts.txt covers {start} frames but the trajectory has {len(poses)}")
    return SimpleNamespace(
        name=scene_dir.name,
        image=image,
        intrinsics=intrinsics[:start],
        extrinsics=np.linalg.inv(poses[:start]).astype(np.float32),  # OpenCV W2C
        chunks=chunks,
        num_frames=start,
    )


class HistoryBank:
    """Rank 0: every frame generated so far, its frame-level latent and the history geometry."""

    def __init__(self, scene: SimpleNamespace, latent_shape):
        channels, latent_h, latent_w = latent_shape
        self.frames = np.zeros((scene.num_frames, *scene.image.shape), dtype=np.uint8)
        self.latents = torch.zeros((channels, scene.num_frames, latent_h, latent_w), dtype=torch.bfloat16)
        self.geometry = HistoryGeometry(scene.intrinsics, scene.extrinsics, scene_scale=float("nan"))


def save_atomic(path: Path, save_fn) -> None:
    """save_fn(file) writes to a temporary file that replaces path once complete."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        save_fn(f)
    os.replace(tmp, path)


def chunk_done(chunk_dir: Path) -> bool:
    return all((chunk_dir / name).is_file() for name in ("frames.npy", "latents.pt", "geometry.npz"))


def prepare_chunk(pipeline, scene, chunk, chunk_dir: Path, bank: HistoryBank, models: dict, args, device) -> tuple[dict, dict]:
    """Rank 0: geometry + condition selection; returns (DiT inputs, inputs kept for saving / visualization)."""
    vis_dir = chunk_dir / "vis" if args.save_vis else None
    geometry_path = chunk_dir / "geometry.npz"
    if chunk.index == 0:
        inputs = build_first_chunk_inputs(
            scene.image, scene.intrinsics, scene.extrinsics, chunk.target, models["moge"], device=device,
            num_condition=NUM_CONDITION, num_last=NUM_LAST, downsample_factor=DOWNSAMPLE_FACTOR,
            temporal_factor=TEMPORAL_FACTOR, vis_dir=vis_dir,
        )
        bank.geometry.scene_scale = inputs["scene_scale"]
        bank.frames[0] = scene.image
        bank.latents[:, :1] = encode_frame_latents(pipeline, scene.image[None])
        bank.geometry.save(geometry_path, [])
    else:
        if not args.overwrite and geometry_path.is_file():  # geometry done, generation interrupted
            bank.geometry.load(geometry_path)
        inputs = build_subsequent_chunk_inputs(
            bank.geometry, bank.frames[:chunk.start], chunk.start, chunk.target, models["da3"], device=device,
            num_last=NUM_LAST, num_best=NUM_CONDITION - 1 - NUM_LAST, downsample_factor=DOWNSAMPLE_FACTOR,
            temporal_factor=TEMPORAL_FACTOR, geo_filter=args.geo_filter, vis_dir=vis_dir,
        )
        if inputs["updated_frames"]:
            bank.geometry.save(geometry_path, inputs["updated_frames"], keyframes=inputs["keyframes"],
                               anchors=inputs["anchors"])

    condition = inputs["condition_frame_indices"]
    payload = {
        "prompt": chunk.prompt,
        "history_latents": bank.latents[:, torch.as_tensor(condition)].clone(),
        "warp_correspondence": torch.from_numpy(inputs["warp_corres"].astype(np.int32)),
        "frame_rope_indices": inputs["frame_rope_indices"],
        "num_frames": len(condition) + len(chunk.target) // TEMPORAL_FACTOR,
        "condition_frame_indices": condition,
        "generation_frame_indices": inputs["generation_frame_indices"],
    }
    save_atomic(chunk_dir / "pipeline_input.pt", lambda f: torch.save(payload, f))
    inputs["condition_images"] = bank.frames[condition]
    return payload, inputs


def save_chunk(pipeline, scene, chunk, chunk_dir: Path, scene_out: Path, bank: HistoryBank, video: torch.Tensor,
               payload: dict, inputs: dict, args) -> None:
    """Rank 0: the generated frames + their frame-level latents join the history bank; videos are saved."""
    frames = (video[0].permute(1, 2, 3, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)  # [9 + T, H, W, 3]
    generated = frames[len(payload["condition_frame_indices"]):]
    if len(generated) != len(chunk.target):
        raise RuntimeError(f"generated {len(generated)} frames for {len(chunk.target)} targets")

    bank.frames[chunk.target] = generated
    bank.latents[:, chunk.target[0]:chunk.target[-1] + 1] = encode_frame_latents(pipeline, generated)
    torch.cuda.empty_cache()
    write_video(generated, chunk_dir / "generated.mp4", FPS)
    save_atomic(chunk_dir / "latents.pt", lambda f: torch.save(bank.latents[:, chunk.start:chunk.end].clone(), f))
    save_atomic(chunk_dir / "frames.npy", lambda f: np.save(f, bank.frames[chunk.start:chunk.end]))  # last: chunk done
    write_video(bank.frames[:chunk.end], scene_out / "video.mp4", FPS)
    if args.save_vis:
        try:
            save_visualizations(scene, chunk, chunk_dir / "vis", frames, generated, payload, inputs)
        except Exception:
            traceback.print_exc()


def save_visualizations(scene, chunk, vis_dir: Path, frames: np.ndarray, generated: np.ndarray, payload: dict,
                        inputs: dict) -> None:
    vis_dir.mkdir(parents=True, exist_ok=True)
    condition = payload["condition_frame_indices"]
    write_video(frames, vis_dir / "output_with_condition.mp4", FPS)
    save_warp_corres_images(inputs["condition_warp_corres"], inputs["condition_images"], generated, condition,
                            chunk.target, vis_dir / "warp_corres", DOWNSAMPLE_FACTOR)
    if inputs["visibility_counts"] is not None:
        write_video(render_count_frames(inputs["visibility_counts"], generated, chunk.target, max_count=len(condition)),
                    vis_dir / "target_visibility_counts.mp4", FPS)
    if inputs.get("geo_filter") is not None:
        write_video(render_geo_filter_frames(inputs["geo_filter"], generated, chunk.target, DOWNSAMPLE_FACTOR),
                    vis_dir / "geo_filter.mp4", FPS)
    depths = inputs["condition_depths"]
    shown = condition[:len(depths)]
    write_video(render_condition_warp_frames(
        inputs["condition_images"][:len(depths)], depths, scene.intrinsics[shown], scene.extrinsics[shown],
        scene.intrinsics[chunk.target], scene.extrinsics[chunk.target], generated, shown, chunk.target,
        device=f"cuda:{torch.cuda.current_device()}",
    ), vis_dir / "condition_warp.mp4", FPS)
    torch.cuda.empty_cache()


def load_chunk(bank: HistoryBank, chunk, chunk_dir: Path) -> None:
    bank.frames[chunk.start:chunk.end] = np.load(chunk_dir / "frames.npy")
    bank.latents[:, chunk.start:chunk.end] = torch.load(chunk_dir / "latents.pt", map_location="cpu")
    bank.geometry.load(chunk_dir / "geometry.npz")


def run_scene(par, pipeline, scene_dir: Path, scene_out: Path, models: dict, args) -> None:
    main = par.rank == 0
    scene = read_scene(scene_dir)
    chunks = scene.chunks if args.max_chunk < 0 else scene.chunks[:args.max_chunk]
    vae_config = pipeline.vae.config
    latent_shape = (vae_config.latent_channels, HEIGHT // vae_config.spatial_compression_ratio,
                    WIDTH // vae_config.spatial_compression_ratio)
    bank = HistoryBank(scene, latent_shape) if main else None
    if main:
        sys.stdout.set_scene_log(scene_out / "log.txt")
        print(f"==== {scene.name}: {len(chunks)} / {len(scene.chunks)} chunks -> {scene_out}", flush=True)

    for chunk in chunks:
        started = time.time()
        chunk_dir = scene_out / f"chunk_{chunk.index:02d}"
        payload, inputs = None, None
        if main:
            try:
                chunk_dir.mkdir(parents=True, exist_ok=True)
                if not args.overwrite and chunk_done(chunk_dir):
                    load_chunk(bank, chunk, chunk_dir)
                    payload = "done"
                    print(f"[chunk {chunk.index}] loaded {chunk_dir}", flush=True)
                else:
                    print(f"[chunk {chunk.index} / {len(chunks) - 1}] frames [{chunk.start}, {chunk.end}) | {chunk.prompt}",
                          flush=True)
                    payload, inputs = prepare_chunk(pipeline, scene, chunk, chunk_dir, bank, models, args, par.device)
            except Exception:
                payload = f"rank 0 failed to prepare {scene.name} chunk {chunk.index}:\n{traceback.format_exc()}"
        payload = from_main(par, payload)
        if isinstance(payload, str):
            if payload == "done":
                continue
            raise RuntimeError(payload)
        prepared = time.time()

        video = pipeline(
            prompt=payload["prompt"],
            negative_prompt=NEGATIVE_PROMPT,
            num_frames=payload["num_frames"],
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            generator=torch.Generator(device=par.device).manual_seed(args.seed + chunk.index),
            shift=args.shift,
            history_latents=payload["history_latents"],
            latent_correspondence=payload["warp_correspondence"],
            frame_rope_indices=payload["frame_rope_indices"],
            clip_image=Image.fromarray(scene.image),
            use_denoise_history=True,
        ).videos  # [1, 3, 9 + T, H, W]
        generated = time.time()

        if main:
            save_chunk(pipeline, scene, chunk, chunk_dir, scene_out, bank, video, payload, inputs, args)
            print(f"[chunk {chunk.index}] condition {payload['condition_frame_indices'].tolist()} | prepare "
                  f"{prepared - started:.0f}s, generate {generated - prepared:.0f}s, save {time.time() - generated:.0f}s",
                  flush=True)
    if main:
        print(f"==== {scene.name} done: {scene_out / 'video.mp4'}", flush=True)
        sys.stdout.set_scene_log(None)


def main() -> None:
    args = parse_args()
    if launch_workers(args.gpu_ids):
        return
    par = init_parallel()
    output_dir, checkpoint_dir = Path(args.output_dir), Path(args.checkpoint_dir)
    if par.rank == 0:
        sys.stdout = Tee(output_dir / "log.txt")
        print(" ".join(sys.argv), flush=True)

    scene_dirs = sorted(Path(p) for p in glob.glob(os.path.join(args.data_dir, args.scene_dir)) if os.path.isdir(p))
    missing = [p for p in scene_dirs if not (p / "prompts.txt").is_file()]
    scene_dirs = [p for p in scene_dirs if p not in missing]
    if not scene_dirs:
        raise FileNotFoundError(f"no scene with prompts.txt matches {os.path.join(args.data_dir, args.scene_dir)}")

    pipeline = load_pipeline(checkpoint_dir, args.use_dmd, par)
    if args.use_dmd:  # the student's timesteps come with its LoRA and it samples without CFG
        args.guidance_scale, args.num_inference_steps = 1.0, len(pipeline.scheduler.timesteps)
    # Geometry models live on rank 0 only, loaded once for every chunk of every scene.
    models = {"moge": load_moge_model(str(checkpoint_dir / MOGE_SUBDIR), par.device),
              "da3": load_da3_model(str(checkpoint_dir / DA3_SUBDIR), par.device)} if par.rank == 0 else {}
    if par.rank == 0:
        sampler = (f"DMD student, timesteps {[round(float(t), 1) for t in pipeline.scheduler.timesteps]}" if args.use_dmd
                   else f"{args.num_inference_steps} steps, CFG {args.guidance_scale}, shift {args.shift}")
        print(f"SPARC: {sampler}, geo filter {'on' if args.geo_filter else 'off'}, {par.world_size} GPU(s), "
              f"{len(scene_dirs)} scenes {[p.name for p in scene_dirs]}"
              + (f", skipped (no prompts.txt) {[p.name for p in missing]}" if missing else ""), flush=True)

    for scene_dir in scene_dirs:
        run_scene(par, pipeline, scene_dir, output_dir / scene_dir.name, models, args)

    if dist.is_initialized():
        dist.barrier(group=par.cpu_group)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
