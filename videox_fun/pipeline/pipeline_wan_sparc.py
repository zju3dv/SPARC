"""SPARC history-conditioned generation on top of the Wan2.1 I2V DiT.

DiT input = [history chunk, target chunk] along time, each frame = noisy latent 16 + mask 4 + condition latent 16:

* history chunk: N_history frame-level latents (every history frame encoded as its own 1-frame video), mask 1,
  condition latent = the history latents;
* target chunk: N_target causal (4x temporally compressed) latents, mask 0, condition latent 0.

Self-attention uses the SPARC sparse pattern and the per-frame RoPE indices of videox_fun.models.wan_sparc_attention.
"""

import math
from typing import List, Optional, Union

import torch
import torchvision.transforms.functional as TF
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.utils.torch_utils import randn_tensor
from einops import rearrange
from PIL import Image

from ..models.wan_sparc_attention import enable_sparc_attention
from ..utils.fm_solvers import FlowDPMSolverMultistepScheduler, get_sampling_sigmas
from ..utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from .pipeline_wan_fun_inpaint import (WanFunInpaintPipeline, WanPipelineOutput,
                                       retrieve_timesteps)


class WanSPARCPipeline(WanFunInpaintPipeline):

    def _set_timesteps(self, num_inference_steps, timesteps, shift, device):
        if isinstance(self.scheduler, FlowMatchEulerDiscreteScheduler):
            # diffusers caches sigma_min / sigma_max at construction, so the shift only takes effect on a new instance.
            if getattr(self.scheduler, "shift", None) != shift:
                self.scheduler = self.scheduler.__class__.from_config(self.scheduler.config, shift=shift)
            return retrieve_timesteps(self.scheduler, num_inference_steps, device, timesteps, mu=1)[0]
        if isinstance(self.scheduler, FlowUniPCMultistepScheduler):
            self.scheduler.set_timesteps(num_inference_steps, device=device, shift=shift)
            return self.scheduler.timesteps
        if isinstance(self.scheduler, FlowDPMSolverMultistepScheduler):
            return retrieve_timesteps(self.scheduler, device=device, sigmas=get_sampling_sigmas(num_inference_steps, shift))[0]
        return retrieve_timesteps(self.scheduler, num_inference_steps, device, timesteps)[0]

    def encode_frame_latents(self, video: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """[B, 3, F, H, W] in [0, 1] -> [B, C, F, h, w], every frame encoded as its own 1-frame video."""
        b, _, f = video.shape[:3]
        frames = self.image_processor.preprocess(rearrange(video, "b c f h w -> (b f) c h w"), height=height, width=width)
        frames = frames.to(device=self._execution_device, dtype=self.vae.dtype).unsqueeze(2)
        latents = self.vae.encode(frames)[0].mode()
        return rearrange(latents, "(b f) c 1 h w -> b c f h w", b=b, f=f)

    def decode_frame_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """[B, C, F, h, w] frame-level latents -> [B, 3, F, H, W] in [-1, 1], every latent decoded as its own frame."""
        b = latents.shape[0]
        video = self.vae.decode(rearrange(latents, "b c f h w -> (b f) c 1 h w").to(self.vae.dtype)).sample
        return rearrange(video, "(b f) c 1 h w -> b c f h w", b=b)

    def decode_history_and_target(self, history_latents: torch.Tensor, target_latents: torch.Tensor) -> torch.Tensor:
        """-> [B, 3, N_history + 4 * N_target, H, W] in [0, 1].

        History latents are decoded frame by frame. The target latents were encoded behind the last history frame
        ([last history frame] + target frames), and the causal VAE encodes that first frame on its own, so its
        frame-level latent is the prefix the target latents are decoded behind; the prefix frame is dropped after.
        """
        history = self.decode_frame_latents(history_latents)
        target = self.vae.decode(torch.cat([history_latents[:, :, -1:], target_latents], dim=2).to(self.vae.dtype)).sample
        video = torch.cat([history, target[:, :, 1:]], dim=2)
        return (video / 2 + 0.5).clamp(0, 1).cpu().float()

    @torch.no_grad()
    def __call__(
        self,
        prompt: Optional[Union[str, List[str]]] = None,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        height: int = 480,
        width: int = 832,
        num_frames: int = 27,
        num_inference_steps: int = 50,
        timesteps: Optional[List[int]] = None,
        guidance_scale: float = 1.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        history_latents: Optional[torch.Tensor] = None,
        latent_correspondence: Optional[torch.Tensor] = None,
        frame_rope_indices: Optional[torch.Tensor] = None,
        clip_image: Optional[Image.Image] = None,
        use_denoise_history: bool = True,
        max_sequence_length: int = 512,
        shift: float = 5.0,
        output_type: str = "pil",
        return_dict: bool = True,
    ):
        """
        Args:
            num_frames: latent frames of the DiT sequence, N_history + N_target.
            history_latents: [C, N_history, h, w] or [B, C, N_history, h, w] frame-level history latents.
            latent_correspondence: [N_target, H/16, W/16, K, 3] (or with a leading batch dim of 1) of
                (history frame index, history token x, history token y), -1 = no correspondence.
            frame_rope_indices: [num_frames] temporal RoPE index of every latent frame; defaults to 0..num_frames-1.
            use_denoise_history: put the history frames on the noised ground-truth trajectory at every step instead of
                denoising them freely.
            output_type: "latent" returns the [B, C, num_frames, h, w] latents, anything else the decoded video
                [B, 3, N_history + 4 * N_target, H, W].
        """
        self.check_inputs(prompt, height, width, negative_prompt, None, prompt_embeds, negative_prompt_embeds)
        self._guidance_scale = guidance_scale
        self._attention_kwargs = None
        self._interrupt = False

        if prompt is not None:
            batch_size = 1 if isinstance(prompt, str) else len(prompt)
        else:
            batch_size = len(prompt_embeds)
        device = self._execution_device
        weight_dtype = self.text_encoder.dtype
        do_classifier_free_guidance = guidance_scale > 1.0

        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt,
            negative_prompt,
            do_classifier_free_guidance,
            num_videos_per_prompt=1,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            max_sequence_length=max_sequence_length,
            device=device,
        )
        in_prompt_embeds = negative_prompt_embeds + prompt_embeds if do_classifier_free_guidance else prompt_embeds

        timesteps = self._set_timesteps(num_inference_steps, timesteps, shift, device)
        self._num_timesteps = len(timesteps)

        # History latents
        if history_latents is None:
            raise ValueError("`history_latents` is required.")
        if history_latents.ndim == 4:
            history_latents = history_latents.unsqueeze(0)
        history_latents = history_latents.to(device=device, dtype=weight_dtype)
        if history_latents.shape[0] == 1 and batch_size > 1:
            history_latents = history_latents.expand(batch_size, -1, -1, -1, -1)

        latent_channels = self.vae.config.latent_channels
        latent_h = height // self.vae.config.spatial_compression_ratio
        latent_w = width // self.vae.config.spatial_compression_ratio
        num_history = history_latents.shape[2]
        num_target = num_frames - num_history
        if tuple(history_latents.shape) != (batch_size, latent_channels, num_history, latent_h, latent_w):
            raise ValueError(
                f"history_latents {tuple(history_latents.shape)} does not match "
                f"{(batch_size, latent_channels, num_history, latent_h, latent_w)}."
            )
        if num_target <= 0:
            raise ValueError(f"num_frames={num_frames} leaves no target frame after {num_history} history frames.")

        # Sparse attention inputs
        patch_h, patch_w = self.transformer.config.patch_size[1:]
        token_h, token_w = latent_h // patch_h, latent_w // patch_w
        if latent_correspondence is None:
            latent_correspondence = torch.full((num_target, token_h, token_w, 1, 3), -1, dtype=torch.long)
        if latent_correspondence.ndim == 6:
            if latent_correspondence.shape[0] != 1:
                raise ValueError("The sparse attention mask is shared across the batch; pass one latent_correspondence.")
            latent_correspondence = latent_correspondence[0]
        if tuple(latent_correspondence.shape[:3]) != (num_target, token_h, token_w):
            raise ValueError(
                f"latent_correspondence {tuple(latent_correspondence.shape)} does not match "
                f"{(num_target, token_h, token_w)} target tokens."
            )
        if frame_rope_indices is None:
            frame_rope_indices = torch.arange(num_frames)
        frame_rope_indices = torch.as_tensor(frame_rope_indices, dtype=torch.long).flatten().to(device)
        if frame_rope_indices.numel() != num_frames:
            raise ValueError(f"frame_rope_indices has {frame_rope_indices.numel()} entries for {num_frames} frames.")

        # Noise
        shape = (batch_size, latent_channels, num_frames, latent_h, latent_w)
        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=weight_dtype)
        else:
            latents = latents.to(device=device, dtype=weight_dtype)
        if hasattr(self.scheduler, "init_noise_sigma"):
            latents = latents * self.scheduler.init_noise_sigma
        history_noise = latents[:, :, :num_history].clone()

        # Condition y = [mask 4, condition latent 16]
        mask_latents = torch.zeros(batch_size, 4, num_frames, latent_h, latent_w, device=device, dtype=weight_dtype)
        mask_latents[:, :, :num_history] = 1
        condition_latents = torch.zeros_like(latents)
        condition_latents[:, :, :num_history] = history_latents
        y = torch.cat([mask_latents, condition_latents], dim=1)

        # CLIP context
        if clip_image is not None:
            clip_pixels = TF.to_tensor(clip_image).sub_(0.5).div_(0.5).to(device, weight_dtype)
            clip_context = self.clip_image_encoder([clip_pixels[:, None, :, :]])
        else:
            clip_pixels = TF.to_tensor(Image.new("RGB", (512, 512))).sub_(0.5).div_(0.5).to(device, weight_dtype)
            clip_context = torch.zeros_like(self.clip_image_encoder([clip_pixels[:, None, :, :]]))
        clip_context = clip_context.expand(batch_size, -1, -1)

        seq_len = num_frames * token_h * token_w
        sp_size = getattr(self.transformer, "sp_world_size", 1)
        state = getattr(self.transformer, "sparc_state", None) or enable_sparc_attention(self.transformer)
        state.set_inputs(latent_correspondence, frame_rope_indices, num_history)
        try:
            state.block_mask(int(math.ceil(seq_len / sp_size)) * sp_size, device)

            self.transformer.num_inference_steps = num_inference_steps
            with self.progress_bar(total=len(timesteps)) as progress_bar:
                for i, t in enumerate(timesteps):
                    self.transformer.current_steps = i
                    if use_denoise_history: # ! optional
                        sigma = self.scheduler.sigmas[i].to(device=device, dtype=torch.float32)
                        latents[:, :, :num_history] = (
                            (1.0 - sigma) * history_latents.float() + sigma * history_noise.float()
                        ).to(latents.dtype)

                    latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
                    if hasattr(self.scheduler, "scale_model_input"):
                        latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
                    y_input = torch.cat([y] * 2) if do_classifier_free_guidance else y
                    clip_input = torch.cat([clip_context] * 2) if do_classifier_free_guidance else clip_context
                    timestep = t.expand(latent_model_input.shape[0])

                    with torch.amp.autocast("cuda", dtype=weight_dtype), torch.cuda.device(device=device):
                        noise_pred = self.transformer(
                            x=latent_model_input,
                            context=in_prompt_embeds,
                            t=timestep,
                            seq_len=seq_len,
                            y=y_input,
                            clip_fea=clip_input,
                        )

                    if do_classifier_free_guidance:
                        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
                    latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                    progress_bar.update()
        finally:
            state.clear()

        latents[:, :, :num_history] = history_latents
        if output_type == "latent":
            video = latents
        else:
            video = self.decode_history_and_target(latents[:, :, :num_history], latents[:, :, num_history:])

        self.maybe_free_model_hooks()
        if not return_dict:
            return video
        return WanPipelineOutput(videos=video)
