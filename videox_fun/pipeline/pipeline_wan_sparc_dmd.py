"""WanSPARCPipeline sampling with the 4-step DMD-distilled student.

Same inputs, history handling (use_denoise_history) and decoding as WanSPARCPipeline; only the scheduler is the few-step
DMDFewStepScheduler and guidance stays 1 (the student was distilled from the guided teacher). The student LoRA is attached
to the transformer with videox_fun.models.wan_sparc_lora.attach_lora_for_inference.
"""

from ..utils.dmd_scheduler import DMDFewStepScheduler
from .pipeline_wan_sparc import WanSPARCPipeline


class WanSPARCDMDPipeline(WanSPARCPipeline):

    @classmethod
    def from_pipeline(cls, pipeline: WanSPARCPipeline, denoising_timesteps) -> "WanSPARCDMDPipeline":
        return cls(
            tokenizer=pipeline.tokenizer, text_encoder=pipeline.text_encoder, vae=pipeline.vae,
            transformer=pipeline.transformer, clip_image_encoder=pipeline.clip_image_encoder,
            scheduler=DMDFewStepScheduler(denoising_timesteps),
        )

    def __call__(self, *args, generator=None, guidance_scale: float = 1.0, **kwargs):
        if guidance_scale != 1.0:
            raise ValueError("the DMD student samples without classifier-free guidance (guidance_scale 1)")
        self.scheduler.generator = generator
        kwargs.pop("num_inference_steps", None)
        return super().__call__(*args, generator=generator, guidance_scale=1.0,
                                num_inference_steps=len(self.scheduler.denoising_timesteps), **kwargs)
