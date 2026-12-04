"""Few-step sampler of a DMD-distilled student (shared by DMD training, its validation and roaming inference).

At each timestep t_i of the list the student predicts the flow v, the sample becomes its x0 prediction
x0 = x_t - sigma_i * v, and x0 is re-noised with fresh noise to the next timestep: x = (1 - sigma_{i+1}) x0 + sigma_{i+1} eps.
The last step returns x0 itself. sigma = t / num_train_timesteps on the flow-matching grid.

Timesteps are given VideoX-Fun style (train_distill_lora.py --denoising_step_indices_list) as positions 1000 / 750 / 500 / 250
on the shift-5 training grid of 1000 timesteps, i.e. t = 1000 / 937.5 / 833.3 / 625.
"""

import torch
from diffusers import FlowMatchEulerDiscreteScheduler

DEFAULT_DENOISING_STEP_INDICES = (1000, 750, 500, 250)


def dmd_denoising_timesteps(train_scheduler: FlowMatchEulerDiscreteScheduler, step_indices=DEFAULT_DENOISING_STEP_INDICES) -> torch.Tensor:
    """[N] float timesteps of the student, noisiest first, on the shifted training grid of train_scheduler's config (a fresh
    instance: set_timesteps of an inference run leaves the scheduler on its own, shorter grid)."""
    train_scheduler = FlowMatchEulerDiscreteScheduler.from_config(train_scheduler.config)
    num_train = len(train_scheduler.timesteps)
    positions = torch.tensor([num_train - int(index) for index in step_indices])
    if (positions < 0).any() or (positions >= num_train).any() or not (positions[1:] > positions[:-1]).all():
        raise ValueError(f"step indices {list(step_indices)} must be decreasing values in (0, {num_train}]")
    return train_scheduler.timesteps[positions].float()


class DMDFewStepScheduler:
    """Scheduler interface of WanSPARCPipeline (set_timesteps / timesteps / sigmas / step) for the few-step sampler.

    num_inference_steps passed by the pipeline is ignored: the timestep list fixes the number of steps. The re-noising
    draws from `generator` (set it per call, see WanSPARCDMDPipeline).
    """

    order = 1

    def __init__(self, denoising_timesteps, num_train_timesteps: int = 1000):
        self.denoising_timesteps = torch.as_tensor(denoising_timesteps, dtype=torch.float32)
        self.num_train_timesteps = num_train_timesteps
        self.generator = None
        self.set_timesteps()

    def set_timesteps(self, num_inference_steps=None, device=None, **kwargs):
        self.timesteps = self.denoising_timesteps.to(device) if device is not None else self.denoising_timesteps.clone()
        self.sigmas = torch.cat([self.timesteps / self.num_train_timesteps, self.timesteps.new_zeros(1)])
        self._index = 0

    def step(self, model_output, timestep, sample, return_dict=False, **kwargs):
        index = int(torch.argmin((self.timesteps.to(sample.device) - float(timestep)).abs()))
        sigma, sigma_next = float(self.sigmas[index]), float(self.sigmas[index + 1])
        x0 = sample.float() - sigma * model_output.float()
        if index + 1 < len(self.timesteps):
            noise = torch.randn(x0.shape, generator=self.generator, device=x0.device, dtype=torch.float32)
            x0 = (1.0 - sigma_next) * x0 + sigma_next * noise
        return (x0.to(sample.dtype),)
