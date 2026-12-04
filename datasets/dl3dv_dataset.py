import os
from pathlib import Path

import torch
from torch.utils.data import Dataset

CACHE_NAME = "cache_latent.pt"


def held_out_scenes(roots, data_root: Path) -> set[str]:
    """subset/scene of every clip the symlinks in `roots` (validation / test dirs) point to."""
    real_root = Path(os.path.realpath(data_root))
    scenes = set()
    for root in roots:
        if not root.is_dir():
            continue
        for link in root.iterdir():
            real = Path(os.path.realpath(link))
            if real.is_dir() and real.is_relative_to(real_root):
                scenes.add(str(real.relative_to(real_root).parent))
    return scenes


def available_chunks(clip_dir: Path, chunk_names) -> list[str]:
    """The chunks of chunk_names whose cache_latent.pt exists (the caches are written atomically)."""
    return [name for name in chunk_names if (clip_dir / name / CACHE_NAME).is_file()]


class DL3DVSPARCDataset(Dataset):
    """One sample per line of `sample_list` (subset/scene/clip_xxx/chunk_xxx, e.g. scene_chunk_lists.txt), read from
    {data_root}/{line}/cache_latent.pt; every listed chunk of a clip is a separate training sample.
    """

    def __init__(self, data_root: Path, sample_list: Path, use_camera_adapter: bool = False):
        self.data_root = data_root
        self.use_camera_adapter = use_camera_adapter
        lines = (line.strip().rstrip("/") for line in sample_list.read_text().splitlines())
        self.samples = [tuple(line.rsplit("/", 1)) for line in lines if line]

    @property
    def clips(self) -> list[str]:
        return [clip for clip, _ in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        clip, chunk = self.samples[index]
        cache = torch.load(self.data_root / clip / chunk / CACHE_NAME, map_location="cpu", weights_only=False)
        sample = {
            "clip": clip, # clip_xxx
            "chunk": chunk,
            "latents": torch.cat([cache["condition_latents"], cache["gt_latents"]], dim=1), # * [16, 9 + 18, 60, 104]
            "num_history": cache["condition_latents"].shape[1], # * 9
            "prompt_embeds": cache["prompt_embeds"], 
            "clip_context": cache["clip_context"],
            "warp_correspondence": cache["warp_correspondence"], # * [18, 30, 52, 36, 3] -> [N_target, patch_H, patch_W, N_corres, 3]
            "frame_rope_indices": cache["frame_rope_indices"], # * [27] -> [0 * 5, 1, 2, ..., 22]
        }
        if self.use_camera_adapter:
            for key in ("condition_intrinsics", "generation_intrinsics", "condition_extrinsics", "generation_extrinsics", "sample_size"):
                sample[key] = cache[key]
            if "camera_image_size" in cache:
                sample["camera_image_size"] = cache["camera_image_size"]
        return sample


def first_item(batch):
    return batch[0]


if __name__ == "__main__":
    dataset = DL3DVSPARCDataset(Path("data/processed/DL3DV"), Path("data/processed/DL3DV/scene_chunk_lists.txt"))
    print(len(dataset))
    sample = dataset[0]

    # import ipdb; ipdb.set_trace()
    [print(key, sample[key].shape) if isinstance(sample[key], torch.Tensor) else print(key, sample[key]) for key in sample.keys()]