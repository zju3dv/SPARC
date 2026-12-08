<div align="center">

<img src="assets/sparc_icon.gif" alt="SPARC" width="600">

# SPARC: Geometry-Guided Attention Pruning for Long-Horizon Camera-Controlled Video Generation

### ARXIV 2026

<p>
  <a href="https://yzszy.github.io/">Zesong Yang</a><sup>1</sup>,
  <a href="https://chenweikai.github.io/">Weikai Chen</a><sup>2‡</sup>,
  <a href="https://scholar.google.com/citations?user=WhwTrhcAAAAJ&hl=zh-CN">Liyuan Cui</a><sup>1</sup>,
  <a href="https://y-u-a-n-l-i.github.io/">Yuan Li</a><sup>1</sup>,
  <a href="https://jaceyhuang.github.io/">Jiaxin Huang</a><sup>1</sup>,
  <a href="https://lutao2021.github.io/">Lutao Jiang</a><sup>3</sup>,
  Runze Zhang<sup>2</sup>,
  <br>
  Yingda Yin<sup>2</sup>,
  Xiaoyang Huang<sup>2</sup>,
  Kai Yan<sup>2</sup>,
  Keyang Luo<sup>2</sup>,
  Xin WANG<sup>2</sup>,
  <a href="http://www.cad.zju.edu.cn/home/bao">Hujun Bao</a><sup>1</sup>,
  <a href="https://zhpcui.github.io/">Zhaopeng Cui</a><sup>1†</sup>
</p>

<p>
  <sup>1</sup>State Key Laboratory of CAD&amp;CG, Zhejiang University &nbsp;&nbsp;
  <sup>2</sup>LIGHTSPEED &nbsp;&nbsp;
  <sup>3</sup>HKUST(GZ)
</p>

<p>
  <sup>‡</sup>Project Lead &nbsp;&nbsp; <sup>†</sup>Corresponding Author
</p>

[![Project Page](https://img.shields.io/badge/Project_Page-SPARC-2563eb?style=flat-square)](https://zju3dv.github.io/SPARC/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.34064-b31b1b?style=flat-square)](https://arxiv.org/abs/2611.34064)
[![Video](https://img.shields.io/badge/Video-YouTube-ff0000?style=flat-square&logo=youtube&logoColor=white)](https://zju3dv.github.io/SPARC/#video)
[![Hugging Face](https://img.shields.io/badge/🤗_Hugging_Face-Model-ffcc4d?style=flat-square)](https://huggingface.co/YZsZY/SPARC)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green?style=flat-square)](LICENSE)

</div>

<p align="center">
  <img src="assets/teaser.png" alt="SPARC teaser" width="100%">
</p>

## 📰 News

- **[2026-12-08]** Release inference code and [model weights](https://huggingface.co/YZsZY/SPARC). 🔥
- **[2026-11-25]** Release project page and arxiv paper. 🌏

## ✨ Overview

We provide the inference pipeline for SPARC, built on [Wan2.1-I2V-14B-480P](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P), with the following checkpoints on [Hugging Face](https://huggingface.co/YZsZY/SPARC):

- `self_attn.safetensors`: finetuned self-attention weights for our pruned sparse attention.
- `dmd_lora.safetensors`: a LoRA checkpoint for 4-step DMD inference.

## 🔬 Method overview

<p align="center">
  <img src="assets/pipeline.jpg" alt="SPARC pipeline" width="100%">
</p>

**System overview.** For each target chunk, SPARC establishes token-level correspondences with historical observations through local geometric projection, and prunes the backbone's native self-attention to focus on geometrically corresponding historical tokens and local spatiotemporal context for previously observed regions, while newly revealed regions retain dense attention. Historical RoPE re-indexing removes artificial temporal ordering among the retrieved observations; generated observations are appended to the history bank for continuous rollout.

## 🛠️ Environment Setup

```bash
git clone https://github.com/zju3dv/SPARC.git
cd SPARC
conda create -n sparc python=3.11 -y
conda activate sparc
# install the modules and download the used model weights
bash run_init_env.sh
```

SPARC relies on several pre-trained weights; `run_init_env.sh` automatically downloads them into `./models_weight`:

```
models_weight
├── depth-anything-3            # Depth Anything 3 (DA3NESTED-GIANT-LARGE-1.1)
├── moge-2-vitl-normal          # used to extract sky masks
├── SPARC
│   ├── dmd_lora.safetensors    # 4-step DMD LoRA
│   └── self_attn.safetensors   # finetuned self-attention
└── Wan2.1-I2V-14B-480P         # base video diffusion model
```

## 🚀 Quick Start

We provide test scenes in `data/demo`. To run a single scene:

```bash
bash run_demo.sh \
    --data_dir data/demo \
    --scene_dir beautiful-ancient-chinese-architecture \
    --max_chunk -1 \
    --checkpoint_dir models_weight \
    --output_dir outputs/demo/ \
    --gpu_ids 0 1 2 3 4 5 6 7 \
    --guidance_scale 5.0 \
    --shift 5.0 \
    --num_inference_steps 50 \
    --use_dmd
```

- `--data_dir`, `--scene_dir`: the input scene is `{data_dir}/{scene_dir}`; pass `--scene_dir "*"` (quoted) to run every scene under `data_dir`.
- `--max_chunk`: maximum number of chunks to generate per scene; `-1` generates all chunks.
- `--checkpoint_dir`: folder that holds all model weights (see the layout above).
- `--output_dir`: results of each scene are saved to `{output_dir}/{scene_dir}/`. Rerunning the same command resumes from the last finished chunk; add `--overwrite` to regenerate.
- `--gpu_ids`: GPUs used for sequence-parallel inference; the number of GPUs must divide 40 (e.g. 1, 2, 4, 8).
- `--num_inference_steps`: number of denoising steps.
- `--use_dmd`: sample with the 4-step DMD LoRA without CFG (`--guidance_scale` and `--num_inference_steps` are ignored). Remove it for 50-step sampling with CFG.

We verified inference on a single NVIDIA 96GB GPU with CUDA 12.4. Processing an 832x480 video at 81 frames requires approximately 40GB of VRAM. **We provide reference inference results in `reference_results`.**

### Run on your own data

Organize each scene following `data/demo`:

```
<scene_dir>
├── image.png        # 832x480 RGB first frame
├── intrinsics.npy   # [N_frames, 4] camera intrinsics (fx, fy, cx, cy) of each target frame
├── poses.npy        # [N_frames, 4, 4] camera-to-world poses (OpenCV convention)
└── prompts.txt      # per-chunk text prompts
```

`prompts.txt` alternates between a frame-count line and a prompt line for each chunk. We use 73 frames for the first chunk and 72 frames for each subsequent chunk:

```
73
<prompt of chunk 1>
72
<prompt of chunk 2>
...
```
**Note that** the scale of camera trajectory in `poses.npy` should be aligned with the [MoGe](https://github.com/microsoft/MoGe) depth predicted from `image.png`.

## 📄 License

Original SPARC code is licensed under [Apache 2.0](LICENSE).
Third-party components retain their respective licenses.

## 📝 Citation

If you find this work useful for your research, please consider citing:

```bibtex
@article{yang2026sparc,
  title   = {SPARC: Geometry-Guided Attention Pruning for Long-Horizon Camera-Controlled Video Generation},
  author  = {Yang, Zesong and Chen, Weikai and Cui, Liyuan and Li, Yuan and Huang, Jiaxin and
             Jiang, Lutao and Zhang, Runze and Yin, Yingda and Huang, Xiaoyang and Yan, Kai and
             Luo, Keyang and Wang, Xin and Bao, Hujun and Cui, Zhaopeng},
  journal = {arXiv preprint arXiv:2611.34064},
  year    = {2026}
}
```
