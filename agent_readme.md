# 请帮我按照如下要求，整理当前项目的推理部分代码
* 原始的推理代码位于 @scripts/inference_roaming.sh 和 4-step DMD inference @scripts/inference_roaming_dmd.sh
* 帮我在 @run_demo.sh 和 @inference_roaming.py 基础上进行重新整理
* 帮我将代码中和 sgmem 相关的部分都改为 sparc, 比如 videox_fun/pipeline/pipeline_wan_sgmem.py -> videox_fun/pipeline/pipeline_wan_sparc.py
* 将推理代码按照如下要求进行整理:
    * 所有的模型权重路径都来自 @models_weight
    * 目前 50-steps 和 4-step DMD inference 分为两个代码实现，帮我进行统一为一份代码，权重也拷贝到了 @models_weight/SPARC
    * 目前 inference 的逻辑比较乱，同时代码不是很美观，帮我对其进行优化
    * 调用 depth anything 3 时，注意其路径为 extra_modules/Depth-Anything-3
    * 我希望最后的代码用法如下:
        ```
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
        其中具体的参数细节如下:
            * data_dir & scene_dir: 输入的数据路径 -> {data_dir}/{scene_dir}, 如果 scene_dir 为 "*", 表示推理 data_dir 的所有场景
            * max_chunk: 最多推理的 chunk 次数，如果为-1，则表示所有chunk
            * checkpoint_dir: 权重保存位置，包括 depth anything 3, moge, wan2.1-14B 等所有相关的模型权重
            * output_dir: 将每个场景的推理结果保存到 {output_dir}/{scene_dir}/
            * gpu_ids: 使用的 gpu 数量
            * shift: 推理采样使用的 shift
            * num_inference_steps: 去噪次数, 如果使用 use_dmd，默认为 4-steps
            * use_dmd: 使用 4-step DMD 去噪，需要加载 lora 权重 @models_weight/SPARC/dmd_lora.safetensors, 同时不使用 CFG
    * 注意，不使用 history-KV-cache
* 我提供了如下的容器:
    * taiji_client exec G085_aigc_3DGS_Zesong_Inference-1203_011018-LQ_ieg_TechCenter_O_TJ-GPU_4 8b1d89fea23512e201a237bc60000384 bash
    * taiji_client exec G085_aigc_3DGS_Zesong_Inference-1203_093554-LQ_ieg_TechCenter_O_TJ-GPU_8 8b1d8992a235134b01a2398b40440553 bash
    * 容器路径: /root/models_weight 都有对应的模型权重，但是需要将 models_weight/SPARC 拷贝到容器中
    * 容器当前都有推理任务，可以等其完成后执行任务
* 帮我对当前推理代码进行整理和优化，并且整理完后对 data/demo 中的数据都进行重新推理，包括 50-steps 和 4-steps DMD, 分别保存到 outputs/demo/{50-steps/4-steps-dmd}
* 可以将相关辅助代码保存到 tmp_agent_tools, 请自行决策方案
* 代码原始路径可以参考 @/apdcephfs_tj5/share_303570626/zesongyang/Codes/SGMem，注意当前代码不要考虑 wan2.1 1.3B 模型


# 帮我在当前的 README.md 按照标准学术仓库，结合如下内容进行更新，注意保持精简:
* 首先添加 huggingface 模型权重的链接: https://huggingface.co/YZsZY/SPARC
* 然后更新 News: [2026-12-xx] 开源了推理代码和模型权重
## 然后将 Overview 中的 Teaser 部分移到 News 之前，同时删除当前 Overview 中的文字内容，改成如下对模型权重的介绍:
    * We provides the inference pipeline for SPARC:
        * a finetuned self-attention checkpoint for sparse attention
        * a lora checkpoint for 4-step DMD inference
## 然后增加如下部分:
    * Environment Setup 模块
        ```bash
        git clone https://github.com/zju3dv/SPARC.git
        cd SPARC
        conda create -n sparc python=3.11 -y
        conda activate sparc
        # install the modules and download the used model weights
        bash run_init_env.sh
        ```
        * sparc relies on specific pre-trained weights, `run_init_env.sh` will automatically download them into ./models_weight folder:
            * 然后列一个 model weights 的 layout
                - models_weight
                    - depth-anything-3
                    - SPARC
                        - dmd_lora.safetensors
                        - self_attn.safetensors
                    - moge-2-vitl-normal # used for extract skymask
                    - Wan2.1-I2V-14B-480P # Base Video Diffusion Model
    * Quick Start 部分
        * 我们提供了测试数据 `data/demo`, 可以运行:
            ```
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
            * 解释各个参数
            * 我们在 single NVIDIA 96G GPU with CUDA 12.4 验证了推理; For inference, processing an 832x480 video at 81 frames requires approximately 40GB of VRAM
        * 如果希望 run on your own data, 请参考 data/demo 的数据格式:
            - image.png # 832 x 480 RGB image
            - intrinsics.npy # camera intrinsics of each target frames, np.array with shape [N_frames, 4] -> [fx,fy,cx,cy]
            - poses.npy # [N,4,4] (OpenCV camera-to-world)
            - prompts.txt # text prompt for each chunk, we use 73 frames for first chunk and 72 frames for subsequent chunks

# 帮我将推理结果保存到 reference_results:
* 将视频 /apdcephfs_tj5/share_303570626/zesongyang/Codes/SPARC/outputs/demo/{50-steps/4-steps-dmd}/{scene_name}/video_compress.mp4 拷贝到 reference_results/{50-steps/4-steps-dmd}/{scene_name}.mp4