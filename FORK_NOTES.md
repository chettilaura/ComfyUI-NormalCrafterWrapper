# Fork notes

A modified fork of [AIWarper/ComfyUI-NormalCrafterWrapper](https://github.com/AIWarper/ComfyUI-NormalCrafterWrapper), a ComfyUI custom node for [NormalCrafter](https://github.com/Binyr/NormalCrafter) (Bin, Hu, Wang, Chen, Wang), built on [Stability AI's Stable Video Diffusion](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt).

This fork focuses on **production reliability and VRAM management**: running the node repeatedly in a batch/production context (rather than a single interactive generation) surfaced memory and dependency issues that the changes below address.

## What changed, and why

- **Local-only model loading, no auto-download.** The original node pulls model weights from the Hugging Face Hub on first run via `huggingface_hub.snapshot_download`. In a production/pipeline environment you generally want deployment to be reproducible and not dependent on an outbound network call the first time a node runs, so this fork requires the model to already exist on disk and fails fast with a clear error message if it doesn't, instead of silently downloading.
- **Explicit VRAM lifecycle management.** Added `comfy.model_management.unload_all_models()` + `torch.cuda.empty_cache()` before loading, and `torch.cuda.ipc_collect()` + `comfy.model_management.soft_empty_cache()` after processing, so the node plays nicely with other models resident in ComfyUI's memory manager instead of assuming it owns the whole GPU.
- **Granular offload controls.** Replaced the single `offload_pipe_to_cpu_on_finish` toggle with two independent options — `enable_model_cpu_offload` and `enable_sequential_cpu_offload` — so memory/speed tradeoffs can be tuned per-machine instead of being a single all-or-nothing switch.
- **Forced FP16 + autocast.** The pipeline (UNet, VAE, image encoder) now loads in FP16 consistently, and inference runs under `torch.autocast`, instead of branching on a runtime-selected dtype.
- **Xformers fallback chain.** `use_xformers` (`auto` / `disable` / `force`) tries xformers memory-efficient attention first and falls back to attention slicing only if xformers isn't active, rather than leaving the pipeline on default (slower, more memory-hungry) attention.
- **Fixed a missing `image_encoder` wire-up.** The pipeline requires a CLIP vision image encoder; this was not being passed into `NormalCrafterPipeline.from_pretrained(...)` in the version this fork started from, which is required for the pipeline to run correctly against a fully local model directory.

See [`dev-history/`](dev-history/) for the unmodified upstream file (`01_original_upstream.py`) and an intermediate refactor step (`02_intermediate_refactor.py`), kept for reference alongside the final version in [`normal_crafter_nodes.py`](normal_crafter_nodes.py).

## Credits & attribution

- Original ComfyUI wrapper: [AIWarper/ComfyUI-NormalCrafterWrapper](https://github.com/AIWarper/ComfyUI-NormalCrafterWrapper)
- Underlying research/model: [Binyr/NormalCrafter](https://github.com/Binyr/NormalCrafter)
- Video diffusion backbone: [stabilityai/stable-video-diffusion-img2vid-xt](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt)

The upstream repository does not include a LICENSE file, so it defaults to "all rights reserved" for the original author. This fork is shared publicly, with clear attribution, purely to document the technical changes described above — it does not claim any license over the original work. If you are the original author and have concerns about this fork, please open an issue.
