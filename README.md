# ComfyUI-NormalCrafterWrapper (Memory-Optimized Fork)

> 🔧 **This is a modified fork of [AIWarper/ComfyUI-NormalCrafterWrapper](https://github.com/AIWarper/ComfyUI-NormalCrafterWrapper).** See **[FORK_NOTES.md](FORK_NOTES.md)** for exactly what changed, why, and full credits/license notes.

A ComfyUI custom node for [NormalCrafter](https://github.com/Binyr/NormalCrafter) (Bin, Hu, Wang, Chen, Wang) — a video diffusion model that generates temporally consistent normal maps from input video frames, built on [Stability AI's Stable Video Diffusion](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt).

## Installation

1. Clone this repository into your `ComfyUI/custom_nodes/` directory:
   ```bash
   cd ComfyUI/custom_nodes/
   git clone <this-repo-url>
   ```
2. Install dependencies:
   ```bash
   ACTIVATE YOUR VENV FIRST
   cd ComfyUI-NormalCrafterWrapper
   pip install -r requirements.txt
   ```
3. **Download the model manually** (this fork does not auto-download): place the NormalCrafter model files (with `unet/`, `vae/`, and `image_encoder/` subfolders and a `model_index.json`) under:
   ```
   ComfyUI/models/normalcrafter_models/NormalCrafter/
   ```
4. Restart ComfyUI.

## Node: NormalCrafter (Process Video)

Takes a sequence of video frames and outputs a corresponding sequence of normal map images.

### Parameters

- **`images`**: Input image sequence (video frames).
- **`pipe_override`** (optional): A pre-loaded NormalCrafter pipeline instance, if you want to manage loading yourself.
- **`seed`**: Controls randomness for reproducible results.
- **`max_res_dimension`** (default: 1024): Max dimension (height or width) frames are resized to, preserving aspect ratio.
- **`window_size`** (default: 14): Number of consecutive frames processed together in a sliding window.
- **`time_step_size`** (default: 10): How far the sliding window advances between chunks; smaller than `window_size` creates overlap for smoother transitions.
- **`decode_chunk_size`** (default: 4): Number of latent frames the VAE decodes at once — primarily a VRAM control.
- **`enable_model_cpu_offload`** (default: True): Offloads the whole pipeline to CPU between model sub-components to save VRAM.
- **`enable_sequential_cpu_offload`** (default: False): More aggressive, more granular CPU offload — slower but uses less VRAM than model offload.
- **`use_xformers`** (`auto` / `disable` / `force`): Controls memory-efficient attention (see fallback chain above).

### Troubleshooting flicker / improving temporal consistency

- **Increase `window_size`** for more temporal context.
- **Use a `time_step_size` smaller than `window_size`** to create overlap between windows, which gets blended for smoother transitions.

### Dependencies

See `requirements.txt`. Core: `torch`, `diffusers`, `transformers`, `accelerate`, `mediapy`, `decord`, `numpy`, `Pillow`.
