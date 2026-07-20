# ComfyUI/custom_nodes/ComfyUI-NormalCrafter/normal_crafter_nodes.py

import torch
import torchvision.transforms as transforms
import torch.nn.functional as F
import numpy as np
from PIL import Image
import os
import logging

import comfy.model_management
import model_management
import comfy.utils
from comfy.utils import common_upscale
import folder_paths # ComfyUI's way to get model paths

# --- REGISTER FOLDER PATHS FOR YAML ---
# Register the "normalcrafter" category pointing to the parent folder
NC_BASE_PATH = os.path.join(folder_paths.models_dir, "normalcrafter_models")
folder_paths.add_model_folder_path("normalcrafter_models", NC_BASE_PATH)

# Handle PIL version compatibility
try:
    LANCZOS = Image.Resampling.LANCZOS
except AttributeError:
    LANCZOS = Image.LANCZOS

# Try to import required components (Removed huggingface_hub)
try:
    from diffusers import AutoencoderKLTemporalDecoder
    from transformers import CLIPVisionModelWithProjection
except ImportError:
    print("ComfyUI-NormalCrafter: Missing essential libraries. Please ensure 'diffusers', 'transformers', and 'accelerate' are installed.")

try:
    # This assumes the 'normalcrafter' directory is correctly placed within ComfyUI-NormalCrafter
    from .normalcrafter.normal_crafter_ppl import NormalCrafterPipeline
    from .normalcrafter.unet import DiffusersUNetSpatioTemporalConditionModelNormalCrafter
except ImportError as e:
    print(f"ComfyUI-NormalCrafter: Error importing NormalCrafter components: {e}. "
          "Ensure the 'normalcrafter' directory is correctly placed inside 'ComfyUI-NormalCrafter'.")

# Global variable to cache the pipeline
NORMALCRAFTER_PIPE = None
CURRENT_PIPE_CONFIG = {} 
NORMALCRAFTER_REPO_NAME = "NormalCrafter" # Subfolder name designated by the model creator

class DetailTransfer:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "target": ("IMAGE", ),
                "source": ("IMAGE", ),
                "mode": ([
                    "add",
                    "multiply",
                    "screen",
                    "overlay",
                    "soft_light",
                    "hard_light",
                    "color_dodge",
                    "color_burn",
                    "difference",
                    "exclusion",
                    "divide",
                    ], 
                    {"default": "add"}
                    ),
                "blur_sigma": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 100.0, "step": 0.01}),
                "blend_factor": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.001,  "round": 0.001}),
            },
            "optional": {
                "mask": ("MASK", ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "process"
    CATEGORY = "NormalCrafter"

    def adjust_mask(self, mask, target_tensor):
        if len(mask.shape) == 3:
            mask = mask.unsqueeze(1)
            target_channels = target_tensor.shape[1]
            mask = mask.expand(-1, target_channels, -1, -1)
        return mask

    def process(self, target, source, mode, blur_sigma, blend_factor, mask=None):
        B, H, W, C = target.shape
        device = model_management.get_torch_device()
        target_tensor = target.permute(0, 3, 1, 2).clone().to(device)
        source_tensor = source.permute(0, 3, 1, 2).clone().to(device)

        if target.shape[1:] != source.shape[1:]:
            source_tensor = comfy.utils.common_upscale(source_tensor, W, H, "bilinear", "disabled")

        if source.shape[0] < B:
            source_tensor = source_tensor[0].unsqueeze(0).repeat(B, 1, 1, 1)

        kernel_size = int(6 * int(blur_sigma) + 1)
        gaussian_blur = transforms.GaussianBlur(kernel_size=(kernel_size, kernel_size), sigma=(blur_sigma, blur_sigma))

        blurred_target = gaussian_blur(target_tensor)
        blurred_source = gaussian_blur(source_tensor)
        
        if mode == "add":
            tensor_out = (source_tensor - blurred_source) + blurred_target
        elif mode == "multiply":
            tensor_out = source_tensor * blurred_target
        elif mode == "screen":
            tensor_out = 1 - (1 - source_tensor) * (1 - blurred_target)
        elif mode == "overlay":
            tensor_out = torch.where(blurred_target < 0.5, 2 * source_tensor * blurred_target, 1 - 2 * (1 - source_tensor) * (1 - blurred_target))
        elif mode == "soft_light":
            tensor_out = (1 - 2 * blurred_target) * source_tensor**2 + 2 * blurred_target * source_tensor
        elif mode == "hard_light":
            tensor_out = torch.where(source_tensor < 0.5, 2 * source_tensor * blurred_target, 1 - 2 * (1 - source_tensor) * (1 - blurred_target))
        elif mode == "difference":
            tensor_out = torch.abs(blurred_target - source_tensor)
        elif mode == "exclusion":
            tensor_out = 0.5 - 2 * (blurred_target - 0.5) * (source_tensor - 0.5)
        elif mode == "color_dodge":
            tensor_out = blurred_target / (1 - source_tensor)
        elif mode == "color_burn":
            tensor_out = 1 - (1 - blurred_target) / source_tensor
        elif mode == "divide":
            tensor_out = (source_tensor / blurred_source) * blurred_target
        else:
            tensor_out = source_tensor
        
        tensor_out = torch.lerp(target_tensor, tensor_out, blend_factor)
        if mask is not None:
            mask = self.adjust_mask(mask, target_tensor)
            mask = mask.to(device)
            tensor_out = torch.lerp(target_tensor, tensor_out, mask)
        tensor_out = torch.clamp(tensor_out, 0, 1)
        tensor_out = tensor_out.permute(0, 2, 3, 1).cpu().float()
        return (tensor_out,)


class NormalCrafterNode:
    def __init__(self):
        self.pipe = None 
        self.last_processed_dimensions = None 

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff}),
                "max_res_dimension": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
                "window_size": ("INT", {"default": 14, "min": 2, "max": 64}),
                "time_step_size": ("INT", {"default": 10, "min": 1, "max": 64}),
                "decode_chunk_size": ("INT", {"default": 4, "min": 1, "max": 64}),
                # --- NEW MEMORY MANAGEMENT CONTROLS ---
                "enable_model_cpu_offload": ("BOOLEAN", {"default": True}),
                "enable_sequential_cpu_offload": ("BOOLEAN", {"default": False}),
                "use_xformers": (["auto", "disable", "force"], {"default": "auto"}),
            },
            "optional": {
                "pipe_override": ("NORMALCRAFTER_PIPE",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "process"
    CATEGORY = "NormalCrafter"

    def _get_local_nc_model_path(self):
        base_paths = folder_paths.get_folder_paths("normalcrafter_models")
        for path in base_paths:
            if os.path.exists(os.path.join(path, "model_index.json")):
                return path
            potential_path = os.path.join(path, NORMALCRAFTER_REPO_NAME)
            if os.path.exists(os.path.join(potential_path, "model_index.json")):
                return potential_path
        return os.path.join(NC_BASE_PATH, NORMALCRAFTER_REPO_NAME)

    def _check_local_model_exists(self):
        local_nc_path = self._get_local_nc_model_path()
        unet_config_path = os.path.join(local_nc_path, "unet", "config.json")
        if not os.path.exists(unet_config_path):
            error_msg = (f"\n[NormalCrafter ERROR] Model NOT found!\n"
                         f"The node looked in: {os.path.abspath(local_nc_path)}\n")
            print(error_msg)
            raise FileNotFoundError(error_msg)
        return local_nc_path

    def _configure_xformers(self, pipe, use_xformers="auto"):
        if use_xformers == "disable":
            if hasattr(pipe, 'disable_xformers_memory_efficient_attention'):
                pipe.disable_xformers_memory_efficient_attention()
        elif use_xformers == "force":
            if hasattr(pipe, 'enable_xformers_memory_efficient_attention'):
                pipe.enable_xformers_memory_efficient_attention()
        else: 
            if hasattr(pipe, 'enable_xformers_memory_efficient_attention'):
                try:
                    pipe.enable_xformers_memory_efficient_attention()
                except:
                    pass

    def _load_pipeline(self, enable_model_cpu_offload, enable_sequential_cpu_offload, use_xformers="auto"):
        global NORMALCRAFTER_PIPE
        
        target_device_for_this_run = comfy.model_management.get_torch_device()
        
        # FORCE FP16 EVERYWHERE (both VAE and UNet)
        final_torch_dtype_for_load = torch.float16

        if NORMALCRAFTER_PIPE is None:
            print(f"ComfyUI-NormalCrafter: Loading local model...")
            local_nc_model_path = self._check_local_model_exists()

            # CLEAR VRAM BEFORE LOADING
            comfy.model_management.unload_all_models()
            torch.cuda.empty_cache()
            print("ComfyUI-NormalCrafter: VRAM cleared before loading.")

            # Load components, forced to float16
            unet = DiffusersUNetSpatioTemporalConditionModelNormalCrafter.from_pretrained(
                local_nc_model_path, subfolder="unet", low_cpu_mem_usage=True, 
                torch_dtype=final_torch_dtype_for_load, local_files_only=True
            )
            vae = AutoencoderKLTemporalDecoder.from_pretrained(
                local_nc_model_path, subfolder="vae", low_cpu_mem_usage=True, 
                torch_dtype=final_torch_dtype_for_load, local_files_only=True
            )

            from transformers import CLIPVisionModelWithProjection
            image_encoder = CLIPVisionModelWithProjection.from_pretrained(
                local_nc_model_path, subfolder="image_encoder", 
                torch_dtype=final_torch_dtype_for_load, 
                local_files_only=True,
                variant="fp16" # <--- This tells it to look for model.fp16.safetensors
            )

            pipe = NormalCrafterPipeline.from_pretrained(
                local_nc_model_path, 
                unet=unet, 
                vae=vae, 
                image_encoder=image_encoder, # <--- CRUCIAL LINE THAT WAS MISSING
                torch_dtype=final_torch_dtype_for_load,
                local_files_only=True
            )

            NORMALCRAFTER_PIPE = pipe

        self.pipe = NORMALCRAFTER_PIPE

        # --- XFORMERS vs SLICING HANDLING ---
        xformers_is_active = False

        if use_xformers == "force":
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
                xformers_is_active = True
                print("ComfyUI-NormalCrafter: Xformers forced on by user.")
            except Exception as e:
                print(f"ComfyUI-NormalCrafter: Could not force Xformers: {e}")
                
        elif use_xformers == "auto":
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
                xformers_is_active = True
                print("ComfyUI-NormalCrafter: Xformers enabled automatically.")
            except:
                print("ComfyUI-NormalCrafter: Xformers not available. Falling back to plan B.")
                
        elif use_xformers == "disable":
            if hasattr(self.pipe, 'disable_xformers_memory_efficient_attention'):
                self.pipe.disable_xformers_memory_efficient_attention()
            print("ComfyUI-NormalCrafter: Xformers disabled by user.")

        # Attention slicing only kicks in if Xformers did NOT activate
        if not xformers_is_active:
            try:
                self.pipe.enable_attention_slicing()
                print("ComfyUI-NormalCrafter: Attention slicing enabled as a memory safety net.")
            except Exception as e:
                print(f"ComfyUI-NormalCrafter: Could not enable attention slicing: {e}")



        # OFFLOAD HANDLING BASED ON USER TOGGLES
        if enable_sequential_cpu_offload:
            self.pipe.enable_sequential_cpu_offload()
            print("ComfyUI-NormalCrafter: Sequential CPU offload enabled")
        elif enable_model_cpu_offload:
            self.pipe.enable_model_cpu_offload()
            print("ComfyUI-NormalCrafter: CPU model offload enabled")
        else:
            self.pipe.to(target_device_for_this_run)
            print("ComfyUI-NormalCrafter: No offload, model entirely on GPU")




        return self.pipe

    def make_safe_size(self, images: torch.Tensor, max_res_dim: int, device: torch.device) -> torch.Tensor:
        imgs = images.to(device, non_blocking=True).permute(0, 3, 1, 2)
        _, _, H, W = imgs.shape

        if max(H, W) > max_res_dim:
            scale = max_res_dim / max(H, W)
            target_h, target_w = int(round(H * scale)), int(round(W * scale))
        else:
            target_h, target_w = H, W

        min_dim = 64
        align = 64
        target_h = max(min_dim, ((target_h + align - 1) // align) * align)
        target_w = max(min_dim, ((target_w + align - 1) // align) * align)

        imgs_resized = F.interpolate(imgs, size=(target_h, target_w), mode="bilinear", align_corners=False)
        return imgs_resized.permute(0, 2, 3, 1).contiguous()

    def process(self, images: torch.Tensor, seed: int, max_res_dimension: int,
                window_size: int, time_step_size: int, decode_chunk_size: int,
                enable_model_cpu_offload: bool, enable_sequential_cpu_offload: bool,
                use_xformers: str = "auto", 
                pipe_override=None):

        default_fps_for_time_ids = 7
        default_motion_bucket_id = 127
        default_noise_aug_strength = 0.0

        if pipe_override is not None:
            self.pipe = pipe_override
            print("ComfyUI-NormalCrafter: Using provided pipe_override.")
        else:
            # Call the new, optimized loader
            self._load_pipeline(enable_model_cpu_offload, enable_sequential_cpu_offload, use_xformers)

        if self.pipe is None:
            raise RuntimeError("ComfyUI-NormalCrafter: Pipeline could not be loaded.")
        
        processing_device = comfy.model_management.get_torch_device()
        
        orig_h, orig_w = images.shape[1:3]
        resized_tensor = self.make_safe_size(images, max_res_dimension, processing_device)
        num_actual_frames = resized_tensor.shape[0]

        if num_actual_frames == 0:
             return (torch.zeros_like(images),)

        if num_actual_frames < window_size:
            padding_needed = window_size - num_actual_frames
            last_frame = resized_tensor[-1:]
            pad_frames = last_frame.repeat(padding_needed, 1, 1, 1)
            effective_frames_for_pipeline = torch.cat([resized_tensor, pad_frames], dim=0)
        else:
            effective_frames_for_pipeline = resized_tensor

        generator = torch.Generator(device=processing_device).manual_seed(seed)

        output_frames_pt = None
        try:
            # AUTOCAST ADDED
            #with torch.inference_mode():
            with torch.inference_mode(), torch.autocast(processing_device.type, dtype=torch.float16):
                output_frames_pt = self.pipe(
                    images=resized_tensor,
                    decode_chunk_size=decode_chunk_size,
                    time_step_size=time_step_size,
                    window_size=window_size,
                    fps=default_fps_for_time_ids,
                    motion_bucket_id=default_motion_bucket_id,
                    noise_aug_strength=default_noise_aug_strength,
                    generator=generator
                ).frames[0]
        except RuntimeError as e:
            if "CUDA error" in str(e) and use_xformers != "disable":
                if hasattr(self.pipe, 'disable_xformers_memory_efficient_attention'):
                    self.pipe.disable_xformers_memory_efficient_attention()
                    # AUTOCAST ADDED
                    #with torch.inference_mode():
                    with torch.inference_mode(), torch.autocast(processing_device.type, dtype=torch.float16):
                        output_frames_pt = self.pipe(
                            images=resized_tensor,
                            decode_chunk_size=decode_chunk_size,
                            time_step_size=time_step_size,
                            window_size=window_size,
                            fps=default_fps_for_time_ids,
                            motion_bucket_id=default_motion_bucket_id,
                            noise_aug_strength=default_noise_aug_strength,
                            generator=generator
                        ).frames[0]
                else: raise e
            else: raise e
        
        if output_frames_pt is None:
            raise RuntimeError("ComfyUI-NormalCrafter: Failed to generate output frames.")

        if len(resized_tensor) > num_actual_frames:
            output_frames_pt = output_frames_pt[:num_actual_frames, ...]

        output_frames_pt = (output_frames_pt.clamp(-1., 1.) * 0.5) + 0.5
        output_frames_pt = F.interpolate(output_frames_pt, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        output_frames_pt = output_frames_pt.permute(0, 2, 3, 1).contiguous()


        if NORMALCRAFTER_PIPE is not None:
            print("ComfyUI-NormalCrafter: Done processing. Freeing VRAM held by Diffusers...")

            # If offload was used, the weights are already scattered across devices.
            # Force-move the pipe back to CPU just to be safe.
            try:
                NORMALCRAFTER_PIPE.to("cpu")
            except:
                pass

            # Aggressively clear the PyTorch cache
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect() # Extra safety for shared memory

            # Let ComfyUI's native manager know it can take back control
            comfy.model_management.soft_empty_cache()

        return (output_frames_pt,)