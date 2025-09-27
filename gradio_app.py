# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import argparse
import logging
import os
import sys
import warnings
import tempfile
import shutil
from datetime import datetime
from typing import Optional, Tuple, Union
import gc

warnings.filterwarnings('ignore')

import random
import torch
import torch.distributed as dist
from PIL import Image
import gradio as gr
import numpy as np

import wan
from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, SUPPORTED_SIZES, WAN_CONFIGS
from wan.utils.prompt_extend import DashScopePromptExpander, QwenPromptExpander
from wan.utils.utils import merge_video_audio, save_video, str2bool

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model cache
model_cache = {}

# Example prompts for each task
EXAMPLE_PROMPT = {
    "t2v-A14B": {
        "prompt": "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.",
    },
    "i2v-A14B": {
        "prompt": "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside.",
    },
    "ti2v-5B": {
        "prompt": "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.",
    },
    "animate-14B": {
        "prompt": "视频中的人在做动作",
    },
    "s2v-14B": {
        "prompt": "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside.",
    },
}

class WanGradioApp:
    def __init__(self):
        self.current_model = None
        self.current_task = None
        self.device = 0 if torch.cuda.is_available() else "cpu"
        
    def load_model(self, task: str, ckpt_dir: str, use_offload: bool = True, 
                   convert_dtype: bool = True, t5_cpu: bool = False) -> bool:
        """Load a Wan model for the specified task."""
        try:
            if task in model_cache and model_cache[task]['ckpt_dir'] == ckpt_dir:
                logger.info(f"Using cached model for {task}")
                self.current_model = model_cache[task]['model']
                self.current_task = task
                return True
                
            logger.info(f"Loading model for task: {task}")
            cfg = WAN_CONFIGS[task]
            
            # Clear previous model from memory
            if self.current_model is not None:
                del self.current_model
                torch.cuda.empty_cache()
                gc.collect()
            
            # Load the appropriate model based on task
            if "t2v" in task:
                self.current_model = wan.WanT2V(
                    config=cfg,
                    checkpoint_dir=ckpt_dir,
                    device_id=self.device,
                    rank=0,
                    t5_fsdp=False,
                    dit_fsdp=False,
                    use_sp=False,
                    t5_cpu=t5_cpu,
                    convert_model_dtype=convert_dtype,
                )
            elif "ti2v" in task:
                self.current_model = wan.WanTI2V(
                    config=cfg,
                    checkpoint_dir=ckpt_dir,
                    device_id=self.device,
                    rank=0,
                    t5_fsdp=False,
                    dit_fsdp=False,
                    use_sp=False,
                    t5_cpu=t5_cpu,
                    convert_model_dtype=convert_dtype,
                )
            elif "animate" in task:
                self.current_model = wan.WanAnimate(
                    config=cfg,
                    checkpoint_dir=ckpt_dir,
                    device_id=self.device,
                    rank=0,
                    t5_fsdp=False,
                    dit_fsdp=False,
                    use_sp=False,
                    t5_cpu=t5_cpu,
                    convert_model_dtype=convert_dtype,
                    use_relighting_lora=False
                )
            elif "s2v" in task:
                self.current_model = wan.WanS2V(
                    config=cfg,
                    checkpoint_dir=ckpt_dir,
                    device_id=self.device,
                    rank=0,
                    t5_fsdp=False,
                    dit_fsdp=False,
                    use_sp=False,
                    t5_cpu=t5_cpu,
                    convert_model_dtype=convert_dtype,
                )
            else:  # i2v
                self.current_model = wan.WanI2V(
                    config=cfg,
                    checkpoint_dir=ckpt_dir,
                    device_id=self.device,
                    rank=0,
                    t5_fsdp=False,
                    dit_fsdp=False,
                    use_sp=False,
                    t5_cpu=t5_cpu,
                    convert_model_dtype=convert_dtype,
                )
            
            # Cache the model
            model_cache[task] = {
                'model': self.current_model,
                'ckpt_dir': ckpt_dir
            }
            
            self.current_task = task
            logger.info(f"Successfully loaded model for {task}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model for {task}: {str(e)}")
            return False
    
    def generate_video(self, task: str, ckpt_dir: str, prompt: str, 
                      size: str, image: Optional[Image.Image] = None,
                      audio_path: Optional[str] = None, 
                      use_prompt_extend: bool = False,
                      prompt_extend_method: str = "local_qwen",
                      prompt_extend_target_lang: str = "zh",
                      sample_steps: Optional[int] = None,
                      sample_guide_scale: Optional[float] = None,
                      sample_shift: Optional[float] = None,
                      frame_num: Optional[int] = None,
                      seed: int = -1,
                      use_offload: bool = True,
                      convert_dtype: bool = True,
                      t5_cpu: bool = False,
                      # S2V specific parameters
                      enable_tts: bool = False,
                      tts_prompt_audio: Optional[str] = None,
                      tts_prompt_text: Optional[str] = None,
                      tts_text: Optional[str] = None,
                      num_clip: Optional[int] = None,
                      pose_video: Optional[str] = None,
                      start_from_ref: bool = False,
                      infer_frames: int = 80,
                      # Animate specific parameters
                      src_root_path: Optional[str] = None,
                      refert_num: int = 1,
                      replace_flag: bool = False,
                      use_relighting_lora: bool = False) -> Tuple[Optional[str], str]:
        """Generate video using the specified parameters."""
        try:
            # Load model if not already loaded or different task
            if self.current_task != task or self.current_model is None:
                if not self.load_model(task, ckpt_dir, use_offload, convert_dtype, t5_cpu):
                    return None, f"Failed to load model for task: {task}"
            
            # Set random seed
            if seed < 0:
                seed = random.randint(0, sys.maxsize)
            torch.manual_seed(seed)
            
            # Get configuration
            cfg = WAN_CONFIGS[task]
            
            # Set default parameters
            if sample_steps is None:
                sample_steps = cfg.sample_steps
            if sample_guide_scale is None:
                sample_guide_scale = cfg.sample_guide_scale
            if sample_shift is None:
                sample_shift = cfg.sample_shift
            if frame_num is None:
                frame_num = cfg.frame_num
            
            # Handle prompt extension
            input_prompt = prompt
            if use_prompt_extend and prompt.strip():
                try:
                    if prompt_extend_method == "dashscope":
                        prompt_expander = DashScopePromptExpander(
                            model_name=None,
                            task=task,
                            is_vl=image is not None
                        )
                    else:  # local_qwen
                        prompt_expander = QwenPromptExpander(
                            model_name=None,
                            task=task,
                            is_vl=image is not None,
                            device=0
                        )
                    
                    prompt_output = prompt_expander(
                        prompt,
                        image=image,
                        tar_lang=prompt_extend_target_lang,
                        seed=seed
                    )
                    
                    if prompt_output.status:
                        input_prompt = prompt_output.prompt
                        logger.info(f"Extended prompt: {input_prompt}")
                    else:
                        logger.warning(f"Prompt extension failed: {prompt_output.message}")
                except Exception as e:
                    logger.warning(f"Prompt extension failed: {str(e)}")
            
            # Generate video based on task type
            if "t2v" in task:
                video = self.current_model.generate(
                    input_prompt,
                    size=SIZE_CONFIGS[size],
                    frame_num=frame_num,
                    shift=sample_shift,
                    sample_solver='unipc',
                    sampling_steps=sample_steps,
                    guide_scale=sample_guide_scale,
                    seed=seed,
                    offload_model=use_offload
                )
            elif "ti2v" in task:
                video = self.current_model.generate(
                    input_prompt,
                    img=image,
                    size=SIZE_CONFIGS[size],
                    max_area=MAX_AREA_CONFIGS[size],
                    frame_num=frame_num,
                    shift=sample_shift,
                    sample_solver='unipc',
                    sampling_steps=sample_steps,
                    guide_scale=sample_guide_scale,
                    seed=seed,
                    offload_model=use_offload
                )
            elif "animate" in task:
                if src_root_path is None:
                    return None, "Source root path is required for animate task"
                video = self.current_model.generate(
                    src_root_path=src_root_path,
                    replace_flag=replace_flag,
                    refert_num=refert_num,
                    clip_len=frame_num,
                    shift=sample_shift,
                    sample_solver='unipc',
                    sampling_steps=sample_steps,
                    guide_scale=sample_guide_scale,
                    seed=seed,
                    offload_model=use_offload
                )
            elif "s2v" in task:
                video = self.current_model.generate(
                    input_prompt=input_prompt,
                    ref_image_path=image,
                    audio_path=audio_path,
                    enable_tts=enable_tts,
                    tts_prompt_audio=tts_prompt_audio,
                    tts_prompt_text=tts_prompt_text,
                    tts_text=tts_text,
                    num_repeat=num_clip,
                    pose_video=pose_video,
                    max_area=MAX_AREA_CONFIGS[size],
                    infer_frames=infer_frames,
                    shift=sample_shift,
                    sample_solver='unipc',
                    sampling_steps=sample_steps,
                    guide_scale=sample_guide_scale,
                    seed=seed,
                    offload_model=use_offload,
                    init_first_frame=start_from_ref,
                )
            else:  # i2v
                video = self.current_model.generate(
                    input_prompt,
                    image,
                    max_area=MAX_AREA_CONFIGS[size],
                    frame_num=frame_num,
                    shift=sample_shift,
                    sample_solver='unipc',
                    sampling_steps=sample_steps,
                    guide_scale=sample_guide_scale,
                    seed=seed,
                    offload_model=use_offload
                )
            
            # Save video
            formatted_time = datetime.now().strftime("%Y%m%d_%H%M%S")
            formatted_prompt = input_prompt.replace(" ", "_").replace("/", "_")[:50]
            output_filename = f"{task}_{size.replace('*','x')}_{formatted_prompt}_{formatted_time}.mp4"
            output_path = os.path.join(tempfile.gettempdir(), output_filename)
            
            save_video(
                tensor=video[None],
                save_file=output_path,
                fps=cfg.sample_fps,
                nrow=1,
                normalize=True,
                value_range=(-1, 1)
            )
            
            # Merge audio for S2V if needed
            if "s2v" in task and audio_path:
                if enable_tts:
                    merge_video_audio(video_path=output_path, audio_path="tts.wav")
                else:
                    merge_video_audio(video_path=output_path, audio_path=audio_path)
            
            # Clean up
            del video
            torch.cuda.empty_cache()
            gc.collect()
            
            return output_path, "Video generated successfully!"
            
        except Exception as e:
            logger.error(f"Video generation failed: {str(e)}")
            return None, f"Generation failed: {str(e)}"

# Initialize the app
app = WanGradioApp()

def create_interface():
    """Create the Gradio interface."""
    
    with gr.Blocks(title="Wan2.2 Video Generation", theme=gr.themes.Soft()) as interface:
        gr.Markdown("""
        # 🎬 Wan2.2 Video Generation
        
        Generate high-quality videos using Wan2.2 models. Support for Text-to-Video, Image-to-Video, 
        Text-Image-to-Video, Speech-to-Video, and Character Animation.
        """)
        
        with gr.Tabs():
            # Text-to-Video Tab
            with gr.Tab("Text-to-Video (T2V-A14B)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        t2v_ckpt_dir = gr.Textbox(
                            label="Model Checkpoint Directory",
                            value="./Wan2.2-T2V-A14B",
                            placeholder="Path to Wan2.2-T2V-A14B model directory"
                        )
                        t2v_prompt = gr.Textbox(
                            label="Prompt",
                            value=EXAMPLE_PROMPT["t2v-A14B"]["prompt"],
                            lines=3,
                            placeholder="Describe the video you want to generate..."
                        )
                        t2v_size = gr.Dropdown(
                            label="Video Size",
                            choices=SUPPORTED_SIZES["t2v-A14B"],
                            value="1280*720"
                        )
                        t2v_seed = gr.Number(label="Seed", value=-1, precision=0)
                        
                        with gr.Accordion("Advanced Settings", open=False):
                            t2v_sample_steps = gr.Slider(1, 100, value=40, step=1, label="Sampling Steps")
                            t2v_guide_scale = gr.Slider(1.0, 10.0, value=3.0, step=0.1, label="Guidance Scale")
                            t2v_sample_shift = gr.Slider(0.0, 20.0, value=12.0, step=0.1, label="Sample Shift")
                            t2v_frame_num = gr.Slider(1, 200, value=81, step=4, label="Frame Number")
                            t2v_use_offload = gr.Checkbox(label="Use Model Offloading", value=True)
                            t2v_convert_dtype = gr.Checkbox(label="Convert Model Dtype", value=True)
                            t2v_t5_cpu = gr.Checkbox(label="T5 on CPU", value=False)
                        
                        with gr.Accordion("Prompt Extension", open=False):
                            t2v_use_prompt_extend = gr.Checkbox(label="Use Prompt Extension", value=False)
                            t2v_prompt_extend_method = gr.Dropdown(
                                choices=["local_qwen", "dashscope"],
                                value="local_qwen",
                                label="Extension Method"
                            )
                            t2v_prompt_extend_lang = gr.Dropdown(
                                choices=["zh", "en"],
                                value="zh",
                                label="Target Language"
                            )
                        
                        t2v_generate_btn = gr.Button("Generate Video", variant="primary")
                    
                    with gr.Column(scale=1):
                        t2v_output_video = gr.Video(label="Generated Video")
                        t2v_status = gr.Textbox(label="Status", interactive=False)
            
            # Image-to-Video Tab
            with gr.Tab("Image-to-Video (I2V-A14B)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        i2v_ckpt_dir = gr.Textbox(
                            label="Model Checkpoint Directory",
                            value="./Wan2.2-I2V-A14B",
                            placeholder="Path to Wan2.2-I2V-A14B model directory"
                        )
                        i2v_image = gr.Image(
                            label="Input Image",
                            type="pil",
                            value="examples/i2v_input.JPG"
                        )
                        i2v_prompt = gr.Textbox(
                            label="Prompt",
                            value=EXAMPLE_PROMPT["i2v-A14B"]["prompt"],
                            lines=3,
                            placeholder="Describe how the image should animate..."
                        )
                        i2v_size = gr.Dropdown(
                            label="Video Size",
                            choices=SUPPORTED_SIZES["i2v-A14B"],
                            value="1280*720"
                        )
                        i2v_seed = gr.Number(label="Seed", value=-1, precision=0)
                        
                        with gr.Accordion("Advanced Settings", open=False):
                            i2v_sample_steps = gr.Slider(1, 100, value=40, step=1, label="Sampling Steps")
                            i2v_guide_scale = gr.Slider(1.0, 10.0, value=3.5, step=0.1, label="Guidance Scale")
                            i2v_sample_shift = gr.Slider(0.0, 20.0, value=5.0, step=0.1, label="Sample Shift")
                            i2v_frame_num = gr.Slider(1, 200, value=81, step=4, label="Frame Number")
                            i2v_use_offload = gr.Checkbox(label="Use Model Offloading", value=True)
                            i2v_convert_dtype = gr.Checkbox(label="Convert Model Dtype", value=True)
                            i2v_t5_cpu = gr.Checkbox(label="T5 on CPU", value=False)
                        
                        i2v_generate_btn = gr.Button("Generate Video", variant="primary")
                    
                    with gr.Column(scale=1):
                        i2v_output_video = gr.Video(label="Generated Video")
                        i2v_status = gr.Textbox(label="Status", interactive=False)
            
            # Text-Image-to-Video Tab
            with gr.Tab("Text-Image-to-Video (TI2V-5B)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        ti2v_ckpt_dir = gr.Textbox(
                            label="Model Checkpoint Directory",
                            value="./Wan2.2-TI2V-5B",
                            placeholder="Path to Wan2.2-TI2V-5B model directory"
                        )
                        ti2v_prompt = gr.Textbox(
                            label="Prompt",
                            value=EXAMPLE_PROMPT["ti2v-5B"]["prompt"],
                            lines=3,
                            placeholder="Describe the video you want to generate..."
                        )
                        ti2v_image = gr.Image(
                            label="Input Image (Optional)",
                            type="pil",
                            value=None
                        )
                        ti2v_size = gr.Dropdown(
                            label="Video Size",
                            choices=SUPPORTED_SIZES["ti2v-5B"],
                            value="1280*704"
                        )
                        ti2v_seed = gr.Number(label="Seed", value=-1, precision=0)
                        
                        with gr.Accordion("Advanced Settings", open=False):
                            ti2v_sample_steps = gr.Slider(1, 100, value=50, step=1, label="Sampling Steps")
                            ti2v_guide_scale = gr.Slider(1.0, 10.0, value=5.0, step=0.1, label="Guidance Scale")
                            ti2v_sample_shift = gr.Slider(0.0, 20.0, value=5.0, step=0.1, label="Sample Shift")
                            ti2v_frame_num = gr.Slider(1, 200, value=121, step=4, label="Frame Number")
                            ti2v_use_offload = gr.Checkbox(label="Use Model Offloading", value=True)
                            ti2v_convert_dtype = gr.Checkbox(label="Convert Model Dtype", value=True)
                            ti2v_t5_cpu = gr.Checkbox(label="T5 on CPU", value=True)
                        
                        ti2v_generate_btn = gr.Button("Generate Video", variant="primary")
                    
                    with gr.Column(scale=1):
                        ti2v_output_video = gr.Video(label="Generated Video")
                        ti2v_status = gr.Textbox(label="Status", interactive=False)
            
            # Speech-to-Video Tab
            with gr.Tab("Speech-to-Video (S2V-14B)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        s2v_ckpt_dir = gr.Textbox(
                            label="Model Checkpoint Directory",
                            value="./Wan2.2-S2V-14B",
                            placeholder="Path to Wan2.2-S2V-14B model directory"
                        )
                        s2v_prompt = gr.Textbox(
                            label="Prompt",
                            value=EXAMPLE_PROMPT["s2v-14B"]["prompt"],
                            lines=3,
                            placeholder="Describe the video content..."
                        )
                        s2v_image = gr.Image(
                            label="Reference Image",
                            type="pil",
                            value="examples/i2v_input.JPG"
                        )
                        s2v_audio = gr.Audio(
                            label="Audio File",
                            value="examples/talk.wav"
                        )
                        s2v_size = gr.Dropdown(
                            label="Video Size",
                            choices=SUPPORTED_SIZES["s2v-14B"],
                            value="1024*704"
                        )
                        s2v_seed = gr.Number(label="Seed", value=-1, precision=0)
                        
                        with gr.Accordion("TTS Settings", open=False):
                            s2v_enable_tts = gr.Checkbox(label="Enable TTS", value=False)
                            s2v_tts_prompt_audio = gr.Audio(
                                label="TTS Prompt Audio",
                                value="examples/zero_shot_prompt.wav"
                            )
                            s2v_tts_prompt_text = gr.Textbox(
                                label="TTS Prompt Text",
                                value="希望你以后能够做的比我还好呦。"
                            )
                            s2v_tts_text = gr.Textbox(
                                label="Text to Synthesize",
                                value="收到好友从远方寄来的生日礼物，那份意外的惊喜与深深的祝福让我心中充满了甜蜜的快乐，笑容如花儿般绽放。",
                                lines=3
                            )
                        
                        with gr.Accordion("Advanced Settings", open=False):
                            s2v_sample_steps = gr.Slider(1, 100, value=40, step=1, label="Sampling Steps")
                            s2v_guide_scale = gr.Slider(1.0, 10.0, value=3.5, step=0.1, label="Guidance Scale")
                            s2v_sample_shift = gr.Slider(0.0, 20.0, value=5.0, step=0.1, label="Sample Shift")
                            s2v_infer_frames = gr.Slider(1, 200, value=80, step=4, label="Inference Frames")
                            s2v_num_clip = gr.Number(label="Number of Clips", value=None, precision=0)
                            s2v_pose_video = gr.Video(label="Pose Video (Optional)")
                            s2v_start_from_ref = gr.Checkbox(label="Start from Reference", value=False)
                            s2v_use_offload = gr.Checkbox(label="Use Model Offloading", value=True)
                            s2v_convert_dtype = gr.Checkbox(label="Convert Model Dtype", value=True)
                            s2v_t5_cpu = gr.Checkbox(label="T5 on CPU", value=False)
                        
                        s2v_generate_btn = gr.Button("Generate Video", variant="primary")
                    
                    with gr.Column(scale=1):
                        s2v_output_video = gr.Video(label="Generated Video")
                        s2v_status = gr.Textbox(label="Status", interactive=False)
            
            # Character Animation Tab
            with gr.Tab("Character Animation (Animate-14B)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        animate_ckpt_dir = gr.Textbox(
                            label="Model Checkpoint Directory",
                            value="./Wan2.2-Animate-14B",
                            placeholder="Path to Wan2.2-Animate-14B model directory"
                        )
                        animate_src_root_path = gr.Textbox(
                            label="Source Root Path",
                            placeholder="Path to preprocessed data directory"
                        )
                        animate_prompt = gr.Textbox(
                            label="Prompt",
                            value=EXAMPLE_PROMPT["animate-14B"]["prompt"],
                            lines=2
                        )
                        animate_seed = gr.Number(label="Seed", value=-1, precision=0)
                        
                        with gr.Accordion("Animation Settings", open=False):
                            animate_replace_flag = gr.Checkbox(label="Replacement Mode", value=False)
                            animate_use_relighting_lora = gr.Checkbox(label="Use Relighting LoRA", value=False)
                            animate_refert_num = gr.Slider(1, 10, value=1, step=1, label="Reference Number")
                        
                        with gr.Accordion("Advanced Settings", open=False):
                            animate_sample_steps = gr.Slider(1, 100, value=20, step=1, label="Sampling Steps")
                            animate_guide_scale = gr.Slider(1.0, 10.0, value=1.0, step=0.1, label="Guidance Scale")
                            animate_sample_shift = gr.Slider(0.0, 20.0, value=5.0, step=0.1, label="Sample Shift")
                            animate_frame_num = gr.Slider(1, 200, value=77, step=4, label="Frame Number")
                            animate_use_offload = gr.Checkbox(label="Use Model Offloading", value=True)
                            animate_convert_dtype = gr.Checkbox(label="Convert Model Dtype", value=True)
                            animate_t5_cpu = gr.Checkbox(label="T5 on CPU", value=False)
                        
                        animate_generate_btn = gr.Button("Generate Video", variant="primary")
                    
                    with gr.Column(scale=1):
                        animate_output_video = gr.Video(label="Generated Video")
                        animate_status = gr.Textbox(label="Status", interactive=False)
        
        # Event handlers
        def generate_t2v(ckpt_dir, prompt, size, seed, sample_steps, guide_scale, sample_shift, 
                        frame_num, use_offload, convert_dtype, t5_cpu, use_prompt_extend, 
                        prompt_extend_method, prompt_extend_lang):
            return app.generate_video(
                task="t2v-A14B",
                ckpt_dir=ckpt_dir,
                prompt=prompt,
                size=size,
                seed=seed,
                sample_steps=sample_steps,
                sample_guide_scale=guide_scale,
                sample_shift=sample_shift,
                frame_num=frame_num,
                use_offload=use_offload,
                convert_dtype=convert_dtype,
                t5_cpu=t5_cpu,
                use_prompt_extend=use_prompt_extend,
                prompt_extend_method=prompt_extend_method,
                prompt_extend_target_lang=prompt_extend_lang
            )
        
        def generate_i2v(ckpt_dir, image, prompt, size, seed, sample_steps, guide_scale, 
                        sample_shift, frame_num, use_offload, convert_dtype, t5_cpu):
            return app.generate_video(
                task="i2v-A14B",
                ckpt_dir=ckpt_dir,
                prompt=prompt,
                size=size,
                image=image,
                seed=seed,
                sample_steps=sample_steps,
                sample_guide_scale=guide_scale,
                sample_shift=sample_shift,
                frame_num=frame_num,
                use_offload=use_offload,
                convert_dtype=convert_dtype,
                t5_cpu=t5_cpu
            )
        
        def generate_ti2v(ckpt_dir, prompt, image, size, seed, sample_steps, guide_scale, 
                         sample_shift, frame_num, use_offload, convert_dtype, t5_cpu):
            return app.generate_video(
                task="ti2v-5B",
                ckpt_dir=ckpt_dir,
                prompt=prompt,
                size=size,
                image=image,
                seed=seed,
                sample_steps=sample_steps,
                sample_guide_scale=guide_scale,
                sample_shift=sample_shift,
                frame_num=frame_num,
                use_offload=use_offload,
                convert_dtype=convert_dtype,
                t5_cpu=t5_cpu
            )
        
        def generate_s2v(ckpt_dir, prompt, image, audio, size, seed, enable_tts, 
                        tts_prompt_audio, tts_prompt_text, tts_text, sample_steps, 
                        guide_scale, sample_shift, infer_frames, num_clip, pose_video, 
                        start_from_ref, use_offload, convert_dtype, t5_cpu):
            return app.generate_video(
                task="s2v-14B",
                ckpt_dir=ckpt_dir,
                prompt=prompt,
                size=size,
                image=image,
                audio_path=audio,
                seed=seed,
                enable_tts=enable_tts,
                tts_prompt_audio=tts_prompt_audio,
                tts_prompt_text=tts_prompt_text,
                tts_text=tts_text,
                sample_steps=sample_steps,
                sample_guide_scale=guide_scale,
                sample_shift=sample_shift,
                infer_frames=infer_frames,
                num_clip=num_clip,
                pose_video=pose_video,
                start_from_ref=start_from_ref,
                use_offload=use_offload,
                convert_dtype=convert_dtype,
                t5_cpu=t5_cpu
            )
        
        def generate_animate(ckpt_dir, src_root_path, prompt, seed, replace_flag, 
                           use_relighting_lora, refert_num, sample_steps, guide_scale, 
                           sample_shift, frame_num, use_offload, convert_dtype, t5_cpu):
            return app.generate_video(
                task="animate-14B",
                ckpt_dir=ckpt_dir,
                prompt=prompt,
                size="1280*720",  # Fixed size for animate
                src_root_path=src_root_path,
                seed=seed,
                replace_flag=replace_flag,
                use_relighting_lora=use_relighting_lora,
                refert_num=refert_num,
                sample_steps=sample_steps,
                sample_guide_scale=guide_scale,
                sample_shift=sample_shift,
                frame_num=frame_num,
                use_offload=use_offload,
                convert_dtype=convert_dtype,
                t5_cpu=t5_cpu
            )
        
        # Connect event handlers
        t2v_generate_btn.click(
            generate_t2v,
            inputs=[t2v_ckpt_dir, t2v_prompt, t2v_size, t2v_seed, t2v_sample_steps, 
                   t2v_guide_scale, t2v_sample_shift, t2v_frame_num, t2v_use_offload, 
                   t2v_convert_dtype, t2v_t5_cpu, t2v_use_prompt_extend, 
                   t2v_prompt_extend_method, t2v_prompt_extend_lang],
            outputs=[t2v_output_video, t2v_status]
        )
        
        i2v_generate_btn.click(
            generate_i2v,
            inputs=[i2v_ckpt_dir, i2v_image, i2v_prompt, i2v_size, i2v_seed, 
                   i2v_sample_steps, i2v_guide_scale, i2v_sample_shift, i2v_frame_num, 
                   i2v_use_offload, i2v_convert_dtype, i2v_t5_cpu],
            outputs=[i2v_output_video, i2v_status]
        )
        
        ti2v_generate_btn.click(
            generate_ti2v,
            inputs=[ti2v_ckpt_dir, ti2v_prompt, ti2v_image, ti2v_size, ti2v_seed, 
                   ti2v_sample_steps, ti2v_guide_scale, ti2v_sample_shift, ti2v_frame_num, 
                   ti2v_use_offload, ti2v_convert_dtype, ti2v_t5_cpu],
            outputs=[ti2v_output_video, ti2v_status]
        )
        
        s2v_generate_btn.click(
            generate_s2v,
            inputs=[s2v_ckpt_dir, s2v_prompt, s2v_image, s2v_audio, s2v_size, s2v_seed, 
                   s2v_enable_tts, s2v_tts_prompt_audio, s2v_tts_prompt_text, s2v_tts_text, 
                   s2v_sample_steps, s2v_guide_scale, s2v_sample_shift, s2v_infer_frames, 
                   s2v_num_clip, s2v_pose_video, s2v_start_from_ref, s2v_use_offload, 
                   s2v_convert_dtype, s2v_t5_cpu],
            outputs=[s2v_output_video, s2v_status]
        )
        
        animate_generate_btn.click(
            generate_animate,
            inputs=[animate_ckpt_dir, animate_src_root_path, animate_prompt, animate_seed, 
                   animate_replace_flag, animate_use_relighting_lora, animate_refert_num, 
                   animate_sample_steps, animate_guide_scale, animate_sample_shift, 
                   animate_frame_num, animate_use_offload, animate_convert_dtype, animate_t5_cpu],
            outputs=[animate_output_video, animate_status]
        )
    
    return interface

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wan2.2 Gradio App")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to run the app on")
    parser.add_argument("--port", type=int, default=7860, help="Port to run the app on")
    parser.add_argument("--share", action="store_true", help="Create a public link")
    args = parser.parse_args()
    
    interface = create_interface()
    interface.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True
    )
