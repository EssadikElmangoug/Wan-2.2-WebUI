# Wan2.2 Gradio Web Interface

A user-friendly web interface for Wan2.2 video generation models using Gradio.

## Features

- **Text-to-Video (T2V-A14B)**: Generate videos from text descriptions
- **Image-to-Video (I2V-A14B)**: Animate static images with text prompts
- **Text-Image-to-Video (TI2V-5B)**: Unified model supporting both T2V and I2V
- **Speech-to-Video (S2V-14B)**: Generate videos synchronized with audio
- **Character Animation (Animate-14B)**: Character animation and replacement

## Installation

1. **Install base requirements** (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```

2. **Install Gradio-specific requirements**:
   ```bash
   pip install -r requirements_gradio.txt
   ```

3. **Download models** (see main README for model download instructions):
   - Wan2.2-T2V-A14B
   - Wan2.2-I2V-A14B
   - Wan2.2-TI2V-5B
   - Wan2.2-S2V-14B
   - Wan2.2-Animate-14B

## Usage

### Quick Start

1. **Launch the Gradio app**:
   ```bash
   python run_gradio.py
   ```

2. **Open your browser** and navigate to `http://localhost:7860`

3. **Select a model tab** and configure your generation parameters

4. **Click "Generate Video"** to create your video

### Command Line Options

```bash
python run_gradio.py --help
```

Available options:
- `--host`: Host to run the app on (default: 0.0.0.0)
- `--port`: Port to run the app on (default: 7860)
- `--share`: Create a public link (requires internet)
- `--debug`: Enable debug mode

### Examples

**Local access only**:
```bash
python run_gradio.py --host 127.0.0.1 --port 8080
```

**Public access** (creates a shareable link):
```bash
python run_gradio.py --share
```

**Custom port**:
```bash
python run_gradio.py --port 9000
```

## Model Configuration

### Text-to-Video (T2V-A14B)
- **Supported sizes**: 720×1280, 1280×720, 480×832, 832×480
- **Default settings**: 40 sampling steps, 3.0 guidance scale
- **Memory requirements**: ~80GB VRAM (can be reduced with offloading)

### Image-to-Video (I2V-A14B)
- **Supported sizes**: 720×1280, 1280×720, 480×832, 832×480
- **Input**: Image + text prompt
- **Default settings**: 40 sampling steps, 3.5 guidance scale

### Text-Image-to-Video (TI2V-5B)
- **Supported sizes**: 704×1280, 1280×704
- **Input**: Text prompt + optional image
- **Default settings**: 50 sampling steps, 5.0 guidance scale
- **Memory requirements**: ~24GB VRAM (RTX 4090 compatible)

### Speech-to-Video (S2V-14B)
- **Supported sizes**: 720×1280, 1280×720, 480×832, 832×480, 1024×704, 704×1024, 704×1280, 1280×704
- **Input**: Text prompt + reference image + audio file
- **Features**: TTS support, pose-driven generation
- **Default settings**: 40 sampling steps, 3.5 guidance scale

### Character Animation (Animate-14B)
- **Supported sizes**: 720×1280, 1280×720
- **Input**: Preprocessed data directory
- **Modes**: Animation mode, Replacement mode
- **Default settings**: 20 sampling steps, 1.0 guidance scale

## Advanced Features

### Prompt Extension
- **Local Qwen**: Uses local Qwen models for prompt enhancement
- **Dashscope API**: Uses Alibaba Cloud's Dashscope API
- **Languages**: Chinese (zh) and English (en)

### Memory Optimization
- **Model Offloading**: Offloads model to CPU after each forward pass
- **Dtype Conversion**: Converts model parameters to reduce memory usage
- **T5 on CPU**: Places T5 text encoder on CPU to save GPU memory

### TTS Integration (S2V)
- **CosyVoice**: Text-to-speech synthesis
- **Zero-shot**: Uses reference audio for voice cloning
- **Custom prompts**: Supports custom TTS prompts

## Troubleshooting

### Common Issues

1. **Out of Memory (OOM)**:
   - Enable "Use Model Offloading"
   - Enable "Convert Model Dtype"
   - Enable "T5 on CPU" (for TI2V-5B)

2. **Model Loading Failed**:
   - Check model checkpoint directory path
   - Ensure all required model files are present
   - Verify sufficient disk space

3. **Generation Failed**:
   - Check input parameters
   - Verify input files (images, audio) are valid
   - Check GPU memory availability

### Performance Tips

1. **For RTX 4090 (24GB)**:
   - Use TI2V-5B model
   - Enable all memory optimization options
   - Use smaller video sizes

2. **For High-end GPUs (80GB+)**:
   - Use A14B models for best quality
   - Disable offloading for faster generation
   - Use larger video sizes

3. **For Multi-GPU Systems**:
   - Use command-line interface for distributed inference
   - Gradio app is optimized for single-GPU usage

## File Structure

```
Wan2.2/
├── gradio_app.py          # Main Gradio application
├── run_gradio.py          # Launcher script
├── requirements_gradio.txt # Gradio-specific requirements
├── GRADIO_README.md       # This file
├── generate.py            # Original command-line interface
├── requirements.txt       # Base requirements
└── wan/                   # Wan model implementations
```

## API Reference

### WanGradioApp Class

Main application class that handles model loading and video generation.

#### Methods

- `load_model(task, ckpt_dir, use_offload, convert_dtype, t5_cpu)`: Load a model for the specified task
- `generate_video(...)`: Generate video with the specified parameters

### Supported Tasks

- `t2v-A14B`: Text-to-Video
- `i2v-A14B`: Image-to-Video  
- `ti2v-5B`: Text-Image-to-Video
- `s2v-14B`: Speech-to-Video
- `animate-14B`: Character Animation

## Contributing

To contribute to the Gradio interface:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is licensed under the Apache 2.0 License. See the main README for details.

## Support

For issues and questions:
- Check the main [README.md](README.md) for general information
- Join the [Discord community](https://discord.gg/AKNgpMK4Yj)
- Visit the [project website](https://wan.video)
