# Face Filter Studio 🎭

A **production-quality, real-time Face Filter & Face Shape Manipulation** application built with Python. Similar to Snapchat/Instagram filters but fully custom-built using open-source tools.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## ✨ Features

### 🎨 Enhanced Image Filters (16 Filters)
- **High-Quality Color Processing**: Grayscale, Sepia, Vintage, Warm, Cool
- **Artistic Effects**: Cartoon, Sketch, Edge Detection, Emboss
- **Professional Tools**: HDR (with tone mapping), Sharpen, Blur
- **Creative Filters**: Vignette, Pixelate, Invert
- **Optimized Blending**: Smooth intensity control (0-100%)

### 🔄 Precision Face Shape Manipulation (8 Modes)
- **Face Slimming** - Gradual inward transformation with vertical weighting
- **Face Widening** - Proportional expansion maintaining natural ratios
- **Jawline Reshaping** - Professional jaw definition with curvature control
- **Chin Long/Short** - Vertical chin adjustment preserving face harmony
- **Cheeks In/Out** - Fine-tuned cheek manipulation
- **Adaptive Smoothing** - Temporal filtering for stable, jitter-free warping
- **Natural Proportions** - Intelligent landmark displacement

### 😎 100% Accurate Face Overlays (9 Built-in + Custom Support)
- **Multi-Point Anchoring** - 2-4 landmarks per overlay for rock-solid positioning
- **Temporal Smoothing** - Eliminates jitter and tracking noise
- **Adaptive Scaling** - Perfect size calculation based on facial dimensions
- **Rotation Tracking** - Follows head movement with smooth interpolation
- **High-Quality Rendering** - Anti-aliased overlays with proper alpha blending
- **Built-in Overlays**: Sunglasses, Glasses, Mask, Mustache, Beard, Crown, Cat/Dog Ears, Hearts, Stars

### 🛠️ Advanced Technical Features
- **468-Point Face Mesh** - MediaPipe's state-of-the-art landmark detection
- **Delaunay Triangulation** - Smooth, artifact-free face warping
- **Temporal Filtering** - Stabilizes all effects across frames
- **Performance Optimization** - Maintains 25-30+ FPS on standard hardware
- **Enhanced UI/UX** - Gradient status bars, smooth notifications, visual intensity slider
- **Before/After Comparison** - Real-time effect preview
- **Professional Screenshot System** - Save high-quality processed images

## 📋 Requirements

- Python 3.8+
- Webcam

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/face-filter-studio.git
cd face-filter-studio
```

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
python main.py
```

## ⌨️ Keyboard Controls

| Key | Action |
|-----|--------|
| **Q** | Quit application |
| **H** | Toggle help panel |
| **L** | Toggle landmark visualization |
| **S** | Save screenshot |
| **SPACE** | Toggle before/after view |

### Filters
| Key | Action |
|-----|--------|
| **F** | Next filter |
| **D** | Previous filter |
| **1-9** | Select filter directly |

### Face Warp
| Key | Action |
|-----|--------|
| **W** | Next warp mode |
| **E** | Previous warp mode |
| **+/-** | Adjust intensity |
| **R** | Reset warp |

### Overlays
| Key | Action |
|-----|--------|
| **O** | Next overlay |
| **I** | Previous overlay |

## 🏗️ Project Architecture

```
face-filter-studio/
├── main.py              # Application entry point
├── camera.py            # Webcam handling & frame capture
├── face_detection.py    # MediaPipe face mesh & landmarks
├── face_warp.py         # Face shape manipulation logic
├── filters.py           # Image filters (grayscale, sepia, etc.)
├── overlays.py          # Face overlays (masks, glasses, etc.)
├── ui.py                # UI components & controls
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── screenshots/         # Saved screenshots
```

## 🔧 Command Line Options

```bash
python main.py [options]

Options:
  --camera, -c INT      Camera device index (default: 0)
  --width, -W INT       Frame width (default: 1280)
  --height, -H INT      Frame height (default: 720)
  --assets, -a PATH     Custom overlay images directory
```

### Examples
```bash
# Use secondary camera
python main.py --camera 1

# Full HD resolution
python main.py --width 1920 --height 1080

# Use custom overlay images
python main.py --assets ./my_overlays
```

## 📐 Technical Details

### Face Detection
Uses **MediaPipe Face Mesh** for high-accuracy facial landmark detection:
- 468 facial landmarks per face
- Real-time performance (30+ FPS)
- Robust to varying lighting conditions
- Head pose estimation support

### Face Warping
Implements **Delaunay triangulation** with **piecewise affine transformation**:
1. Extract facial landmarks
2. Create Delaunay triangulation
3. Calculate destination points based on warp mode
4. Apply affine warp to each triangle
5. Blend with seamless cloning for smooth results

### Image Processing Pipeline
```
Camera → Face Detection → Face Warp → Filters → Overlays → UI → Display
```

## 🎯 Performance Tips

### Maximizing Accuracy

1. **Optimal Lighting** - Even, front-facing light source
2. **Face Position** - Keep face centered and fully visible
3. **Stabilization Time** - Allow 2-3 seconds after changing effects for temporal smoothing to optimize
4. **Smooth Movements** - Gradual head movements for best overlay tracking
5. **Good Hardware** - 720p @ 25+ FPS recommended for real-time accuracy

### Maximizing Performance

1. **Lower resolution** for better FPS on slower hardware
2. **Disable landmarks** when not debugging
3. **Use simpler filters** (grayscale, sepia) for best performance
4. **Close other applications** that use the camera

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 Adding Custom Overlays

Place PNG images with transparency in a folder and run:
```bash
python main.py --assets ./your_overlays
```

Supported overlay types:
- `sunglasses.png`
- `glasses.png`
- `mask.png`
- `mustache.png`
- `beard.png`
- `hat.png`
- `crown.png`
- `dog_ears.png`
- `cat_ears.png`

## 🐛 Troubleshooting

### Camera not found
- Check if webcam is connected and not used by another app
- Try different camera index: `python main.py --camera 1`

### Low FPS
- Reduce resolution: `python main.py --width 640 --height 480`
- Disable face warp when not needed
- Close browser tabs and other heavy applications

### MediaPipe installation issues
```bash
pip install --upgrade pip
pip install mediapipe --no-cache-dir
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [MediaPipe](https://mediapipe.dev/) - Face mesh model
- [OpenCV](https://opencv.org/) - Computer vision library
- [NumPy](https://numpy.org/) - Numerical computing
- [SciPy](https://scipy.org/) - Delaunay triangulation

---

Made with ❤️ by a Computer Vision Engineer

**⭐ Star this repository if you found it useful!**
