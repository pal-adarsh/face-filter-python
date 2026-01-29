# 🚀 Quick Start Guide - Enhanced Version

Welcome to **Face Filter Studio**! This guide will help you get the best experience with 100% accuracy.

## ⚡ First-Time Setup

### 1. Install Dependencies
```powershell
# Navigate to project folder
cd p:\New-Projects\Filter-python

# Install all required packages
pip install -r requirements.txt
```

### 2. Launch Application
```powershell
python main.py
```

### 3. First Run Tips
- **Allow camera access** when prompted
- **Good lighting** is crucial for accurate face detection
- Position your face **centered in frame**
- Keep your **face fully visible** (don't cover landmarks)

## 🎯 Maximizing Accuracy

### Face Detection (468 Landmarks)
- ✅ **Face frame directly** - look at the camera
- ✅ **Even lighting** - avoid strong backlighting
- ✅ **Medium distance** - not too close, not too far
- ✅ **Stable position** - minimize rapid movements
- ❌ Avoid extreme angles
- ❌ Don't cover your face with hands

### Face Shape Manipulation (Warping)
1. Press **[W]** to cycle through warp modes:
   - **Slim** - Narrows face gradually
   - **Wide** - Expands face proportionally
   - **Jawline** - Sharpens jaw definition
   - **Chin Long/Short** - Adjusts chin length
   - **Cheeks In/Out** - Fine-tune cheeks

2. Adjust intensity with **[+]** or **[-]**
   - Start at **50%** for natural look
   - Use **60-70%** for noticeable effect
   - Max **100%** for dramatic transformation

3. Press **[R]** to reset if needed

### Image Filters
- Press **[F]** for next filter, **[D]** for previous
- **Best filters for real-time:**
  - Grayscale, Sepia (fastest)
  - Warm, Cool (fast, natural)
  - HDR, Sharpen (moderate speed)
- **Performance-intensive:**
  - Cartoon, Sketch (slower but impressive)

### Face Overlays (Most Accurate)
Enhanced overlay system with:
- **Multi-point anchoring** - Uses 2-4 landmarks per overlay
- **Temporal smoothing** - Reduces jitter
- **Adaptive scaling** - Perfect size every time
- **Rotation tracking** - Follows head movement

**Tips for best overlay accuracy:**
- Keep head movements **smooth**
- Face camera **directly** for symmetrical placement
- Use **[O]** for next overlay, **[I]** for previous

## 🎨 Recommended Combinations

### Natural Enhancement
1. **HDR Filter** + **Jawline Warp (40%)**
2. Result: Defined, professional look

### Artistic Effect
1. **Cartoon Filter** + **Wide Face (30%)** + **Sunglasses**
2. Result: Fun, illustrated style

### Glamour Mode
1. **Warm Filter** + **Slim Face (50%)** + **Crown**
2. Result: Magazine-style portrait

### Retro Vibes
1. **Vintage Filter** + **Mustache** + **Glasses**
2. Result: Classic 70s look

## ⌨️ Master Keyboard Shortcuts

| Category | Key | Function | Accuracy Tip |
|----------|-----|----------|--------------|
| **General** | H | Toggle help | - |
| | Q | Quit | - |
| | L | Show landmarks | Use to verify detection |
| | S | Save screenshot | Captures processed frame |
| | SPACE | Before/After | Compare accuracy |
| **Filters** | F | Next filter | - |
| | D | Previous filter | - |
| | 1-9 | Direct select | Quick access |
| **Warp** | W | Next mode | Try all modes |
| | E | Previous mode | - |
| | + | Increase (10%) | Fine-tune gradually |
| | - | Decrease (10%) | - |
| | R | Reset warp | Start fresh |
| **Overlays** | O | Next overlay | - |
| | I | Previous overlay | - |

## 🔧 Performance Optimization

### High FPS (30+)
```powershell
# Standard resolution
python main.py --width 1280 --height 720
```

### Maximum Performance (60+ FPS)
```powershell
# Lower resolution
python main.py --width 640 --height 480
```

### Best Quality (20+ FPS)
```powershell
# Full HD
python main.py --width 1920 --height 1080
```

## 💡 Pro Tips

### 1. Lighting Setup
- Use **front lighting** (window or lamp facing you)
- Avoid **overhead lights** (create shadows)
- **Diffused light** is better than direct sunlight

### 2. Camera Position
- **Eye level** camera placement
- **Arms length** distance from screen
- **Tripod or stable surface** for best results

### 3. Optimal Workflow
1. Start with **no effects** - verify face detection (green indicator)
2. Add **one effect at a time** - test each feature
3. Use **[SPACE]** to compare before/after
4. Adjust **intensity gradually** for natural results
5. Save favorites with **[S]** key

### 4. Troubleshooting

**Face not detected?**
- Check **lighting** - increase room brightness
- Move **closer/farther** from camera
- Remove **glasses/mask** temporarily
- Look **directly at camera**

**Overlays not aligned?**
- Keep face **centered** in frame
- Avoid **rapid head movements**
- Let system **stabilize** for 2-3 seconds
- System uses **temporal smoothing** - alignment improves over time

**Low FPS?**
- Lower **resolution** (see Performance section)
- Disable **landmarks** with [L]
- Use **simpler filters** (grayscale, sepia)
- Close **other applications**

**Warp looks unnatural?**
- Reduce **intensity** to 40-60%
- Try different **warp modes**
- Press **[R]** to reset and try again
- Use **before/after** view to compare

## 📊 Understanding UI Elements

### Status Bar (Top)
- **FPS Counter** 
  - Green (25+) = Excellent
  - Orange (15-24) = Good
  - Red (<15) = Reduce quality settings

- **Face Detection**
  - ● DETECTED = Active tracking
  - ○ SEARCHING = Looking for face

- **Active Effects** - Shows current filter/warp/overlay

### Bottom Indicators
- **Intensity Slider** - Visual warp strength
  - Green zone (0-50%) = Natural
  - Yellow zone (50-75%) = Noticeable
  - Red zone (75-100%) = Dramatic

### Notifications
- Smooth slide-in animations
- Color-coded by category:
  - Cyan = Filter changes
  - Green = Warp changes
  - Magenta = Overlay changes
  - Yellow = System status

## 🎓 Getting 100% Accuracy

The key to 100% accuracy is understanding the **temporal smoothing** system:

1. **Initial Detection** (0-1 second)
   - System locks onto face
   - Landmarks calibrate

2. **Stabilization Phase** (1-3 seconds)
   - Smoothing algorithms activate
   - Overlay positions refine
   - Warp calculations optimize

3. **Optimal Performance** (3+ seconds)
   - Maximum accuracy achieved
   - All effects stable
   - Best visual quality

**Best Practice:** After changing effects, wait 2-3 seconds for the system to stabilize for perfect accuracy!

## 📸 Capturing Perfect Shots

1. Apply desired effects
2. Wait for **stabilization** (3 seconds)
3. Look at camera, **natural expression**
4. Press **[S]** to save
5. Find image in `screenshots/` folder

## 🎉 Have Fun!

Experiment with different combinations and find your style. The enhanced accuracy system ensures professional-quality results every time!

---

**Need Help?** Press **[H]** in the application for the interactive help panel.

**Found a great combination?** Save it and share with friends!
