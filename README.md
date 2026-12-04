# Corner Align

Find and align the bottom-left corner of trading cards in phone photos using multi-scale, multi-rotation template matching.

## What It Does

Given a photo of a card corner, this module:

1. **Finds the corner** — searches across multiple scales (0.3×–1.5×) and rotations (±20°)
2. **Two output modes:**
   - **Aligned** — corrects rotation, scale, and translation → 900×700 canonical frame
   - **Raw crop** — unprocessed corner + 0.3× padding → for evidence/onchain storage

## Why

Card photos vary in zoom, tilt, and position. To compare corner printing quality, card codes, or physical wear between cards, you need a consistent frame. The bottom-left corner is a stable landmark — same position on every card — with distinctive features (physical corner edge + printed code).

## Usage

```python
from align_corner import find_corner, align_to_reference, crop_corner_raw

# Find corner in a photo
bbox, angle, scale, confidence, method = find_corner(img_bgr, 'templates/')

# Option A: Align to canonical 900×700 frame
aligned = align_to_reference(img_bgr, bbox, angle)

# Option B: Raw crop (unprocessed)
crop = crop_corner_raw(img_bgr, bbox)
```

### Command Line

```bash
# Align a single image
python3 align_corner.py photo.jpg --output aligned.png

# Raw corner crop
python3 align_corner.py photo.jpg --crop --output corner-raw.png

# Show detection details + save visualization
python3 align_corner.py photo.jpg --verbose
```

Supports HEIC input (auto-converts via macOS `sips`).

## How Detection Works

Three-stage search:

1. **Fast pass (0°):** Template matching at 0° rotation on downscaled image. If confidence ≥ 0.4, done.
2. **Coarse search (±20°, 2° steps):** Always runs. Catches tilted cards.
3. **Fine refinement (±2°, 0.5° steps):** Sub-degree precision around best coarse angle.

A **bottom-left quadrant constraint** rejects false matches on text/artwork elsewhere on the card — the corner must be found in the lower-left region of the image.

Multiple template scales (0.3×–1.5×) and multiple reference templates are tried. Best match across all wins.

## Templates

Reference corner crops live in `templates/`. These are small PNG images cut from sample phone photos of card corners.

### Current Templates

- `phone-c15.png` — phone close-up of C15 corner
- `phone-c15-wide.png` — wider crop including more border context
- `phone-c11.png` — phone close-up of C11 corner
- `phone-c11-wide.png` — wider crop

### How to Create a New Template

1. **Take a phone photo** of a card corner (bottom-left, zoomed in)
2. **Crop the corner region** — include the card corner edge + printed code + surrounding border. Use any image editor or:
   ```bash
   python3 -c "import cv2; img=cv2.imread('photo.jpg'); cv2.imwrite('template.png', img[y1:y2, x1:x2])"
   ```
3. **Save as PNG** in `templates/`. The loader picks up all `.png`/`.jpg`/`.jpeg` files.
4. Templates should be **upright** (not rotated). The matcher handles rotation.

### What Makes a Good Template

- **Card corner + code visible** — include the physical edge and the printed code
- **Tight crop** — just the corner region, not the whole card
- **In-focus** — sharpness matters more than resolution
- **Different capture conditions help** — phone vs scan, different cards, different lighting

## Output

### Aligned mode (default)

`align_to_reference()` produces a 900×700 BGR image where:
- Corner center is at (450, 350)
- Corner is upright (rotation corrected to 0°)
- Corner width is normalized to 500 pixels
- Non-image areas are black

### Raw crop mode (`--crop`)

`crop_corner_raw()` produces an unprocessed crop where:
- Corner is detected but not corrected (original rotation/scale preserved)
- Padding = 0.3× corner dimensions on all sides
- No color processing, no normalization

## Dependencies

- Python 3
- OpenCV (`pip install opencv-python`)
- NumPy (`pip install numpy`)

## License

MIT
