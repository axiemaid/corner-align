"""
Corner Align — find and align the bottom-left corner of trading cards.

Multi-scale, multi-rotation template matching adapted from kanji-align.
Finds the card corner (physical edge + printed code region) and produces
a canonical aligned crop with rotation/scale correction.

Usage:
    from align_corner import find_corner, align_to_reference, crop_corner_raw
    bbox, angle, scale, conf, method = find_corner(img_bgr, 'templates/')
    aligned = align_to_reference(img_bgr, bbox, angle)

    # Or from command line:
    # python3 align_corner.py photo.jpg --output aligned.png
"""

import os
import sys
import numpy as np
import cv2


def find_corner(img_bgr, templates_dir,
                scales=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5),
                max_dim=1920,
                coarse_angles=(-20, -16, -12, -8, -4, -2, 0, 2, 4, 8, 12, 16, 20),
                fine_step=0.5, fine_range=2.0):
    """
    Find the bottom-left card corner using multi-scale, multi-rotation
    template matching.

    Three-stage search:
      1. Fast pass: 0° only on downscaled image. If confidence ≥ 0.4, done.
      2. Coarse fallback: all coarse_angles if stage 1 fails.
      3. Fine refinement: ±fine_range at fine_step around best coarse angle.

    Args:
        img_bgr: Image as BGR numpy array (cv2 format)
        templates_dir: Directory with reference corner crops (upright)
        scales: Tuple of scale factors to try
        max_dim: Max image dimension before downscaling (for speed)
        coarse_angles: Rotation angles for fallback search (degrees)
        fine_step: Step size for fine angle refinement (degrees)
        fine_range: Search ±this many degrees around coarse best (degrees)

    Returns:
        bbox: (x1, y1, x2, y2) corner bounding box in original image
        angle: float — rotation angle (degrees, positive = CCW)
        scale: float — scale factor of matched template
        confidence: float — match confidence (0–1)
        method: str — description of what matched
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()
    h, w = gray.shape

    # For large images, try both downscaled (fast) and full resolution
    images_to_search = [(gray, 1.0)]
    if max(h, w) > max_dim:
        scale_down = max_dim / max(h, w)
        gray_small = cv2.resize(gray, None, fx=scale_down, fy=scale_down,
                                interpolation=cv2.INTER_AREA)
        images_to_search = [(gray_small, scale_down), (gray, 1.0)]

    if not os.path.exists(templates_dir):
        return None, 0.0, 0.0, 0.0, 'no_templates'

    # Load templates once
    templates = []
    for tmpl_file in sorted(os.listdir(templates_dir)):
        if not tmpl_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        tmpl = cv2.imread(os.path.join(templates_dir, tmpl_file), cv2.IMREAD_GRAYSCALE)
        if tmpl is not None:
            templates.append((tmpl_file, tmpl))

    if not templates:
        return None, 0.0, 0.0, 0.0, 'no_templates'

    # Bottom-left quadrant constraint: corner center should be in
    # the lower-left region of the image. This prevents false matches
    # on text patterns elsewhere (e.g. card art, titles).
    # Allow some tolerance — rotated cards may shift the corner slightly.
    def in_bottom_left(x, y, ih, iw):
        return x < iw * 0.55 and y > ih * 0.45

    def search(angles, target_img, sd):
        best = None
        ih, iw = target_img.shape[:2]
        for tmpl_file, tmpl in templates:
            for s in scales:
                scaled = cv2.resize(tmpl, None, fx=s, fy=s)
                sh, sw = scaled.shape[:2]
                if ih < sh or iw < sw:
                    continue

                for angle in angles:
                    if angle == 0:
                        rotated = scaled
                    else:
                        M = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), angle, 1.0)
                        rotated = cv2.warpAffine(scaled, M, (sw, sh),
                                                 borderMode=cv2.BORDER_REPLICATE)

                    result = cv2.matchTemplate(target_img, rotated, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(result)

                    # Check match center is in bottom-left quadrant
                    rh, rw = rotated.shape[:2]
                    cx = max_loc[0] + rw // 2
                    cy = max_loc[1] + rh // 2
                    if not in_bottom_left(cx, cy, ih, iw):
                        continue

                    if best is None or max_val > best[0]:
                        bbox = (max_loc[0], max_loc[1],
                                max_loc[0] + rw, max_loc[1] + rh)
                        tag = f'{tmpl_file}@{s:.1f}x'
                        if angle != 0:
                            tag += f'@{angle}deg'
                        best = (max_val, bbox, s, tag, sd, float(angle))
        return best

    # Stage 1: fast — 0° only
    best = None
    for target_img, sd in images_to_search:
        best = search([0], target_img, sd)
        if best and best[0] >= 0.4:
            break

    # Stage 2: coarse angles
    for target_img, sd in images_to_search:
        best_fb = search(list(coarse_angles), target_img, sd)
        if best_fb and (best is None or best_fb[0] > best[0] + 0.01):
            best = best_fb
        if best and best[0] >= 0.4:
            break

    # Stage 3: fine refinement
    if best and best[0] >= 0.4 and best[5] != 0:
        coarse_angle = best[5]
        fine_angles = [round(coarse_angle + offset, 2)
                       for offset in np.arange(-fine_range, fine_range + fine_step, fine_step)
                       if abs(coarse_angle + offset) <= max(abs(a) for a in coarse_angles)]
        for target_img, sd in images_to_search:
            best_fine = search(fine_angles, target_img, sd)
            if best_fine and best_fine[0] > best[0]:
                best = best_fine
            break

    if not best:
        return None, 0.0, 0.0, 0.0, 'no_match'

    score, bbox, scale, method, sd, angle = best

    # Scale bbox back to original coordinates
    if sd != 1.0:
        x1, y1, x2, y2 = bbox
        bbox = (int(x1 / sd), int(y1 / sd),
                int(x2 / sd), int(y2 / sd))

    if score < 0.4:
        return None, float(angle), float(scale), float(score), method

    return bbox, float(angle), float(scale), float(score), method


def crop_corner_raw(img_bgr, bbox, padding=0.3, pad_bottom=1.0, square=True):
    """
    Crop the corner region with padding — unprocessed.

    No alignment, no rotation correction, no color processing.
    Raw pixels only — for onchain storage or evidence capture.

    The template matches on the inner art border corner, which sits
    above the physical card corner. Extra bottom padding captures the
    physical card edge.

    Args:
        img_bgr: Source image (BGR, cv2 format)
        bbox: (x1, y1, x2, y2) from find_corner()
        padding: Multiplier for top/left/right padding (default 0.3)
        pad_bottom: Multiplier for bottom padding (default 1.0) —
                    extra space to include physical card corner
        square: If True, extend the shorter dimension to make a square crop

    Returns:
        Raw unprocessed square crop containing corner + physical card edge
    """
    x1, y1, x2, y2 = bbox
    h, w = img_bgr.shape[:2]
    corner_h = y2 - y1
    corner_w = x2 - x1

    pad_top = int(corner_h * padding)
    pad_left = int(corner_w * padding)
    pad_right = int(corner_w * padding)
    pad_bottom_px = int(corner_h * pad_bottom)

    # Calculate crop bounds
    crop_x1 = max(0, x1 - pad_left)
    crop_y1 = max(0, y1 - pad_top)
    crop_x2 = min(w, x2 + pad_right)
    crop_y2 = min(h, y2 + pad_bottom_px)

    # Square it up — extend the shorter dimension
    if square:
        crop_w = crop_x2 - crop_x1
        crop_h = crop_y2 - crop_y1
        if crop_w > crop_h:
            # Wider than tall — extend bottom
            diff = crop_w - crop_h
            crop_y2 = min(h, crop_y2 + diff)
        elif crop_h > crop_w:
            # Taller than wide — extend right
            diff = crop_h - crop_w
            crop_x2 = min(w, crop_x2 + diff)

    return img_bgr[crop_y1:crop_y2, crop_x1:crop_x2]


def align_to_reference(img_bgr, bbox, angle,
                       pad_left=1.0, pad_bottom=1.0,
                       pad_top=0.3, pad_right=0.3,
                       target_corner_w=500):
    """
    Transform image so the corner is aligned with bbox-relative padding.

    Corrects translation, scale, AND rotation. Produces a square image
    where padding is proportional to the matched bbox dimensions:

    - Left:   pad_left × bbox width   (captures code + physical edge)
    - Bottom: pad_bottom × bbox height (captures physical card edge)
    - Top:    pad_top × bbox height
    - Right:  pad_right × bbox width

    Output is auto-squared (shorter dimension extended).
    Corner width is normalized to target_corner_w pixels.

    Args:
        img_bgr: Source image (BGR, cv2 format)
        bbox: (x1, y1, x2, y2) from find_corner()
        angle: Rotation angle from find_corner() (degrees, positive = CCW)
        pad_left: Left padding as multiplier of bbox width (default 1.0)
        pad_bottom: Bottom padding as multiplier of bbox height (default 1.0)
        pad_top: Top padding as multiplier of bbox height (default 0.3)
        pad_right: Right padding as multiplier of bbox width (default 0.3)
        target_corner_w: Target bbox width in output pixels (default 500)

    Returns:
        aligned: square BGR image
    """
    x1, y1, x2, y2 = bbox
    bw = float(x2 - x1)
    bh = float(y2 - y1)
    if bw < 1:
        bw = 1.0
    if bh < 1:
        bh = 1.0

    # Scale factor: normalize bbox width to target_corner_w
    sf = target_corner_w / bw

    # Output dimensions in source-pixel space (before scaling)
    out_w_src = bw * (pad_left + 1.0 + pad_right)
    out_h_src = bh * (pad_top + 1.0 + pad_bottom)

    # Square it: extend shorter dimension
    if out_w_src > out_h_src:
        # Wider — extend bottom
        extra = (out_w_src - out_h_src) / bh
        pad_bottom += extra
        out_h_src = out_w_src
    elif out_h_src > out_w_src:
        # Taller — extend right
        extra = (out_h_src - out_w_src) / bw
        pad_right += extra
        out_w_src = out_h_src

    # Output pixel dimensions (square)
    out_size = int(out_w_src * sf)

    # Anchor: top-left corner of bbox in source coords
    # After transform, bbox top-left goes to (pad_left * bw * sf, pad_top * bh * sf)
    cx = x1
    cy = y1

    M = cv2.getRotationMatrix2D((cx, cy), -angle, sf)
    # Translate so bbox top-left lands at (pad_left*bw*sf, pad_top*bh*sf)
    M[0, 2] += pad_left * bw * sf - cx
    M[1, 2] += pad_top * bh * sf - cy

    aligned = cv2.warpAffine(img_bgr, M, (out_size, out_size),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(0, 0, 0))
    return aligned


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Find and align the bottom-left corner of trading cards')
    parser.add_argument('image', help='Input image path')
    parser.add_argument('--output', '-o', default=None, help='Save aligned image')
    parser.add_argument('--templates', '-t',
                        default=os.path.join(os.path.dirname(__file__), 'templates'),
                        help='Templates directory')
    parser.add_argument('--crop', '-c', action='store_true',
                        help='Save raw corner crop instead of aligned image')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Print details and save debug output')
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        # Try HEIC → JPEG via macOS sips
        import subprocess
        try:
            jpg_tmp = args.image + '.sips-convert.jpg'
            subprocess.run(['sips', '-s', 'format', 'jpeg', args.image, '--out', jpg_tmp],
                           check=True, capture_output=True, timeout=30)
            img = cv2.imread(jpg_tmp)
            if img is not None:
                args.image = jpg_tmp
        except Exception:
            pass
    if img is None:
        print(f"Error: cannot read {args.image}")
        sys.exit(1)

    h, w = img.shape[:2]
    print(f"Image: {w}x{h}")

    bbox, angle, scale, conf, method = find_corner(img, args.templates)

    if bbox is None:
        print(f"FAILED: no corner found (conf={conf:.3f}, method={method})")
        sys.exit(1)

    x1, y1, x2, y2 = bbox
    print(f"Found corner: bbox=[{x1},{y1},{x2},{y2}] ({x2-x1}x{y2-y1}) "
          f"angle={angle:.1f}° scale={scale:.1f}x conf={conf:.3f} method={method}")

    if args.crop:
        crop = crop_corner_raw(img, bbox)
        print(f"Crop: {crop.shape[1]}x{crop.shape[0]}")
        if args.output:
            cv2.imwrite(args.output, crop)
            print(f"Saved: {args.output}")
        else:
            out = os.path.splitext(args.image)[0] + '-corner-crop.png'
            cv2.imwrite(out, crop)
            print(f"Saved: {out}")
    else:
        aligned = align_to_reference(img, bbox, angle)
        print(f"Aligned: {aligned.shape[1]}x{aligned.shape[0]}")
        if args.output:
            cv2.imwrite(args.output, aligned)
            print(f"Saved: {args.output}")
        else:
            out = os.path.splitext(args.image)[0] + '-corner-aligned.png'
            cv2.imwrite(out, aligned)
            print(f"Saved: {out}")

    # Verbose: draw detection box on a copy
    if args.verbose:
        vis = img.copy()
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
        # Draw center cross
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.drawMarker(vis, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
        vis_out = os.path.splitext(args.image)[0] + '-corner-detection.png'
        cv2.imwrite(vis_out, vis)
        print(f"Detection viz: {vis_out}")
