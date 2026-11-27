#!/usr/bin/env python3
"""
make_markers.py - printable ArUco docking markers + a ChArUco camera-calibration board.

Output (A4 PDFs at EXACT scale, 600 dpi) in this folder:
    aruco_4x4_50_id20..id23_150mm.pdf one docking marker per page (black square = 150 mm)
    charuco_calib_A4.pdf              calibration board (7 x 5 squares, 32 mm squares, 24 mm markers, IDs 0-16)

Why these choices:
    DICT_4X4_50  = big cells (4 x 4 + border), easiest to read from far away with a wide-angle camera;
                   only 50 IDs, which is plenty and makes false matches unlikely.
    150 mm       = fills enough pixels at 1 m (pre-dock spot), still fits on A4 with a white margin.
    White margin = the detector needs a white "quiet zone" around the black border. Don't trim it off.

PRINT AT 100 % / "Actual size" (NOT "Fit to page"), then check the 100 mm scale bar with a ruler.

Run: python3 make_markers.py      (system python3, OpenCV 4.5.4 with cv2.aruco)
"""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DPI = 600
MM = DPI / 25.4                          # pixels per millimetre
A4 = (round(210 * MM), round(297 * MM))  # portrait (w, h) in pixels
HERE = os.path.dirname(os.path.abspath(__file__))
DICT = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
MARKER_MM = 150
DOCK_IDS = (20, 21, 22, 23)   # separate from the calibration board's IDs 0-16


def font(size_mm):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, round(size_mm * MM))
    return ImageFont.load_default()


def scale_bar(draw, x_mm, y_mm):
    """A 100 mm line with end ticks, to check the print scale with a ruler."""
    x0, y, x1 = round(x_mm * MM), round(y_mm * MM), round((x_mm + 100) * MM)
    draw.line([(x0, y), (x1, y)], fill=0, width=round(0.5 * MM))
    for x in (x0, x1):
        draw.line([(x, y - round(3 * MM)), (x, y + round(3 * MM))], fill=0, width=round(0.5 * MM))
    draw.text((x0, y + round(5 * MM)), "100 mm - check with a ruler (print at 100 %, not 'fit to page')",
              fill=0, font=font(3.5))


def marker_page(marker_id):
    side = round(MARKER_MM * MM)
    img = cv2.aruco.drawMarker(DICT, marker_id, side)
    page = Image.new("L", A4, 255)
    x = (A4[0] - side) // 2
    y = round(45 * MM)
    page.paste(Image.fromarray(img), (x, y))
    d = ImageDraw.Draw(page)
    d.text((round(20 * MM), round(15 * MM)), f"ArUco DICT_4X4_50   ID {marker_id}", fill=0, font=font(8))
    d.text((round(20 * MM), round(27 * MM)), f"black square = {MARKER_MM} mm   (keep the white margin)",
           fill=0, font=font(5))
    # small arrow under the marker = which way is UP when mounting
    cx, ay = A4[0] // 2, y + side + round(12 * MM)
    d.polygon([(cx, ay), (cx - round(6 * MM), ay + round(10 * MM)), (cx + round(6 * MM), ay + round(10 * MM))],
              fill=0)
    d.text((cx + round(10 * MM), ay), "this side UP", fill=0, font=font(5))
    scale_bar(d, 55, 250)
    out = os.path.join(HERE, f"aruco_4x4_50_id{marker_id}_{MARKER_MM}mm.pdf")
    page.save(out, resolution=DPI)
    return out


def charuco_page():
    sq, mk = 32, 24                                     # mm
    cols, rows = 7, 5
    board = cv2.aruco.CharucoBoard_create(cols, rows, sq / 1000, mk / 1000, DICT)
    w, h = round(cols * sq * MM), round(rows * sq * MM)
    img = board.draw((w, h), marginSize=0, borderBits=1)
    land = (A4[1], A4[0])                               # landscape
    page = Image.new("L", land, 255)
    x, y = (land[0] - w) // 2, round(18 * MM)
    page.paste(Image.fromarray(img), (x, y))
    d = ImageDraw.Draw(page)
    d.text((round(15 * MM), round(7 * MM)),
           f"ChArUco calibration board {cols} x {rows}, square {sq} mm, marker {mk} mm, DICT_4X4_50, IDs 0-16",
           fill=0, font=font(4))
    scale_bar(d, 15, 18 + rows * sq + 6)
    out = os.path.join(HERE, "charuco_calib_A4.pdf")
    page.save(out, resolution=DPI)
    return out


if __name__ == "__main__":
    files = [marker_page(i) for i in DOCK_IDS] + [charuco_page()]
    # self-check: the detector must find each marker ID in its own page image
    for i in DOCK_IDS:
        side = round(MARKER_MM * MM)
        img = cv2.aruco.drawMarker(DICT, i, side)
        img = cv2.copyMakeBorder(img, 200, 200, 200, 200, cv2.BORDER_CONSTANT, value=255)
        _, ids, _ = cv2.aruco.detectMarkers(cv2.resize(img, (800, 800)), DICT)
        print(f"id {i}: detected {None if ids is None else ids.ravel().tolist()}")
    print("\n".join(files))
