"""Generates fake ID-style documents with known text, to measure OCR accuracy.

Every name and number is invented and the layout copies no real card. Each
sample is a flat scan or a simulated phone photo (perspective, blur, shadow,
noise, JPEG, sometimes a cluttered desk) with the exact printed text saved beside it.

    python generate_samples.py --out data/dev  --seed 1
    python generate_samples.py --out data/test --seed 2

Tune on dev only; report the score on test.
"""
import argparse
import json
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Verdana.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/System/Library/Fonts/Supplemental/Tahoma.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
FIRST = "Asha Ramesh Kavya Suresh Meena Arjun Divya Naveen Lakshmi Imran Pooja Kiran".split()
LAST = "Kumar Rao Sharma Patil Gowda Nair Reddy Khan Iyer Das Verma Shetty".split()
STREETS = "Station Road,Temple Street,Market Road,Lake View Road,Park Street".split(",")
CITIES = "Mysuru Bangalore Hubli Mangalore Pune Chennai Nagpur Kochi".split()

_D = [[(i + j) % 5 if j < 5 else 5 + (i + j) % 5 for j in range(10)] for i in range(5)]
_D += [[5 + (i - j) % 5 if j < 5 else (i - j) % 5 for j in range(10)] for i in range(5)]
_P = [list(range(10)), [1, 5, 7, 6, 2, 8, 3, 0, 9, 4]]
for _ in range(6):
    _P.append([_P[1][x] for x in _P[-1]])


def aadhaar(rng):
    """A random number with a valid check digit."""
    body = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    for check in "0123456789":
        c = 0
        for i, digit in enumerate(reversed(body + check)):
            c = _D[c][_P[i % 8][int(digit)]]
        if c == 0:
            n = body + check
            return f"{n[:4]} {n[4:8]} {n[8:]}"


def letters(rng, n):
    return "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(n))


def digits(rng, n):
    return str(rng.randint(1, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(n - 1))


def text_lines(rng):
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    date = lambda a, b: f"{rng.randint(1, 28):02}/{rng.randint(1, 12):02}/{rng.randint(a, b)}"
    lines = [
        "SAMPLE IDENTITY RECORD",
        f"Name: {name}",
        f"Father's Name: {rng.choice(FIRST)} {name.split()[1]}",
        f"Date of Birth: {date(1955, 2005)}",
        f"Gender: {rng.choice(['Male', 'Female'])}",
    ]
    lines += rng.sample(
        [
            f"Aadhaar Number: {aadhaar(rng)}",
            f"PAN Number: {letters(rng, 5)}{digits(rng, 4)}{letters(rng, 1)}",
            f"Passport Number: {letters(rng, 1)}{digits(rng, 7)}",
            f"Date of Issue: {date(2012, 2024)}",
        ],
        3,
    )
    lines.append(f"Address: {rng.randint(1, 99)} {rng.choice(STREETS)} {rng.choice(CITIES)}")
    lines.append(f"PIN Code: {digits(rng, 6)}")
    return lines


def draw_card(lines, rng):
    font_path = rng.choice([f for f in FONTS if os.path.exists(f)])
    size = rng.randint(27, 32)
    tint = tuple(rng.randint(222, 255) for _ in range(3))
    card = Image.new("RGB", (1000, 640), tint)
    draw = ImageDraw.Draw(card)
    for x in range(-640, 1000, 26):  # faint security-style pattern
        draw.line([(x, 640), (x + 640, 0)], fill=tuple(c - 9 for c in tint))
    draw.rectangle([780, 120, 950, 330], fill=(168, 172, 180))  # photo box
    draw.ellipse([825, 150, 905, 235], fill=(125, 125, 132))
    ink = tuple(rng.randint(10, 60) for _ in range(3))
    for i, line in enumerate(lines):
        font = ImageFont.truetype(font_path, size + 6 if i == 0 else size)
        draw.text((45, 30 + i * 58), line, font=font, fill=ink)
    return cv2.cvtColor(np.array(card), cv2.COLOR_RGB2BGR)


def as_scan(card, rng, noise):
    page = np.full((900, 1300, 3), 250, np.uint8)
    page[130:770, 150:1150] = card
    matrix = cv2.getRotationMatrix2D((650, 450), rng.uniform(-3, 3), 1)
    page = cv2.warpAffine(page, matrix, (1300, 900), borderValue=(250, 250, 250))
    return np.clip(page + noise.normal(0, 4, page.shape), 0, 255).astype(np.uint8)


def wooden_desk(w, h, rng, noise):
    """Wood grain, plank gaps and a printed page poking in: edges and stray
    text that OCR tends to read as words."""
    base = np.array([rng.randint(40, 70), rng.randint(70, 105), rng.randint(110, 150)], np.float32)
    streaks = cv2.GaussianBlur(noise.normal(0, 90, (h, w)).astype(np.float32), (0, 0), sigmaX=60, sigmaY=1.5)
    desk = np.clip(base + 4 * streaks[..., None], 0, 255).astype(np.uint8)
    for y in range(rng.randint(60, 200), h, rng.randint(280, 420)):
        cv2.line(desk, (0, y), (w, y + rng.randint(-12, 12)), (25, 35, 50), rng.randint(3, 7))
    page = Image.new("RGB", (int(w * 0.5), int(h * 0.09)), (236, 236, 232))
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(next(f for f in FONTS if os.path.exists(f)), 30)
    for i in range(6):
        words = " ".join(rng.choice(STREETS + CITIES + LAST) for _ in range(9))
        draw.text((20, 12 + i * 42), words, font=font, fill=(60, 60, 60))
    x = rng.randint(0, w // 2)
    desk[: page.height, x : x + page.width] = np.array(page)[:, : w - x]
    return desk


def as_photo(card, rng, noise, hard, cluttered=False):
    w, h = (2800, 2100) if cluttered else (1600, 1200)
    desk = np.array([rng.randint(35, 150) for _ in range(3)], np.float32)
    grain = cv2.GaussianBlur(noise.normal(0, 60, (h, w)).astype(np.float32), (0, 0), 6)
    photo = np.clip(desk + grain[..., None], 0, 255).astype(np.uint8)
    if cluttered:
        photo = wooden_desk(w, h, rng, noise)

    width = w * (rng.uniform(0.42, 0.6) if hard else rng.uniform(0.62, 0.8))
    height = width * 0.64
    angle = np.radians(rng.uniform(-12, 12) if hard else rng.uniform(-6, 6))
    corners = np.float32([[-width, -height], [width, -height], [width, height], [-width, height]]) / 2
    turn = np.float32([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    slack = width * (0.05 if hard else 0.025)
    shift = np.float32([[rng.uniform(-slack, slack) for _ in "xy"] for _ in range(4)])
    corners = corners @ turn.T + [w / 2, h / 2] + shift
    source = np.float32([[0, 0], [1000, 0], [1000, 640], [0, 640]])
    matrix = cv2.getPerspectiveTransform(source, corners.astype(np.float32))
    warped = cv2.warpPerspective(card, matrix, (w, h), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full(card.shape[:2], 255, np.uint8), matrix, (w, h))
    photo[mask > 127] = warped[mask > 127]

    # A soft shadow across the picture.
    ramp = np.linspace(rng.uniform(0.45, 0.65) if hard else 0.8, 1.05, w, dtype=np.float32)
    if rng.random() < 0.5:
        ramp = ramp[::-1]
    photo = photo * ramp[None, :, None]
    photo = cv2.GaussianBlur(photo, (0, 0), rng.uniform(0.9, 1.4) if hard else rng.uniform(0.4, 0.8))
    photo += noise.normal(0, 8 if hard else 4, photo.shape)
    return np.clip(photo, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--per-kind", type=int, default=10)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng, noise = random.Random(args.seed), np.random.default_rng(args.seed)
    truth = {}
    for kind in ("scan", "photo", "hard_photo", "cluttered"):
        for i in range(args.per_kind):
            lines = text_lines(rng)
            card = draw_card(lines, rng)
            if kind == "scan":
                image = as_scan(card, rng, noise)
            else:
                image = as_photo(card, rng, noise, kind == "hard_photo", kind == "cluttered")
            name = f"{kind}_{i:02}.jpg"
            quality = rng.randint(55, 75) if kind == "hard_photo" else 88
            cv2.imwrite(os.path.join(args.out, name), image, [cv2.IMWRITE_JPEG_QUALITY, quality])
            truth[name] = {"kind": kind, "lines": lines}
    with open(os.path.join(args.out, "truth.json"), "w") as f:
        json.dump(truth, f, indent=1)
    print(f"{len(truth)} samples in {args.out}")


if __name__ == "__main__":
    main()
