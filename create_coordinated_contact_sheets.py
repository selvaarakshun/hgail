from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path("outputs/coordinated_trajectory")
LIVE = Path("outputs/live_gan_validation/route0_20261222_150401")

FRAMES = [10, 30, 50, 56]

VARIANTS = [
    ("baseline", "baseline.png"),
    ("X -0.16", "all_X_minus_0.16.png"),
    ("X +0.16", "all_X_plus_0.16.png"),
    ("Y -0.16", "all_Y_minus_0.16.png"),
    ("Y +0.16", "all_Y_plus_0.16.png"),
    ("Scale 0.75", "scale_0.75.png"),
    ("Scale 1.25", "scale_1.25.png"),
]

W, H = 384, 384
LABEL_H = 32

for frame in FRAMES:
    folder = ROOT / f"frame_{frame:03d}"
    actual_path = LIVE / f"frame_{frame:03d}" / "actual_birdview.png"

    sheet = Image.new(
        "RGB",
        (W * 4, (H + LABEL_H) * 2 + (H + LABEL_H)),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    # Actual BEV
    actual = Image.open(actual_path).convert("RGB").resize((W, H))
    sheet.paste(actual, (0, 0))
    draw.text((8, H + 5), "ACTUAL BEV", fill="black")

    for index, (label, filename) in enumerate(VARIANTS):
        row = 1 + index // 4
        col = index % 4

        image = Image.open(folder / filename).convert("RGB")
        image = image.resize((W, H))

        x = col * W
        y = row * (H + LABEL_H)

        sheet.paste(image, (x, y))
        draw.text((x + 8, y + H + 5), label, fill="black")

    path = ROOT / f"contact_frame_{frame:03d}.png"
    sheet.save(path)
    print("Saved:", path)
