from pathlib import Path
from PIL import Image, ImageDraw

root = Path("outputs/live_gan_validation/route0_20261222_150401")
frames = [10, 30, 40, 50, 56]
names = ["ROAD", "ROUTE", "LANE"]

w, h = 260, 230
canvas = Image.new("RGB", (w * 6, h * len(frames)), "white")
draw = ImageDraw.Draw(canvas)

for row, step in enumerate(frames):
    folder = root / f"frame_{step:03d}"

    for col, kind in enumerate(["actual", "generated"]):
        image = Image.open(
            folder / f"{kind}_birdview.png"
        ).convert("RGB")

        for channel, name in enumerate(names):
            panel = image.getchannel(channel).resize((w, h - 30))

            x = (col * 3 + channel) * w
            y = row * h

            draw.text(
                (x + 5, y + 3),
                f"F{step} {kind.upper()} {name}",
                fill="black",
            )
            canvas.paste(panel, (x, y + 25))

out = root / "channel_comparison.png"
canvas.save(out)
print("Saved:", out)
