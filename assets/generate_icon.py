"""Generate custom multi-resolution application icon and logo assets."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def create_app_icon(output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark slate background
    pad = 12
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=52,
        fill=(18, 24, 38, 255),
        outline=(56, 189, 248, 255),
        width=6,
    )

    # Inner subtle ring
    draw.rounded_rectangle(
        [28, 28, size - 28, size - 28],
        radius=40,
        outline=(30, 58, 95, 255),
        width=3,
    )

    # Document / ID card frame glyph
    card_rect = [58, 72, 198, 172]
    draw.rounded_rectangle(
        card_rect,
        radius=16,
        fill=(28, 39, 61, 255),
        outline=(56, 189, 248, 255),
        width=5,
    )

    # Avatar circle inside ID card
    draw.ellipse([74, 92, 114, 132], fill=(56, 189, 248, 255))
    draw.arc([68, 130, 120, 168], start=180, end=360, fill=(56, 189, 248, 255), width=6)

    # Lines inside ID card
    draw.rounded_rectangle([130, 96, 182, 106], radius=4, fill=(148, 163, 184, 255))
    draw.rounded_rectangle([130, 116, 174, 126], radius=4, fill=(100, 116, 139, 255))
    draw.rounded_rectangle([130, 136, 164, 146], radius=4, fill=(100, 116, 139, 255))

    # Verification shield/check badge at bottom-right
    bx, by, br = 192, 184, 34
    draw.ellipse([bx - br, by - br, bx + br, by + br], fill=(16, 185, 129, 255), outline=(18, 24, 38, 255), width=5)
    draw.line([(bx - 13, by + 1), (bx - 3, by + 11), (bx + 15, by - 10)], fill=(255, 255, 255, 255), width=6)

    # Subtle top label
    try:
        font = ImageFont.load_default()
        draw.text((88, 44), "KYC STUDIO", fill=(186, 230, 253, 220), font=font)
    except Exception:
        pass

    png_path = output_dir / "logo.png"
    ico_path = output_dir / "app.ico"
    img.save(png_path, format="PNG")
    img.save(ico_path, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    return ico_path, png_path


if __name__ == "__main__":
    assets_dir = Path(__file__).resolve().parent
    ico, png = create_app_icon(assets_dir)
    print(f"Generated {ico} and {png}")
