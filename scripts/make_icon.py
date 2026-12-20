"""Convert the uploaded JAW image into a square multi-size Windows .ico file."""
from pathlib import Path
from PIL import Image


def make_square_icon(src_path: Path, dst_path: Path) -> None:
    img = Image.open(src_path).convert("RGBA")
    bg = img.getpixel((2, 2))
    side = max(img.width, img.height)
    canvas = Image.new("RGBA", (side, side), bg)
    offset_x = (side - img.width) // 2
    offset_y = (side - img.height) // 2
    canvas.paste(img, (offset_x, offset_y), img)
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst_path, format="ICO", sizes=sizes)
    print(f"Generated {dst_path} from {src_path} ({img.width}x{img.height} -> {side}x{side}, sizes={len(sizes)})")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    make_square_icon(root / "assets" / "jaw_icon_source.png", root / "assets" / "jaw.ico")
