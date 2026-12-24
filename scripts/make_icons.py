from pathlib import Path
from PIL import Image
src = Path(r"Z:\_Downloads\Gemini_Generated_Image_y35aymy35aymy35a.jpg")
root = Path(r"C:\Users\User\Desktop\TikTokWizard-V2")
brand = root / "assets" / "brand"; brand.mkdir(parents=True, exist_ok=True)
icons = root / "apps" / "desktop" / "src-tauri" / "icons"
ui = root / "apps" / "desktop" / "ui"
im = Image.open(src).convert("RGB")
w, h = im.size
im.save(brand / "wizard_source.jpg", quality=95)
# Face + hat crop stays legible at 16-32 px; full art is too busy at tray sizes.
s = int(w * 0.62); x = int(w * 0.19); y = int(h * 0.03)
icon = im.crop((x, y, x + s, y + s)).resize((1024, 1024), Image.LANCZOS)
icon.save(icons / "icon.png")
icon.save(icons / "icon.ico", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (24, 24), (16, 16)])
icon.resize((256, 256), Image.LANCZOS).save(ui / "icon.png")
print(im.size, "crop", (x, y, s))
