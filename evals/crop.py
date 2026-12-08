import sys
from PIL import Image
for p in sys.argv[1:]:
    im = Image.open(p).convert("RGB"); w, h = im.size; bg = im.getpixel((5, h - 5))
    px = im.load(); last = 0
    for y in range(h - 1, 0, -1):
        if any(px[x, y] != bg for x in range(0, w, 4)): last = y; break
    im.crop((0, 0, w, min(h, last + 88))).save(p)
    print(p, im.crop((0, 0, w, min(h, last + 88))).size)
