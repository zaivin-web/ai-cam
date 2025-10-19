"""Generate a tiny synthetic dataset (images + YOLO labels) for quick tests.

Creates images with random rectangles labeled as class 0.
"""
import os
import random
from PIL import Image, ImageDraw


def make_one(path_img, path_label, img_size=(640, 480)):
    img = Image.new('RGB', img_size, (50, 50, 50))
    draw = ImageDraw.Draw(img)
    boxes = []
    for _ in range(random.randint(1, 4)):
        x1 = random.randint(0, img_size[0] - 40)
        y1 = random.randint(0, img_size[1] - 40)
        x2 = random.randint(x1 + 20, min(img_size[0], x1 + 200))
        y2 = random.randint(y1 + 20, min(img_size[1], y1 + 200))
        draw.rectangle([x1, y1, x2, y2], outline=(255, 255, 255))
        # convert to YOLO normalized
        x_c = (x1 + x2) / 2.0 / img_size[0]
        y_c = (y1 + y2) / 2.0 / img_size[1]
        w = (x2 - x1) / img_size[0]
        h = (y2 - y1) / img_size[1]
        boxes.append((0, x_c, y_c, w, h))

    img.save(path_img)
    with open(path_label, 'w') as f:
        for b in boxes:
            f.write(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")


def main():
    base = 'datasets/demo'
    for sub in ['images/train', 'images/val', 'labels/train', 'labels/val']:
        os.makedirs(os.path.join(base, sub), exist_ok=True)

    for i in range(10):
        img_p = os.path.join(base, 'images', 'train', f'train_{i}.jpg')
        lbl_p = os.path.join(base, 'labels', 'train', f'train_{i}.txt')
        make_one(img_p, lbl_p)

    for i in range(4):
        img_p = os.path.join(base, 'images', 'val', f'val_{i}.jpg')
        lbl_p = os.path.join(base, 'labels', 'val', f'val_{i}.txt')
        make_one(img_p, lbl_p)

    print('Demo dataset created at datasets/demo')


if __name__ == '__main__':
    main()
