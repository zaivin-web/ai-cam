"""Simple dataset validator for YOLO-format datasets.

Checks:
 - each image in images_dir has a matching .txt label in labels_dir (optional)
 - label values are normalized between 0 and 1
 - class ids are within [0, nc-1] if nc provided
"""
import argparse
import os
from PIL import Image


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--images_dir', required=True)
    p.add_argument('--labels_dir', required=True)
    p.add_argument('--nc', type=int, default=None, help='Number of classes (optional)')
    return p.parse_args()


def check_label_file(img_path, label_path, nc=None):
    img = Image.open(img_path)
    w, h = img.size
    problems = []
    if not os.path.exists(label_path):
        problems.append('MISSING_LABEL')
        return problems

    with open(label_path, 'r') as f:
        for line_no, line in enumerate(f, start=1):
            parts = line.strip().split()
            if len(parts) != 5:
                problems.append(f'LINE_{line_no}_BAD_FORMAT')
                continue
            cls_id = int(parts[0])
            if nc is not None and not (0 <= cls_id < nc):
                problems.append(f'LINE_{line_no}_CLASS_OUT_OF_RANGE')
            vals = list(map(float, parts[1:]))
            for v in vals:
                if v < 0.0 or v > 1.0:
                    problems.append(f'LINE_{line_no}_VALUE_OUT_OF_RANGE')
    return problems


def main():
    args = parse_args()
    images = [f for f in os.listdir(args.images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    total = len(images)
    missing = 0
    bad = 0
    for img in images:
        img_path = os.path.join(args.images_dir, img)
        label_path = os.path.join(args.labels_dir, os.path.splitext(img)[0] + '.txt')
        problems = check_label_file(img_path, label_path, args.nc)
        if problems:
            print(img, '->', problems)
            if 'MISSING_LABEL' in problems:
                missing += 1
            else:
                bad += 1

    print('\nSummary:')
    print(' Total images:', total)
    print(' Missing labels:', missing)
    print(' Labels with issues:', bad)


if __name__ == '__main__':
    main()
