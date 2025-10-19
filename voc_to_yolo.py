"""Convert Pascal VOC XML annotations to YOLOv5/YOLOv8 text format.

Usage:
  python voc_to_yolo.py --voc_dir path/to/VOCxmls --images_dir path/to/images --out_labels_dir path/to/labels --classes person

This script assumes all XMLs follow Pascal VOC structure and that class names to convert are provided.
"""
import os
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path


def convert_box(size, box):
    # size: (width, height), box: (xmin, ymin, xmax, ymax)
    w, h = size
    xmin, ymin, xmax, ymax = box
    x_center = (xmin + xmax) / 2.0 / w
    y_center = (ymin + ymax) / 2.0 / h
    width = (xmax - xmin) / w
    height = (ymax - ymin) / h
    return x_center, y_center, width, height


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--voc_dir', required=True, help='Folder with Pascal VOC XML files')
    p.add_argument('--images_dir', required=True, help='Folder with images corresponding to XMLs')
    p.add_argument('--out_labels_dir', required=True, help='Output folder for YOLO .txt labels')
    p.add_argument('--classes', nargs='+', default=['person'], help='Class names; first is index 0')
    return p.parse_args()


def main():
    args = parse_args()
    Path(args.out_labels_dir).mkdir(parents=True, exist_ok=True)

    class_map = {name: i for i, name in enumerate(args.classes)}

    xml_files = [f for f in os.listdir(args.voc_dir) if f.lower().endswith('.xml')]
    for xml in xml_files:
        tree = ET.parse(os.path.join(args.voc_dir, xml))
        root = tree.getroot()
        size = root.find('size')
        width = int(size.find('width').text)
        height = int(size.find('height').text)

        lines = []
        for obj in root.findall('object'):
            name = obj.find('name').text
            if name not in class_map:
                continue
            cls_id = class_map[name]
            bndbox = obj.find('bndbox')
            xmin = float(bndbox.find('xmin').text)
            ymin = float(bndbox.find('ymin').text)
            xmax = float(bndbox.find('xmax').text)
            ymax = float(bndbox.find('ymax').text)
            x_c, y_c, w, h = convert_box((width, height), (xmin, ymin, xmax, ymax))
            lines.append(f"{cls_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}")

        # write label file with same base name as image
        base = os.path.splitext(xml)[0]
        out_path = os.path.join(args.out_labels_dir, base + '.txt')
        with open(out_path, 'w') as f:
            f.write('\n'.join(lines))

    print(f"Converted {len(xml_files)} XML files to {args.out_labels_dir}")


if __name__ == '__main__':
    main()
