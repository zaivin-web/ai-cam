#!/usr/bin/env python3
"""
train.py

Simple wrapper to train/fine-tune a YOLOv8 model using the Ultralytics API.

Usage examples:
  python train.py --data data.yaml --epochs 20 --weights yolov8n.pt

If you don't have a GPU, training will run on CPU (very slow). Consider using
Google Colab with a GPU for serious training.
"""
import argparse
import os
import sys
from ultralytics import YOLO
import torch


def parse_args():
    p = argparse.ArgumentParser(description='Train YOLOv8 model (ultralytics)')
    p.add_argument('--data', type=str, required=True, help='Path to dataset yaml (train/val/nc/names)')
    p.add_argument('--weights', type=str, default='yolov8n.pt', help='Pretrained weights to fine-tune')
    p.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    p.add_argument('--batch', type=int, default=None, help='Batch size (let ultralytics decide if None)')
    p.add_argument('--imgsz', type=int, default=640, help='Image size')
    p.add_argument('--project', type=str, default='runs/train', help='Project folder for runs')
    p.add_argument('--name', type=str, default=None, help='Run name (overrides autogen)')
    p.add_argument('--device', type=str, default=None, help="Device to use: 'cpu' or 'cuda' (autodetected if omitted)")
    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.data):
        print(f"ERROR: data yaml not found: {args.data}")
        sys.exit(2)

    cuda_available = torch.cuda.is_available()
    device = args.device if args.device is not None else ('cuda' if cuda_available else 'cpu')

    print('Python executable:', sys.executable)
    print('Ultralytics YOLO training wrapper')
    print('Using device:', device)
    print('Data yaml:', args.data)
    print('Weights:', args.weights)
    print('Epochs:', args.epochs)

    # Create model and run training
    model = YOLO(args.weights)

    # Pass device through the train API when supported. ultralytics will auto-detect GPU if available.
    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        project=args.project,
    )
    if args.batch is not None:
        train_kwargs['batch'] = args.batch
    if args.name:
        train_kwargs['name'] = args.name
    # device argument accepted by ultralytics train() - set to 'cpu' or 'cuda'
    train_kwargs['device'] = device

    print('\nStarting training with the following parameters:')
    for k, v in train_kwargs.items():
        print(f'  {k}: {v}')

    model.train(**train_kwargs)

    print('\nTraining finished. Check the runs folder for outputs (best.pt, last.pt, training logs).')


if __name__ == '__main__':
    main()
