from ultralytics import YOLO
import cv2
import argparse
import os
import glob


def parse_args():
    p = argparse.ArgumentParser(description='Run YOLOv8 camera inference')
    p.add_argument('--weights', type=str, default='yolov8n.pt', help='Path to model weights (.pt)')
    p.add_argument('--source', type=str, default='0', help="Source: camera index (0), or path to video file")
    p.add_argument('--filter', type=str, default='person', help='Class name to filter and display (default: person)')
    return p.parse_args()


def main():
    args = parse_args()

    # Resolve weights path: if missing, try to find runs/train/*/weights/{best.pt,last.pt}
    weights = args.weights
    if not os.path.exists(weights):
        print(f"Warning: weights path not found: {weights}. Searching runs/train for candidate weights...")
        candidates = []
        for p in glob.glob(os.path.join('runs', 'train', '*', 'weights', '*.pt')):
            candidates.append(p)
        # prefer best.pt then last.pt
        best_candidates = [c for c in candidates if os.path.basename(c).lower().startswith('best')]
        last_candidates = [c for c in candidates if os.path.basename(c).lower().startswith('last')]
        pick = None
        if best_candidates:
            pick = sorted(best_candidates)[-1]
        elif last_candidates:
            pick = sorted(last_candidates)[-1]
        elif candidates:
            pick = sorted(candidates)[-1]

        if pick:
            print(f"Using discovered weights: {pick}")
            weights = pick
        else:
            print('ERROR: No weights found. Please provide a valid path to a .pt weights file.')
            return

    # Load model
    model = YOLO(weights)

    # Open source (camera index or file)
    try:
        src = int(args.source)
    except Exception:
        src = args.source

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f'ERROR: could not open source: {args.source}')
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run detection (ultralytics Model is callable)
        results = model(frame)

        # Filter detections by class name
        filtered_boxes = []
        for result in results:
            for box in result.boxes:
                cls_idx = int(box.cls)
                cls_name = result.names[cls_idx]
                if cls_name == args.filter:
                    filtered_boxes.append((box, result))

        annotated_frame = frame.copy()
        if filtered_boxes:
            for box, result in filtered_boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0].item()) if hasattr(box.conf, '__len__') else float(box.conf)
                cls = int(box.cls)
                label = f"{result.names[cls]} {conf:.2f}"
                cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(annotated_frame, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.imshow(f'YOLO Detection (filter={args.filter})', annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

