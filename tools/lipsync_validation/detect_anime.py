import json
from pathlib import Path
import cv2
import torch
from anime_face_detector.detector import LandmarkDetector

torch.set_num_threads(4)
root = Path('/app/data/lipsync-anime-validation')
detector = LandmarkDetector(
    root / 'runtime/hrnetv2.safetensors',
    face_detector_name='yolov3',
    face_detector_checkpoint_path=root / 'runtime/yolov3.safetensors',
    device='cuda',
)
for scene in ['bright', 'closeup']:
    capture = cv2.VideoCapture(str(root / scene / 'source.mp4'))
    records = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        predictions = detector(frame)
        records.append([{key: value.tolist() for key, value in pred.items()} for pred in predictions])
        index = len(records) - 1
        if index % 10 == 0:
            for pred in predictions:
                x1, y1, x2, y2, score = pred['bbox']
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
                for i, (x, y, confidence) in enumerate(pred['keypoints']):
                    cv2.circle(frame, (int(x), int(y)), 3, (0,0,255), -1)
                    cv2.putText(frame,str(i),(int(x),int(y)),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,0),1)
            cv2.imwrite(str(root / scene / f'anime-landmarks-{index}.jpg'), frame)
        print(scene, index, [(round(float(p['bbox'][4]),3), round(float(p['keypoints'][:,2].mean()),3)) for p in predictions], flush=True)
    capture.release()
    (root / scene / 'anime-detections.json').write_text(json.dumps(records))
