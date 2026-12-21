from pathlib import Path
import cv2
import numpy as np
import torch
from anime_face_detector.detector import LandmarkDetector

torch.set_num_threads(4)
root=Path('/app/data/lipsync-anime-validation')
detector=LandmarkDetector(root/'runtime/hrnetv2.safetensors', face_detector_name='yolov3', face_detector_checkpoint_path=root/'runtime/yolov3.safetensors', device='cuda')
cap=cv2.VideoCapture(str(root/'closeup/source.mp4'))
ok,frame=cap.read();cap.release()
h,w=frame.shape[:2]
for angle in [-60,-45,-30,0,30,45,60]:
    matrix=cv2.getRotationMatrix2D((w/2,h/2),angle,1)
    rotated=cv2.warpAffine(frame,matrix,(w,h))
    preds=detector(rotated)
    for pred in preds:
        points=pred['keypoints'];box=pred['bbox']
        if box[-1]<.5:continue
        print(angle,box.tolist(),points[:,2].mean(),flush=True)
        for i,(x,y,score) in enumerate(points):
            cv2.circle(rotated,(int(x),int(y)),3,(0,0,255),-1)
            cv2.putText(rotated,str(i),(int(x),int(y)),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1)
    cv2.imwrite(str(root/'closeup'/f'rotation-{angle}.jpg'),rotated)
