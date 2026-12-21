from pathlib import Path
import cv2
import numpy as np
import torch
from anime_face_detector.detector import LandmarkDetector

torch.set_num_threads(4)
root=Path('/app/data/lipsync-anime-validation')
for device in ['cpu','cuda']:
    detector=LandmarkDetector(root/'runtime/hrnetv2.safetensors',face_detector_name='yolov3',face_detector_checkpoint_path=root/'runtime/yolov3.safetensors',device=device)
    for scene in ['bright','closeup']:
        cap=cv2.VideoCapture(str(root/scene/'source.mp4'));ok,frame=cap.read();cap.release()
        for i in range(3):
            pred=detector(frame.copy())[0]
            print(device,scene,i,pred['bbox'].tolist(),pred['keypoints'][:,2].mean(),pred['keypoints'][[5,8,23,25]].tolist(),flush=True)
        drawn=frame.copy()
        for i,(x,y,score) in enumerate(pred['keypoints']):
            cv2.circle(drawn,(int(x),int(y)),3,(0,0,255),-1)
            cv2.putText(drawn,str(i),(int(x),int(y)),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1)
        cv2.imwrite(str(root/scene/f'stability-{device}.jpg'),drawn)
