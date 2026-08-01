import cv2
import flask
import numpy as np

print('cv2', cv2.__version__)
print('cv2.face', hasattr(cv2, 'face'))
if hasattr(cv2, 'face'):
    print('LBPH', hasattr(cv2.face, 'LBPHFaceRecognizer_create'))
print('flask', flask.__version__)
print('numpy', np.__version__)
