import ctypes
from pathlib import Path
ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
import cv2
import numpy as np
import win32gui
import mss

out = Path('.tmp_vm_capture')
out.mkdir(exist_ok=True)
def find_vm():
    hits=[]
    def cb(h,_):
        t=win32gui.GetWindowText(h)
        if t and 'Virtual Machine Connection' in t and win32gui.IsWindowVisible(h):
            hits.append(h)
    win32gui.EnumWindows(cb,None)
    return hits[0]
hwnd=find_vm()
cx,cy=win32gui.ClientToScreen(hwnd,(0,0))
with mss.mss() as sct:
    raw=sct.grab({'left':cx+1,'top':cy+52,'width':1366,'height':768})
    img=np.asarray(raw)[:,:,:3].copy()
cv2.imwrite(str(out/'screen_vm_offset_1366x768.png'),img)
print(img.shape, img[:5,:5], img[-5:,:5])
