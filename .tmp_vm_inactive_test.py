import ctypes
from pathlib import Path
ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
import cv2
import numpy as np
import win32gui
import mss

out=Path('.tmp_vm_capture')
out.mkdir(exist_ok=True)
def find(title):
    hits=[]
    def cb(h,_):
        t=win32gui.GetWindowText(h)
        if t and title in t and win32gui.IsWindowVisible(h):
            hits.append(h)
    win32gui.EnumWindows(cb,None)
    return hits[0] if hits else None

vm=find('Virtual Machine Connection')
explorer=find('MapleStoryFarm')
print('before fg',win32gui.GetForegroundWindow(),'vm',vm,'explorer',explorer)
ctypes.windll.user32.SetForegroundWindow(int(explorer))
import time; time.sleep(0.3)
print('after fg',win32gui.GetForegroundWindow())
cx,cy=win32gui.ClientToScreen(vm,(0,0))
with mss.mss() as sct:
    raw=sct.grab({'left':cx+1,'top':cy+52,'width':1366,'height':768})
    img=np.asarray(raw)[:,:,:3].copy()
cv2.imwrite(str(out/'inactive_screen_1366x768.png'),img)
print('img',img.shape,'minmax',img.min(),img.max())
