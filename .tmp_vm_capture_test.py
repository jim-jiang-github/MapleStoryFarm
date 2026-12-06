import ctypes
from pathlib import Path

ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
import cv2
import numpy as np
import win32gui
import win32ui
import mss

out = Path('.tmp_vm_capture')
out.mkdir(exist_ok=True)

def find_vm():
    hits = []
    def cb(h,_):
        t = win32gui.GetWindowText(h)
        if t and 'Virtual Machine Connection' in t and win32gui.IsWindowVisible(h):
            hits.append(h)
    win32gui.EnumWindows(cb, None)
    return hits[0] if hits else None

hwnd = find_vm()
print('hwnd', hwnd)
print('window', win32gui.GetWindowRect(hwnd))
print('client', win32gui.GetClientRect(hwnd), win32gui.ClientToScreen(hwnd,(0,0)))
print('foreground', win32gui.GetForegroundWindow())
l,t,r,b = win32gui.GetWindowRect(hwnd)
w,h = r-l,b-t
dc = win32gui.GetWindowDC(hwnd)
mdc = win32ui.CreateDCFromHandle(dc)
bmp = win32ui.CreateBitmap()
bmp.CreateCompatibleBitmap(mdc,w,h)
mdc = mdc.CreateCompatibleDC()
mdc.SelectObject(bmp)
ok = ctypes.windll.user32.PrintWindow(int(hwnd), int(mdc.GetSafeHdc()), 2)
data = bmp.GetBitmapBits(True)
img = np.frombuffer(data,np.uint8).reshape(h,w,4)[:,:,:3].copy()
cv2.imwrite(str(out/'printwindow.png'), img)
print('print ok', ok, 'img', img.shape, 'min/max', img.min(), img.max())
mdc.DeleteDC()
win32gui.DeleteObject(bmp.GetHandle())
win32gui.ReleaseDC(hwnd, dc)

cx,cy = win32gui.ClientToScreen(hwnd,(0,0))
with mss.mss() as sct:
    raw = sct.grab({'left':cx,'top':cy,'width':1366,'height':768})
    arr = np.asarray(raw)[:,:,:3].copy()
cv2.imwrite(str(out/'screen_client_1366x768.png'), arr)
print('screen client crop saved', arr.shape)
raw2 = sct.grab({'left':l,'top':t,'width':w,'height':h})
arr2 = np.asarray(raw2)[:,:,:3].copy()
cv2.imwrite(str(out/'screen_window.png'), arr2)
print('screen window saved', arr2.shape)
