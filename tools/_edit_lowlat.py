import io

P = r"webui/capture/screen.py"
s = io.open(P, encoding="utf-8").read()

old = chr(10).join([
    '        if self.prefer == "window":',
    '            try:',
    '                ghwnd = window.find_game_window()',
    '                if not ghwnd:',
    '                    raise RuntimeError("未找到游戏窗口")',
    '                frame = grab_window(ghwnd)',
    '                if int(frame[::8, ::8].max()) < 8:',
    '                    raise RuntimeError("游戏窗口画面全黑")',
    '                self.win_error = ""',
    '                return frame, "window"',
    '            except Exception as e:  # noqa: BLE001',
    '                self.win_error = f"{type(e).__name__}: {e}"',
    '                self.error = f"抓屏失败｜窗口：{self.win_error}"',
    '                time.sleep(0.2)',
    '                return None',
])

new = chr(10).join([
    '        if self.prefer == "window":',
    '            ghwnd = window.find_game_window()',
    '            if not ghwnd:',
    '                self.error = "未找到游戏窗口"',
    '                time.sleep(0.2)',
    '                return None',
    '            # 低延迟优先：直接抓窗口客户区所在的屏幕位置（桌面合成器即时输出）。',
    '            # BitBlt 窗口 DC 对 DirectX 游戏要经 GDI 重定向，滞后 1~2 个合成周期。',
    '            region = window.game_client_region(ghwnd)',
    '            if region:',
    '                try:',
    '                    raw = sct.grab(region)',
    '                    frame = np.asarray(raw)[:, :, :3].copy()',
    '                    w, h = native_client_size(ghwnd)',
    '                    if frame.shape[1] != w or frame.shape[0] != h:',
    '                        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)',
    '                    if int(frame[::8, ::8].max()) >= 8:',
    '                        self.win_error = ""',
    '                        return frame, "window"',
    '                except Exception as e:  # noqa: BLE001',
    '                    self.win_error = f"屏幕：{type(e).__name__}: {e}"',
    '            # 兜底：窗口被完全遮挡/最小化时屏幕上没有它的内容，退回读窗口 DC。',
    '            try:',
    '                frame = grab_window(ghwnd)',
    '                if int(frame[::8, ::8].max()) < 8:',
    '                    raise RuntimeError("游戏窗口画面全黑")',
    '                self.win_error = ""',
    '                return frame, "window"',
    '            except Exception as e:  # noqa: BLE001',
    '                self.win_error = (self.win_error + "｜" if self.win_error else "") + f"窗口：{type(e).__name__}: {e}"',
    '                self.error = f"抓屏失败｜{self.win_error}"',
    '                time.sleep(0.2)',
    '                return None',
])

assert old in s, "window branch not found"
s = s.replace(old, new, 1)
io.open(P, "w", encoding="utf-8", newline="").write(s)
print("ok")
