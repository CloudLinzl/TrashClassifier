import threading
import cv2
import os
import numpy as np
import time

class VideoPlayer:
    def __init__(self, video_path, display_size=(1280, 720)):
        self.video_path = video_path
        self.display_size = display_size
        self._cap_video = None
        self._frame = None
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._frame_available = False  # 添加帧可用标志

        if os.path.exists(self.video_path):
            self._cap_video = cv2.VideoCapture(self.video_path)
            if not self._cap_video.isOpened():
                raise RuntimeError(f"无法打开视频文件：{self.video_path}")
            self._start_thread()
        else:
            raise FileNotFoundError(f"视频文件未找到：{self.video_path}")

    def _start_thread(self):
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self):
        while self._running:
            if not self._cap_video.isOpened():
                self._cap_video = cv2.VideoCapture(self.video_path)
                if not self._cap_video.isOpened():
                    print(f"错误：无法重新打开视频文件 {self.video_path}")
                    time.sleep(1)  # 避免频繁重试
                    continue

            ret, frame = self._cap_video.read()
            if ret:
                resized_frame = cv2.resize(frame, self.display_size)
                with self._lock:
                    self._frame = resized_frame
                    self._frame_available = True
            else:
                # 视频结束，重新开始
                self._cap_video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                # print("视频播放结束，重新开始...")
            
            time.sleep(0.03)  # 控制帧率，约30fps

    def get_frame(self):
        with self._lock:
            if self._frame_available and self._frame is not None:
                return self._frame.copy()  # 返回副本避免线程冲突
            else:
                return None

    def is_frame_available(self):
        """检查是否有可用的帧"""
        with self._lock:
            return self._frame_available and self._frame is not None

    def release(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap_video is not None and self._cap_video.isOpened():
            self._cap_video.release()
        print("视频播放器已释放")