import tkinter as tk
import threading

class FullscreenWindow:
    def __init__(self):
        self.root = tk.Tk()
        self.root.attributes('-fullscreen', True)
        self.root.configure(background='black')
        self.labels = []
        self._lock = threading.Lock()  # 添加线程锁
        self.message_label = None  # 复用的单个动态文本控件

        # 切换永久显示某段文本
        if True:
            self.title_label = tk.Label(self.root, text='trash sorting', font=('Noto Sans', 54), fg='white', bg='black')
            self.title_label.pack()
            self.title_label.place(relx=0.5, rely=0.05, anchor='center')
        
        # 初始隐藏窗口
        self.root.withdraw()

    def show(self):
        """显示窗口（线程安全）"""
        with self._lock:
            self.root.deiconify()
            self.root.update()

    def hide(self):
        """隐藏窗口（线程安全）"""
        with self._lock:
            self.root.withdraw()
            self.root.update()

    def show_text(self, text, x, y):
        """在窗口 (x, y) 处显示文本（线程安全）"""
        with self._lock:
            if self.message_label is None:
                self.message_label = tk.Label(self.root, text=text, font=("terminal", 50), fg='white', bg='black')
                self.message_label.pack()
            else:
                self.message_label.configure(text=text)
            self.message_label.place(relx=x, rely=y, anchor='center')
            self.root.update()

    def clear_text(self):
        """清空文本（线程安全）"""
        with self._lock:
            if self.message_label is not None:
                self.message_label.configure(text="")
                self.message_label.place_forget()
            self.root.update()