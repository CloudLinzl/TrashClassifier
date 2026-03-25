import numpy as np
import cv2
import yolov8_realtime
import data
import uart
import time
import display
import threading
import queue

class Detecter():
    def __init__(self, model, camera_id, port, baud):
        self.runner = yolov8_realtime.RKNNYOLOv8InferenceRunner(model)
        # 初始化摄像头
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            print(f"摄像头 {camera_id} 无法打开，尝试其他摄像头...")
            for i in range(1, 4):
                self.cap = cv2.VideoCapture(i)
                if self.cap.isOpened():
                    print(f"使用摄像头 {i}")
                    break
            if not self.cap.isOpened():
                raise RuntimeError("无法打开任何摄像头")
        # 优化摄像头缓冲（部分设备支持），尽量读取最新帧
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        self.com = uart.COM(port, baud)

        self.dic = {'q': 0, 'y': 0, 'k': 0, 'c': 0}
        self.dic_round = {'q': 0, 'y': 0, 'k':0, 'c': 0}
        self.round_ok = True
        self.CLASSES = data.CLASSES
        self.dic_CN = {'q': "其他垃圾", 'y': '有害垃圾', 'k': '可回收垃圾', 'c': '厨余垃圾'}
        self.count = 0
        self.round = 0
        self.debug = True  # 控制是否打印稳定性提示
        self.empty_count = 0
        self.last_ok_time = 0.0
        self.post_ok_quick_end_s = 0.3
        self.empty_threshold_default = 2

        # Tkinter窗口和线程安全机制
        self.win = display.FullscreenWindow()
        self.tk_lock = threading.Lock()
        self.detection_queue = queue.Queue(maxsize=5)
        self.running = True
        
        # 启动检测线程
        self.detect_thread = threading.Thread(target=self._detect_loop, daemon=True)
        self.detect_thread.start()
        
        # 抓取偏移相关参数（像素单位，可根据实际标定调整）
        self.gripper_outer_radius_px = 120
        self.safety_margin_px = 15
        self.offset_gain = 1.3
        # 运行时黑名单（从 data.BLACK_LIST 初始化为 set）
        self.black_list = set(data.BLACK_LIST)
        self.black_list_to_append = set(data.BLACK_LIST_TO_APPEND)

        # 显示调度：单线程串行处理显示事件，避免多线程并发覆盖
        self.display_events = queue.Queue(maxsize=100)
        self.display_scheduler_thread = threading.Thread(target=self._display_scheduler_loop, daemon=True)
        self.display_scheduler_thread.start()

    def _compute_offset_pick(self, target_bbox, neighbor_bbox):
        cx_t = (target_bbox[0] + target_bbox[2]) / 2.0
        cy_t = (target_bbox[1] + target_bbox[3]) / 2.0
        cx_n = (neighbor_bbox[0] + neighbor_bbox[2]) / 2.0
        cy_n = (neighbor_bbox[1] + neighbor_bbox[3]) / 2.0

        w_t = abs(target_bbox[2] - target_bbox[0])
        h_t = abs(target_bbox[3] - target_bbox[1])
        w_n = abs(neighbor_bbox[2] - neighbor_bbox[0])
        h_n = abs(neighbor_bbox[3] - neighbor_bbox[1])

        r_t = 0.5 * min(w_t, h_t)
        r_n = 0.5 * min(w_n, h_n)

        dx = cx_t - cx_n
        dy = cy_t - cy_n
        d = np.hypot(dx, dy)

        if d == 0:
            unit_x, unit_y = 1.0, 0.0
        else:
            unit_x = dx / d
            unit_y = dy / d

        delta_raw = max(0.0, self.gripper_outer_radius_px + r_n + self.safety_margin_px - d)
        delta_max = max(0.0, r_t - self.safety_margin_px)
        delta = min(self.offset_gain * delta_raw, delta_max)

        pick_x = cx_t + delta * unit_x
        pick_y = cy_t + delta * unit_y

        return pick_x, pick_y, delta

    def _compute_offset_pick_multi(self, target_bbox, neighbor_bboxes):
        cx_t = (target_bbox[0] + target_bbox[2]) / 2.0
        cy_t = (target_bbox[1] + target_bbox[3]) / 2.0

        w_t = abs(target_bbox[2] - target_bbox[0])
        h_t = abs(target_bbox[3] - target_bbox[1])
        r_t = 0.5 * min(w_t, h_t)

        delta_max = max(0.0, r_t - self.safety_margin_px)
        if delta_max <= 0 or not neighbor_bboxes:
            return cx_t, cy_t

        vx, vy = 0.0, 0.0
        nearest = None
        nearest_d = None
        nearest_bbox = None
        for nb in neighbor_bboxes:
            cx_n = (nb[0] + nb[2]) / 2.0
            cy_n = (nb[1] + nb[3]) / 2.0
            w_n = abs(nb[2] - nb[0])
            h_n = abs(nb[3] - nb[1])
            r_n = 0.5 * min(w_n, h_n)
            dx = cx_t - cx_n
            dy = cy_t - cy_n
            d = np.hypot(dx, dy)
            if nearest_d is None or d < nearest_d:
                nearest_d = d
                nearest = (dx, dy)
                nearest_bbox = nb
            if d == 0:
                ux, uy = 1.0, 0.0
            else:
                ux, uy = dx / d, dy / d
            delta_need = max(0.0, self.gripper_outer_radius_px + r_n + self.safety_margin_px - d)
            vx += delta_need * ux
            vy += delta_need * uy

        norm_v = np.hypot(vx, vy)
        if norm_v < 1e-6:
            # 邻居方向抵消，退化为最近邻单邻居策略
            if nearest is None:
                return cx_t, cy_t
            dx, dy = nearest
            d = np.hypot(dx, dy)
            if d == 0:
                ux, uy = 1.0, 0.0
            else:
                ux, uy = dx / d, dy / d
            # 利用单邻居偏移公式，但限制最大偏移
            pick_x, pick_y, delta = self._compute_offset_pick(target_bbox, nearest_bbox)
            delta = min(delta, delta_max)
            pick_x = cx_t + delta * ux
            pick_y = cy_t + delta * uy
            return pick_x, pick_y

        ux, uy = vx / norm_v, vy / norm_v
        delta = min(self.offset_gain * norm_v, delta_max)
        pick_x = cx_t + delta * ux
        pick_y = cy_t + delta * uy
        return pick_x, pick_y

    def _select_target_and_neighbors(self, boxes, classes):
        # 应用黑名单过滤（动态 + 静态），并排除 'None'
        valid_indices = [
            i for i, cl in enumerate(classes)
            if self.CLASSES[cl] != 'None' and self.CLASSES[cl] not in self.black_list
        ]
        if not valid_indices:
            return None, None, []

        sizes = [int((boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1])) for i in valid_indices]
        max_idx_in_valid = int(np.argmax(sizes))
        target_i = valid_indices[max_idx_in_valid]
        target_bbox = boxes[target_i]
        classid = self.CLASSES[classes[target_i]]

        cx_t = (target_bbox[0] + target_bbox[2]) / 2.0
        cy_t = (target_bbox[1] + target_bbox[3]) / 2.0
        neighbor_bboxes = []
        for i in valid_indices:
            if i == target_i:
                continue
            neighbor_bboxes.append(boxes[i])
        return classid, target_bbox, neighbor_bboxes

    # 显示事件调度
    def _enqueue_display(self, text, duration, state, priority):
        """入队显示事件，由调度线程串行处理。"""
        evt = {
            'type': 'show',
            'text': text,
            'duration': float(duration),
            'state': state,
            'priority': int(priority)
        }
        try:
            self.display_events.put_nowait(evt)
        except queue.Full:
            # 队列满时丢弃最低优先级事件（此处简单忽略）
            pass

    def _enqueue_clear(self, state=None, priority=2):
        """请求清除当前显示（可指定只清某状态）。"""
        evt = {
            'type': 'clear_request',
            'state': state,
            'priority': int(priority)
        }
        try:
            self.display_events.put_nowait(evt)
        except queue.Full:
            pass

    def _display_scheduler_loop(self):
        """单一显示调度线程：按优先级串行显示，并支持高优先级中断。"""
        current = None  # {'text','end','state','priority'}
        pending_low = None  # 仅保留一个待显示的低优先级事件
        while self.running:
            now = time.perf_counter()
            # 到时清除
            if current and now >= current['end']:
                try:
                    self.detection_queue.put_nowait(('clear', None))
                except queue.Full:
                    pass
                current = None
                # 立刻显示一个待处理的低优先级事件
                if pending_low:
                    evt = pending_low
                    pending_low = None
                    try:
                        self.detection_queue.put_nowait(('show', evt['text']))
                    except queue.Full:
                        pass
                    current = {
                        'text': evt['text'],
                        'end': time.perf_counter() + evt['duration'],
                        'state': evt.get('state'),
                        'priority': evt.get('priority', 1)
                    }
                    continue

            # 取事件
            try:
                evt = self.display_events.get(timeout=0.05)
            except queue.Empty:
                evt = None

            if not evt:
                continue

            if evt['type'] == 'show':
                # 如果当前为空，直接显示
                if not current:
                    try:
                        self.detection_queue.put_nowait(('show', evt['text']))
                    except queue.Full:
                        pass
                    current = {
                        'text': evt['text'],
                        'end': time.perf_counter() + evt['duration'],
                        'state': evt.get('state'),
                        'priority': evt.get('priority', 1)
                    }
                else:
                    # 高优先级中断显示；否则暂存为等待显示
                    if int(evt.get('priority', 1)) > int(current.get('priority', 1)):
                        try:
                            self.detection_queue.put_nowait(('show', evt['text']))
                        except queue.Full:
                            pass
                        current = {
                            'text': evt['text'],
                            'end': time.perf_counter() + evt['duration'],
                            'state': evt.get('state'),
                            'priority': evt.get('priority', 1)
                        }
                    else:
                        pending_low = evt
            elif evt['type'] == 'clear_request':
                # 请求清除：若状态匹配或未指定状态，且优先级不低于当前，则清除
                if current and (evt.get('state') in (None, current.get('state'))):
                    if int(evt.get('priority', 2)) >= int(current.get('priority', 1)):
                        try:
                            self.detection_queue.put_nowait(('clear', None))
                        except queue.Full:
                            pass
                        current = None
                        # 有待显示的事件则立刻显示
                        if pending_low:
                            e2 = pending_low
                            pending_low = None
                            try:
                                self.detection_queue.put_nowait(('show', e2['text']))
                            except queue.Full:
                                pass
                            current = {
                                'text': e2['text'],
                                'end': time.perf_counter() + e2['duration'],
                                'state': e2.get('state'),
                                'priority': e2.get('priority', 1)
                            }

    def _detect_loop(self):
        """后台检测线程"""
        while self.running:
            try:
                boxes1, classes1, scores1 = self.runner.run_camera(self.cap, 10)
                time.sleep(0.05)
                boxes2, classes2, scores2 = self.runner.run_camera(self.cap, 2)
                if boxes2 is None and boxes1 is None:
                    self.empty_count += 1
                    th = 1 if (time.perf_counter() - self.last_ok_time) < self.post_ok_quick_end_s else self.empty_threshold_default
                    if self.empty_count >= th and self.round_ok == False:
                        self.round_ok = True
                        for j, i in enumerate(self.dic_round): self.dic_round[i] = 0
                        print('本轮分类结束！')
                    time.sleep(0.05)
                    continue
                if not self.is_stable(boxes1, boxes2, classes1, classes2):
                    continue

                if boxes2 is not None:
                    classid, target_bbox, neighbor_bboxes = self._select_target_and_neighbors(boxes2, classes2)
                    if classid is None:
                        self.empty_count += 1
                        th = 1 if (time.perf_counter() - self.last_ok_time) < self.post_ok_quick_end_s else self.empty_threshold_default
                        if self.empty_count >= th and self.round_ok == False:
                            self.round_ok = True
                            for j, i in enumerate(self.dic_round): self.dic_round[i] = 0
                            print('本轮分类结束！')
                        time.sleep(0.1)
                        continue
                    self.empty_count = 0
                    if self.round_ok:
                        for k in self.dic_round:
                            self.dic_round[k] = 0
                        self.round += 1
                        text_counting = f'第{self.round}轮分类：'
                        for cl in classes2:
                            name = self.CLASSES[cl]
                            if name != 'None' and name not in self.black_list:
                                self.dic_round[name[0]] += 1
                        for j,i in enumerate(self.dic):
                            text_counting += f'\n{self.dic_CN[i]}: {self.dic_round[i]}' if self.dic_round[i] > 0 else ''
                        # self._enqueue_display(text_counting, 5, 'without_ok', priority=2)
                    left, top, right, bottom = [int(_b) for _b in target_bbox]
                    cx = (left + right) / 2.0
                    cy = (top + bottom) / 2.0
                    if neighbor_bboxes:
                        pick_x, pick_y = self._compute_offset_pick_multi(target_bbox, neighbor_bboxes)
                    else:
                        pick_x, pick_y = cx, cy
                    # 边界保护
                    pick_x = max(0, min(640, pick_x))
                    pick_y = max(0, min(640, pick_y))
                    xc = int(round(pick_x))
                    yc = int(round(640 - pick_y))
                    xl = abs(int(right - left))
                    yl = abs(int(bottom - top))
                    max_len = xl if xl > yl else yl
                        
                    self.count += 1
                    self.dic[classid[0]] += 1

                    
                    print("开始发送")
                    data = f"{classid[0]}{xc} {yc} {max_len}"
                    print(f"发送数据: {data}")
                    self.com.send(data)

                    if self.round_ok:
                        self.round_ok = False

                    # 先显示不带OK的文本（入队调度，低优先级）
                    text_without_ok = f'{self.count}. {self.dic_CN[classid[0]]} 1'
                    self._enqueue_display(text_without_ok, 7, 'without_ok', priority=1)
                    
                    # 等待串口响应
                    response = self.com.get_data(100)
                    if response != 'f':
                        print(f"收到电控信号: {response}")
                        # 如果在追加黑名单列表中，加入黑名单，后续忽略
                        if classid in self.black_list_to_append:
                            self.black_list.add(classid)
                        # 显示带OK文本（最高优先级，可中断当前显示）
                        text_with_ok = f'{self.count}. {self.dic_CN[classid[0]]} 1 OK!'
                        self._enqueue_display(text_with_ok, 3, 'with_ok', priority=3)
                        self.last_ok_time = time.perf_counter()
                    else:
                        print("未收到电控信号，清除显示")
                        # 通过调度线程请求清除当前无OK显示
                        self._enqueue_clear(state='without_ok', priority=2)
                    time.sleep(0.05)
                    
                    # 已移除性能计时打印
                                     
                
                        
            except Exception as e:
                print(f"检测过程中出错: {e}")
                time.sleep(0.1)

    def process_detection_results(self):
        """在主线程中处理检测结果的显示"""
        try:
            while not self.detection_queue.empty():
                action, data = self.detection_queue.get_nowait()
                with self.tk_lock:  # 确保Tkinter操作线程安全
                    if action == 'show' and data:
                        self.win.clear_text()
                        self.win.show_text(data, 0.5, 0.5)
                        self.win.show()
                    elif action == 'clear':
                        self.win.clear_text()
                        self.win.hide()
        except queue.Empty:
            pass

    def detect(self):
        """主线程调用，处理检测结果的显示"""
        self.process_detection_results()

    # 已移除 find_max（未使用）
    
    def is_stable(self, boxes1, boxes2, classes1, classes2):
        cx1, cx2, cy1, cy2 = 0, 0, 0, 0
        dic = {'q': 0, 'y': 0, 'k': 0, 'c': 0}
        if boxes1 is not None:
            for _box, _class in zip(boxes1, classes1):
                cx1 += (_box[0] + _box[2]) // 2
                cy1 += (_box[1] + _box[3]) // 2
                dic[self.CLASSES[_class][0]] += 1
        if boxes2 is not None:
            for _box, _class in zip(boxes2, classes2):
                cx2 += (_box[0] + _box[2]) // 2
                cy2 += (_box[1] + _box[3]) // 2
                dic[self.CLASSES[_class][0]] -= 1
        if abs(cx1 - cx2) > 4 or abs(cy1 - cy2) > 4:
            if self.debug:
                print('他不一样')
            return False
        for i in dic:
            if dic[i] != 0:
                if self.debug:
                    print('他不一样')
                return False
        return True
    
    def release(self):
        """释放资源"""
        self.running = False
        if self.detect_thread.is_alive():
            self.detect_thread.join(timeout=2.0)
        if hasattr(self, 'display_scheduler_thread') and self.display_scheduler_thread.is_alive():
            self.display_scheduler_thread.join(timeout=1.0)
        if hasattr(self, 'cap') and self.cap is not None:
            self.cap.release()
        if hasattr(self, 'com') and self.com is not None:
            self.com.close()
