import os
import cv2
import sys
import time
import data

from rknnlite.api import RKNNLite
import numpy as np

class RKNNYOLOv8InferenceRunner:

    OBJ_THRESH = 0.25
    NMS_THRESH = 0.45

    IMG_SIZE = (640, 640)

    LEFT_BORDER = 72
    BOTTOM_BORDER = 57
    X_LENGTH = 376
    Y_LENGTH = 372

    CLASSES =  data.CLASSES
    ready = False
    rknn = None
    print_detections = False  # 控制是否打印检测框信息

    def __init__(self, model_path):
        self.rknn = RKNNLite(verbose=False)
        ret = self.rknn.load_rknn(model_path)
        if ret != 0:
            print('Load RKNN model failed')
            sys.exit(ret)

        ret = self.rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
        if ret != 0:
            print('Init runtime failed')
            sys.exit(ret)
        self.ready = True

    def filter_boxes(self, boxes, box_confidences, box_class_probs):
        """Filter boxes with object threshold."""
        
        box_confidences = box_confidences.reshape(-1)

        class_max_score = np.max(box_class_probs, axis=-1)
        classes = np.argmax(box_class_probs, axis=-1)

        _class_pos = np.where(class_max_score* box_confidences >= self.OBJ_THRESH)
        scores = (class_max_score* box_confidences)[_class_pos]

        boxes = boxes[_class_pos]
        classes = classes[_class_pos]

        return boxes, classes, scores

    def nms_boxes(self, boxes, scores):
        x = boxes[:, 0]
        y = boxes[:, 1]
        w = boxes[:, 2] - boxes[:, 0]
        h = boxes[:, 3] - boxes[:, 1]

        areas = w * h
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x[i], x[order[1:]])
            yy1 = np.maximum(y[i], y[order[1:]])
            xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
            yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])

            w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
            h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
            inter = w1 * h1

            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(ovr <= self.NMS_THRESH)[0]
            order = order[inds + 1]
        keep = np.array(keep)
        return keep

    def dfl(self, position):
        n, c, h, w = position.shape
        p_num = 4
        mc = c // p_num
        
        y = position.reshape(n, p_num, mc, h, w)
        
        y_exp = np.exp(y - np.max(y, axis=2, keepdims=True))
        y_softmax = y_exp / np.sum(y_exp, axis=2, keepdims=True)
        
        acc_matrix = np.arange(mc, dtype=np.float32).reshape(1, 1, mc, 1, 1)
        y = np.sum(y_softmax * acc_matrix, axis=2)
        
        return y

    def box_process(self, position):
        grid_h, grid_w = position.shape[2:4]
        col, row = np.meshgrid(np.arange(0, grid_w), np.arange(0, grid_h))
        col = col.reshape(1, 1, grid_h, grid_w)
        row = row.reshape(1, 1, grid_h, grid_w)
        grid = np.concatenate((col, row), axis=1)
        stride = np.array([self.IMG_SIZE[1]//grid_h, self.IMG_SIZE[0]//grid_w]).reshape(1,2,1,1)

        position = self.dfl(position)
        box_xy  = grid +0.5 -position[:,0:2,:,:]
        box_xy2 = grid +0.5 +position[:,2:4,:,:]
        xyxy = np.concatenate((box_xy*stride, box_xy2*stride), axis=1)

        return xyxy

    def post_process(self, input_data):
        boxes, scores, classes_conf = [], [], []
        defualt_branch=3
        pair_per_branch = len(input_data)//defualt_branch
        for i in range(defualt_branch):
            boxes.append(self.box_process(input_data[pair_per_branch*i]))
            classes_conf.append(input_data[pair_per_branch*i+1])
            scores.append(np.ones_like(input_data[pair_per_branch*i+1][:,:1,:,:], dtype=np.float32))

        def sp_flatten(_in):
            ch = _in.shape[1]
            _in = _in.transpose(0,2,3,1)
            return _in.reshape(-1, ch)

        boxes = [sp_flatten(_v) for _v in boxes]
        classes_conf = [sp_flatten(_v) for _v in classes_conf]
        scores = [sp_flatten(_v) for _v in scores]

        boxes = np.concatenate(boxes)
        classes_conf = np.concatenate(classes_conf)
        scores = np.concatenate(scores)

        boxes, classes, scores = self.filter_boxes(boxes, scores, classes_conf)

        # nms
        nboxes, nclasses, nscores = [], [], []
        for c in set(classes):
            inds = np.where(classes == c)
            b = boxes[inds]
            c = classes[inds]
            s = scores[inds]
            keep = self.nms_boxes(b, s)

            if len(keep) != 0:
                nboxes.append(b[keep])
                nclasses.append(c[keep])
                nscores.append(s[keep])

        if not nclasses and not nscores:
            return None, None, None

        boxes = np.concatenate(nboxes)
        classes = np.concatenate(nclasses)
        scores = np.concatenate(nscores)

        return boxes, classes, scores

    
    def process_frame(self, frame):
        """处理单个帧并进行目标检测（直接使用 resize 后的帧）"""
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        input_data = img.astype(np.uint8)
        input_data = np.expand_dims(input_data, axis=0)
        outputs = self.rknn.inference(inputs=[input_data])
        boxes, classes, scores = self.post_process(outputs)
        
        return boxes, classes, scores
    
    def draw(self, image, boxes, scores, classes):
        for box, score, cl in zip(boxes, scores, classes):
            if(self.CLASSES[cl] != 'None'):
                top, left, right, bottom = [int(_b) for _b in box]
                if self.print_detections:
                    print("%s @ (%d %d %d %d) %.3f" % (self.CLASSES[cl], top, left, right, bottom, score))
                cv2.rectangle(image, (top, left), (right, bottom), (255, 0, 0), 2)
                cv2.putText(image, '{0} {1:.2f}'.format(self.CLASSES[cl], score),
                            (top, left - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    def run_camera(self, cap, grab_times, drop_frames=True):
        """运行摄像头实时检测
        
        Args:
            cap: cv2.VideoCapture对象
            drop_frames: 是否丢弃旧帧，默认为True，连续识别验证时可设为False
        """
        # cv2.namedWindow("YOLOv8 Real-time Detection", cv2.WINDOW_NORMAL)
        # cv2.resizeWindow("YOLOv8 Real-time Detection", 800, 600)
        if drop_frames:
            for _ in range(grab_times):  # 丢弃几帧旧的
                cap.grab()
        ret, frame = cap.read()
        frame = frame[int(self.BOTTOM_BORDER) : int(self.BOTTOM_BORDER + self.Y_LENGTH), int(self.LEFT_BORDER) : int(self.LEFT_BORDER + self.X_LENGTH)]                   #TODO: matrix
        frame = cv2.resize(frame,self.IMG_SIZE)
        boxes, classes, scores = self.process_frame(frame)
        if self.print_detections and (boxes is not None):
            for box, score, cl in zip(boxes, scores, classes):
                if(self.CLASSES[cl] != 'None'):
                    top, left, right, bottom = [int(_b) for _b in box]
                    print("%s @ (%d %d %d %d) %.3f" % (self.CLASSES[cl], top, left, right, bottom, score))
    
        # if boxes is not None:
        #     self.draw(frame, boxes, scores, classes)
        # cv2.imshow("YOLOv8 Real-time Detection", frame)
        # cv2.waitKey(1)
    
        return boxes, classes, scores