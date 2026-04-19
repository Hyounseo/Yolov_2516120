
import cv2
import numpy as np

# ================== EDIT THESE ==================
NAME_TEXT = "Hyounseo"
ID_TEXT = "2516120"
# =================================================

MODEL_PATH = "yolov7.onnx"
CONF_THRES = 0.25
NMS_THRES = 0.45
INPUT_SIZE = 640

CLASSES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
    "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
    "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange",
    "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed",
    "dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave",
    "oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
]

def letterbox(img, new_shape=640):
    h, w = img.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    nh, nw = int(h * scale), int(w * scale)
    img_resized = cv2.resize(img, (nw, nh))
    top = (new_shape - nh) // 2
    bottom = new_shape - nh - top
    left = (new_shape - nw) // 2
    right = new_shape - nw - left
    img_padded = cv2.copyMakeBorder(
        img_resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114,114,114)
    )
    return img_padded, scale, left, top

def nms(boxes, scores, iou_thres):
    idxs = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRES, iou_thres)
    return idxs

net = cv2.dnn.readNet(MODEL_PATH)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img, scale, pad_x, pad_y = letterbox(frame, INPUT_SIZE)

    blob = cv2.dnn.blobFromImage(
        img, 1/255.0, (INPUT_SIZE, INPUT_SIZE),
        swapRB=True, crop=False
    )
    net.setInput(blob)
    outputs = net.forward()[0]

    boxes, scores, class_ids = [], [], []

    for det in outputs:
        conf = det[4]
        if conf < CONF_THRES:
            continue

        class_score = det[5:]
        class_id = np.argmax(class_score)
        score = class_score[class_id] * conf

        if score > CONF_THRES:
            cx, cy, w, h = det[0:4]
            x = int((cx - w/2 - pad_x) / scale)
            y = int((cy - h/2 - pad_y) / scale)
            w = int(w / scale)
            h = int(h / scale)

            boxes.append([x, y, w, h])
            scores.append(float(score))
            class_ids.append(class_id)

    idxs = nms(boxes, scores, NMS_THRES)

    if len(idxs) > 0:
        for i in idxs.flatten():
            x, y, w, h = boxes[i]
            label = f"{CLASSES[class_ids[i]]} {scores[i]:.2f}"
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(
                frame, label, (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2
            )

    text = f"{NAME_TEXT} {ID_TEXT}"
    cv2.putText(
        frame, text, (20, frame.shape[0]-20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2
    )

    cv2.imshow("YOLOv7 Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
