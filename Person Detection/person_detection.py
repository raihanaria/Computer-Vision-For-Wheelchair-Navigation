import cv2
import time
import pycuda.driver as cuda
import pycuda.autoinit
from yoloDetPaving import YoloTRT

categories_person = ["person"]

def main():
    cuda.init()
    device = cuda.Device(0)
    context = device.make_context()

    model_person = YoloTRT(
        library="yolov5/build/libmyplugins.so",
        engine="yolov5/build/yolov5s.engine",
        conf=0.5,
        iou=0.5,
        yolo_ver="v5",
        model_type="pretrained"
    )

    cap1 = cv2.VideoCapture(2)
    prev_time = time.time()

    while True:
        ret, frame = cap1.read()
        if not ret:
            break

        frame_resized = cv2.resize(frame, (640, 480))
        detections, inf_time = model_person.Inference(frame_resized)

        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time)
        prev_time = curr_time

        for obj in detections:
            class_id = int(obj['class'])
            if class_id != 0:
                continue

            x1, y1, x2, y2 = map(int, obj['box'])
            conf = obj['conf']
            name = categories_person[0]
            cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame_resized, f"{name}: {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.putText(frame_resized, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Deteksi Orang", frame_resized)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap1.release()
    context.pop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
