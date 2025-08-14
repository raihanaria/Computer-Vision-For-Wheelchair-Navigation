import cv2
import time
import serial
import pycuda.driver as cuda
import pycuda.autoinit
from yoloDetPaving import YoloTRT

categories_person = ["person"]

def main():
    # Init CUDA
    cuda.init()
    device = cuda.Device(0)
    context = device.make_context()

    # Init model YOLO
    model_person = YoloTRT(
        library="yolov5/build/libmyplugins.so",
        engine="yolov5/build/yolov5s.engine",
        conf=0.5,
        iou=0.5,
        yolo_ver="v5",
        model_type="pretrained"
    )

    # Init kamera
    cap1 = cv2.VideoCapture(0)
    prev_time = time.time()

    # Init Serial
    try:
        ser = serial.Serial('/dev/ttyACM0', 9600, timeout=1)
        print("Serial connected to Arduino.")
    except serial.SerialException:
        print("Failed to connect to Arduino.")
        ser = None

    person_detected_prev = False

    while True:
        ret, frame = cap1.read()
        if not ret:
            break

        frame_resized = cv2.resize(frame, (640, 480))
        detections, inf_time = model_person.Inference(frame_resized)

        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time)
        prev_time = curr_time

        person_detected = False

        for obj in detections:
            class_id = int(obj['class'])
            if class_id != 0:
                continue  # Hanya deteksi orang

            person_detected = True

            x1, y1, x2, y2 = map(int, obj['box'])
            conf = obj['conf']
            name = categories_person[0]
            cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame_resized, f"{name}: {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Kirim sinyal serial hanya saat baru terdeteksi
        if person_detected and not person_detected_prev:
            if ser:
                ser.write(b'1\n')
                print("Sent '1' to Arduino")
        person_detected_prev = person_detected

        cv2.putText(frame_resized, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Deteksi Orang", frame_resized)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap1.release()
    context.pop()
    cv2.destroyAllWindows()
    if ser:
        ser.close()

# Hati-hati, Python pakai __name__ bukan _name_
if __name__ == "__main__":
    main()
