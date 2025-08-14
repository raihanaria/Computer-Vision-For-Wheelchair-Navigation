import cv2
import time
import serial
import math
import pycuda.driver as cuda
import pycuda.autoinit
from yoloDetPaving import YoloTRT

categories_person = ["person"]

# Kalibrasi jarak berdasarkan referensi gambar orang
KNOWN_WIDTH_CM = 45  # asumsi lebar bahu manusia dewasa
KNOWN_DISTANCE_CM = 100  # jarak saat foto diambil
REF_IMAGE_OBJ_WIDTH = 50  # pixel lebar bounding box saat jarak 100 cm

# Hitung focal length
FOCAL_LENGTH = (REF_IMAGE_OBJ_WIDTH * KNOWN_DISTANCE_CM) / KNOWN_WIDTH_CM

def distance_finder(focal_length, known_width, obj_width_in_frame):
    if obj_width_in_frame <= 0:
        return 
    return (known_width * focal_length) / obj_width_in_frame

def main():
    # Init CUDA
    cuda.init()
    device = cuda.Device(0)
    context = device.make_context()

    # Init YOLO model
    model_person = YoloTRT(
        library="yolov5/build/libmyplugins.so",
        engine="yolov5/build/yolov5s.engine",
        conf=0.5,
        iou=0.5,
        yolo_ver="v5",
        model_type="pretrained"
    )

    cap = cv2.VideoCapture(0)
    prev_time = time.time()

    # Serial setup
    try:
        ser = serial.Serial('/dev/ttyACM0', 9600, timeout=1)
        print("Serial connected to Arduino.")
        time.sleep(2)
    except serial.SerialException as e:
        ser = None
        print(f"Failed to connect to Arduino: {e}")

    send_delay = 3  # detik
    last_sent_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_resized = cv2.resize(frame, (640, 480))
        frame_center_x = frame_resized.shape[1] // 2

        detections, inf_time = model_person.Inference(frame_resized)

        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time)
        prev_time = curr_time

        for obj in detections:
            if int(obj['class']) != 0:
                continue  # hanya deteksi person

            x1, y1, x2, y2 = map(int, obj['box'])
            obj_width_in_frame = x2 - x1
            center_x = (x1 + x2) // 2
            side = 'right' if center_x > frame_center_x else 'left'

            # Estimasi jarak
            distance_cm = (distance_finder(FOCAL_LENGTH, KNOWN_WIDTH_CM, obj_width_in_frame)*10)

            # Visualisasi bounding box dan jarak
            cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame_resized, f"{distance_cm:.1f} cm", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            # Kirim serial hanya jika jarak < 100 cm dan delay cukup
            if distance_cm < 100 and (curr_time - last_sent_time > send_delay):
                if ser:
                    if side == 'right':
                        ser.write(b'5\n')
                        print(f"Sent '5' (kanan, jarak {distance_cm:.1f} cm)")
                    else:
                        ser.write(b'6\n')
                        print(f"Sent '6' (kiri, jarak {distance_cm:.1f} cm)")
                    last_sent_time = curr_time

            break  # hanya deteksi 1 orang dulu

        cv2.putText(frame_resized, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Deteksi Orang", frame_resized)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    context.pop()
    cv2.destroyAllWindows()
    if ser:
        ser.close()

if __name__ == "__main__":
    main()
