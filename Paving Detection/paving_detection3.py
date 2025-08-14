import cv2
import time
import serial
import pycuda.driver as cuda
import pycuda.autoinit
from yoloDetPaving import YoloTRT

categories_paving = ["2", "3", "4", "Go", "Stop"]
serial_mapping = {"2": "1", "3": "2", "4": "3", "Stop": "4"}

# Parameter kalibrasi (sesuaikan berdasarkan hasil foto referensi)
KNOWN_WIDTH = 30  # cm (lebar paving)
KNOWN_DISTANCE = 120  # cm
REF_IMAGE_OBJ_WIDTH = 50  # pixel (dari foto referensi)

# Hitung focal length
FOCAL_LENGTH = (REF_IMAGE_OBJ_WIDTH * KNOWN_DISTANCE) / KNOWN_WIDTH

def distance_finder(focal_length, known_width, obj_width_in_frame):
    return (known_width * focal_length) / obj_width_in_frame

def main():
    cuda.init()
    device = cuda.Device(0)
    context = device.make_context()

    model_paving = YoloTRT(
        library="yolov5/build/libmyplugins.so",
        engine="yolov5/build/bestbest.engine",
        conf=0.55,
        iou=0.75,
        yolo_ver="v5",
        model_type="paving"
    )

    cap0 = cv2.VideoCapture(0)
    prev_time = time.time()

    try:
        ser = serial.Serial('/dev/ttyACM0', 9600, timeout=1)
        time.sleep(2)
        print("Serial connection to Arduino established.")
    except serial.SerialException as e:
        ser = None
        print(f"Failed to connect to Arduino: {e}")

    # Flag dan delay
    already_sent = {}
    cooldown = 3  # detik
    last_sent_time = {}

    while True:
        ret, frame = cap0.read()
        if not ret:
            break

        frame_resized = cv2.resize(frame, (640, 480))
        detections, inf_time = model_paving.Inference(frame_resized)

        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time)
        prev_time = curr_time

        for obj in detections:
            x1, y1, x2, y2 = map(int, obj['box'])
            class_id = int(obj['class'])
            conf = obj['conf']
            name = categories_paving[class_id] if class_id < len(categories_paving) else str(class_id)

            # Estimasi jarak
            obj_width_in_frame = x2 - x1
            distance_cm = (distance_finder(FOCAL_LENGTH, KNOWN_WIDTH, obj_width_in_frame) * 10)

            # Visualisasi
            cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame_resized, f"{name}: {conf:.2f} Dist: {distance_cm:.1f}cm",
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

            # Serial kirim dengan delay & flag
            if 90 <= distance_cm <= 135 and name in serial_mapping:
                if name not in already_sent:
                    already_sent[name] = False
                    last_sent_time[name] = 0

                if not already_sent[name] or (curr_time - last_sent_time[name]) > cooldown:
                    if ser is not None and ser.is_open:
                        ser.write((serial_mapping[name] + '\n').encode())
                        print(f"Sent to Arduino: {serial_mapping[name]} for class {name} at {distance_cm:.1f} cm")
                        already_sent[name] = True
                        last_sent_time[name] = curr_time
            else:
                if name in already_sent:
                    already_sent[name] = False  # reset jika tidak dalam range

        cv2.putText(frame_resized, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Paving Taktil", frame_resized)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap0.release()
    context.pop()
    if ser:
        ser.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
