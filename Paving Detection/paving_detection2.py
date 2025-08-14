import cv2
import time
import pycuda.driver as cuda
import pycuda.autoinit
from yoloDetPaving import YoloTRT

categories_paving = ["2", "3", "4", "Go", "Stop"]

# Parameter kalibrasi (ganti sesuai hasil kalibrasi kamu)
KNOWN_WIDTH = 30 # lebar paving dalam cm (misal 20 cm)
KNOWN_DISTANCE = 120  # jarak ke paving saat kalibrasi dalam cm
REF_IMAGE_OBJ_WIDTH = 50  # lebar paving di gambar kalibrasi (dalam pixel)

# Hitung panjang fokus kamera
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
        conf=0.5,
        iou=0.7,
        yolo_ver="v5",
        model_type="paving"
    )

    cap0 = cv2.VideoCapture(0)
    prev_time = time.time()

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
            distance_cm = (distance_finder(FOCAL_LENGTH, KNOWN_WIDTH, obj_width_in_frame)*10)

            # Gambar bounding box dan info
            cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (255, 0, 0), 2)
            label_text = f"{name}: {conf:.2f} Dist: {distance_cm:.2f}cm"
            cv2.putText(frame_resized, label_text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        cv2.putText(frame_resized, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Paving Taktil", frame_resized)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap0.release()
    context.pop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
