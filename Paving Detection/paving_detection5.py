import cv2
import time
from queue import Queue
import pycuda.driver as cuda
import pycuda.autoinit
from yoloDetPaving import YoloTRT

categories_paving = ["2", "3", "4", "Go", "Stop"]
serial_mapping = {"2": "1", "3": "2", "4": "3", "Stop": "4"}

KNOWN_WIDTH = 30  # cm
KNOWN_DISTANCE = 120  # cm
REF_IMAGE_OBJ_WIDTH = 50  # pixel
FOCAL_LENGTH = (REF_IMAGE_OBJ_WIDTH * KNOWN_DISTANCE) / KNOWN_WIDTH


def distance_finder(focal_length, known_width, obj_width_in_frame):
    return (known_width * focal_length) / obj_width_in_frame


def main(queue: Queue):
    cuda.init()
    device = cuda.Device(0)
    context = device.make_context()

    model = YoloTRT(
        library="yolov5/build/libmyplugins.so",
        engine="yolov5/build/bestbest.engine",
        conf=0.6,
        iou=0.7,
        yolo_ver="v5",
        model_type="paving"
    )

    cap = cv2.VideoCapture(0)
    prev_time = time.time()

    # Flag dan delay
    already_sent = {}
    cooldown = 3  # detik
    last_sent_time = {}


    # Open log file in write mode
    with open("paving_detection_log.txt", "w") as log_file:
        try:
            while True:
                frame_start_time = time.time()

                ret, frame = cap.read()
                if not ret:
                    break

                frame_resized = cv2.resize(frame, (640, 480))

                detect_start_time = time.time()
                detections, _ = model.Inference(frame_resized)
                detect_end_time = time.time()

                curr_time = time.time()
                fps = 1.0 / (curr_time - prev_time)
                prev_time = curr_time

                detection_time = detect_end_time - detect_start_time

                for obj in detections:
                    x1, y1, x2, y2 = map(int, obj['box'])
                    class_id = int(obj['class'])
                    name = categories_paving[class_id] if class_id < len(categories_paving) else str(class_id)

                    obj_width_in_frame = x2 - x1
                    distance_cm = (distance_finder(FOCAL_LENGTH, KNOWN_WIDTH, obj_width_in_frame) * 10)

                    if 90 <= distance_cm <= 145 and name in serial_mapping:
                        if name not in already_sent:
                            already_sent[name] = False
                            last_sent_time[name] = 0

                        if not already_sent[name] or (curr_time - last_sent_time[name]) > cooldown:
                            queue_start_time = time.time()
                            queue.put(serial_mapping[name])
                            queue_end_time = time.time()

                            queue_time = queue_end_time - queue_start_time

                        # Log detection and queue time to the file
                            #log_file.write(f"[PAVING] - Detection: {name}, Frame→Detect: {detection_time:.3f}s, Detect→Queue: {queue_time:.3f}s\n")

                            already_sent[name] = True
                            last_sent_time[name] = curr_time

                        # Log detection and queue time to the file
                        log_file.write(f"[PAVING] - Detection: {name}, Frame→Detect: {detection_time:.3f}s, Detect→Queue: {queue_time:.3f}s\n")

                    cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(frame_resized, f"{name} {distance_cm:.1f}cm", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

                cv2.putText(frame_resized, f"FPS: {fps:.2f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow("Paving Detection", frame_resized)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        except KeyboardInterrupt:
            print("Paving detection interrupted")

        cap.release()
        context.pop()
        cv2.destroyAllWindows()