import cv2
import time
from queue import Queue
import pycuda.driver as cuda
import pycuda.autoinit
from yoloDetPaving import YoloTRT

categories_person = ["person"]
KNOWN_WIDTH = 45  # cm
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
        engine="yolov5/build/yolov5s.engine",
        conf=0.5,
        iou=0.5,
        yolo_ver="v5",
        model_type="pretrained"
    )

    cap = cv2.VideoCapture(2)
    prev_time = time.time()

    # Flag dan delay
    already_sent = {}
    cooldown = 3  # detik
    last_sent_time = {}


    # Open log file in write mode
    with open("person_detection_log.txt", "w") as log_file:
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
                    class_id = int(obj['class'])
                    if class_id != 0:
                        continue

                    x1, y1, x2, y2 = map(int, obj['box'])
                    width_in_frame = x2 - x1
                    distance_cm = (distance_finder(FOCAL_LENGTH, KNOWN_WIDTH, width_in_frame) * 5)

                    center_x = (x1 + x2) / 2

                    if distance_cm <= 170:
                        if center_x < 320:
                            if "6" not in already_sent or (curr_time - last_sent_time.get("6", 0)) > cooldown:

                                queue_start_time = time.time()
                                queue.put("6")
                                queue_end_time = time.time()
                                queue_time = queue_end_time - queue_start_time
                                #log_file.write(f"[PERSON] - Detection: Person, Frame→Detect: {detection_time:.3f}s, Detect→Queue: {queue_time:.3f}s\n")
                                already_sent["6"] = True
                                last_sent_time["6"] = curr_time
                        else:
                            if "5" not in already_sent or (curr_time - last_sent_time.get("5", 0)) > cooldown:

                                queue_start_time = time.time()
                                queue.put("5")
                                queue_end_time = time.time()
                                queue_time = queue_end_time - queue_start_time
                                #log_file.write(f"[PERSON] - Detection: Person, Frame→Detect: {detection_time:.3f}s, Detect→Queue: {queue_time:.3f}s\n")
                                already_sent["5"] = True
                                last_sent_time["5"] = curr_time

                        # Log detection and queue time to the file
                        log_file.write(f"[PERSON] - Detection: Person, Frame→Detect: {detection_time:.3f}s, Detect→Queue: {queue_time:.3f}s\n")

                    cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame_resized, f"Person {distance_cm:.1f}cm", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                cv2.putText(frame_resized, f"FPS: {fps:.2f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow("Person Detection", frame_resized)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        except KeyboardInterrupt:
            print("Person detection interrupted")

        cap.release()
        context.pop()
        cv2.destroyAllWindows()