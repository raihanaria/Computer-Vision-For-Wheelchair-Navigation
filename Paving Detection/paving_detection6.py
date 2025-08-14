import cv2
import time
import numpy as np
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

def correct_distance_for_angle(distance_cm, x1, x2, frame_width=640):
    """
    Koreksi jarak berdasarkan posisi lateral objek untuk mendapatkan jarak yang lebih akurat
    """
    obj_center_x = (x1 + x2) / 2
    frame_center = frame_width / 2
    
    # Hitung offset dari pusat frame
    offset_pixels = abs(obj_center_x - frame_center)
    
    # Konversi ke derajat (asumsi FOV horizontal 60°)
    max_offset = frame_width / 2
    max_angle = 30  # derajat (setengah dari FOV)
    angle_degrees = (offset_pixels / max_offset) * max_angle
    angle_radians = np.radians(angle_degrees)
    
    # Koreksi jarak menggunakan cosinus untuk mendapatkan jarak perpendikular
    corrected_distance = distance_cm * np.cos(angle_radians)
    
    return corrected_distance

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
                detections, *_ = model.Inference(frame_resized)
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
                    
                    # Jarak original
                    distance_cm_original = (distance_finder(FOCAL_LENGTH, KNOWN_WIDTH, obj_width_in_frame) * 10)
                    
                    # Jarak yang dikoreksi untuk posisi lateral
                    distance_cm_corrected = correct_distance_for_angle(distance_cm_original, x1, x2)
                    
                    # Gunakan jarak yang dikoreksi untuk logika deteksi
                    if 90 <= distance_cm_corrected <= 145 and name in serial_mapping:
                        queue_start_time = time.time()
                        queue.put(serial_mapping[name])
                        queue_end_time = time.time()
                        queue_time = queue_end_time - queue_start_time
                        
                        # Log detection dengan kedua jarak untuk perbandingan
                        log_file.write(f"[PAVING] - Detection: {name}, Original: {distance_cm_original:.1f}cm, Corrected: {distance_cm_corrected:.1f}cm, Frame→Detect: {detection_time:.3f}s, Detect→Queue: {queue_time:.3f}s\n")
                    
                    cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    
                    # Tampilkan kedua jarak untuk perbandingan
                    cv2.putText(frame_resized, f"{name} Orig:{distance_cm_original:.1f}cm", (x1, y1 - 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
                    cv2.putText(frame_resized, f"Corr:{distance_cm_corrected:.1f}cm", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                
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

if __name__ == "__main__":
    from queue import Queue
    test_queue = Queue()
    main(test_queue)
