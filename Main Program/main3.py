from multiprocessing import Process, Queue
import time
import serial
import paving_detection5
import person_detection5

def main():
    q = Queue()

    # Start detection processes
    p1 = Process(target=paving_detection5.main, args=(q,))
    p2 = Process(target=person_detection5.main, args=(q,))
    p1.start()
    p2.start()

    # Init Serial
    try:
        ser = serial.Serial('/dev/ttyACM0', 9600, timeout=1)
        time.sleep(2)  # Wait for the serial connection to initialize
        print("Serial to Arduino connected.")
    except serial.SerialException:
        ser = None
        print("Failed to connect to Arduino.")

    last_sent = {}
    cooldown = 3  # seconds

    # Open log file in write mode
    with open("main_log.txt", "w") as log_file:
        try:
            while True:
                if not q.empty():
                    # Time: Detect → Main (data coming from queue)
                    data_start_time = time.time()
                    data = q.get()
                    data_end_time = time.time()
                    detect_to_main_time = data_end_time - data_start_time

                    now = time.time()
                    if data not in last_sent or now - last_sent[data] > cooldown:
                        if ser:  # Only send data if serial is initialized
                            # Time: Main → Arduino (sending data)
                            send_start_time = time.time()
                            ser.write((data + '\n').encode())
                            send_end_time = time.time()
                            main_to_arduino_time = send_end_time - send_start_time

                            log_message = (f"[MAIN] - Data: {data}, "
                                           f"Detect→Main: {detect_to_main_time:.3f}s, "
                                           f"Main→Arduino: {main_to_arduino_time:.3f}s\n")
                            log_file.write(log_message)  # Write log to file

                            print(f"Sent to Arduino: {data}")
                            last_sent[data] = now

        except KeyboardInterrupt:
            print("Main process interrupted.")

        # Wait for processes to finish
        p1.join()
        p2.join()

if __name__ == "__main__":
    main()