# main.py

from multiprocessing import Process, Queue
import time
import serial
import paving_detection4
import person_detection4

def main():
    q = Queue()

    # Start detection processes
    p1 = Process(target=paving_detection4.main, args=(q,))
    p2 = Process(target=person_detection4.main, args=(q,))
    p1.start()
    p2.start()

    # Init Serial
    try:
        ser = serial.Serial('/dev/ttyACM0', 9600, timeout=1)
        time.sleep(2)
        print("Serial to Arduino connected.")
    except serial.SerialException:
        ser = None
        print("Failed to connect to Arduino.")

    last_sent = {}
    cooldown = 3  # seconds

    while True:
        if not q.empty():
            data = q.get()
            now = time.time()
            if data not in last_sent or now - last_sent[data] > cooldown:
                if ser:
                    ser.write((data + '\n').encode())
                    print(f"Sent to Arduino: {data}")
                    last_sent[data] = now
    
if __name__ == "__main__":
    main()
