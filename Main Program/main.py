from multiprocessing import Process

def run_paving():
    import paving_detection
    paving_detection.main()

def run_person():
    import person_detection2
    person_detection2.main()

if __name__ == '__main__':
    p1 = Process(target=run_paving)
    p2 = Process(target=run_person)

    p1.start()
    p2.start()

    p1.join()
    p2.join()
