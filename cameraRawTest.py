import cv2
import datetime
import os
import time
import threading
import queue

# ==== USER SETTINGS ====
USE_VIDEO_FILES = True  # Set to True to use local video files instead of live camera
CAM1_SOURCE = "Training_data/OG Deadlift feather.mp4"  # or "C:/path/to/video1.mp4"
CAM2_SOURCE = "Training_data/OG Deadlift feather.mp4"  # or "C:/path/to/video2.mp4"
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 360
# ========================

def get_timestamp():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

def get_timestamp_filename(prefix="video", session_name="session", ext="mp4"):
    timestamp = get_timestamp()
    return f"{prefix}_{session_name}_{timestamp}.{ext}"

def read_camera(cam_source, frame_queue, stop_event, name, use_video_file):
    cap = cv2.VideoCapture(cam_source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open {name} at {cam_source}")
        frame_queue.put(None)
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None:
        fps = 30.0
    delay = 1 / fps

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            frame_queue.put(None)
            break
        frame_queue.put((frame, time.time()))
        if use_video_file:
            time.sleep(delay)
        else:
            time.sleep(0.001)

    cap.release()

def create_writer(filename, fps, width, height):
    # H.264 codec for MP4 (Make sure OpenCV is compiled with FFMPEG)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Try 'avc1' or 'X264' if needed
    return cv2.VideoWriter(filename, fourcc, fps, (width, height))

def main():
    print("--- Dual Camera Synchronized Recorder [MP4 Output] ---")
    print("Controls: R = Record | P = Pause | Q = Quit")
    print("------------------------------------------------------")

    frame_queue1 = queue.Queue()
    frame_queue2 = queue.Queue()
    stop_event = threading.Event()

    # Start threads
    thread1 = threading.Thread(target=read_camera, args=(CAM1_SOURCE, frame_queue1, stop_event, "Camera 1", USE_VIDEO_FILES), daemon=True)
    thread2 = threading.Thread(target=read_camera, args=(CAM2_SOURCE, frame_queue2, stop_event, "Camera 2", USE_VIDEO_FILES), daemon=True)
    thread1.start()
    thread2.start()

    print("[INFO] Initializing sources...")
    while frame_queue1.empty() or frame_queue2.empty():
        time.sleep(0.1)

    frame1_info = frame_queue1.get()
    frame2_info = frame_queue2.get()

    if frame1_info is None or frame2_info is None:
        print("[ERROR] Failed to initialize both inputs.")
        return

    frame1, _ = frame1_info
    frame2, _ = frame2_info

    height1, width1 = frame1.shape[:2]
    height2, width2 = frame2.shape[:2]

    # Determine FPS
    cap1 = cv2.VideoCapture(CAM1_SOURCE)
    cap2 = cv2.VideoCapture(CAM2_SOURCE)
    fps1 = cap1.get(cv2.CAP_PROP_FPS) or 30.0
    fps2 = cap2.get(cv2.CAP_PROP_FPS) or 30.0
    cap1.release()
    cap2.release()

    print(f"[Camera 1] Resolution: {width1}x{height1}, FPS: {fps1}")
    print(f"[Camera 2] Resolution: {width2}x{height2}, FPS: {fps2}")

    output_dir = "recordings"
    os.makedirs(output_dir, exist_ok=True)

    is_recording = False
    is_paused = False
    out1 = out2 = None
    session_name = ""

    while True:
        if not frame_queue1.empty() and not frame_queue2.empty():
            frame1_info = frame_queue1.get()
            frame2_info = frame_queue2.get()

            if frame1_info is None or frame2_info is None:
                print("[ERROR] Lost input from one of the sources.")
                break

            frame1, timestamp1 = frame1_info
            frame2, timestamp2 = frame2_info

            if not is_paused:
                f1_display = cv2.resize(frame1, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
                f2_display = cv2.resize(frame2, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

                cv2.imshow("Camera 1", f1_display)
                cv2.imshow("Camera 2", f2_display)

                if is_recording:
                    out1.write(frame1)
                    out2.write(frame2)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('r'):
            if not is_recording:
                session_name = input("Enter session name: ").strip().replace(" ", "_")
                notes = input("Session notes (optional): ")

                filename1 = os.path.join(output_dir, get_timestamp_filename("cam1", session_name, "mp4"))
                filename2 = os.path.join(output_dir, get_timestamp_filename("cam2", session_name, "mp4"))

                out1 = create_writer(filename1, fps1, width1, height1)
                out2 = create_writer(filename2, fps2, width2, height2)

                if out1.isOpened() and out2.isOpened():
                    is_recording = True
                    print(f"[RECORDING STARTED] cam1 → {filename1}")
                    print(f"[RECORDING STARTED] cam2 → {filename2}")

                    with open(os.path.join(output_dir, f"{session_name}_{get_timestamp()}_meta.txt"), 'w') as f:
                        f.write(f"Session Name: {session_name}\n")
                        f.write(f"Started: {get_timestamp()}\n")
                        f.write(f"Notes: {notes}\n")
                        f.write(f"Camera 1: {CAM1_SOURCE}, Resolution: {width1}x{height1}, FPS: {fps1}\n")
                        f.write(f"Camera 2: {CAM2_SOURCE}, Resolution: {width2}x{height2}, FPS: {fps2}\n")
                else:
                    print("[ERROR] Could not open video writers.")
                    if out1: out1.release()
                    if out2: out2.release()
                    out1 = out2 = None
            else:
                is_recording = False
                if out1:
                    out1.release()
                    print("[SAVED] Camera 1")
                if out2:
                    out2.release()
                    print("[SAVED] Camera 2")
                out1 = out2 = None
            time.sleep(0.3)

        elif key == ord('p'):
            is_paused = not is_paused
            print("Paused." if is_paused else "Resumed.")
            time.sleep(0.3)

        elif key == ord('q'):
            print("Exiting...")
            break

    if is_recording:
        if out1: out1.release()
        if out2: out2.release()

    stop_event.set()
    cv2.destroyAllWindows()
    print("Application closed.")

if __name__ == "__main__":
    main()
