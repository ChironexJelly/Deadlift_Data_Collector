import cv2
import datetime
import os
import time
import threading
import queue
import data_stream_module  # <--- Import your new module here

# ==== USER SETTINGS ====
USE_VIDEO_FILES = True  # Set to True to use local video files instead of live camera
CAM1_SOURCE = "Training_data/OG Deadlift feather.mp4"  # or 0 for default webcam, or "http://IP:PORT/video"
CAM2_SOURCE = "Training_data/OG Deadlift feather.mp4"  # or 1 for another webcam, etc.
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 360

# --- Network Settings for Data Streaming ---
# **IMPORTANT: REPLACE WITH THE ACTUAL IP ADDRESS OF YOUR SECOND LAPTOP**
# You need to find the local IP address of the laptop that will be RECEIVING the data.
# Example: '192.168.1.100' or '10.0.0.5'
RECEIVER_IP_FOR_STREAM = '192.168.1.X'  # <--- *** UPDATE THIS ***
PORT_FOR_STREAM = 50000  # This port must match the receiver's port
DEADLIFT_REP_THRESHOLD = 0.8  # Calibrate this Y-coordinate threshold (0-1) for deadlift rep detection


# ========================

def get_timestamp():
    """Returns a formatted string of the current date and time."""
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def get_timestamp_filename(prefix="video", session_name="session", ext="mp4"):
    """Generates a unique filename with timestamp and session name."""
    timestamp = get_timestamp()
    return f"{prefix}_{session_name}_{timestamp}.{ext}"


def read_camera(cam_source, frame_queue, stop_event, name, use_video_file):
    """
    Thread function to read frames from a camera source and put them into a queue.
    """
    cap = cv2.VideoCapture(cam_source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open {name} at {cam_source}. Check source or permissions.")
        frame_queue.put(None)  # Signal failure to the main thread
        stop_event.set()  # Also signal global stop if a camera fails
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None:  # Fallback if FPS cannot be determined (e.g., some webcams)
        fps = 30.0

    # Introduce a small delay for video files to mimic real-time or for live cameras to yield CPU
    delay = 1 / fps if use_video_file else 0.001

    print(f"[INFO] {name} thread started. Reading from {cam_source}")
    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            print(f"[INFO] {name} stream ended or failed to read frame.")
            frame_queue.put(None)  # Signal end of stream
            break

        # Convert BGR to RGB for MediaPipe processing (it prefers RGB)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Put original BGR frame, RGB frame, and timestamp into the queue
        try:
            frame_queue.put((frame, frame_rgb, time.time()), timeout=1)  # Bounded put with timeout
        except queue.Full:
            print(f"[WARNING] {name} frame queue is full. Dropping frame to maintain real-time flow.")
            continue  # Drop the frame if the consumer (main loop) is too slow

        time.sleep(delay)  # Control frame rate / allow other threads to run

    cap.release()
    print(f"[INFO] {name} camera thread terminated.")


def create_writer(filename, fps, width, height):
    """
    Creates a VideoWriter object for saving video files.
    """
    # H.264 codec for MP4. 'mp4v' is a common choice.
    # On some systems, 'avc1' or 'X264' might be needed if mp4v fails.
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(filename, fourcc, fps, (width, height))
    if not writer.isOpened():
        print(f"[ERROR] Failed to open VideoWriter for {filename}. Codec may not be supported.")
    return writer


def main():
    print("--- Dual Camera Synchronized Recorder with Live Pose Streaming ---")
    print("Controls: R = Record (toggle) | P = Pause/Resume Display | Q = Quit")
    print("----------------------------------------------------------------")

    # Queues for frames from each camera
    frame_queue1 = queue.Queue(maxsize=10)
    frame_queue2 = queue.Queue(maxsize=10)
    stop_event = threading.Event()  # Event to signal all threads to stop gracefully

    # --- Initialize Data Streamer ---
    # The DataStreamer will process frames from CAM1_SOURCE (or whichever camera you prefer
    # for pose estimation) and send data to the second laptop.
    data_streamer = data_stream_module.DataStreamer(
        receiver_ip=RECEIVER_IP_FOR_STREAM,
        port=PORT_FOR_STREAM,
        deadlift_bottom_threshold=DEADLIFT_REP_THRESHOLD
    )
    # Attempt to connect the streamer's socket. If it fails, exit.
    if not data_streamer.connect():
        print("[CRITICAL] Failed to connect DataStreamer. Please check receiver IP/Port and firewall.")
        # No need to set stop_event here, as no camera threads are started yet.
        return

    # Start a separate thread for the DataStreamer to *send* data from its internal queue.
    # This prevents the main loop from blocking on network send operations.
    stream_send_thread = threading.Thread(target=data_streamer.stream_data_thread_func,
                                          args=(stop_event,),
                                          daemon=True)  # Daemon thread exits when main program exits
    stream_send_thread.start()

    # Start camera reading threads
    thread1 = threading.Thread(target=read_camera,
                               args=(CAM1_SOURCE, frame_queue1, stop_event, "Camera 1", USE_VIDEO_FILES), daemon=True)
    thread2 = threading.Thread(target=read_camera,
                               args=(CAM2_SOURCE, frame_queue2, stop_event, "Camera 2", USE_VIDEO_FILES), daemon=True)
    thread1.start()
    thread2.start()

    print("[INFO] Initializing camera sources. Please wait...")
    # Wait until both camera threads have put at least one frame into their queues
    # or until a stop event is triggered (e.g., camera fails to open).
    while frame_queue1.empty() or frame_queue2.empty():
        if stop_event.is_set():
            print("[INFO] Stop event detected during camera initialization. Exiting.")
            data_streamer.close()  # Clean up streamer resources
            return
        time.sleep(0.1)  # Short delay to prevent busy-waiting

    # Get initial frames to determine resolutions and FPS
    # We'll put these frames back into the queues after inspection
    initial_frame1_info = frame_queue1.get()
    initial_frame2_info = frame_queue2.get()

    if initial_frame1_info is None or initial_frame2_info is None:
        print("[ERROR] One or both camera inputs failed to initialize. Exiting.")
        stop_event.set()  # Signal all threads to stop
        data_streamer.close()
        return

    frame1_bgr, frame1_rgb, timestamp1 = initial_frame1_info
    frame2_bgr, frame2_rgb, timestamp2 = initial_frame2_info

    height1, width1 = frame1_bgr.shape[:2]
    height2, width2 = frame2_bgr.shape[:2]

    # Re-determine FPS from sources to ensure accuracy, especially for video files
    cap1_fps_check = cv2.VideoCapture(CAM1_SOURCE)
    cap2_fps_check = cv2.VideoCapture(CAM2_SOURCE)
    fps1 = cap1_fps_check.get(cv2.CAP_PROP_FPS) or 30.0
    fps2 = cap2_fps_check.get(cv2.CAP_PROP_FPS) or 30.0
    cap1_fps_check.release()
    cap2_fps_check.release()

    print(f"[INFO] Camera 1: Resolution={width1}x{height1}, FPS={fps1}")
    print(f"[INFO] Camera 2: Resolution={width2}x{height2}, FPS={fps2}")

    output_dir = "recordings"
    os.makedirs(output_dir, exist_ok=True)  # Create output directory if it doesn't exist

    is_recording = False
    is_paused = False
    out1 = out2 = None  # VideoWriter objects
    session_name = ""

    # Put the initial frames back into the queues so they are processed/displayed
    frame_queue1.put(initial_frame1_info)
    frame_queue2.put(initial_frame2_info)

    print("\n[INFO] Initialization complete. Press 'R' to start recording.")

    # --- Main Loop for Display and Processing ---
    while True:
        # Check if any thread signaled to stop (e.g., camera error, user 'q' press)
        if stop_event.is_set():
            print("[INFO] Stop event detected. Shutting down main loop.")
            break

        # Only process frames if not paused and both queues have frames available
        if not is_paused and not frame_queue1.empty() and not frame_queue2.empty():
            # Get the latest synchronized frames
            frame1_bgr, frame1_rgb, timestamp1 = frame_queue1.get()
            frame2_bgr, frame2_rgb, timestamp2 = frame_queue2.get()

            # Handle cases where a camera thread might have signaled end of stream
            if frame1_bgr is None or frame2_bgr is None:
                print("[INFO] One or both camera streams ended. Exiting main loop gracefully.")
                stop_event.set()  # Ensure all threads get the stop signal
                break

            # --- Data Streamer Processing (using CAM1_SOURCE's frame) ---
            # This is where the MediaPipe pose estimation happens.
            # It returns an annotated frame (with landmarks) and the data packet.
            annotated_frame_cam1, data_packet_to_stream = data_streamer.process_frame(frame1_rgb, timestamp1)

            # If a data packet was generated, try to put it into the streamer's send queue.
            # Use put_nowait to avoid blocking the main display loop if the sender queue is full.
            # If the queue is full, it means the network sender thread is falling behind
            # or the receiver is disconnected, and we prioritize real-time display/processing
            # by dropping older data.
            if data_packet_to_stream is not None:
                try:
                    data_streamer.frame_data_queue.put_nowait(data_packet_to_stream)
                except queue.Full:
                    print("[WARNING] Data stream queue full. Dropping data packet for performance.")

            # Use the annotated frame for display if processing was successful, else use original BGR
            if annotated_frame_cam1 is None:  # This could happen if MediaPipe model wasn't initialized
                annotated_frame_cam1 = frame1_bgr

                # --- Display Frames ---
            # Resize frames for consistent display size
            f1_display = cv2.resize(annotated_frame_cam1, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
            f2_display = cv2.resize(frame2_bgr,
                                    (DISPLAY_WIDTH, DISPLAY_HEIGHT))  # Cam2 is not pose-processed for display here

            cv2.imshow("Camera 1 (Pose Processed)", f1_display)
            cv2.imshow("Camera 2 (Raw)", f2_display)

            # --- Recording Logic ---
            if is_recording:
                out1.write(frame1_bgr)  # Write original BGR frame to file
                out2.write(frame2_bgr)  # Write original BGR frame to file

        # --- Keyboard Controls ---
        key = cv2.waitKey(1) & 0xFF

        if key == ord('r'):
            if not is_recording:
                # Start recording
                session_name = input("Enter session name: ").strip().replace(" ", "_")
                notes = input("Session notes (optional): ")

                filename1 = os.path.join(output_dir, get_timestamp_filename("cam1", session_name, "mp4"))
                filename2 = os.path.join(output_dir, get_timestamp_filename("cam2", session_name, "mp4"))

                out1 = create_writer(filename1, fps1, width1, height1)
                out2 = create_writer(filename2, fps2, width2, height2)

                if out1.isOpened() and out2.isOpened():
                    is_recording = True
                    print(f"[RECORDING STARTED] Camera 1 recording to: {filename1}")
                    print(f"[RECORDING STARTED] Camera 2 recording to: {filename2}")

                    # Save session metadata
                    meta_filename = os.path.join(output_dir, f"{session_name}_{get_timestamp()}_meta.txt")
                    with open(meta_filename, 'w') as f:
                        f.write(f"Session Name: {session_name}\n")
                        f.write(f"Started: {get_timestamp()}\n")
                        f.write(f"Notes: {notes}\n")
                        f.write(f"Camera 1 Source: {CAM1_SOURCE}, Resolution: {width1}x{height1}, FPS: {fps1}\n")
                        f.write(f"Camera 2 Source: {CAM2_SOURCE}, Resolution: {width2}x{height2}, FPS: {fps2}\n")
                        f.write(f"Data Stream Receiver IP: {RECEIVER_IP_FOR_STREAM}, Port: {PORT_FOR_STREAM}\n")
                        f.write(f"Deadlift Rep Threshold: {DEADLIFT_REP_THRESHOLD}\n")
                    print(f"[INFO] Session metadata saved to: {meta_filename}")
                else:
                    print("[ERROR] Could not open video writers. Check output directory or codec support.")
                    # Clean up any partially opened writers
                    if out1: out1.release()
                    if out2: out2.release()
                    out1 = out2 = None
            else:
                # Stop recording
                is_recording = False
                if out1:
                    out1.release()
                    print("[INFO] Camera 1 recording stopped.")
                if out2:
                    out2.release()
                    print("[INFO] Camera 2 recording stopped.")
                out1 = out2 = None
            time.sleep(0.3)  # Debounce key press to avoid multiple toggles

        elif key == ord('p'):
            is_paused = not is_paused
            print("[INFO] Display Paused." if is_paused else "[INFO] Display Resumed.")
            time.sleep(0.3)  # Debounce key press

        elif key == ord('q'):
            print("[INFO] 'Q' pressed. Exiting application...")
            stop_event.set()  # Signal all worker threads to stop
            break

    # --- Global Cleanup ---
    if is_recording:  # Ensure any active video writers are released on exit
        if out1: out1.release()
        if out2: out2.release()

    # Signal the data streaming send thread to stop by putting a None (sentinel value)
    try:
        data_streamer.frame_data_queue.put(None, timeout=1)
    except queue.Full:
        # If the queue is full and we can't even put None, it means the sender thread
        # might be stuck or already exiting. No worries, stop_event will catch it.
        pass

    # Wait for all threads to finish their work (with a timeout)
    print("[INFO] Waiting for threads to terminate...")
    thread1.join(timeout=5)
    thread2.join(timeout=5)
    stream_send_thread.join(timeout=5)

    # Ensure all DataStreamer resources (socket, MediaPipe model) are closed
    data_streamer.close()

    cv2.destroyAllWindows()  # Close all OpenCV windows
    print("Application closed successfully.")


if __name__ == "__main__":
    main()