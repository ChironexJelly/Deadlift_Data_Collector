
import cv2
import mediapipe as mp
import datetime
import os
import csv
import numpy as np # For float('nan') to represent missing data in CSV
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
# --- Configuration ---
# IMPORTANT: Set this environment variable AT THE VERY TOP OF YOUR SCRIPT
# This helps prevent the "Descriptors cannot be created directly" protobuf error.

OUTPUT_BASE_DIR = "recordings" # Base directory for all recordings
FRONT_CAM_ID = 0             # Your webcam ID (often 0)
SIDE_CAM_ID = 1              # DroidCam ID (often 1, 2, or higher)

# --- Global Variables for Recording State and Writers ---
front_video_writer = None
side_video_writer = None
landmark_data_file = None
csv_writer = None
recording_state = "READY" # States: "READY", "RECORDING", "PAUSED"
frame_counter = 0 # To track frame index for landmark data in CSV

# MediaPipe setup (using global definitions for easy access)
mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic

# --- Helper functions for Landmark Data Extraction and CSV Header ---
def get_landmark_csv_header():
    """Generates a comprehensive CSV header for all MediaPipe Holistic landmarks."""
    header = ['frame_idx']

    # Pose landmarks (33 landmarks, with x,y,z and visibility)
    for i in range(len(mp_holistic.PoseLandmark)):
        for coord in ['x', 'y', 'z', 'visibility']:
            header.append(f'pose_{mp_holistic.PoseLandmark(i).name}_{coord}')

    # Face landmarks (468 landmarks, with x,y,z - no visibility for FaceMesh)
    for i in range(468):
        for coord in ['x', 'y', 'z']:
            header.append(f'face_{i}_{coord}')

    # Left Hand landmarks (21 landmarks, with x,y,z - no visibility for HandLandmark)
    for i in range(len(mp_holistic.HandLandmark)):
        for coord in ['x', 'y', 'z']:
            header.append(f'left_hand_{mp_holistic.HandLandmark(i).name}_{coord}')

    # Right Hand landmarks (21 landmarks, with x,y,z - no visibility for HandLandmark)
    for i in range(len(mp_holistic.HandLandmark)):
        for coord in ['x', 'y', 'z']:
            header.append(f'right_hand_{mp_holistic.HandLandmark(i).name}_{coord}')

    return header

def extract_landmarks_to_row(results, frame_idx):
    """Extracts MediaPipe Holistic landmarks into a flat row for CSV."""
    row = [frame_idx]

    def append_landmark_coords(landmarks_obj, num_expected_landmarks, include_visibility):
        if landmarks_obj:
            for landmark in landmarks_obj.landmark:
                row.extend([landmark.x, landmark.y, landmark.z])
                if include_visibility:
                    row.append(landmark.visibility)
        else:
            # Append NaN (Not a Number) for missing landmarks if they weren't detected
            coords_per_landmark = 4 if include_visibility else 3
            row.extend([np.nan] * (num_expected_landmarks * coords_per_landmark))

    # Append Pose Landmarks
    append_landmark_coords(results.pose_landmarks, 33, True)
    # Append Face Landmarks
    append_landmark_coords(results.face_landmarks, 468, False)
    # Append Left Hand Landmarks
    append_landmark_coords(results.left_hand_landmarks, 21, False)
    # Append Right Hand Landmarks
    append_landmark_coords(results.right_hand_landmarks, 21, False)

    return row

# --- Video and Data Writer Management ---
def create_writers(frame_width, frame_height, fps):
    """Initializes video writers for raw streams and a CSV writer for landmark data."""
    global front_video_writer, side_video_writer, landmark_data_file, csv_writer, frame_counter

    # Create a unique subdirectory for each recording session based on timestamp
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    session_dir = os.path.join(OUTPUT_BASE_DIR, timestamp)
    os.makedirs(session_dir, exist_ok=True)

    # Video Writers setup for .mp4 format
    front_video_filename = os.path.join(session_dir, "front_raw.mp4")
    side_video_filename = os.path.join(session_dir, "side_raw.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for .mp4 files (e.g., MPEG-4)

    try:
        front_video_writer = cv2.VideoWriter(front_video_filename, fourcc, fps, (frame_width, frame_height))
        side_video_writer = cv2.VideoWriter(side_video_filename, fourcc, fps, (frame_width, frame_height))

        if not front_video_writer.isOpened():
            raise IOError(f"Could not open video writer for front camera: {front_video_filename}")
        if not side_video_writer.isOpened():
            raise IOError(f"Could not open video writer for side camera: {side_video_filename}")

        # Landmark Data CSV Writer setup
        landmark_data_filename = os.path.join(session_dir, "holistic_landmarks.csv")
        landmark_data_file = open(landmark_data_filename, 'w', newline='') # 'w' for write mode, newline='' for proper CSV handling
        csv_writer = csv.writer(landmark_data_file)
        csv_writer.writerow(get_landmark_csv_header()) # Write CSV header as the first row

        frame_counter = 0 # Reset frame counter for each new recording session

        print(f"\n🎥 Starting new recording session in: {session_dir}")
        print(f"   Front video: {front_video_filename}")
        print(f"   Side video: {side_video_filename}")
        print(f"   Landmark data: {landmark_data_filename}")
        return True

    except IOError as e:
        print(f"🔴 Error creating writers: {e}")
        release_writers() # Clean up any writers that might have opened if an error occurs
        return False

def release_writers():
    """Releases all open video writers and closes the landmark data file."""
    global front_video_writer, side_video_writer, landmark_data_file, csv_writer

    if front_video_writer is not None:
        front_video_writer.release()
        front_video_writer = None
        print("✅ Front video writer released.")
    if side_video_writer is not None:
        side_video_writer.release()
        side_video_writer = None
        print("✅ Side video writer released.")
    if landmark_data_file is not None:
        landmark_data_file.close() # Close the file
        landmark_data_file = None
        csv_writer = None
        print("✅ Landmark data file closed.")

# --- Main Application Logic ---
def main():
    global recording_state, frame_counter

    # Create the base output directory if it doesn't exist
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

    # Initialize MediaPipe Holistic model
    # model_complexity: 0 for fastest, 1 for balanced, 2 for highest quality (slowest)
    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # Initialize camera capture objects
    cam_front = cv2.VideoCapture(FRONT_CAM_ID)
    cam_side = cv2.VideoCapture(SIDE_CAM_ID)

    # Check if cameras opened successfully
    if not cam_front.isOpened():
        print(f"🔴 Error: Could not open front camera (ID {FRONT_CAM_ID}). Please check connection and try again.")
        holistic.close() # Close MediaPipe if cameras fail
        return
    if not cam_side.isOpened():
        print(f"🔴 Error: Could not open side camera (ID {SIDE_CAM_ID}). Please check connection and try again.")
        holistic.close()
        cam_front.release() # Release the first camera if the second fails
        return

    # --- Set Camera Resolutions and Get FPS ---
    # These dimensions will be used for both display and recorded videos.
    target_width, target_height = 640, 480
    target_recording_fps = 30 # Desired FPS for recorded video files

    cam_front.set(cv2.CAP_PROP_FRAME_WIDTH, target_width)
    cam_front.set(cv2.CAP_PROP_FRAME_HEIGHT, target_height)
    cam_front.set(cv2.CAP_PROP_FPS, target_recording_fps)

    cam_side.set(cv2.CAP_PROP_FRAME_WIDTH, target_width)
    cam_side.set(cv2.CAP_PROP_FRAME_HEIGHT, target_height)
    cam_side.set(cv2.CAP_PROP_FPS, target_recording_fps)

    # Report actual camera capabilities (may differ from set values)
    print(f"Front camera FPS capability: {cam_front.get(cv2.CAP_PROP_FPS)}")
    print(f"Side camera FPS capability: {cam_side.get(cv2.CAP_PROP_FPS)}")

    print("\n--- Dual Camera Recorder with MediaPipe Tracking (CPU Mode) ---")
    print("Press 'R' (Record) to START a new recording session.")
    print("Press 'P' (Pause) to PAUSE/RESUME writing frames and data to files.")
    print("Press 'S' (Stop) to STOP the current recording, save files, and be ready for a new recording.")
    print("Press 'Q' (Quit) to EXIT the application.\n")

    # --- Main Loop for Camera Capture, Processing, Display, and Recording ---
    while True:
        # Read raw frames from both cameras
        ret1, frame1_raw = cam_front.read()
        ret2, frame2_raw = cam_side.read()

        if not ret1 or not ret2:
            print("🔴 Could not read from one or both cameras. Breaking loop and exiting.")
            break # Exit the loop if a camera fails

        # --- MediaPipe Processing (on front camera's raw frame) ---
        # MediaPipe Holistic expects RGB image. Convert BGR (OpenCV default) to RGB.
        frame1_rgb = cv2.cvtColor(frame1_raw, cv2.COLOR_BGR2RGB)
        results = holistic.process(frame1_rgb) # Perform the holistic tracking

        # --- Prepare Frames for Display Only (can include overlays) ---
        # Create copies of raw frames for display so that original raw frames are available for saving.
        frame1_display = frame1_raw.copy()
        frame2_display = frame2_raw.copy()

        # Optional: Flip front camera for display (mirror fix for self-view)
        frame1_display = cv2.flip(frame1_display, 1)

        # Draw MediaPipe landmarks on the DISPLAY frames (these overlays will NOT be in the saved raw videos)
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame1_display, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                                     mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2), # Green for Pose
                                     mp_drawing.DrawingSpec(color=(0,0,255), thickness=2, circle_radius=2)) # Red for Connections
        if results.face_landmarks:
            mp_drawing.draw_landmarks(frame1_display, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION,
                                     mp_drawing.DrawingSpec(color=(255,0,0), thickness=1, circle_radius=1), # Blue for Face
                                     mp_drawing.DrawingSpec(color=(128,128,128), thickness=1, circle_radius=1)) # Grey for Connections
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(frame1_display, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                                     mp_drawing.DrawingSpec(color=(255,255,0), thickness=2, circle_radius=2), # Cyan for Left Hand
                                     mp_drawing.DrawingSpec(color=(0,128,128), thickness=2, circle_radius=2))
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(frame1_display, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                                     mp_drawing.DrawingSpec(color=(255,0,255), thickness=2, circle_radius=2), # Magenta for Right Hand
                                     mp_drawing.DrawingSpec(color=(128,0,128), thickness=2, circle_radius=2))

        # Resize display frames to ensure consistent size for side-by-side view
        frame1_display = cv2.resize(frame1_display, (target_width, target_height))
        frame2_display = cv2.resize(frame2_display, (target_width, target_height))

        # Concatenate frames for side-by-side display
        combined_display = cv2.hconcat([frame1_display, frame2_display])

        # --- Recording Logic ---
        if recording_state == "RECORDING":
            frame_counter += 1 # Increment frame counter for current recording session

            # Write raw video frames (IMPORTANT: using frame1_raw and frame2_raw, NOT the _display versions)
            if front_video_writer is not None and side_video_writer is not None:
                front_video_writer.write(cv2.resize(frame1_raw, (target_width, target_height)))
                side_video_writer.write(cv2.resize(frame2_raw, (target_width, target_height)))
            else:
                # This block should ideally not be reached if create_writers was successful
                print("🔴 Recording state is RECORDING but video writers are not initialized. Stopping recording.")
                recording_state = "READY"
                release_writers() # Attempt to clean up

            # Write landmark data to CSV
            if csv_writer is not None and results:
                landmark_row = extract_landmarks_to_row(results, frame_counter)
                csv_writer.writerow(landmark_row)
            else:
                # This block should ideally not be reached if create_writers was successful
                print("🔴 Recording state is RECORDING but CSV writer is not initialized. Stopping recording.")
                recording_state = "READY"
                release_writers()

            # Add status text to the DISPLAY window
            cv2.putText(combined_display, "RECORDING...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(combined_display, f"Frame: {frame_counter}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

        elif recording_state == "PAUSED":
            # Add status text to the DISPLAY window
            cv2.putText(combined_display, "PAUSED", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(combined_display, f"Frame: {frame_counter}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)


        # --- Display the Combined Preview Window ---
        cv2.imshow("📷 Dual Camera Preview with MediaPipe Tracking", combined_display)

        # --- Handle User Key Presses ---
        key = cv2.waitKey(1) & 0xFF

        if key == ord("r"): # 'R' key to Start/Resume recording
            if recording_state == "READY":
                print("▶️ Starting new recording session...")
                # Attempt to create new writers; if successful, change state to RECORDING
                if create_writers(target_width, target_height, target_recording_fps):
                    recording_state = "RECORDING"
                else:
                    # If writers could not be created (e.g., permission issue), stay in READY
                    recording_state = "READY"
            elif recording_state == "PAUSED":
                print("▶️ Resuming recording...")
                recording_state = "RECORDING"
            else: # Already RECORDING
                print("⚠️ Already recording. Press 'S' to stop first, or 'P' to pause.")
        elif key == ord("p"): # 'P' key to Pause/Resume recording
            if recording_state == "RECORDING":
                print("⏸️ Pausing recording...")
                recording_state = "PAUSED"
            elif recording_state == "PAUSED":
                print("▶️ Resuming recording...")
                recording_state = "RECORDING"
            else: # READY or not recording
                print("⚠️ Not recording to pause.")
        elif key == ord("s"): # 'S' key to Stop and Save recording
            if recording_state == "RECORDING" or recording_state == "PAUSED":
                print("⏹️ Stopping and saving current recording...")
                release_writers() # This closes and saves the files
                recording_state = "READY" # Reset state to ready for a new recording
            else: # No active recording
                print("⚠️ No active recording to stop.")
        elif key == ord("q"): # 'Q' key to Quit
            print("Exiting application.")
            break # Exit the main while loop

    # --- Final Cleanup before Application Closes ---
    release_writers() # Ensure any open writers are released (in case loop broke for 'q')
    holistic.close() # Release MediaPipe resources
    cam_front.release() # Release camera resources
    cam_side.release()
    cv2.destroyAllWindows() # Close all OpenCV windows
    print("Application closed.")

if __name__ == "__main__":
    main()