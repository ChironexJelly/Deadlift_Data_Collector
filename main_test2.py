import os
import cv2
import time

# Set PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION at the very top before any MediaPipe imports
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

# Rest of your imports
from core.capture_manager import MultiCameraCaptureManager
from core.holistic_processor import HolisticTracker
from core.joint_angles import get_joint_angles
from core.rep_counter import RepCounter
from core.physics_engine import PhysicsEngine
from core.data_saver import DataSaver

from utils.file_namer import generate_session_folder
from utils.uuid_generator import generate_human_session_id


def main():
    print("===PLEASE NOTE: AFTER SAVING THE SESSION PLEASE CHECK 'recordings' folder manually and check for raw video files.")
    print("--- Deadlift Multi-Camera Capture ---")
    print("Press 'R' (Record) to START a new recording session.")
    print("Press 'P' (Pause) to PAUSE/RESUME writing frames and data to files.")
    print("Press 'S' (Stop) to STOP the current recording, save files, and be ready for a new recording.")
    print("Press 'Q' (Quit) to EXIT the application.")


    # Get user input
    lifter_name = input("👤 Lifter's name: ").strip()
    session_id = generate_human_session_id(lifter_name)
    session_folder = generate_session_folder("recordings", lifter_name, session_id)
    os.makedirs(session_folder, exist_ok=True)

    # Choose input source
    print("\n Input source type:")
    print("1. Camera stream (default)")
    print("2. Video file(s)")
    choice = input("Select input [1/2]: ").strip()

    camera_sources = {}
    is_video = False

    if choice == "2":
        print("\n VIDEO MODE SELECTED")
        cam_front_path = input(" Path to front video file: ").strip()
        cam_side_path = input(" Path to side video file: ").strip()

        # Define default paths if user enters nothing
        default_front_video = "Training_data/Incline Dumbbell Chest Press (45 degree).mp4"
        default_side_video = "Training_data/Incline Dumbbell Chest Press (45 degree).mp4"

        # Use provided path or default if empty
        front_source = cam_front_path if cam_front_path else default_front_video
        side_source = cam_side_path if cam_side_path else default_side_video

        # Check if files exist and provide feedback
        if not os.path.exists(front_source):
            print(f"WARNING: Front video file not found at: '{front_source}'. Using default: '{default_front_video}'")
            front_source = default_front_video

        if not os.path.exists(side_source):
            print(f"WARNING: Side video file not found at: '{side_source}'. Using default: '{default_side_video}'")
            side_source = default_side_video

        camera_sources = {
            "front": front_source,
            "side": side_source
        }
        is_video = True
    else:
        print("\n CAMERA MODE SELECTED")
        camera_sources = {
            "front": 0,
            "side": 1,  # Change if needed
        }

    print(" Starting camera feeds...")
    cam_manager = MultiCameraCaptureManager(camera_sources, session_folder, is_video=is_video)
    holistic = HolisticTracker()
    rep_counter = RepCounter(output_folder=session_folder)

    physics = PhysicsEngine(user_height_m=1.80, bar_weight_kg=100)
    saver = DataSaver(session_folder)

    scale_calibrated = False

    # Define target display size and create named windows ONCE before the loop
    display_width = 720  # Desired width for display window
    display_height = 1080  # Desired height for display window (maintain aspect ratio if needed)

    # You can adjust positions to prevent overlap
    window_positions = {
        "front": (50, 50),
        "side": (display_width + 100, 50)
    }

    # Consistent window titles
    for cam_name in camera_sources.keys():
        window_name = f"📷 {cam_name.capitalize()} Camera" # Example: "📷 Front Camera"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, display_width, display_height)
        cv2.moveWindow(window_name, window_positions[cam_name][0], window_positions[cam_name][1])

    # --- Recording State Variable ---
    is_recording = False
    # --- End Recording State Variable ---

    while True:
        original_frames = cam_manager.read_all_frames() # Store original frames

        if any(f is None for f in original_frames.values()):
            print("️ One or more streams ended.")
            break

        processed_frames_for_writing = {} # Frames with landmarks for processed video
        current_display_frames = {} # Frames with text overlays for display

        for cam_name, frame in original_frames.items(): # Iterate over original frames
            if frame is None:
                continue

            results = holistic.process(frame)

            if not scale_calibrated:
                physics.calibrate_scale(frame.shape[0])
                scale_calibrated = True

            # Create a copy of the original frame for drawing landmarks for the saved PROCESSED video
            processed_frame_for_save = frame.copy()

            # --- Drawing for Saved Video (Original Resolution) ---
            # Draw landmarks on the original resolution frame for high-quality saved video
            processed_frame_for_save = holistic.draw_landmarks(processed_frame_for_save, results)
            # Store the original resolution frame with landmarks for writing to processed video
            processed_frames_for_writing[cam_name] = processed_frame_for_save
            # --- End Drawing for Saved Video ---

            # --- Drawing for Display (Resized Resolution) ---
            # Create the display frame by resizing the processed_frame_for_save
            display_frame = cv2.resize(processed_frame_for_save, (display_width, display_height),
                                        interpolation=cv2.INTER_AREA)

            # Define font parameters for DISPLAY (tuned for 800x600 window)
            display_font_face = cv2.FONT_HERSHEY_SIMPLEX
            display_font_scale = 0.8  # Overall font scale for display text
            display_thickness = 2  # Overall thickness for display text
            text_start_x = 10  # Starting X position for all text
            line_spacing = 30  # Vertical space between text lines (adjust as needed)

            # Current Y position, will be updated after each line of text
            current_display_y_pos = 40

            # Initialize variables for current frame's data
            current_reps = rep_counter.reps
            current_physics_data = None
            current_angles_display = {}  # Dictionary to store angles for display

            lm = None
            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark

                angles = get_joint_angles(lm, frame.shape, frame)
                rep_counter.update(angles)

                if 'hip_angle' in angles:
                    current_angles_display['Hip'] = angles['hip_angle']
                if 'knee_angle' in angles:
                    current_angles_display['Knee'] = angles['knee_angle']
                if 'torso_angle' in angles:
                    current_angles_display['Torso'] = angles['torso_angle']

                if lm and lm[15] and lm[16]: # Added lm check here for robustness
                    bar_y = int((lm[15].y + lm[16].y) / 2 * frame.shape[0])
                    current_physics_data = physics.update_bar_position(bar_y)

                    saver.append_joint_angles(cam_name, angles)
                    saver.append_physics_data(cam_name, current_physics_data)
                else:
                    current_physics_data = None
            else:
                current_physics_data = None # Ensure it's None if no pose is detected

            setup_val = rep_counter.min_rom if hasattr(rep_counter, 'min_rom') else "N/A"
            cam_res_text = f"Cam Reso: {cam_name.capitalize()}: {display_frame.shape[1]}x{display_frame.shape[0]}"

            # --- Display Text Overlays on display_frame ---

            # 1. Display Reps
            reps_text = f"Reps: {current_reps}"
            cv2.putText(display_frame, reps_text, (text_start_x, current_display_y_pos),
                        display_font_face, display_font_scale, (0, 255, 255), display_thickness, cv2.LINE_AA)  # Yellow
            current_display_y_pos += line_spacing

            # 2. Display Power
            if current_physics_data:
                power_text = f"Power: {current_physics_data['power_w']:.1f}W"
                cv2.putText(display_frame, power_text, (text_start_x, current_display_y_pos),
                            display_font_face, display_font_scale, (255, 255, 0), display_thickness,
                            cv2.LINE_AA)  # Cyan
            else:
                power_text = "Power: N/A"
                cv2.putText(display_frame, power_text, (text_start_x, current_display_y_pos),
                            display_font_face, display_font_scale, (255, 255, 255), display_thickness,
                            cv2.LINE_AA)  # White
            current_display_y_pos += line_spacing

            # 3. Display Setup (uncommented)
            setup_text = f"Setup ROM: {setup_val}"
            cv2.putText(display_frame, setup_text, (text_start_x, current_display_y_pos),
                        display_font_face, display_font_scale, (0, 255, 128), display_thickness,
                        cv2.LINE_AA)  # Bright Green
            current_display_y_pos += line_spacing


            # 4. Display Camera Resolution
            cv2.putText(display_frame, cam_res_text, (text_start_x, current_display_y_pos),
                        display_font_face, display_font_scale, (0, 165, 255), display_thickness,
                        cv2.LINE_AA)  # Bright Orange
            current_display_y_pos += line_spacing

            # 5. Display Live Angles (Debugging)
            if current_angles_display:
                cv2.putText(display_frame, "--- Angles ---", (text_start_x, current_display_y_pos),
                            display_font_face, display_font_scale * 0.9, (200, 200, 200), display_thickness,
                            cv2.LINE_AA)  # Grey separator
                current_display_y_pos += int(line_spacing * 0.8)  # Ensure integer for pixel arithmetic

                for angle_name, angle_val in sorted(current_angles_display.items()):
                    angle_text = f"{angle_name}: {angle_val:.1f} deg"
                    angle_color = (255, 128, 255) if angle_name == 'Hip' else \
                        (255, 255, 128) if angle_name == 'Knee' else \
                            (128, 255, 255) if angle_name == 'Torso' else \
                                (200, 200, 200)

                    cv2.putText(display_frame, angle_text, (text_start_x, current_display_y_pos),
                                display_font_face, display_font_scale * 0.7, angle_color, display_thickness - 1,
                                cv2.LINE_AA)
                    current_display_y_pos += int(line_spacing * 0.7)  # Ensure integer

            # --- Recording Status Indicator ---
            recording_status_text = "RECORDING" if is_recording else "PAUSED"
            recording_status_color = (0, 0, 255) if is_recording else (0, 255, 0)  # Red for Recording, Green for Paused
            # Position this at a fixed, prominent location (e.g., top right or bottom right)
            (text_w, text_h), _ = cv2.getTextSize(recording_status_text, display_font_face, display_font_scale,
                                                 display_thickness)
            status_x = display_frame.shape[1] - text_w - 10  # 10 pixels from right edge
            status_y = 40  # Consistent top position

            cv2.putText(display_frame, recording_status_text, (status_x, status_y),
                        display_font_face, display_font_scale, recording_status_color, display_thickness + 1,
                        cv2.LINE_AA)
            # --- End Recording Status Indicator ---

            # Handle case where no pose is detected at all
            if not results.pose_landmarks:
                no_pose_text = "No Pose Detected!"
                cv2.putText(display_frame, no_pose_text, (text_start_x, 40),
                            display_font_face, display_font_scale * 1.2, (0, 0, 255), display_thickness + 1,
                            cv2.LINE_AA)

            current_display_frames[cam_name] = display_frame # Store for display
            cv2.imshow(f"📷 {cam_name.capitalize()} Camera", display_frame) # Consistent window title for imshow
            # --- End Drawing for Display ---

        # --- Conditional Frame Writing ---
        if is_recording:
            # Pass both original_frames and processed_frames_for_writing
            cam_manager.write_frames(original_frames, processed_frames_for_writing)
        # --- End Conditional Frame Writing ---

        key = cv2.waitKey(1) & 0xFF # Use & 0xFF to ensure consistent key code across systems
        if key == ord("q"):
            print("\n Session ended by user (Quit).")
            break
        elif key == ord("r"):
            if not is_recording:
                is_recording = True
                print(" Recording started!")
            else:
                print(" Already recording.")
        elif key == ord("p"): # Changed 's' to 'p' for PAUSE/RESUME
            is_recording = not is_recording # Toggle recording state
            if is_recording:
                print(" Recording resumed!")
            else:
                print(" Recording paused.")
        elif key == ord("s"): # New 'S' key for STOP current recording session and save
            if is_recording:
                print("\n Stopping current recording session and saving data...")
                # Assuming 'saver.save_all()' and 'cam_manager.release_all()' handles all data and video writers
                # This will break the main loop and proceed to the final save and cleanup.
                # If you need to restart a *new recording session* without restarting the script,
                # the architecture needs more significant changes (e.g., encapsulating the main loop).
                break # Exit the main loop to trigger final saving and cleanup


    cam_manager.release_all()
    saver.save_all()
    cv2.destroyAllWindows()

    # Save summary report
    # Ensure rep_counter.rep_durations and rep_counter.min_rom are handled safely
    durations = rep_counter.rep_durations if hasattr(rep_counter, 'rep_durations') and rep_counter.rep_durations is not None else []
    avg_duration = round(sum(durations) / len(durations), 2) if durations else 0

    rom_threshold_used = rep_counter.min_rom if hasattr(rep_counter, 'min_rom') else "N/A" # Default if not set

    summary = {
        "total_reps": rep_counter.reps,
        "rep_durations_sec": durations,
        "avg_rep_duration_sec": avg_duration,
        "rom_threshold_used": rom_threshold_used
    }

    summary_path = os.path.join(session_folder, "summary.txt")
    with open(summary_path, "w") as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")

    print(f" Summary saved: {summary_path}")
    print("Application exited.")


if __name__ == "__main__":
    main()