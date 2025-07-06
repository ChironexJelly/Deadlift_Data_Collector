import os
import cv2
import time
import sys

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

from core.capture_manager import MultiCameraCaptureManager
from core.holistic_processor import HolisticTracker
from core.joint_angles import get_joint_angles
from core.rep_counter import RepCounter
from core.physics_engine import PhysicsEngine
from core.data_saver import DataSaver
from utils.file_namer import generate_session_folder
from utils.uuid_generator import generate_human_session_id


def main():
    print("=== PLEASE NOTE: After saving the session, manually check the 'recordings' folder for all video files. ===")
    print("--- Deadlift Multi-Camera Capture & Analysis ---")
    print("Instructions:")
    print("  Press 'R' (Record) to START a new recording session.")
    print("  Press 'P' (Pause/Play) to PAUSE/RESUME writing frames and data to files.")
    print("  Press 'S' (Stop) to STOP the current recording, save files, and exit.")
    print("  Press 'Q' (Quit) to EXIT the application immediately without saving current recording data.")

    lifter_name = input("👤 Lifter's name: ").strip()
    if not lifter_name:
        lifter_name = "UnknownLifter"
        print(f"No name entered, using default: '{lifter_name}'")

    session_id = generate_human_session_id(lifter_name)
    session_folder = generate_session_folder("recordings", lifter_name, session_id)
    os.makedirs(session_folder, exist_ok=True)
    print(f"\nSession data will be saved to: {session_folder}")

    print("\n Input source type:")
    print("1. Camera stream (default)")
    print("2. Video file(s)")
    choice = input("Select input [1/2]: ").strip()

    camera_sources = {}
    is_video_input = False

    if choice == "2":
        print("\n=== VIDEO FILE MODE SELECTED ===")
        cam_front_path = input(" Path to FRONT video file (leave empty for default): ").strip()
        cam_side_path = input(" Path to SIDE video file (leave empty for default): ").strip()

        default_front_video = "Training_data/Incline Dumbbell Chest Press (45 degree).mp4"
        default_side_video = "Training_data/Incline Dumbbell Chest Press (45 degree).mp4"

        front_source = cam_front_path if cam_front_path else default_front_video
        side_source = cam_side_path if cam_side_path else default_side_video

        if not os.path.exists(front_source):
            print(f"WARNING: Front video file not found at: '{front_source}'. Attempting to use default.")
            front_source = default_front_video
            if not os.path.exists(front_source):
                print(f"CRITICAL: Default front video '{default_front_video}' also not found. Exiting.")
                return

        if not os.path.exists(side_source):
            print(f"WARNING: Side video file not found at: '{side_source}'. Attempting to use default.")
            side_source = default_side_video
            if not os.path.exists(side_source):
                print(f"CRITICAL: Default side video '{default_side_video}' also not found. Exiting.")
                return

        camera_sources = {
            "front": front_source,
            "side": side_source
        }
        is_video_input = True
    else:
        print("\n=== LIVE CAMERA MODE SELECTED ===")
        camera_sources = {
            "front": 0,
            "side": 1,
        }
        is_video_input = False

    # Define the target FPS for your *output video* and *processing loop*.
    # Adjust this value based on your system's performance.
    # Typical values for real-time human pose estimation might be 10, 15, or 20 FPS.
    TARGET_RECORDING_FPS = 15.0 # <--- IMPORTANT: Adjust this value!

    # Initialize cam_manager with the TARGET_RECORDING_FPS
    cam_manager = MultiCameraCaptureManager(camera_sources, session_folder,
                                            is_video=is_video_input,
                                            target_fps=TARGET_RECORDING_FPS) # <--- Pass target_fps here

    if not any(cam_manager.caps.values()):
        print("CRITICAL: No cameras opened successfully. Exiting application.")
        cam_manager.release_all()
        cv2.destroyAllWindows()
        return

    holistic = HolisticTracker()
    rep_counter = RepCounter(output_folder=session_folder)

    physics = PhysicsEngine(user_height_m=1.80, bar_weight_kg=100)
    saver = DataSaver(session_folder)

    scale_calibrated = False

    display_width = 720
    display_height = 1080

    window_positions = {
        "front": (50, 50),
        "side": (display_width + 100, 50)
    }

    for cam_name in camera_sources.keys():
        window_name = f"📷 {cam_name.capitalize()} Camera"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, display_width, display_height)
        cv2.moveWindow(window_name, window_positions[cam_name][0], window_positions[cam_name][1])

    is_recording = False
    print("\n--- Starting Main Capture Loop ---")
    frame_count = 0
    recorded_frame_count = 0

    # FPS Calculation Variables for live display
    start_time_display = time.time()
    display_fps = 0

    # For controlling loop speed
    frame_time_target = 1.0 / TARGET_RECORDING_FPS # Time each frame should take in seconds

    try:
        while True:
            loop_start_time = time.time() # Mark the beginning of the loop iteration

            frame_count += 1
            current_time_display = time.time()
            elapsed_time_display = current_time_display - start_time_display

            if elapsed_time_display > 1.0:
                display_fps = frame_count / elapsed_time_display
                start_time_display = current_time_display
                frame_count = 0

            original_frames = cam_manager.read_all_frames()

            if any(f is None for f in original_frames.values()):
                print("\n[DEBUG] One or more input streams ended or became unavailable. Exiting loop.")
                break

            processed_frames_for_writing = {}

            for cam_name, frame in original_frames.items():
                if frame is None:
                    continue

                results = holistic.process(frame)

                if not scale_calibrated:
                    if frame.shape[0] > 0 and frame.shape[1] > 0:
                        physics.calibrate_scale(frame.shape[0])
                        scale_calibrated = True
                        print(f"[DEBUG] Physics engine scale calibrated with frame height: {frame.shape[0]}")
                    else:
                        print(f"WARNING: Cannot calibrate physics engine, invalid frame dimensions for {cam_name}: {frame.shape}")

                processed_frame_for_save = frame.copy()
                processed_frame_for_save = holistic.draw_landmarks(processed_frame_for_save, results)
                processed_frames_for_writing[cam_name] = processed_frame_for_save

                display_frame = cv2.resize(processed_frame_for_save, (display_width, display_height),
                                           interpolation=cv2.INTER_AREA)

                display_font_face = cv2.FONT_HERSHEY_SIMPLEX
                display_font_scale = 0.8
                display_thickness = 2
                text_start_x = 10
                line_spacing = 30
                current_display_y_pos = 40

                current_reps = rep_counter.reps
                current_physics_data = None
                current_angles_display = {}

                lm = None
                if results.pose_landmarks:
                    lm = results.pose_landmarks.landmark

                    angles = get_joint_angles(lm, frame.shape, frame)
                    rep_counter.update(angles)

                    if 'hip_angle' in angles: current_angles_display['Hip'] = angles['hip_angle']
                    if 'knee_angle' in angles: current_angles_display['Knee'] = angles['knee_angle']
                    if 'torso_angle' in angles: current_angles_display['Torso'] = angles['torso_angle']

                    if lm and lm[15] and lm[16]:
                        bar_y = int((lm[15].y + lm[16].y) / 2 * frame.shape[0])
                        current_physics_data = physics.update_bar_position(bar_y)

                        saver.append_joint_angles(cam_name, angles)
                        saver.append_physics_data(cam_name, current_physics_data)
                    else:
                        current_physics_data = None
                else:
                    current_physics_data = None

                setup_val = rep_counter.min_rom if hasattr(rep_counter, 'min_rom') else "N/A"
                cam_res_text = f"Cam Reso: {display_frame.shape[1]}x{display_frame.shape[0]}"

                reps_text = f"Reps: {current_reps}"
                cv2.putText(display_frame, reps_text, (text_start_x, current_display_y_pos), display_font_face, display_font_scale, (0, 255, 255), display_thickness, cv2.LINE_AA)
                current_display_y_pos += line_spacing

                if current_physics_data:
                    power_text = f"Power: {current_physics_data['power_w']:.1f}W"
                    cv2.putText(display_frame, power_text, (text_start_x, current_display_y_pos), display_font_face, display_font_scale, (255, 255, 0), display_thickness, cv2.LINE_AA)
                else:
                    power_text = "Power: N/A"
                    cv2.putText(display_frame, power_text, (text_start_x, current_display_y_pos), display_font_face, display_font_scale, (255, 255, 255), display_thickness, cv2.LINE_AA)
                current_display_y_pos += line_spacing

                setup_text = f"Setup ROM: {setup_val}"
                cv2.putText(display_frame, setup_text, (text_start_x, current_display_y_pos), display_font_face, display_font_scale, (0, 255, 128), display_thickness, cv2.LINE_AA)
                current_display_y_pos += line_spacing

                cv2.putText(display_frame, cam_res_text, (text_start_x, current_display_y_pos), display_font_face, display_font_scale, (0, 165, 255), display_thickness, cv2.LINE_AA)
                current_display_y_pos += line_spacing

                if current_angles_display:
                    cv2.putText(display_frame, "--- Angles ---", (text_start_y, current_display_y_pos), display_font_face, display_font_scale * 0.9, (200, 200, 200), display_thickness, cv2.LINE_AA)
                    current_display_y_pos += int(line_spacing * 0.8)

                    for angle_name, angle_val in sorted(current_angles_display.items()):
                        angle_text = f"{angle_name}: {angle_val:.1f} deg"
                        angle_color = (255, 128, 255) if angle_name == 'Hip' else \
                                      (255, 255, 128) if angle_name == 'Knee' else \
                                      (128, 255, 255) if angle_name == 'Torso' else \
                                      (200, 200, 200)

                        cv2.putText(display_frame, angle_text, (text_start_x, current_display_y_pos), display_font_face, display_font_scale * 0.7, angle_color, display_thickness - 1, cv2.LINE_AA)
                        current_display_y_pos += int(line_spacing * 0.7)

                recording_status_text = "RECORDING" if is_recording else "PAUSED"
                recording_status_color = (0, 0, 255) if is_recording else (0, 255, 0)
                (text_w, text_h), _ = cv2.getTextSize(recording_status_text, display_font_face, display_font_scale, display_thickness)
                status_x = display_frame.shape[1] - text_w - 10
                status_y = 40

                cv2.putText(display_frame, recording_status_text, (status_x, status_y),
                            display_font_face, display_font_scale, recording_status_color, display_thickness + 1, cv2.LINE_AA)

                fps_text = f"Live FPS: {display_fps:.1f}"
                cv2.putText(display_frame, fps_text, (text_start_x, display_frame.shape[0] - 20),
                            display_font_face, display_font_scale, (0, 255, 0), display_thickness, cv2.LINE_AA)

                if not results.pose_landmarks:
                    no_pose_text = "No Pose Detected!"
                    cv2.putText(display_frame, no_pose_text, (text_start_x, display_frame.shape[0] // 2),
                                display_font_face, display_font_scale * 1.5, (0, 0, 255), display_thickness + 2, cv2.LINE_AA)

                cv2.imshow(f"📷 {cam_name.capitalize()} Camera", display_frame)

            if is_recording:
                for cam_name, frame in original_frames.items():
                    if frame is not None and (frame.shape[0] == 0 or frame.shape[1] == 0):
                        print(f"WARNING: Camera {cam_name} returned empty/invalid original frame (shape: {frame.shape}) for writing.")
                for cam_name, frame in processed_frames_for_writing.items():
                    if frame is not None and (frame.shape[0] == 0 or frame.shape[1] == 0):
                        print(f"WARNING: Camera {cam_name} returned empty/invalid processed frame (shape: {frame.shape}) for writing.")

                cam_manager.write_frames(original_frames, processed_frames_for_writing)
                recorded_frame_count += 1

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("\n[DEBUG] 'Q' key pressed. Exiting loop (no full save).")
                break
            elif key == ord("r"):
                if not is_recording:
                    is_recording = True
                    print(">>> Recording started! (Press 'P' to pause, 'S' to stop and save)")
                else:
                    print(">>> Already recording. Press 'P' to pause.")
            elif key == ord("p"):
                is_recording = not is_recording
                if is_recording:
                    print(">>> Recording resumed!")
                else:
                    print(">>> Recording paused.")
            elif key == ord("s"):
                if is_recording:
                    print("\n>>> 'S' key pressed. Stopping current recording session and saving all data...")
                    break
                else:
                    print(">>> Not currently recording. Press 'R' to start recording.")

            # --- Enforce Target FPS ---
            loop_end_time = time.time()
            time_taken = loop_end_time - loop_start_time
            if time_taken < frame_time_target:
                time_to_sleep = frame_time_target - time_taken
                time.sleep(time_to_sleep)
            else:
                # print(f"WARNING: Loop took too long ({time_taken:.3f}s) to meet {TARGET_RECORDING_FPS:.1f} FPS target ({frame_time_target:.3f}s per frame).")
                pass # Don't sleep if already behind schedule
            # --- End Enforce Target FPS ---

    except Exception as e:
        print(f"\nCRITICAL ERROR in main loop: {e}")
        import traceback
        traceback.print_exc()

    finally:
        print("\n[DEBUG] Main loop finished. Initiating final cleanup operations.")
        cam_manager.release_all()
        saver.save_all()
        cv2.destroyAllWindows()

        durations = rep_counter.rep_durations if hasattr(rep_counter, 'rep_durations') and rep_counter.rep_durations is not None else []
        avg_duration = round(sum(durations) / len(durations), 2) if durations else 0
        rom_threshold_used = rep_counter.min_rom if hasattr(rep_counter, 'min_rom') else "N/A"

        summary = {
            "total_reps": rep_counter.reps,
            "rep_durations_sec": durations,
            "avg_rep_duration_sec": avg_duration,
            "rom_threshold_used": rom_threshold_used,
            "lifter_name": lifter_name,
            "session_id": session_id,
            "session_folder": session_folder,
            "recorded_frames_count": recorded_frame_count,
            "average_processing_fps": f"{display_fps:.1f} (approx)", # This will be the FPS observed *before* exit
            "target_recording_fps": TARGET_RECORDING_FPS # Add target FPS to summary for verification
        }

        summary_path = os.path.join(session_folder, "summary.txt")
        try:
            with open(summary_path, "w") as f:
                for k, v in summary.items():
                    f.write(f"{k}: {v}\n")
            print(f" Summary saved to: {summary_path}")
        except IOError as e:
            print(f"ERROR: Could not save summary file: {e}")

        print("\n--- Application exited. ---")


if __name__ == "__main__":
    main()