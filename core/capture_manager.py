import cv2
import os

class MultiCameraCaptureManager:
    """
    Manages capturing frames from multiple camera sources (webcams or video files)
    and writing them to separate raw and processed video files.
    """
    def __init__(self, camera_sources: dict, output_folder: str, is_video: bool = False, target_fps: float = 20.0):
        """
        Initializes the MultiCameraCaptureManager.

        Args:
            camera_sources (dict): A dictionary where keys are camera names (e.g., "front", "side")
                                   and values are camera indices (int) or video file paths (str).
            output_folder (str): The directory where video files will be saved.
            is_video (bool): True if input sources are video files, False if camera streams.
            target_fps (float): The desired FPS for the output video files.
                                This should match the target FPS of your main loop.
        """
        print("\n[DEBUG] MultiCameraCaptureManager: Initializing...")
        self.camera_sources = camera_sources
        self.output_folder = output_folder
        self.is_video = is_video
        self.target_fps = target_fps
        self.caps = {}
        self.raw_video_writers = {}
        self.processed_video_writers = {}

        self._init_captures()
        self._init_video_writers()
        print("[DEBUG] MultiCameraCaptureManager: Initialization complete.")


    def _init_captures(self):
        """
        Initializes cv2.VideoCapture objects for all specified camera sources.
        """
        print("\n--- Initializing Camera Captures ---")
        for cam_name, source in self.camera_sources.items():
            print(f"[DEBUG] Attempting to open {cam_name} camera/video source: '{source}'")
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                print(f"ERROR: Could not open {cam_name} camera/video source '{source}'.")
                self.caps[cam_name] = None
            else:
                self.caps[cam_name] = cap
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps_cap = cap.get(cv2.CAP_PROP_FPS) # Get camera reported FPS for info
                print(f"SUCCESS: {cam_name.capitalize()} camera/video '{source}' opened. Resolution: {width}x{height}, Camera FPS: {fps_cap:.1f}")

    def _init_video_writers(self):
        """
        Initializes cv2.VideoWriter objects for both raw and processed video streams.
        Ensures codecs, frame rates, and resolutions are correctly set.
        """
        print("\n--- Initializing Video Writers ---")
        # --- CHANGE STARTS HERE ---
        # Set FOURCC to 0 for uncompressed AVI.
        # This will result in very large files!
        VIDEO_FOURCC_CODE = 0
        VIDEO_EXTENSION = '.avi' # AVI is typically used for uncompressed streams
        # --- CHANGE ENDS HERE ---

        for cam_name, cap in self.caps.items():
            if cap is None or not cap.isOpened():
                print(f"[DEBUG] Skipping video writer initialization for '{cam_name}' (capture not opened).")
                continue

            # Use the specified target_fps for the video writers
            fps_for_writer = self.target_fps
            print(f"INFO: Using target_fps of {fps_for_writer:.1f} for video writers.")

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            if width <= 0 or height <= 0:
                print(f"ERROR: Invalid frame dimensions ({width}x{height}) obtained from {cam_name}. Cannot initialize video writer.")
                self.raw_video_writers[cam_name] = None
                self.processed_video_writers[cam_name] = None
                continue

            # --- For Raw Video ---
            raw_output_path = os.path.join(self.output_folder, f'{cam_name}_raw_video{VIDEO_EXTENSION}')
            print(f"[DEBUG] Attempting to initialize RAW video writer for {cam_name} at '{raw_output_path}' with FOURCC 'Uncompressed', FPS: {fps_for_writer:.1f}, Resolution: {width}x{height}")
            raw_writer = cv2.VideoWriter(raw_output_path, VIDEO_FOURCC_CODE, fps_for_writer, (width, height))
            if not raw_writer.isOpened():
                print(f"ERROR: Could not create RAW video writer for {cam_name} at '{raw_output_path}'.")
                print("       Possible reasons: Codec '0' not supported by your OpenCV/FFmpeg build for uncompressed, insufficient permissions, disk full.")
                self.raw_video_writers[cam_name] = None
            else:
                self.raw_video_writers[cam_name] = raw_writer
                print(f"SUCCESS: RAW video writer initialized for {cam_name} at '{raw_output_path}' ({width}x{height} @ {fps_for_writer:.1f} FPS) using Uncompressed") # Changed text here

            # --- For Processed Video (with overlays) ---
            processed_output_path = os.path.join(self.output_folder, f'{cam_name}_processed_video{VIDEO_EXTENSION}')
            print(f"[DEBUG] Attempting to initialize PROCESSED video writer for {cam_name} at '{processed_output_path}' with FOURCC 'Uncompressed', FPS: {fps_for_writer:.1f}, Resolution: {width}x{height}")
            processed_writer = cv2.VideoWriter(processed_output_path, VIDEO_FOURCC_CODE, fps_for_writer, (width, height))
            if not processed_writer.isOpened():
                print(f"ERROR: Could not create PROCESSED video writer for {cam_name} at '{processed_output_path}'.")
                print("       Possible reasons: Codec '0' not supported by your OpenCV/FFmpeg build for uncompressed, insufficient permissions, disk full.")
                self.processed_video_writers[cam_name] = None
            else:
                self.processed_video_writers[cam_name] = processed_writer
                print(f"SUCCESS: PROCESSED video writer initialized for {cam_name} at '{processed_output_path}' ({width}x{height} @ {fps_for_writer:.1f} FPS) using Uncompressed") # Changed text here
        print("--- Video Writer Initialization Complete ---\n")

    def _VIDEO_FOURCC_to_string(self, fourcc_int):
        """Helper to convert FourCC integer back to string for printing.
           Special handling for 0 (uncompressed)."""
        if fourcc_int == 0:
            return "Uncompressed"
        return "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)])

    def read_all_frames(self) -> dict:
        frames = {}
        for cam_name, cap in self.caps.items():
            if cap and cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    frames[cam_name] = frame
                else:
                    frames[cam_name] = None
                    print(f"[DEBUG] No frame read (ret=False) from {cam_name}. Stream might have ended or error occurred.")
            else:
                frames[cam_name] = None
                print(f"[DEBUG] Capture for {cam_name} not opened or unavailable when trying to read.")
        return frames

    def write_frames(self, raw_frames: dict, processed_frames: dict):
        for cam_name, writer in self.raw_video_writers.items():
            if writer:
                frame_to_write = raw_frames.get(cam_name)
                if frame_to_write is not None:
                    if frame_to_write.shape[0] > 0 and frame_to_write.shape[1] > 0:
                        try:
                            writer.write(frame_to_write)
                        except Exception as e:
                            print(f"ERROR: Failed to write RAW frame for {cam_name} to disk: {e}")
                    else:
                        print(f"WARNING: RAW frame for {cam_name} has invalid dimensions ({frame_to_write.shape[0]}x{frame_to_write.shape[1]}). Not writing.")
                else:
                    print(f"WARNING: RAW frame for {cam_name} is None. Not writing.")

        for cam_name, writer in self.processed_video_writers.items():
            if writer:
                frame_to_write = processed_frames.get(cam_name)
                if frame_to_write is not None:
                    if frame_to_write.shape[0] > 0 and frame_to_write.shape[1] > 0:
                        try:
                            writer.write(frame_to_write)
                        except Exception as e:
                            print(f"ERROR: Failed to write PROCESSED frame for {cam_name} to disk: {e}")
                    else:
                        print(f"WARNING: PROCESSED frame for {cam_name} has invalid dimensions ({frame_to_write.shape[0]}x{frame_to_write.shape[1]}). Not writing.")
                else:
                    print(f"WARNING: PROCESSED frame for {cam_name} is None. Not writing.")


    def release_all(self):
        print("\n--- Releasing Resources ---")
        print("[DEBUG] Initiating release of camera captures...")
        for cam_name, cap in self.caps.items():
            if cap:
                try:
                    cap.release()
                    print(f"SUCCESS: Released camera capture for {cam_name}.")
                except Exception as e:
                    print(f"ERROR: Failed to release camera capture for {cam_name}: {e}")
            else:
                print(f"[DEBUG] Camera capture for {cam_name} was not initialized or already released.")

        print("[DEBUG] Initiating release of RAW video writers...")
        for cam_name, writer in self.raw_video_writers.items():
            if writer:
                try:
                    writer.release()
                    print(f"SUCCESS: Released RAW video writer for {cam_name}.")
                except Exception as e:
                    print(f"ERROR: Failed to release RAW video writer for {cam_name}: {e}")
            else:
                print(f"[DEBUG] RAW video writer for {cam_name} was not initialized or already released.")

        print("[DEBUG] Initiating release of PROCESSED video writers...")
        for cam_name, writer in self.processed_video_writers.items():
            if writer:
                try:
                    writer.release()
                    print(f"SUCCESS: Released PROCESSED video writer for {cam_name}.")
                except Exception as e:
                    print(f"ERROR: Failed to release PROCESSED video writer for {cam_name}: {e}")
            else:
                print(f"[DEBUG] PROCESSED video writer for {cam_name} was not initialized or already released.")

        print("--- All camera captures and video writers released. ---\n")