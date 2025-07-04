# core/capture_manager.py

import cv2
import os
import time

class MultiCameraCaptureManager:
    def __init__(self, camera_sources: dict, output_folder: str, is_video: bool = False):
        self.camera_sources = camera_sources
        self.output_folder = output_folder
        self.is_video = is_video
        self.captures = {}
        self.video_writers = {}  # For processed footage
        self.raw_video_writers = {} # New: For raw footage

        self._initialize_captures()

    def _initialize_captures(self):
        for cam_name, source in self.camera_sources.items():
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                print(f"Error: Could not open {cam_name} stream from {source}")
                self.captures[cam_name] = None
                continue
            self.captures[cam_name] = cap

            # Get video properties for setting up VideoWriters
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps == 0 and not self.is_video: # Handle webcam case where FPS might be 0 initially
                fps = 30 # Default to 30 FPS for live cameras
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*'XVID') # Codec for AVI output. You can try 'mp4v' for .mp4

            # Initialize VideoWriter for PROCESSED footage
            processed_output_path = os.path.join(self.output_folder, f"{cam_name}_processed_output.avi")
            self.video_writers[cam_name] = cv2.VideoWriter(processed_output_path, fourcc, fps, (width, height))
            if not self.video_writers[cam_name].isOpened():
                print(f"Error: Could not open processed video writer for {cam_name} at {processed_output_path}")

            # New: Initialize VideoWriter for RAW footage
            raw_output_path = os.path.join(self.output_folder, f"{cam_name}_raw_footage.avi")
            self.raw_video_writers[cam_name] = cv2.VideoWriter(raw_output_path, fourcc, fps, (width, height))
            if not self.raw_video_writers[cam_name].isOpened():
                print(f"Error: Could not open raw video writer for {cam_name} at {raw_output_path}")


    def read_all_frames(self) -> dict:
        frames = {}
        for cam_name, cap in self.captures.items():
            if cap:
                ret, frame = cap.read()
                if not ret:
                    frames[cam_name] = None
                else:
                    frames[cam_name] = frame
                    # New: Write raw frame immediately after reading
                    if self.raw_video_writers[cam_name].isOpened():
                        self.raw_video_writers[cam_name].write(frame)
            else:
                frames[cam_name] = None
        return frames

    def write_frames(self, processed_frames: dict):
        # This method is for writing PROCESSED frames
        for cam_name, frame in processed_frames.items():
            if self.video_writers[cam_name].isOpened():
                self.video_writers[cam_name].write(frame)

    def release_all(self):
        for cam_name, cap in self.captures.items():
            if cap:
                cap.release()
        for cam_name, writer in self.video_writers.items():
            if writer:
                writer.release()
        # New: Release raw video writers
        for cam_name, writer in self.raw_video_writers.items():
            if writer:
                writer.release()
        print("Released all camera captures and video writers.")