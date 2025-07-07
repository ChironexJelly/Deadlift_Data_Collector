import socket
import json
import datetime
import os

# ==== USER SETTINGS ====
# IP_ADDRESS: Use '0.0.0.0' to listen on all available network interfaces.
# This is usually the best option for a server to accept connections from any local IP.
IP_ADDRESS = '0.0.0.0'
PORT = 50000  # This must match the PORT_FOR_STREAM in your main.py
BUFFER_SIZE = 4096  # Size of the buffer for receiving data

# Output file settings
SAVE_TO_FILE = True  # Set to True to save received data to a text file
OUTPUT_DIR = "received_data"  # Directory to save data files


# ========================

def get_timestamp_filename(prefix="data", ext="txt"):
    """Generates a unique filename with timestamp."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}.{ext}"


def main():
    print("--- TCP Data Receiver for Pose Estimation Data ---")
    print(f"Listening on {IP_ADDRESS}:{PORT}")
    print("Waiting for client connection...")

    server_socket = None
    output_file = None
    file_writer = None

    if SAVE_TO_FILE:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        filename = os.path.join(OUTPUT_DIR, get_timestamp_filename("pose_data", "jsonl"))
        try:
            output_file = open(filename, 'a')  # 'a' for append mode, 'w' for write (overwrite)
            file_writer = output_file
            print(f"Received data will be saved to: {filename}")
        except IOError as e:
            print(f"[ERROR] Could not open output file {filename}: {e}")
            SAVE_TO_FILE = False  # Disable saving if file cannot be opened

    try:
        # Create a TCP/IP socket
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

        # Allow the address to be reused immediately after the socket is closed
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        # Bind the socket to the address and port
        server_socket.bind((IP_ADDRESS, PORT))

        # Listen for incoming connections (max 1 client in queue)
        server_socket.listen(1)

        conn = None  # Initialize conn outside the loop

        # Loop to accept new connections if the old one breaks
        while True:
            print("\n[INFO] Waiting for a new connection...")
            conn, addr = server_socket.accept()  # This blocks until a client connects
            print(f"[INFO] Connected by {addr}")

            # Data buffer for handling fragmented messages
            data_buffer = b""

            try:
                while True:
                    # Receive data in chunks
                    data = conn.recv(BUFFER_SIZE)
                    if not data:
                        # Client disconnected
                        print(f"[INFO] Client {addr} disconnected.")
                        break

                    data_buffer += data

                    # Process the buffer line by line
                    # Look for newline delimiter to separate JSON messages
                    while b'\n' in data_buffer:
                        message, data_buffer = data_buffer.split(b'\n', 1)
                        try:
                            # Decode byte string to UTF-8 string and then parse JSON
                            json_data = json.loads(message.decode('utf-8'))

                            # --- Process the received data ---
                            # You can add your data processing logic here.
                            # For now, we'll just print it and optionally save it.

                            # Example of accessing specific data:
                            timestamp = json_data.get('timestamp', 'N/A')
                            angles = json_data.get('angles', {})
                            reps = json_data.get('physics', {}).get('reps', 'N/A')

                            print(
                                f"[{datetime.datetime.fromtimestamp(timestamp).strftime('%H:%M:%S.%f')[:-3]}] Reps: {reps}, Left Elbow: {angles.get('left_elbow', 'N/A')}, Right Hip: {angles.get('right_hip', 'N/A')}")
                            # print(json.dumps(json_data, indent=2)) # Uncomment for full raw data print

                            if SAVE_TO_FILE and file_writer:
                                file_writer.write(json.dumps(json_data) + '\n')
                                # Flush to disk frequently to avoid data loss on crash
                                file_writer.flush()

                        except json.JSONDecodeError as e:
                            print(
                                f"[ERROR] JSON decoding error: {e}. Message: {message.decode('utf-8', errors='ignore')}")
                            # If there's a JSON error, the message might be corrupt.
                            # It's safer to clear the buffer or try to find the next newline
                            # to avoid repeated errors on the same bad data.
                            data_buffer = b""  # Discard corrupted data after error
                        except Exception as e:
                            print(f"[ERROR] An unexpected error occurred while processing data: {e}")
                            data_buffer = b""  # Discard corrupted data

            except ConnectionResetError:
                print(f"[INFO] Client {addr} forcibly closed the connection.")
            except Exception as e:
                print(f"[ERROR] An unexpected error occurred during communication: {e}")
            finally:
                if conn:
                    conn.close()  # Close the client connection
                    print(f"[INFO] Connection with {addr} closed.")
                # Loop will continue to 'while True' and wait for a new client

    except KeyboardInterrupt:
        print("\n[INFO] Server stopped by user (Ctrl+C).")
    except Exception as e:
        print(f"[CRITICAL] Server error: {e}")
    finally:
        if server_socket:
            server_socket.close()  # Close the server socket
            print("[INFO] Server socket closed.")
        if file_writer:
            file_writer.close()
            print("[INFO] Output file closed.")


if __name__ == "__main__":
    main()