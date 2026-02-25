
import cv2
import cv2.aruco as aruco
import numpy as np
import os

# ---------------- USER PARAMETERS ----------------
CAM_INDEX = 0
ARUCO_DICT = aruco.DICT_4X4_50
MARKER_ID = 0
MARKER_SIZE_CM = 5.0       # pmhysical marker side length
MARKER_PIX_SAVE = 800      # marker image pixels
CALIB_FILENAME = "calib.npz"  # optional camera calibration file
# -------------------------------------------------

click_points = []

def generate_marker():
    """Generate and save ArUco marker PNG."""
    aruco_dict = aruco.getPredefinedDictionary(ARUCO_DICT)
    marker = aruco.generateImageMarker(aruco_dict, MARKER_ID, MARKER_PIX_SAVE)
    fname = f"aruco_marker_{MARKER_ID}.png"
    cv2.imwrite(fname, marker)
    print(f"[+] Saved marker: {fname}")
    print(f"    Print it with side = {MARKER_SIZE_CM} cm for measurement reference.")

def load_calibration(fname=CALIB_FILENAME):
    if not os.path.exists(fname):
        return None, None
    data = np.load(fname)
    return data["camera_matrix"], data["dist_coefs"]

def mouse_callback(event, x, y, flags, param):
    global click_points
    if event == cv2.EVENT_LBUTTONDOWN:
        click_points.append((x, y))
        print(f"Clicked point: ({x}, {y})")

def detect_and_measure(cam_index=CAM_INDEX, marker_size_cm=MARKER_SIZE_CM):
    global click_points
    cam = cv2.VideoCapture(cam_index)
    aruco_dict = aruco.getPredefinedDictionary(ARUCO_DICT)
    parameters = aruco.DetectorParameters()
    detector = aruco.ArucoDetector(aruco_dict, parameters)

    cam_mtx, dist = load_calibration()
    if cam_mtx is None:
        print("[!] No calibration file found. Using identity matrix (approx).")
        w = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cam_mtx = np.array([[w, 0, w/2],
                            [0, w, h/2],
                            [0, 0, 1]], dtype=np.float32)
        dist = np.zeros((5, 1))

    cv2.namedWindow("ArUco Detection")
    cv2.setMouseCallback("ArUco Detection", mouse_callback)

    px_per_cm = None
    print("[*] Detection started. Press ESC to quit.")

    while True:
        ret, frame = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, rejected = detector.detectMarkers(gray)

        if ids is not None:
            frame = aruco.drawDetectedMarkers(frame, corners, ids)
            rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
                corners, marker_size_cm, cam_mtx, dist
            )

            # Use first detected marker to compute pixel scale
            c = corners[0][0]
            pix_width = np.linalg.norm(c[0] - c[1])
            px_per_cm = pix_width / marker_size_cm if pix_width > 0 else None

            for i, marker_id in enumerate(ids.flatten()):
                rvec, tvec = rvecs[i][0], tvecs[i][0]
                # Draw 3D axes
                cv2.drawFrameAxes(frame, cam_mtx, dist, rvec, tvec, marker_size_cm * 0.5)
                # Show distance from camera
                dist_cm = np.linalg.norm(tvec)
                text = f"ID:{marker_id} Dist:{dist_cm:.2f}cm"
                cv2.putText(frame, text, (int(c[0][0]), int(c[0][1]) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No marker detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            px_per_cm = None

        # Draw distance between clicked points
        if len(click_points) == 2 and px_per_cm is not None:
            pt1, pt2 = click_points
            cv2.line(frame, pt1, pt2, (255, 0, 0), 2)
            pixel_dist = np.linalg.norm(np.array(pt1) - np.array(pt2))
            real_dist = pixel_dist / px_per_cm
            cv2.putText(frame, f"{real_dist:.2f} cm",
                        (min(pt1[0], pt2[0]), min(pt1[1], pt2[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        cv2.imshow("ArUco Detection", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == 27:  # ESC
            break
        elif k == ord('r'):  # reset points
            click_points = []

    cam.release()
    cv2.destroyAllWindows()

def main():
    print("=== ArUco Measurement Tool ===")
    print("Press 'm' → generate marker PNG")
    print("Press 'd' → detect & measure marker")
    print("Type 'exit' to quit.")
    print("Instructions during detection:")
    print("- Click two points to measure distance (requires marker scale)")
    print("- Press 'r' to reset clicked points")
    print("- Press ESC to exit camera window")

    while True:
        k = input("\nEnter option (m/d/exit): ").strip().lower()
        if k == 'm':
            generate_marker()
        elif k == 'd':
            detect_and_measure()
        elif k == 'exit' or k == 'q':
            break
        else:
            print("Unknown option. Type 'm', 'd', or 'exit'.")

if __name__ == "__main__":
    main()
