import time
from datetime import datetime
import numpy as np
import cv2
import os
import argparse

from camera.wrapper_manta import AVTManta
from vmbpy import PixelFormat
from utils.make_hdr import make_hdr


CAM1_ID = "DEV_000F314D79D1"
CAM2_ID = "DEV_000F314D6A0E"

parser = argparse.ArgumentParser()
group = parser.add_mutually_exclusive_group()
group.add_argument("--cam1", action="store_true", help="Use cam1 (default)")
group.add_argument("--cam2", action="store_true", help="Use cam2")
args = parser.parse_args()

cam_id = CAM2_ID if args.cam2 else CAM1_ID
print(f"[INFO] Using camera id: {cam_id}")

cam = AVTManta(cam_id)
cam.set_pixel_format(PixelFormat.Mono8)
cam.set_fps(9)
cam.set_gain_auto("Off")
cam.set_gain_db(20.0)
cam.set_white_balance_auto("Off")
cam.set_exposure_auto("Off")
cam.set_exposure_time_us(8000)

img = cam.get_frame()
print("shape:", img.shape, "dtype:", img.dtype, "min:", img.min(), "max:", img.max())
print("    pixel format:", cam.get_pixel_format())
print("    fps:", cam.get_fps())
print("    exposure:", cam.get_exposure_time_us(), "us")


# ----------------------------
# HDR helpers
# ----------------------------
def get_exposure_interval(ideal_exposure, num_steps=7, ratio=8):
    min_exp = max(100, ideal_exposure / ratio)
    max_exp = min(1_000_000, ideal_exposure * ratio)
    exposures = [int(e) for e in np.geomspace(min_exp, max_exp, num_steps)]
    print(f"Exposure interval (us): {exposures}")
    return exposures


def capture_hdr(output_folder_path=None):
    cam.set_pixel_format(PixelFormat.BayerRG12)
    cam.set_exposure_auto("Off")

    base_exposure = cam.get_exposure_time_us()
    exposures = get_exposure_interval(base_exposure)
    capture_time = time.time()
    real_exposures = []
    frames = []

    for exp in exposures:
        cam.set_exposure_time_us(exp)
        time.sleep(0.1)
        for _ in range(10):
            cur_exp = cam.get_exposure_time_us()
            if abs(cur_exp - exp) / exp < 0.1:
                break
            time.sleep(0.01)
        real_exposures.append(cur_exp)

        frame = cam.get_frame()
        frames.append(frame)
        print(f"  exposure: {cur_exp:.0f} us, shape: {frame.shape}")

    cam.set_pixel_format(PixelFormat.Mono8)
    cam.set_exposure_time_us(base_exposure)

    frames_stack = np.stack(frames, axis=-1)   # (H, W, N)
    real_exposures = np.array(real_exposures)

    if output_folder_path is not None:
        os.makedirs(output_folder_path, exist_ok=True)
        timestamp_str = time.strftime('%Y%m%d_%H%M%S', time.localtime(capture_time))

        # Save raw multi-exposure stack
        np.savez(os.path.join(output_folder_path, f'hdr_raw_{timestamp_str}.npz'),
                 frames=frames_stack, exposures=real_exposures)

        # Save individual debayered previews
        for frame, cur_exp in zip(frames, real_exposures):
            frame_color = cv2.cvtColor(frame, cv2.COLOR_BayerRG2RGB)
            frame_8bit = np.clip(frame_color / 16, 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(output_folder_path, f'vis_exp{cur_exp/1000:.2f}ms_{timestamp_str}.png'), frame_8bit)

        # HDR synthesis
        print("Synthesizing HDR...")
        hdr, ldr = make_hdr(frames_stack, real_exposures)
        cv2.imwrite(os.path.join(output_folder_path, f'hdr_ldr_{timestamp_str}.png'), ldr)
        cv2.imwrite(os.path.join(output_folder_path, f'hdr_radiance_{timestamp_str}.hdr'), hdr)
        print(f"  HDR saved: hdr_ldr_{timestamp_str}.png, hdr_radiance_{timestamp_str}.hdr")

    return capture_time, real_exposures


# ----------------------------
# Single + HDR capture
# ----------------------------
def capture_images(output_folder=None):
    if output_folder is None:
        output_folder = os.path.join('results', time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(output_folder, exist_ok=True)

    print("Capturing image")
    cam.set_pixel_format(PixelFormat.BayerRG12)
    vis_exposure = cam.get_exposure_time_us()
    vis_img = cam.get_frame()
    cam.set_pixel_format(PixelFormat.Mono8)

    vis_tstamp = time.time()
    timestamp_str = time.strftime('%Y%m%d_%H%M%S', time.localtime(vis_tstamp))
    np.save(os.path.join(output_folder, f'vis_{timestamp_str}_exp{vis_exposure/1000:.2f}ms_raw.npy'), vis_img)
    vis_img_color = cv2.cvtColor(vis_img, cv2.COLOR_BayerRG2RGB)
    vis_img_8bit = np.clip(vis_img_color / 4095.0 * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_folder, f'vis_{timestamp_str}_exp{vis_exposure/1000:.2f}ms.png'), vis_img_8bit)

    print("Capturing HDR images")
    capture_hdr(output_folder)

    print(f"Saved to {output_folder}")
    return output_folder


# ----------------------------
# Live view
# ----------------------------
ENABLE_VIS = False
cv2.namedWindow('Manta', cv2.WINDOW_NORMAL)

print("Controls:")
print("  'i' - capture images (single + HDR)")
print("  't' - toggle text display")
print("  'q' - quit")
print("  '2' - toggle camera on/off")
print("  '3' - halve exposure")
print("  '4' - double exposure")
print("  '5' - reset exposure to 8000 us")
print("  '6' - toggle pixelformat Mono8 / BayerRG8")
print(f"Current: {'ON' if ENABLE_VIS else 'OFF'}")

time_start = None
time_last = None
effective_FPS = None
vis_exposure_time = None
display_text = True
vis_cam_pixelformat = "Mono8"
output_folder = os.path.join('results', time.strftime('%Y%m%d_%H%M%S'))

while True:
    time_last = time_start
    if time_start is not None and time_last is not None:
        time_start = time.time()
        effective_FPS = 1 / (time_start - time_last)
    if time_start is None:
        time_start = time.time()

    vis_img = None

    if ENABLE_VIS:
        try:
            if vis_exposure_time is not None:
                cam.set_exposure_auto("Off")
                cam.set_exposure_time_us(vis_exposure_time)
            else:
                cam.set_exposure_auto("Off")
                cam.set_exposure_time_us(8000)
            vis_img = cam.get_frame()
            if vis_cam_pixelformat == "BayerRG8":
                vis_img = cv2.cvtColor(vis_img, cv2.COLOR_BayerRG2RGB)
        except Exception as e:
            print(f"Capture failed: {e}")

    if vis_img is not None:
        vis_img_display = vis_img
        vis_status = f"VIS: max {np.max(vis_img)}, min {np.min(vis_img)}, mean {np.mean(vis_img):.1f}"
    else:
        vis_img_display = np.zeros((480, 640, 3), dtype=np.uint8)
        vis_status = "VIS: OFF"

    if len(vis_img_display.shape) == 2:
        vis_img_display = cv2.cvtColor(vis_img_display, cv2.COLOR_GRAY2RGB)

    display_img = vis_img_display.copy()

    if display_text:
        font = cv2.FONT_HERSHEY_SIMPLEX
        if effective_FPS is not None:
            cv2.putText(display_img, f'FPS: {effective_FPS:.2f}', (10, 30), font, 0.7, (255, 255, 255), 2)
        cv2.putText(display_img, vis_status, (10, 60), font, 0.7, (255, 255, 255), 2)
        try:
            cv2.putText(display_img, f'Exposure: {cam.get_exposure_time_us()/1000:.2f}ms', (10, 90), font, 0.7, (255, 255, 255), 2)
        except Exception:
            pass

    cv2.imshow('Manta', display_img)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('2'):
        ENABLE_VIS = not ENABLE_VIS
        print(f"Camera: {'ON' if ENABLE_VIS else 'OFF'}")
    elif key == ord('3'):
        vis_exposure_time = cam.get_exposure_time_us() / 2
    elif key == ord('4'):
        vis_exposure_time = cam.get_exposure_time_us() * 2
    elif key == ord('5'):
        vis_exposure_time = None
        cam.set_exposure_auto("Off")
        cam.set_exposure_time_us(8000)
    elif key == ord('6'):
        vis_cam_pixelformat = "BayerRG8" if vis_cam_pixelformat == "Mono8" else "Mono8"
        print(f"Pixelformat: {vis_cam_pixelformat}")
        cam.set_pixel_format(PixelFormat.BayerRG8 if vis_cam_pixelformat == "BayerRG8" else PixelFormat.Mono8)
    elif key == ord('t'):
        display_text = not display_text
    elif key == ord('i'):
        try:
            output_folder = os.path.join('results', datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            output_folder = capture_images(output_folder)

            font = cv2.FONT_HERSHEY_SIMPLEX
            completion_text = "Capture Complete!"
            text_size = cv2.getTextSize(completion_text, font, 1, 2)[0]
            text_x = (display_img.shape[1] - text_size[0]) // 2
            text_y = (display_img.shape[0] + text_size[1]) // 2
            overlay = display_img.copy()
            cv2.rectangle(overlay, (0, 0), (display_img.shape[1], display_img.shape[0]), (0, 0, 0), -1)
            display_img2 = cv2.addWeighted(overlay, 0.5, display_img, 0.5, 0)
            cv2.putText(display_img2, completion_text, (text_x, text_y), font, 1, (255, 255, 255), 2)
            cv2.imshow('Manta', display_img2)
            cv2.waitKey(1000)
        except Exception as e:
            print(f"Error: {e}")

cv2.destroyAllWindows()
