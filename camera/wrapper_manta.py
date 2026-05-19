import numpy as np
from vmbpy import VmbSystem, FrameStatus, PixelFormat
from typing import Optional


class AVTManta:
    """
    Allied Vision Manta G-1236C wrapper using Vimba X (vmbpy).
    Covers: connect, ROI, pixel format, FPS, exposure (manual/auto), gain (manual/auto),
    white balance (auto), single-frame/grab-loop acquisition.
    """

    def __init__(self, camera_id: Optional[str] = None):
        self._vmb = VmbSystem.get_instance()
        self._vmb.__enter__()                     # enter context
        cams = self._vmb.get_all_cameras()
        if not cams:
            raise RuntimeError("No Allied Vision cameras found.")
        self.cam = None
        # Pick by ID if given (serial/IP), else first
        if camera_id:
            for c in cams:
                if c.get_id() == camera_id:
                    self.cam = c
                    break
            if self.cam is None:
                raise RuntimeError(f"Camera {camera_id} not found. Available: {[c.get_id() for c in cams]}")
        else:
            self.cam = cams[0]
        print("Camera ID:", self.cam.get_id())

        # Open camera
        self.cam.__enter__()

        # Recommended TL stream settings for GigE Vision
        try:
            tl = self.cam.get_tl_stream()
            # Negotiate MTU/packet size & enable resends (GigE best practice)
            tl.StreamAutoNegotiatePacketSize.set(True)
            tl.StreamPacketResendEnable.set(True)
        except Exception:
            pass  # not all transports expose TL features the same way

        # Default to continuous acquisition, no trigger
        self._set_if_exists("TriggerSelector", "FrameStart")
        self._set_if_exists("TriggerMode", "Off")  # "On" means external/soft triggering
        self._streaming = False

    # ---------------- Utility ----------------
    def close(self):
        if self._streaming:
            self.stop()
        if hasattr(self, "cam") and self.cam is not None:
            self.cam.__exit__(None, None, None)
        if hasattr(self, "_vmb") and self._vmb is not None:
            self._vmb.__exit__(None, None, None)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _set_if_exists(self, feature_name, value):
        try:
            feat = getattr(self.cam, feature_name)
            # Handle enums/integers/floats/booleans transparently
            if hasattr(feat, "set"):
                feat.set(value)
            else:
                setattr(self.cam, feature_name, value)
        except Exception:
            # Feature may not exist on every model/firmware
            print(f"Feature {feature_name} not found on {self.cam.get_id()}")
            pass

    # --------------- Core camera config ---------------
    def set_pixel_format(self, pf = PixelFormat.BayerRG12):
        """PixelFormat.Mono8, PixelFormat.BayerRG8, PixelFormat.BayerRG12, PixelFormat.BayerRG12Packed"""
        self.cam.set_pixel_format(pf)
        print(f"PixelFormat set to {pf}")

    def get_pixel_formats(self):
        return self.cam.get_pixel_formats()
    
    def get_pixel_format(self):
        return self.cam.get_pixel_format()

    # --------------- FPS / acquisition rate ---------------
    def set_fps(self, fps: Optional[float]):
        """
        Set desired FPS if supported by camera/transport/exposure constraints.
        If fps is None -> disable fixed frame rate (camera will run as fast as exposure/network allow).
        """
        # Enable frame rate control if available
        try:
            if fps is None:
                self._set_if_exists("AcquisitionFrameRateEnable", False)
            else:
                self._set_if_exists("AcquisitionFrameRateEnable", True)
                # Some cameras expose AcquisitionFrameRate or AcquisitionFrameRateAbs
                if hasattr(self.cam, "AcquisitionFrameRate"):
                    self.cam.AcquisitionFrameRate.set(float(fps))
                else:
                    self.cam.get_feature_by_name("AcquisitionFrameRateAbs").set(float(fps))
            print(f"FPS set to {fps}")
        except Exception as e:
            raise RuntimeError(f"Failed to set FPS: {e}")

    def get_fps(self):
        if hasattr(self.cam, "AcquisitionFrameRate"):
            return self.cam.AcquisitionFrameRate.get()
        else:
            return self.cam.get_feature_by_name("AcquisitionFrameRateAbs").get()

    # --------------- Exposure ---------------
    def set_exposure_auto(self, mode: str = "Continuous"):
        """
        mode in {'Off','Once','Continuous'}
        """
        self._set_if_exists("ExposureAuto", mode)

    def set_exposure_time_us(self, exposure_us: float):
        """Manual exposure in microseconds; disables auto."""
        self._set_if_exists("ExposureAuto", "Off")
        # Vimba X typically uses ExposureTime in microseconds
        if hasattr(self.cam, "ExposureTime"):
            self.cam.ExposureTime.set(float(exposure_us))
        else:
            # Legacy naming on some models
            self.cam.get_feature_by_name("ExposureTimeAbs").set(float(exposure_us))

    def get_exposure_auto(self):
        if hasattr(self.cam, "ExposureAuto"):
            return self.cam.ExposureAuto.get()
        else:
            return self.cam.get_feature_by_name("ExposureAuto").get()   

    def get_exposure_time_us(self):
        if hasattr(self.cam, "ExposureTime"):
            return self.cam.ExposureTime.get()
        else:
            return self.cam.get_feature_by_name("ExposureTimeAbs").get()

    # --------------- Gain ---------------
    def set_gain_auto(self, mode: str = "Continuous"):
        """mode in {'Off','Once','Continuous'}"""
        self._set_if_exists("GainAuto", mode)
        print(f"GainAuto set to {mode}")

    def set_gain_db(self, gain_db: float):
        """Manual gain in dB; disables auto."""
        self._set_if_exists("GainAuto", "Off")
        if hasattr(self.cam, "Gain"):
            self.cam.Gain.set(float(gain_db))
        else:
            self.cam.get_feature_by_name("Gain").set(float(gain_db))
        print(f"Gain set to {gain_db}")

    # --------------- White balance (color models) ---------------
    def set_white_balance_auto(self, mode: str = "Off"):
        """mode in {'Off','Once','Continuous'}"""
        # Some models use BalanceWhiteAuto or WhiteBalanceAuto
        if hasattr(self.cam, "BalanceWhiteAuto"):
            self.cam.BalanceWhiteAuto.set(mode)
        else:
            self._set_if_exists("WhiteBalanceAuto", mode)
        print(f"WhiteBalanceAuto set to {mode}")

    # --------------- Acquisition ---------------
    def start(self):
        if self._streaming:
            return
        # Start image stream (continuous)
        self.cam.start_streaming()
        self._streaming = True
        print("Started streaming")

    def stop(self):
        if not self._streaming:
            return
        self.cam.stop_streaming()
        self._streaming = False
        print("Stopped streaming")
        
    def get_frame(self, timeout_ms: int = None) -> np.ndarray:
        """
        Grab one frame (blocking). Returns HxWxC (uint8/uint16) NumPy array.
        """
        if timeout_ms is None:
            exposure_us = self.get_exposure_time_us()
            timeout_ms = max(2000, int(exposure_us / 1000 * 2 + 1000))
        try:
            frame = self.cam.get_frame(timeout_ms)
            if frame.get_status() != FrameStatus.Complete:
                raise RuntimeError(f"Bad frame status: {frame.get_status()}")
            return frame.as_numpy_ndarray()
        except Exception as e:
            raise RuntimeError(f"Frame capture failed: {e}")
    
    def save_settings(self, file_path: str = "settings.xml"):
        self.cam.save_settings(file_path)

    def load_settings(self, file_path: str = "settings.xml"):
        self.cam.load_settings(file_path)
