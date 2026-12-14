"""AiVision: experimental color discrimination aid, HDMI fbdev output."""
import argparse
import logging
import signal
import time
import numpy as np
import cv2
from color_processing import MODES, enhance
from hdmi_output import ConsoleGraphics, DisplaySink, fit_to_canvas
from color_label import ColorTracker, draw_color_label


def unit_float(text):
    value = float(text)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise argparse.ArgumentTypeError('Expected finite number from 0 to 1')
    return value


def capture_size(text):
    try:
        width, height = (int(v) for v in text.lower().split('x'))
        if not (64 <= width <= 4096 and 64 <= height <= 4096):
            raise ValueError()
        if width % 2 or height % 2:
            raise ValueError()
        return width, height
    except ValueError:
        raise argparse.ArgumentTypeError('Use even dimensions, e.g. 960x720 (64..4096)')


def positive_fps(text):
    value = float(text)
    if not np.isfinite(value) or not 1 <= value <= 120:
        raise argparse.ArgumentTypeError('FPS must be from 1 to 120')
    return value


def choose_wide_mode(modes, size, fps):
    """Prioritize maximum sensor area, then target FPS, then small readout.

    crop_limits are in full sensor coordinates, not output pixel coordinates.
    This is maximum AREA; unusual sensor aspect ratios may differ in width.
    """
    valid = [m for m in modes if m.get('crop_limits') and m.get('fps', 0) > 0]
    if not valid:
        raise RuntimeError('No sensor crop metadata; try --sensor-policy auto')
    area = lambda m: m['crop_limits'][2] * m['crop_limits'][3]
    largest = max(area(m) for m in valid)
    wide = [m for m in valid if area(m) == largest]
    adequate = [m for m in wide if m['size'][0] >= size[0] and m['size'][1] >= size[1]]
    pool = adequate or wide
    fast = [m for m in pool if m['fps'] >= fps]
    if fast:
        return min(fast, key=lambda m: (m['size'][0] * m['size'][1], -m['bit_depth']))
    return max(pool, key=lambda m: (m['fps'], m['bit_depth']))


def configure_camera(camera, args):
    options = {}
    fps = args.fps
    if args.sensor_policy == 'wide':
        mode = choose_wide_mode(camera.sensor_modes, args.capture_size, fps)
        options['sensor'] = {'output_size': mode['size'], 'bit_depth': mode['bit_depth']}
        fps = min(fps, float(mode['fps']))
        logging.info('Sensor readout=%s crop=%s; requested FPS=%.1f, configured=%.1f',
                     mode['size'], mode['crop_limits'], args.fps, fps)
        if mode['size'][0] < args.capture_size[0] or mode['size'][1] < args.capture_size[1]:
            logging.warning('Output exceeds sensor readout: some upscaling is required')
    camera.configure(camera.create_video_configuration(
        main={'size': args.capture_size, 'format': 'RGB888'},
        controls={'FrameRate': fps}, buffer_count=4, queue=False, **options))
    # Request maximum crop of the SELECTED mode. The ISP may still crop
    # to match output aspect ratio; 4:3 preserves more height on 4:3 sensors.
    if args.sensor_policy == 'wide' and 'ScalerCrop' in camera.camera_controls:
        crop = camera.camera_properties.get('ScalerCropMaximum')
        if crop:
            camera.set_controls({'ScalerCrop': tuple(crop)})
    logging.info('Camera=%s; main=%s; sensor=%s',
                 camera.camera_properties.get('Model'),
                 camera.camera_configuration().get('main'),
                 camera.camera_configuration().get('sensor'))


class ModeUART:
    """Optional nonblocking UART. Same VISION_MODE protocol as original K10."""
    def __init__(self, port):
        import serial
        self.port = serial.Serial(port, 9600, timeout=0, write_timeout=0.1)
        self.buffer = bytearray()
        self.discard = False

    def send(self, message):
        self.port.write((message + '\n').encode('ascii'))

    def poll(self, mode):
        for byte in self.port.read(1024):
            if byte == 10:
                message = bytes(self.buffer).decode('ascii', errors='ignore').strip()
                if not self.discard and message.startswith('VISION_MODE='):
                    selected = message.split('=', 1)[1].strip()
                    if selected in MODES:
                        mode = selected
                        self.send('VISION_MODE=' + mode)
                        logging.info('K10 mode: %s', mode)
                self.buffer.clear()
                self.discard = False
            elif not self.discard:
                self.buffer.append(byte)
                if len(self.buffer) > 128:
                    self.buffer.clear()
                    self.discard = True
        return mode

    def close(self):
        self.port.close()


def test_pattern():
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0),
              (0, 255, 255), (255, 255, 0), (255, 0, 255),
              (180, 180, 180), (0, 0, 0)]
    frame = np.zeros((360, 640, 3), np.uint8)
    for index, color in enumerate(colors):
        frame[:, index * 80:(index + 1) * 80] = color
    return frame


def compose(frame, mode, strength, view):
    if view == 'original':
        return frame.copy()
    result = frame.copy() if mode == 'NORMAL' or strength == 0 else enhance(frame, mode, strength)
    if view == 'compare':
        left = fit_to_canvas(frame, (640, 720))
        right = fit_to_canvas(result, (640, 720))
        for image, text in ((left, 'ORIGINAL'), (right, mode)):
            cv2.putText(image, text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (255, 255, 255), 2)
        return np.concatenate((left, right), axis=1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=MODES, default='NORMAL')
    parser.add_argument('--strength', type=unit_float, default=0.5)
    parser.add_argument('--brightness', type=unit_float, default=0.25,
                        help='RGB multiplier, not calibrated luminance')
    parser.add_argument('--view', choices=['original', 'enhanced', 'compare'], default='enhanced')
    parser.add_argument('--fb', default='/dev/fb0')
    parser.add_argument('--tty', default='/dev/tty1')
    parser.add_argument('--uart', help='Optional K10 port, e.g. /dev/serial0')
    parser.add_argument('--probe-fb', action='store_true')
    parser.add_argument('--test-pattern', action='store_true')
    parser.add_argument('--rotate', type=int, choices=[0, 90, 180, 270], default=0)
    parser.add_argument('--mirror', action='store_true')
    parser.add_argument('--no-color-label', action='store_true',
                        help='Disable center color naming (enabled by default)')
    parser.add_argument('--capture-size', type=capture_size, default=(960, 720),
                        help='Camera output WIDTHxHEIGHT; default 960x720 (4:3)')
    parser.add_argument('--fps', type=positive_fps, default=30.0,
                        help='Requested camera FPS, not guaranteed processing FPS')
    parser.add_argument('--sensor-policy', choices=['wide', 'auto'], default='wide',
                        help='wide: maximum readout area; auto: Picamera2 selection')
    parser.add_argument('--list-camera-modes', action='store_true',
                        help='Print sensor modes without opening the display')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    camera = display = console = uart = None
    stopping = False
    previous_signals = {}

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous_signals[sig] = signal.signal(sig, stop)
        if args.list_camera_modes:
            from picamera2 import Picamera2
            camera = Picamera2()
            print('Camera:', camera.camera_properties.get('Model'))
            for index, sensor_mode in enumerate(camera.sensor_modes):
                print(index, sensor_mode)
            return 0
        display = DisplaySink(args.fb, args.brightness, probe=True)
        display.close()
        display = None
        if args.probe_fb:
            return 0
        console = ConsoleGraphics(args.tty)
        display = DisplaySink(args.fb, args.brightness)
        display.show(np.zeros((360, 640, 3), np.uint8))
        if not args.test_pattern:
            from picamera2 import Picamera2
            camera = Picamera2()
            configure_camera(camera, args)
            camera.start()
            metadata = camera.capture_metadata()
            logging.info('Actual ScalerCrop=%s; FrameDuration=%s us',
                         metadata.get('ScalerCrop'), metadata.get('FrameDuration'))
            # Picamera2 RGB888 array bytes are BGR, compatible with OpenCV.
        if args.uart:
            uart = ModeUART(args.uart)
            uart.send('SYSTEM_STATUS=READY')
            uart.send('VISION_MODE=' + args.mode)
        mode = args.mode
        tracker = ColorTracker()
        last_report, count = time.monotonic(), 0
        logging.info('Ready. Ctrl+C to stop. Profile=%s', mode)
        while not stopping:
            if uart:
                mode = uart.poll(mode)
            frame = test_pattern() if args.test_pattern else camera.capture_array('main')
            # Orient raw image first; names and marker use this same image.
            if args.rotate:
                frame = np.rot90(frame, -(args.rotate // 90))
            if args.mirror:
                frame = frame[:, ::-1]
            frame = np.ascontiguousarray(frame)
            name = None
            if not args.no_color_label and not args.test_pattern:
                name = tracker.update(frame)
            # Display test bypasses correction: red, green, blue, yellow, cyan,
            # magenta, gray, black from left to right.
            output = frame if args.test_pattern else compose(frame, mode, args.strength, args.view)
            if name is not None:
                output = draw_color_label(output, name, args.view == 'compare')
            display.show(output)
            count += 1
            now = time.monotonic()
            if now - last_report >= 5:
                logging.info('%.1f FPS | %s | %s', count / (now - last_report), mode, args.view)
                count, last_report = 0, now
            if args.test_pattern:
                time.sleep(0.05)
        return 0
    except Exception:
        logging.exception('Stopped: check framebuffer/console/camera/UART setup in README_RU.md')
        return 1
    finally:
        for resource in (uart, camera, display, console):
            if resource is not None:
                try:
                    resource.close()
                except Exception:
                    logging.exception('Cleanup failed')
        for sig, handler in previous_signals.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
