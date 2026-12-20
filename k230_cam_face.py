# Live camera preview on ST7789 240x240 LCD + face detection (KPU) + face recognition against /data/face_db/*.bin
# LCD: configure(240, 240, hmirror=False, vflip=False, bgr=False) + INVON (0x21) + show(img) at (0,0).
# Sensor chn0: 240x240 RGB565 -> LCD; chn2: 240x240 RGBP888 -> KPU (same FOV as chn0).
# Stop: board user KEY (GPIO53), or Ctrl-C from the REPL.
import os
import time
import gc
import math
from machine import FPIOA, Pin, SPI, SPI_LCD
from media.sensor import *
from media.media import *
import image
import aidemo
import nncase_runtime as nn
import ulab.numpy as np
from libs.AIBase import AIBase
from libs.AI2D import Ai2d
from libs.Utils import *

DB_DIR = '/data/face_db'
DET_KMODEL = '/sdcard/examples/kmodel/face_detection_320.kmodel'
REG_KMODEL = '/sdcard/examples/kmodel/face_recognition.kmodel'
ANCHORS_PATH = '/sdcard/examples/utils/prior_data_320.bin'
CONF_TH = 0.5
NMS_TH = 0.2
REC_TH = 0.70
SIZE = 240


def log(s):
    # printing must never kill the preview if the USB serial link drops
    try:
        print(s)
    except Exception:
        pass

print("=== camera -> ST7789 240x240 preview + face recognition ===")


class FaceDetApp(AIBase):
    def __init__(self, kmodel_path, model_input_size, anchors, confidence_threshold=0.5, nms_threshold=0.2, rgb888p_size=[240, 240], debug_mode=0):
        super().__init__(kmodel_path, model_input_size, rgb888p_size, debug_mode)
        self.model_input_size = model_input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.anchors = anchors
        self.rgb888p_size = [ALIGN_UP(rgb888p_size[0], 16), rgb888p_size[1]]
        self.ai2d = Ai2d(debug_mode)
        self.ai2d.set_ai2d_dtype(nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT, np.uint8, np.uint8)

    def config_preprocess(self, input_image_size=None):
        ai2d_input_size = input_image_size if input_image_size else self.rgb888p_size
        top, bottom, left, right, _ = letterbox_pad_param(self.rgb888p_size, self.model_input_size)
        self.ai2d.pad([0, 0, 0, 0, top, bottom, left, right], 0, [104, 117, 123])
        self.ai2d.resize(nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
        self.ai2d.build([1, 3, ai2d_input_size[1], ai2d_input_size[0]], [1, 3, self.model_input_size[1], self.model_input_size[0]])

    def postprocess(self, results):
        res = aidemo.face_det_post_process(self.confidence_threshold, self.nms_threshold, self.model_input_size[0], self.anchors, self.rgb888p_size, results)
        if len(res) == 0:
            return [], []
        return res[0], res[1]


class FaceRegApp(AIBase):
    def __init__(self, kmodel_path, model_input_size, rgb888p_size=[240, 240], debug_mode=0):
        super().__init__(kmodel_path, model_input_size, rgb888p_size, debug_mode)
        self.model_input_size = model_input_size
        self.rgb888p_size = [ALIGN_UP(rgb888p_size[0], 16), rgb888p_size[1]]
        self.umeyama_args_112 = [
            38.2946, 51.6963,
            73.5318, 51.5014,
            56.0252, 71.7366,
            41.5493, 92.3655,
            70.7299, 92.2041
        ]
        self.ai2d = Ai2d(debug_mode)
        self.ai2d.set_ai2d_dtype(nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT, np.uint8, np.uint8)

    def config_preprocess(self, landm, input_image_size=None):
        ai2d_input_size = input_image_size if input_image_size else self.rgb888p_size
        affine_matrix = self.get_affine_matrix(landm)
        self.ai2d.affine(nn.interp_method.cv2_bilinear, 0, 0, 127, 1, affine_matrix)
        self.ai2d.build([1, 3, ai2d_input_size[1], ai2d_input_size[0]], [1, 3, self.model_input_size[1], self.model_input_size[0]])

    def postprocess(self, results):
        return results[0][0].copy()

    def svd22(self, a):
        s = [0.0, 0.0]
        u = [0.0, 0.0, 0.0, 0.0]
        v = [0.0, 0.0, 0.0, 0.0]
        s[0] = (math.sqrt((a[0] - a[3]) ** 2 + (a[1] + a[2]) ** 2) + math.sqrt((a[0] + a[3]) ** 2 + (a[1] - a[2]) ** 2)) / 2
        s[1] = abs(s[0] - math.sqrt((a[0] - a[3]) ** 2 + (a[1] + a[2]) ** 2))
        v[2] = math.sin((math.atan2(2 * (a[0] * a[1] + a[2] * a[3]), a[0] ** 2 - a[1] ** 2 + a[2] ** 2 - a[3] ** 2)) / 2) if s[0] > s[1] else 0
        v[0] = math.sqrt(1 - v[2] ** 2)
        v[1] = -v[2]
        v[3] = v[0]
        u[0] = -(a[0] * v[0] + a[1] * v[2]) / s[0] if s[0] != 0 else 1
        u[2] = -(a[2] * v[0] + a[3] * v[2]) / s[0] if s[0] != 0 else 0
        u[1] = (a[0] * v[1] + a[1] * v[3]) / s[1] if s[1] != 0 else -u[2]
        u[3] = (a[2] * v[1] + a[3] * v[3]) / s[1] if s[1] != 0 else u[0]
        v[0] = -v[0]
        v[2] = -v[2]
        return u, s, v

    def image_umeyama_112(self, src):
        SRC_NUM = 5
        SRC_DIM = 2
        src_mean = [0.0, 0.0]
        dst_mean = [0.0, 0.0]
        for i in range(0, SRC_NUM * 2, 2):
            src_mean[0] += src[i]
            src_mean[1] += src[i + 1]
            dst_mean[0] += self.umeyama_args_112[i]
            dst_mean[1] += self.umeyama_args_112[i + 1]
        src_mean[0] /= SRC_NUM
        src_mean[1] /= SRC_NUM
        dst_mean[0] /= SRC_NUM
        dst_mean[1] /= SRC_NUM
        src_demean = [[0.0, 0.0] for _ in range(SRC_NUM)]
        dst_demean = [[0.0, 0.0] for _ in range(SRC_NUM)]
        for i in range(SRC_NUM):
            src_demean[i][0] = src[2 * i] - src_mean[0]
            src_demean[i][1] = src[2 * i + 1] - src_mean[1]
            dst_demean[i][0] = self.umeyama_args_112[2 * i] - dst_mean[0]
            dst_demean[i][1] = self.umeyama_args_112[2 * i + 1] - dst_mean[1]
        A = [[0.0, 0.0], [0.0, 0.0]]
        for i in range(SRC_DIM):
            for k in range(SRC_DIM):
                for j in range(SRC_NUM):
                    A[i][k] += dst_demean[j][i] * src_demean[j][k]
                A[i][k] /= SRC_NUM
        T = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        U, S, V = self.svd22([A[0][0], A[0][1], A[1][0], A[1][1]])
        T[0][0] = U[0] * V[0] + U[1] * V[2]
        T[0][1] = U[0] * V[1] + U[1] * V[3]
        T[1][0] = U[2] * V[0] + U[3] * V[2]
        T[1][1] = U[2] * V[1] + U[3] * V[3]
        src_demean_mean = [0.0, 0.0]
        src_demean_var = [0.0, 0.0]
        for i in range(SRC_NUM):
            src_demean_mean[0] += src_demean[i][0]
            src_demean_mean[1] += src_demean[i][1]
        src_demean_mean[0] /= SRC_NUM
        src_demean_mean[1] /= SRC_NUM
        for i in range(SRC_NUM):
            src_demean_var[0] += (src_demean_mean[0] - src_demean[i][0]) ** 2
            src_demean_var[1] += (src_demean_mean[1] - src_demean[i][1]) ** 2
        src_demean_var[0] /= SRC_NUM
        src_demean_var[1] /= SRC_NUM
        scale = 1.0 / (src_demean_var[0] + src_demean_var[1]) * (S[0] + S[1])
        T[0][2] = dst_mean[0] - scale * (T[0][0] * src_mean[0] + T[0][1] * src_mean[1])
        T[1][2] = dst_mean[1] - scale * (T[1][0] * src_mean[0] + T[1][1] * src_mean[1])
        T[0][0] *= scale
        T[0][1] *= scale
        T[1][0] *= scale
        T[1][1] *= scale
        return T

    def get_affine_matrix(self, sparse_points):
        matrix_dst = self.image_umeyama_112(sparse_points)
        return [matrix_dst[0][0], matrix_dst[0][1], matrix_dst[0][2],
                matrix_dst[1][0], matrix_dst[1][1], matrix_dst[1][2]]


class FaceDB:
    def __init__(self, db_dir):
        self.names = []
        self.feats = []
        self.load(db_dir)

    def load(self, db_dir):
        self.names = []
        self.feats = []
        try:
            files = os.listdir(db_dir)
        except Exception:
            files = []
        for fn in files:
            if not fn.endswith('.bin'):
                continue
            try:
                with open(db_dir + '/' + fn, 'rb') as f:
                    data = f.read()
                feat = np.frombuffer(data, dtype=np.float)
                if len(feat) == 0:
                    print("skip bad db file", fn, len(feat))
                    continue
                self.feats.append(feat)
                base = fn[:-4]
                if len(base) > 2 and base[-2] == '_' and base[-1] in '0123456789':
                    base = base[:-2]
                self.names.append(base)
            except Exception as e:
                print("db load err", fn, repr(e))
        print("face db:", len(self.names), "faces:", self.names)

    def search(self, feature):
        if not self.names:
            return 'unknown', 0.0
        n = np.linalg.norm(feature)
        if n == 0:
            return 'unknown', 0.0
        f = feature / n
        best_i = -1
        best_s = 0.0
        for i in range(len(self.names)):
            d = self.feats[i]
            dn = np.linalg.norm(d)
            if dn == 0:
                continue
            s = float(np.dot(f, d / dn)) / 2 + 0.5
            if s > best_s:
                best_s = s
                best_i = i
        if best_i < 0 or best_s < REC_TH:
            return 'unknown', best_s
        return self.names[best_i], best_s


def main():
    # Collect garbage from previous script runs BEFORE arming pins: finalizing stale Pin objects
    # resets those pins' FPIOA config, which turns DC/CS writes into ~5 ms each (lcd.show 98 ms vs 19 ms).
    gc.collect()
    gc.collect()
    fpioa = FPIOA()
    fpioa.set_function(14, FPIOA.GPIO14)
    pin_cs = Pin(14, Pin.OUT, pull=Pin.PULL_NONE, drive=15)
    pin_cs.value(1)
    fpioa.set_function(27, FPIOA.GPIO27)
    pin_dc = Pin(27, Pin.OUT, pull=Pin.PULL_NONE, drive=15)
    pin_dc.value(1)
    fpioa.set_function(42, FPIOA.GPIO42)
    pin_rst = Pin(42, Pin.OUT, pull=Pin.PULL_NONE, drive=15)
    pin_rst.value(1)
    fpioa.set_function(15, fpioa.QSPI0_CLK)
    fpioa.set_function(16, fpioa.QSPI0_D0)
    fpioa.set_function(47, FPIOA.GPIO47)
    pin_bl = Pin(47, Pin.OUT, pull=Pin.PULL_NONE, drive=15)
    pin_bl.value(1)
    fpioa.set_function(53, FPIOA.GPIO53)
    key = Pin(53, Pin.IN, pull=Pin.PULL_DOWN)

    spi = SPI(1, baudrate=1000 * 1000 * 50, polarity=1, phase=1, bits=8)
    lcd = SPI_LCD(spi, pin_dc, pin_cs, pin_rst)
    lcd.configure(240, 240, hmirror=False, vflip=False, bgr=False)
    lcd.init()
    lcd.command(0x21, None)                       # INVON

    anchors = np.fromfile(ANCHORS_PATH, dtype=np.float).reshape((4200, 4))
    t0 = time.ticks_ms()
    det = FaceDetApp(DET_KMODEL, model_input_size=[320, 320], anchors=anchors, confidence_threshold=CONF_TH, nms_threshold=NMS_TH, rgb888p_size=[SIZE, SIZE])
    det.config_preprocess()
    reg = FaceRegApp(REG_KMODEL, model_input_size=[112, 112], rgb888p_size=[SIZE, SIZE])
    db = FaceDB(DB_DIR)
    print("models loaded in", time.ticks_ms() - t0, "ms; recognition", "ON" if db.names else "OFF (db empty)")

    sensor = Sensor(id=2, fps=30)
    sensor.reset()
    sensor.set_framesize(width=SIZE, height=SIZE, chn=CAM_CHN_ID_0)
    sensor.set_pixformat(Sensor.RGB565, chn=CAM_CHN_ID_0)
    sensor.set_framesize(width=SIZE, height=SIZE, chn=CAM_CHN_ID_2)
    sensor.set_pixformat(Sensor.RGBP888, chn=CAM_CHN_ID_2)
    MediaManager.init()
    sensor.run()
    for _ in range(5):
        sensor.snapshot(chn=CAM_CHN_ID_0)
        sensor.snapshot(chn=CAM_CHN_ID_2)

    t0 = time.ticks_ms()
    t_last = t0
    cnt = 0
    fps = 0.0
    ms_ai = 0.0
    acc_snap = acc_det = acc_reg = acc_show = acc_gc = acc_key = 0
    print("LIVE: face detection ON, press the board user KEY (GPIO53) to stop")

    try:
        while True:
            ta = time.ticks_ms()
            img = sensor.snapshot(chn=CAM_CHN_ID_0)
            ai = sensor.snapshot(chn=CAM_CHN_ID_2)
            tb = time.ticks_ms()
            acc_snap += time.ticks_diff(tb, ta)
            t1 = tb
            arr3 = ai.to_numpy_ref()
            boxes, landms = det.run(arr3)
            tc = time.ticks_ms()
            acc_det += time.ticks_diff(tc, t1)
            n = len(boxes)
            if n and cnt < 5:
                log("frame %d: %d face(s) box %s" % (cnt, n, [round(float(v), 1) for v in boxes[0][:4]]))
            labels = []
            arr4 = None
            for i in range(n):
                bx, by, bw, bh = [int(v) for v in boxes[i][:4]]
                x = max(0, min(SIZE - 1, bx))
                y = max(0, min(SIZE - 1, by))
                x2 = max(0, min(SIZE, bx + bw))
                y2 = max(0, min(SIZE, by + bh))
                img.draw_rectangle(x, y, x2 - x, y2 - y, color=(0, 255, 0), thickness=2)
                label = ''
                if db.names and i < len(landms):
                    try:
                        if arr4 is None:
                            # recognition model's affine ai2d needs a real 4D (1,3,H,W) buffer, not the 3D view
                            arr4 = arr3.reshape((1, 3, SIZE, SIZE)).copy()
                        tr = time.ticks_ms()
                        reg.config_preprocess(landms[i])
                        feat = reg.run(arr4)
                        acc_reg += time.ticks_diff(time.ticks_ms(), tr)
                        name, score = db.search(feat)
                        label = '%s %.2f' % (name, score)
                        labels.append(label)
                    except Exception as e:
                        label = 'err'
                        if cnt < 3:
                            print("rec err:", repr(e))
                if label:
                    ty = y - 16 if y >= 16 else y + 2
                    img.draw_string_advanced(x, ty, 16, label, color=(255, 255, 0))
                    if cnt < 5:
                        log("  face %d -> %s" % (i, label))
            ms_ai = time.ticks_diff(time.ticks_ms(), t1)
            if cnt:
                img.draw_string_advanced(4, 4, 14, "%.1f fps %dms" % (fps, int(ms_ai)), color=(255, 255, 255))
            ts = time.ticks_ms()
            lcd.show(img)
            acc_show += time.ticks_diff(time.ticks_ms(), ts)
            cnt += 1
            now = time.ticks_ms()
            if (cnt % 15) == 0:
                dt = time.ticks_diff(now, t_last)
                if dt > 0:
                    fps = 15000.0 / dt
                t_last = now
            gc.collect()
            # gc.collect() on this firmware clears GPIO53's pull-down (pin then floats high -> reads 1);
            # recreate the Pin after collecting so the stop-key check is real, not always-true
            tk = time.ticks_ms()
            acc_gc += time.ticks_diff(tk, now)
            key = Pin(53, Pin.IN, pull=Pin.PULL_DOWN)
            pressed = key.value() == 1
            acc_key += time.ticks_diff(time.ticks_ms(), tk)
            if (cnt % 60) == 0:
                k = 60.0 if cnt >= 60 else cnt
                log("frame %d, %.1f fps, snap %d det %d reg %d show %d gc %d key %d, faces %d %s" % (
                    cnt, cnt * 1000.0 / time.ticks_diff(now, t0),
                    acc_snap / k, acc_det / k, acc_reg / k, acc_show / k, acc_gc / k, acc_key / k, n, labels))
                acc_snap = acc_det = acc_reg = acc_show = acc_gc = acc_key = 0
            if pressed:
                print("KEY pressed -> stop")
                break
    except KeyboardInterrupt:
        print("Ctrl-C -> stop")

    dt = time.ticks_diff(time.ticks_ms(), t0)
    print("DONE: %d frames in %d ms -> %.1f fps" % (cnt, dt, cnt * 1000.0 / max(1, dt)))
    try:
        sensor.stop()
        MediaManager.deinit()
        det.deinit()
        reg.deinit()
    except Exception as e:
        print("cleanup:", repr(e))
    print("=== face preview stopped ===")


main()
