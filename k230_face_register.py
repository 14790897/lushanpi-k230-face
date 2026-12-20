# Register one face from the board camera into /data/face_db/<NAME>.bin
# Run via REPL:  exec(open('/data/k230_face_register.py').read(), {'NAME': 'user'})
import os
import time
import math
import gc
from machine import FPIOA, Pin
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
SIZE = 240
MAX_FRAMES = 90
MIN_FACE_W = 46
MAX_SAMPLES = 16
MAX_TEMPLATES = 3

try:
    NAME = NAME.strip()
except Exception:
    NAME = 'user'
if not NAME:
    NAME = 'user'

print("=== face register:", NAME, "===")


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
        return results[0][0]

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


def run_register():
    anchors = np.fromfile(ANCHORS_PATH, dtype=np.float).reshape((4200, 4))
    det = FaceDetApp(DET_KMODEL, model_input_size=[320, 320], anchors=anchors, rgb888p_size=[SIZE, SIZE])
    det.config_preprocess()
    reg = FaceRegApp(REG_KMODEL, model_input_size=[112, 112], rgb888p_size=[SIZE, SIZE])

    sensor = Sensor(id=2, fps=30)
    sensor.reset()
    sensor.set_framesize(width=SIZE, height=SIZE, chn=CAM_CHN_ID_0)
    sensor.set_pixformat(Sensor.RGB565, chn=CAM_CHN_ID_0)
    sensor.set_framesize(width=SIZE, height=SIZE, chn=CAM_CHN_ID_2)
    sensor.set_pixformat(Sensor.RGBP888, chn=CAM_CHN_ID_2)
    MediaManager.init()
    sensor.run()
    for _ in range(8):
        sensor.snapshot(chn=CAM_CHN_ID_0)
        sensor.snapshot(chn=CAM_CHN_ID_2)

    samples = []
    for i in range(MAX_FRAMES):
        ai = sensor.snapshot(chn=CAM_CHN_ID_2)
        arr3 = ai.to_numpy_ref()
        boxes, landms = det.run(arr3)
        if len(boxes) > 0:
            j = 0
            for k in range(1, len(boxes)):
                if boxes[k][2] > boxes[j][2]:
                    j = k
            bx, by, bw, bh = [int(v) for v in boxes[j][:4]]
            print("frame %d: %d face(s), largest %dx%d at (%d,%d)" % (i, len(boxes), bw, bh, bx, by))
            if bw >= MIN_FACE_W:
                arr4 = arr3.reshape((1, 3, SIZE, SIZE)).copy()
                reg.config_preprocess(landms[j])
                feat = reg.run(arr4).copy()
                samples.append((bw, feat))
                if len(samples) >= MAX_SAMPLES:
                    break
        gc.collect()
        time.sleep_ms(10)

    result = 0
    if not samples:
        print("REGISTER FAILED: no usable face found (need width >= %d px); get closer to the camera" % MIN_FACE_W)
        result = 1
    else:
        try:
            os.mkdir(DB_DIR)
        except Exception:
            pass
        # keep the largest-face samples as templates
        samples.sort(key=lambda s: -s[0])
        chosen = samples[:MAX_TEMPLATES]
        paths = []
        for k in range(len(chosen)):
            path = DB_DIR + '/%s_%d.bin' % (NAME, k + 1)
            with open(path, 'wb') as f:
                f.write(chosen[k][1].tobytes())
            paths.append(path)
        print("collected %d samples, face widths %s" % (len(samples), [s[0] for s in samples]))
        print("REGISTERED", NAME, "->", [(p, os.stat(p)[6]) for p in paths])
        # keep a snapshot for reference
        img = sensor.snapshot(chn=CAM_CHN_ID_0)
        with open(DB_DIR + '/' + NAME + '.jpg', 'wb') as f:
            f.write(img.to_jpeg())
        # self-check: templ vs templ and templ vs existing db entries
        try:
            def sim(a, b):
                return round(float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b))) / 2 + 0.5, 3)
            names = []
            for fn in os.listdir(DB_DIR):
                if fn.endswith('.bin') and not fn.startswith(NAME + '_'):
                    with open(DB_DIR + '/' + fn, 'rb') as f:
                        d = np.frombuffer(f.read(), dtype=np.float)
                    names.append((fn[:-4], [sim(t, d) for bw, t in chosen]))
            print("templ-vs-existing:", names)
        except Exception as e:
            print("self-check err:", repr(e))

    sensor.stop()
    MediaManager.deinit()
    det.deinit()
    reg.deinit()
    print("=== face register end ===")
    return result


run_register()
