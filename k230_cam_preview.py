# Live camera preview on ST7789 240x240 SPI LCD (LuShan-Pi K230) - continuous, no time limit.
# LCD wiring: VCC-Pin1(3V3) GND-Pin6 SCL-Pin23(GPIO15) SDA-Pin19(GPIO16)
#             CS-Pin24(GPIO14) DC-Pin22(GPIO27) RES-Pin35(GPIO42) BLK-Pin12(GPIO47)
# Verified working: configure(240, 240, hmirror=False, vflip=False, bgr=False) + INVON (0x21),
# show(img) at (0, 0).  The driver init sends 0x20 (Inversion Off); this panel needs inversion ON.
# Stop: board user KEY (GPIO53), or Ctrl-C from the REPL.
import time
from machine import FPIOA, Pin, SPI, SPI_LCD
from media.sensor import *
from media.media import *

print("=== camera -> ST7789 240x240 live preview (runs until KEY) ===")
fpioa = FPIOA()
fpioa.set_function(14, FPIOA.GPIO14)          # CS  -> Pin 24
pin_cs = Pin(14, Pin.OUT, pull=Pin.PULL_NONE, drive=15)
pin_cs.value(1)
fpioa.set_function(27, FPIOA.GPIO27)          # DC  -> Pin 22
pin_dc = Pin(27, Pin.OUT, pull=Pin.PULL_NONE, drive=15)
pin_dc.value(1)
fpioa.set_function(42, FPIOA.GPIO42)          # RST -> Pin 35
pin_rst = Pin(42, Pin.OUT, pull=Pin.PULL_NONE, drive=15)
pin_rst.value(1)
fpioa.set_function(15, fpioa.QSPI0_CLK)       # SCL/SCK  -> Pin 23
fpioa.set_function(16, fpioa.QSPI0_D0)        # SDA/MOSI -> Pin 19
fpioa.set_function(47, FPIOA.GPIO47)          # BL -> Pin 12
pin_bl = Pin(47, Pin.OUT, pull=Pin.PULL_NONE, drive=15)
pin_bl.value(1)
fpioa.set_function(53, FPIOA.GPIO53)          # user KEY
key = Pin(53, Pin.IN, pull=Pin.PULL_DOWN)

spi = SPI(1, baudrate=1000 * 1000 * 50, polarity=1, phase=1, bits=8)
lcd = SPI_LCD(spi, pin_dc, pin_cs, pin_rst)
lcd.configure(240, 240, hmirror=False, vflip=False, bgr=False)
lcd.init()
lcd.command(0x21, None)                       # INVON

sensor = Sensor(id=2, fps=30)
sensor.reset()
sensor.set_framesize(width=240, height=240, chn=CAM_CHN_ID_0)
sensor.set_pixformat(Sensor.RGB565, chn=CAM_CHN_ID_0)
MediaManager.init()
sensor.run()
for _ in range(5):
    snap = sensor.snapshot(chn=CAM_CHN_ID_0)
print("camera:", snap.width(), "x", snap.height())

t0 = time.ticks_ms()
t_last = t0
cnt = 0
fps = 0.0
print("LIVE: press the board user KEY (GPIO53) to stop")

try:
    while True:
        img = sensor.snapshot(chn=CAM_CHN_ID_0)
        if cnt:
            img.draw_string_advanced(4, 4, 16, "%.1f fps" % fps, color=(255, 255, 255))
        lcd.show(img)                             # native 240x240 window (0, 0)
        cnt += 1
        now = time.ticks_ms()
        if (cnt % 15) == 0:
            dt = time.ticks_diff(now, t_last)
            if dt > 0:
                fps = 15000.0 / dt
            t_last = now
        if (cnt % 300) == 0:
            print("frame %d, avg %.1f fps" % (cnt, cnt * 1000.0 / time.ticks_diff(now, t0)))
        if key.value() == 1:
            print("KEY pressed -> stop")
            break
except KeyboardInterrupt:
    print("Ctrl-C -> stop")

dt = time.ticks_diff(time.ticks_ms(), t0)
print("DONE: %d frames in %d ms -> %.1f fps" % (cnt, dt, cnt * 1000.0 / max(1, dt)))
try:
    sensor.stop()
    MediaManager.deinit()
except Exception as e:
    print("cleanup:", repr(e))
print("=== preview stopped, last frame stays on screen ===")
