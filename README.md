# 庐山派 K230 人脸识别（ST7789 240×240 小屏）

立创·庐山派 K230-CanMV 标准版 + GC2093 摄像头 + ST7789 240×240 SPI 屏，纯板端跑通「摄像头预览 → 人脸检测 → 对齐 → 特征比对」。

![实拍：240×240 小屏上的人脸识别框](docs/demo.jpg)

不联网、不用服务器：检测模型、识别模型和人脸模板库全在板子上。

## 实测

| 环节 | 模型 / 动作 | 耗时（单张脸） |
|---|---|---|
| 检测 | `face_detection_320.kmodel`（人脸框 + 5 个关键点） | 约 7 ms |
| 识别 | `face_recognition.kmodel`（512 维特征） | 10–20 ms |
| 刷屏 | ST7789 240×240，SPI 50 MHz | 19 ms |
| 其它 | snapshot、`gc.collect()`、按键 | 约 5–10 ms |
| **整机** | 预览 + 检测 + 识别 + 比对 | **20+ fps**（17–24 fps 波动） |

只跑摄像头预览（不跑模型）约 28.5 fps。识别阈值 0.70，注册 3 份模板后同一人的实时相似度实测 0.77–0.94。

## 硬件

- 庐山派 K230-CanMV 标准版（`k230_canmv_lckfb`，双 C908 + 6 TOPS KPU，1 GB LPDDR4）
- GC2093 摄像头（CSI）
- ST7789 240×240 SPI 屏（8 脚）
- 杜邦线 8 根

### 接线（40P 排针）

| 屏幕 | 排针 | GPIO / 功能 |
|---|---|---|
| VCC | Pin 1 | 3V3 |
| GND | Pin 6 | 地 |
| SCL / SCK | Pin 23 | GPIO15 / QSPI0_CLK |
| SDA / MOSI | Pin 19 | GPIO16 / QSPI0_D0 |
| CS | Pin 24 | GPIO14 |
| DC | Pin 22 | GPIO27 |
| RES / RST | Pin 35 | GPIO42 |
| BLK / BL | Pin 12 | GPIO47（背光，拉高点亮） |

方位：40P 排针沿板上沿，靠板内一排是奇数 01–39、靠板外沿一排是偶数 02–40，均左→右；Pin 1（3V3）在左下角。其余针脚不用接。

![ST7789 接 40P 排针位置](docs/pinout_st7789.png)

## 固件与依赖

- CanMV 固件 v1.8（RT-Smart，庐山派 K230 标准版）
- 模型和库都在固件自带的 `/sdcard/examples/` 里，不用另外下载：
  - `/sdcard/examples/kmodel/face_detection_320.kmodel`
  - `/sdcard/examples/kmodel/face_recognition.kmodel`
  - `/sdcard/examples/utils/prior_data_320.bin`
  - `libs.AIBase` / `libs.AI2D` / `libs.Utils` / `aidemo` / `nncase_runtime` / `ulab.numpy`

## 文件

| 文件 | 作用 |
|---|---|
| `k230_cam_face.py` | 主程序：摄像头 → 小屏预览 + 人脸检测 + 识别 + 模板比对 |
| `k230_face_register.py` | 注册工具：连采 16 帧，取脸框最宽的 3 帧存成 3 份模板到 `/data/face_db/` |
| `k230_cam_preview.py` | 只做摄像头预览（先确认屏幕颜色和方向） |

## 使用

把 `k230_cam_face.py`、`k230_face_register.py` 拷到板子 `/data/`（CanMV IDE 另存、MTP 或 REPL 都可以），然后在串口 REPL 里执行：

```python
# 1) 注册一张脸：正对摄像头靠近一点，脸宽 ≥ 46 px；采 16 帧后取脸框最大的 3 帧
exec(open('/data/k230_face_register.py').read(), {'NAME': 'user'})

# 2) 运行识别预览；按板载用户 KEY（GPIO53）或 Ctrl-C 停止
exec(open('/data/k230_cam_face.py').read())

# 只想先看摄像头画面和屏幕颜色：
exec(open('/data/k230_cam_preview.py').read())
```

注册完成后 `/data/face_db/` 里会有：

- `user_1.bin`、`user_2.bin`、`user_3.bin`：三份 512 维 float32 特征模板（各 2048 字节）
- `user.jpg`：注册时的 240×240 快照

文件名规则 `<名字>_<序号>.bin`；没有序号后缀的 `.bin` 也能被读进来，名字取去掉 `_N` 后的部分。

运行 `k230_cam_face.py` 后屏幕上：

- 每张脸画绿框，框上方黄字显示 `名字 0.xx`；相似度最高且 ≥ 0.70 才显示名字，否则显示 `unknown`
- 左上角白字显示 `fps` 和 AI 耗时
- 还没注册任何人脸时识别自动关闭，只画绿框（串口打印 `recognition OFF (db empty)`）

## 识别流程

1. **两路摄像头**：`Sensor(id=2, fps=30)` 开两个 240×240 通道——`chn0` RGB565 直接刷小屏，`chn2` RGBP888 给 KPU（同一视场）
2. **检测**：`face_detection_320.kmodel` 输出人脸框 + 5 个关键点（约 7 ms）
3. **对齐**：5 个关键点做 Umeyama 相似变换 → 仿射裁成 112×112（与官方 `face_registration.py` 同算法）
4. **特征**：`face_recognition.kmodel` 输出 512 个 float（`reg.run()` 要喂 4D 连续拷贝）
5. **比对**：与 `/data/face_db/*.bin` 逐个算 `dot(norm(a), norm(b)) / 2 + 0.5`，取最高分；≥ 0.70 输出名字和分数

## 踩过的坑

1. **ST7789 反色**：驱动 `lcd.init()` 发的是 `0x20`（Inversion Off），这块屏需要补一条 `lcd.command(0x21, None)`（INVON）。不加的话红→青、绿→紫、蓝→黄、白→黑（像「CT 片子」）。
   正确配置：`lcd.configure(240, 240, hmirror=False, vflip=False, bgr=False)`，`show(img)` 直接从 `(0, 0)` 刷整屏；**不要**照抄 TFT_eSPI 的 rowstart=80 偏移（那会让顶部 80 行残留旧画面）。
2. **`gc.collect()` 会复位引脚的 FPIOA 配置**：回收上一轮脚本遗留的 `Pin` 对象时，同名引脚会被复位。
   - 循环里 `gc.collect()` 之后 GPIO53 的下拉会掉，按键悬空恒读 1 → 第一帧就误判「KEY pressed」。所以每帧 gc 之后要重建 `key = Pin(53, Pin.IN, pull=Pin.PULL_DOWN)` 再读。
   - `main()` 开头先 `gc.collect(); gc.collect()` 清掉旧对象，**再**配置 FPIOA / SPI / LCD；否则 LCD 的 DC/CS 每次 `pin.value()` 从 7.5 µs 变成几毫秒，`lcd.show` 从 19 ms 拖到 98 ms。
3. **识别输入必须是 4D 连续拷贝**：`arr3.reshape((1, 3, 240, 240)).copy()`；直接把 3D 视图交给 ai2d 的 affine 会出错。
4. **单模板分数不够**：单份模板与本人相似度只有 0.68–0.69，低于 0.70 阈值；所以注册时采 16 帧、取脸框最宽的 3 帧存 3 份模板。
5. **`lcd.show(img)` 会原地字节交换 `img` 缓冲区**：这是正常的，不要把同一个 buffer 重复 show。
6. 官方例程 `03-Machine/spi_lcd_show.py` 用的 DC=GPIO20（板载绿灯）、RST=GPIO44 不在 40P 排针上，别照抄。

## 验证环境

- 板子：立创·庐山派 K230 标准版（`k230_canmv_lckfb`），CanMV v1.8（RT-Smart，不是 Linux）
- 摄像头：GC2093；屏幕：ST7789 240×240（SPI1，50 MHz，polarity=1，phase=1）
- 串口：USB CDC REPL 115200；`/data` 约 28.7 GB

## 相关

配套 92 秒竖屏教程视频《小屏认脸》里用到的检测框、5 个关键点、112×112 对齐人脸、512 维特征网格和分段耗时，都来自这份代码在板子上的真实输出。
