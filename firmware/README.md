# ESP32-S3 定制固件指南（小柒 / `你好小柒`）

本目录保存基于上游 [`78/xiaozhi-esp32`](https://github.com/78/xiaozhi-esp32)（commit `5bfdc4c`）的最小差异补丁、新增 UI 源码与配置，避免将 1.2GB 上游固件源码与编译产物直接塞入仓库。

## 改动清单

### 补丁改动（`xiaoqi_esp32s3.patch`）
1. **彻底去小智化命名** (`CMakeLists.txt`, `main/boards/common/wifi_board.cc`)：
   - CMake 工程名改为 `project(xiaoqi)`，编译产物与 `flash_args` 输出改为 `build/xiaoqi.bin`。
   - 配网热点 AP 名称与路由器 DHCP 主机名前缀改为 `"Xiaoqi"`（例如 `Xiaoqi-3104`）。
2. **全双工 I2S 双声道输出 + 软件 AEC 回环参考** (`main/audio/codecs/no_audio_codec.h`, `main/audio/codecs/no_audio_codec.cc`)：
   - TX 槽位改为 `I2S_STD_SLOT_BOTH`，确保 MAX98357A 无论 SD_MODE 接左/右/混音都能正常发声。
   - 启用 `XIAOQI_SOFTWARE_AEC` 后，`NoAudioCodecDuplex` 将音量缩放后的 TX PCM（240 采样分块）推送到 PSRAM 环形参考缓冲（16384 采样 ≈ 682ms，零内部 SRAM 开销），并在 `Read()` 中与 ICS43434 麦克风数据交错成 `MR` 双通道，经 `esp_ae_rate_cvt` 同步重采样到 16kHz 送入 ESP-SR FD AEC（`AEC_MODE_FD_LOW_COST` + `AEC_NLP_LEVEL_VERYAGGR`），显著提升播放音乐时的「你好小柒」语音打断能力（同时保留 `features.aec=false`，避免残留回声误触发云端 VAD）。
3. **Duplex I2S 采样率对齐 + 横屏 320×240 配置** (`main/boards/bread-compact-wifi-lcd/config.h`)：注释 `AUDIO_I2S_METHOD_SIMPLEX` 启用全双工，输入输出统一 `24000Hz`，定义 `#define XIAOQI_SOFTWARE_AEC 1`；`CONFIG_LCD_ST7789_240X320` 切换为横屏 `320×240`（`DISPLAY_SWAP_XY true`、`DISPLAY_MIRROR_X true`、`DISPLAY_MIRROR_Y false`，保持 `DISPLAY_SPI_MODE 0` / `DISPLAY_INVERT_COLOR true` / `RGB` 顺序）。
4. **2.4" ST7789 SPI 稳定性 + 双击换台快捷键** (`main/boards/bread-compact-wifi-lcd/compact_wifi_board_lcd.cc`)：SPI 时钟降为 `10MHz`（适配杜邦线/紧凑载板走线）并增加面板初始化校验日志；构造 `NoAudioCodecDuplex` 时传入 `XIAOQI_SOFTWARE_AEC`；保留 `BOOT` 单击对话，新增 `BOOT` 双击本地循环切换频道（`CH1 萌宠 → CH2 时钟 → CH3 番茄钟 → CH1`，带老电视雪花转场）。
5. **实时音频能量与 16 频段频谱采样** (`main/audio/audio_service.cc`)：在 `codec_->OutputData(task.pcm)` 前调用零分配、无锁 Goertzel 16 频段采样 `XiaoqiTvUi::FeedOutputPcm(...)`，驱动说话口型与音乐频谱；并将 `audio_output` 任务栈提升到 `2048 * 3`（6KB）避免播放音频时栈溢出。
6. **Display / Application 集成** (`main/display/lcd_display.cc`, `main/application.cc`, `main/CMakeLists.txt`)：在 `320×240` `LcdDisplay` 上挂载复古小电视 UI，绑定主题中文字体（`assets.Apply()` 后自动切到 `font_noto_sans_common_16_4.bin` 避免缺字方块）；在 `application.cc` 完整解析 `type: "xiaoqi_ui"`（`channel` / `dashboard` / `pomodoro_start` / `pomodoro_stop` / `music_start` / `music_stop`）与 `type: "llm"` 19 种情绪，番茄钟结束播放 `OGG_SUCCESS`。
7. **自定义唤醒词「你好小柒」** (`sdkconfig.defaults.xiaoqi`)：启用 ESP-SR MultiNet7（`ni hao xiao qi`，阈值 `14`）。

### 新增源文件（`firmware/src/`）
- `firmware/src/display/xiaoqi_tv_ui.h`
- `firmware/src/display/xiaoqi_tv_ui.cc`

## Wave-1 复古小电视屏幕功能（320×240 横屏）

- **CH1 萌宠模式 (`pet`)**：大号发光青色矢量萌眼 + 高光瞳孔 + 自然眨眼与随机扫视 + 23:00–06:30 自动困倦 `Zzz`；完整编排 19 种情绪（爱心眼、复古墨镜、眼泪、腮红、思考跳动圆点、惊讶 O 嘴等）；监听青色脉冲边框 + 说话实时 RMS 口型；底部半透明双角色字幕条。
- **CH2 复古时钟仪表盘 (`clock`)**：矢量 7 段翻页时钟卡片（`HH:MM` + 闪烁冒号 + `:SS` 角标，无需额外大字体占 Flash）、WMO 矢量天气图标卡片（支持晴/多云/阴/雾/雨/雪/雷雨与 `weather_code=-1` 降级 `--°C`）、农历/节气条、Wave-2 预留室内 SHT4X 徽章（`IN --° --%`）以及底部散步像素小猫动画。
- **CH3 番茄专注倒计时 (`pomodoro`)**：发光 `lv_arc` 进度环（珊瑚 → 琥珀 → 薄荷）、大号矢量 7 段 `MM:SS`、自定义标签胶囊，归零时闪烁边框并播放提示音。
- **音乐播放浮层 (`music_start` / `music_stop`)**：旋转黑胶唱片 + 唱臂、`PLAYING` / `30s` 试听徽章、滚动中英文歌名/歌手、16 段彩色实时频谱柱（带白色峰值保持帽）。
- **老电视雪花转场**：每次切换频道或进出音乐浮层播放约 280ms CRT 横向噪点与中心白线闪烁过渡。
- **系统状态横幅**：`"system"` 消息（Wi-Fi 配网、IP、OTA 进度、激活码与错误）以顶部琥珀 Toast 呈现，不丢失关键提示。

## 复现编译与烧录（ESP-IDF 6.1）

```bash
# 1. 拉取上游固件并应用补丁 + 复制新增 UI 源码
git clone --depth 1 https://github.com/78/xiaozhi-esp32.git
cd xiaozhi-esp32
git apply ../firmware/xiaoqi_esp32s3.patch
cp -r ../firmware/src/* main/

# 2. 复制配置并把 YOUR_SERVER_IP 改成你的云服务器 IP
cp ../firmware/sdkconfig.defaults.xiaoqi sdkconfig.defaults.local
# 编辑 sdkconfig.defaults.local 中的 CONFIG_OTA_URL

# 3. 编译（跳过外部子模块交互）
source ~/esp/esp-idf/export.sh
idf.py set-target esp32s3
IDF_SKIP_CHECK_SUBMODULES=1 GIT_TERMINAL_PROMPT=0 idf.py build

# 4. 烧录全部分区（首次或修改唤醒词/字体时必须一起烧录 assets 分区）
idf.py -p /dev/cu.usbmodem* flash monitor
```

> 无需额外修改 `sdkconfig` 启用大号 Montserrat 字体：大字时钟与倒计时采用零 Flash 占用的自定义矢量 7 段数码管绘制，中文统一绑定 `LcdDisplay` 主题字体（来自 `assets` 分区内置的 `font_noto_sans_common_16_4.bin`）。
