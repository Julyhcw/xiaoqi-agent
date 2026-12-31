# ESP32-S3 定制固件指南（小柒 / `你好小柒`）

本目录保存基于上游 [`78/xiaozhi-esp32`](https://github.com/78/xiaozhi-esp32)（commit `5bfdc4c`）的最小差异补丁与配置，避免将 1.2GB 上游固件源码与编译产物直接塞入仓库。

## 改动清单（`xiaoqi_esp32s3.patch`）

1. **全双工 I2S 双声道输出** (`main/audio/codecs/no_audio_codec.cc`)：TX 槽位改为 `I2S_STD_SLOT_BOTH`，确保 MAX98357A 无论 SD_MODE 接左/右/混音都能正常发声。
2. **Duplex I2S 采样率对齐** (`main/boards/bread-compact-wifi-lcd/config.h`)：注释 `AUDIO_I2S_METHOD_SIMPLEX` 启用全双工，输入输出统一 `24000Hz`（AudioService 自动重采样至 16kHz）。
3. **2.4" ST7789 SPI 稳定性** (`main/boards/bread-compact-wifi-lcd/compact_wifi_board_lcd.cc`)：SPI 时钟降为 `10MHz`（适配杜邦线/紧凑载板走线）并增加面板初始化校验日志。
4. **自定义唤醒词「你好小柒」** (`sdkconfig.defaults.xiaoqi`)：启用 ESP-SR MultiNet7（`ni hao xiao qi`，阈值 `20`）。

## 复现编译与烧录（ESP-IDF 6.1）

```bash
# 1. 拉取上游固件并应用补丁
git clone --depth 1 https://github.com/78/xiaozhi-esp32.git
cd xiaozhi-esp32
git apply ../firmware/xiaoqi_esp32s3.patch

# 2. 复制配置并把 YOUR_SERVER_IP 改成你的云服务器 IP
cp ../firmware/sdkconfig.defaults.xiaoqi sdkconfig.defaults.local
# 编辑 sdkconfig.defaults.local 中的 CONFIG_OTA_URL

# 3. 编译（跳过外部子模块交互）
source ~/esp/esp-idf/export.sh
idf.py set-target esp32s3
IDF_SKIP_CHECK_SUBMODULES=1 GIT_TERMINAL_PROMPT=0 idf.py build

# 4. 烧录全部分区（首次或修改唤醒词时必须一起烧录 assets 分区）
idf.py -p /dev/cu.usbmodem* flash monitor
```
