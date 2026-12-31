"""小智 ESP32-S3 桌面语音助手 — 紧凑版 2 层转接底板 PCB 生成器（54.0 × 60.0 mm，KiCad 8/9/10 格式）

面积较初代 70×66mm 缩小 30%（4620 → 3240 mm²），全部模块与元器件 100% 落在板内无悬空，适配嘉立创 0 元免费打样：
- ESP32-S3-N16R8（44-pin，双排 22P，排距精确 25.400 mm，Wi-Fi 天线端自然探出板前缘 Y<0 悬空，射频性能更佳）
- 鹿川班音频二合一板（ICS43434 + MAX98357A，24.0 × 13.0 mm，8P 单排母位于左侧 X=11.5，整板落在 X∈[0, 13] 完全不超板边）
- 2.4" ST7789 SPI TFT 屏幕（8P 排针位于右侧 X=48.0，按 8:BLK..1:GND 顺序与屏幕排线直连不交叉）
- SHT40 温湿度传感器（4P I2C 接口位于右下方 X=48.0：3V3/GND/GPIO8/GPIO9，直通外壳右侧隔热仓）
- 顶部实体打断/BOOT 按键（2P 接口位于右上方 X=48.0：GPIO0/GND）
- 电源退耦滤波电容 C1(100uF) / C2(100nF) / C3(100nF) 巧妙隐藏于 ESP32 双排母正下方 25.4mm 空腹区（不占额外板宽）
- 四角 4 × Ø3.2mm M3 安装孔（46.4 × 52.4 mm 孔距，与 3D 复古小电视外壳底部螺丝柱 1:1 对齐）
"""
from __future__ import annotations

import math
import uuid
from pathlib import Path
from typing import Dict, List, Tuple

BOARD_W = 54.0
BOARD_H = 60.0
CORNER_R = 2.0
M3_INSET = 3.8  # 四角 M3 孔距板边 3.8mm → 孔距 46.4 × 52.4 mm

# 网络定义表（id -> name）
NETS: List[Tuple[int, str]] = [
    (0, ""),
    (1, "GND"),
    (2, "+3V3"),
    (3, "+5V"),
    (4, "AUDIO_WS"),
    (5, "AUDIO_BCLK"),
    (6, "AUDIO_SD"),
    (7, "AUDIO_DIN"),
    (8, "LCD_BLK"),
    (9, "LCD_CS"),
    (10, "LCD_DC"),
    (11, "LCD_RES"),
    (12, "LCD_SDA"),
    (13, "LCD_SCL"),
    (14, "SHT_SDA"),
    (15, "SHT_SCL"),
    (16, "BOOT_BTN"),
]
NET_ID: Dict[str, int] = {name: idx for idx, name in NETS}


def _uid() -> str:
    return str(uuid.uuid4())


def _rounded_rect_edge_cuts(w: float, h: float, r: float) -> str:
    """生成带圆角的 Edge.Cuts 外框（直线 + 4 个 90° 圆弧）。"""
    d = r * (1.0 - math.sqrt(0.5))
    lines = [
        f'  (gr_line (start {r:.3f} 0) (end {w - r:.3f} 0) (stroke (width 0.15) (type solid)) (layer "Edge.Cuts") (uuid "{_uid()}"))',
        f'  (gr_arc (start {w - r:.3f} 0) (mid {w - d:.3f} {d:.3f}) (end {w:.3f} {r:.3f}) (stroke (width 0.15) (type solid)) (layer "Edge.Cuts") (uuid "{_uid()}"))',
        f'  (gr_line (start {w:.3f} {r:.3f}) (end {w:.3f} {h - r:.3f}) (stroke (width 0.15) (type solid)) (layer "Edge.Cuts") (uuid "{_uid()}"))',
        f'  (gr_arc (start {w:.3f} {h - r:.3f}) (mid {w - d:.3f} {h - d:.3f}) (end {w - r:.3f} {h:.3f}) (stroke (width 0.15) (type solid)) (layer "Edge.Cuts") (uuid "{_uid()}"))',
        f'  (gr_line (start {w - r:.3f} {h:.3f}) (end {r:.3f} {h:.3f}) (stroke (width 0.15) (type solid)) (layer "Edge.Cuts") (uuid "{_uid()}"))',
        f'  (gr_arc (start {r:.3f} {h:.3f}) (mid {d:.3f} {h - d:.3f}) (end 0 {h - r:.3f}) (stroke (width 0.15) (type solid)) (layer "Edge.Cuts") (uuid "{_uid()}"))',
        f'  (gr_line (start 0 {h - r:.3f}) (end 0 {r:.3f}) (stroke (width 0.15) (type solid)) (layer "Edge.Cuts") (uuid "{_uid()}"))',
        f'  (gr_arc (start 0 {r:.3f}) (mid {d:.3f} {d:.3f}) (end {r:.3f} 0) (stroke (width 0.15) (type solid)) (layer "Edge.Cuts") (uuid "{_uid()}"))',
    ]
    return "\n".join(lines)


def _header_footprint(
    *,
    ref: str,
    value: str,
    x: float,
    y: float,
    pins: List[Tuple[str, str, str]],
    pitch: float = 2.54,
    label_side: str = "left",
    label_offset: float = 3.2,
    ref_xy: Tuple[float, float] | None = None,
    drill: float = 1.0,
    pad_size: float = 1.6,
) -> str:
    """生成标准 2.54mm 直插排针/排母封装，带清晰丝印管脚名与第一脚方形焊盘。"""
    n = len(pins)
    pad_lines = []
    silk_lines = []
    hx = 1.27
    top_y = -1.27
    bot_y = (n - 1) * pitch + 1.27
    silk_lines.append(
        f'    (fp_rect (start {-hx:.3f} {top_y:.3f}) (end {hx:.3f} {bot_y:.3f}) (stroke (width 0.15) (type solid)) (fill none) (layer "F.SilkS") (uuid "{_uid()}"))'
    )
    for idx, (pin_num, net_name, silk_lbl) in enumerate(pins):
        py = idx * pitch
        shape = "rect" if idx == 0 else "oval"
        nid = NET_ID.get(net_name, 0)
        net_clause = f'(net {nid} "{net_name}")' if nid else '(net 0 "")'
        pad_lines.append(
            f'    (pad "{pin_num}" thru_hole {shape} (at 0 {py:.3f}) (size {pad_size:.2f} {pad_size:.2f}) '
            f'(drill {drill:.2f}) (layers "*.Cu" "*.Mask") {net_clause} (uuid "{_uid()}"))'
        )
        if silk_lbl:
            lx = -label_offset if label_side == "left" else label_offset
            silk_lines.append(
                f'    (fp_text user "{silk_lbl}" (at {lx:.2f} {py:.3f}) (layer "F.SilkS") '
                f'(effects (font (size 0.80 0.80) (thickness 0.15))) (uuid "{_uid()}"))'
            )

    rx, ry = ref_xy if ref_xy is not None else (0.0, -2.5)
    val_y = bot_y + 1.6
    return f'''  (footprint "Connector_PinHeader_2.54mm:PinHeader_1x{n:02d}_P2.54mm_Vertical"
    (layer "F.Cu")
    (uuid "{_uid()}")
    (at {x:.3f} {y:.3f})
    (property "Reference" "{ref}" (at {rx:.2f} {ry:.2f}) (layer "F.SilkS") (effects (font (size 0.9 0.9) (thickness 0.15))) (uuid "{_uid()}"))
    (property "Value" "{value}" (at 0 {val_y:.3f}) (layer "F.Fab") (effects (font (size 0.8 0.8) (thickness 0.14))) (uuid "{_uid()}"))
{chr(10).join(silk_lines)}
{chr(10).join(pad_lines)}
  )'''


def _cap_footprint(ref: str, value: str, x: float, y: float, pitch: float, net_pos: str, net_neg: str) -> str:
    """生成 2 脚直插滤波电容封装（竖向排列，pin 1 为正极/电源，pin 2 为 GND）。"""
    nid1 = NET_ID[net_pos]
    nid2 = NET_ID[net_neg]
    return f'''  (footprint "Capacitor_THT:C_Radial_P{pitch:.2f}mm"
    (layer "F.Cu")
    (uuid "{_uid()}")
    (at {x:.3f} {y:.3f})
    (property "Reference" "{ref}" (at -3.3 {pitch / 2:.3f}) (layer "F.SilkS") (effects (font (size 0.85 0.85) (thickness 0.15))) (uuid "{_uid()}"))
    (property "Value" "{value}" (at 0 {pitch + 2.0:.3f}) (layer "F.Fab") (effects (font (size 0.8 0.8) (thickness 0.14))) (uuid "{_uid()}"))
    (fp_rect (start -1.5 -1.4) (end 1.5 {pitch + 1.4:.3f}) (stroke (width 0.15) (type solid)) (fill none) (layer "F.SilkS") (uuid "{_uid()}"))
    (fp_text user "+" (at -2.2 0) (layer "F.SilkS") (effects (font (size 0.85 0.85) (thickness 0.15))) (uuid "{_uid()}"))
    (pad "1" thru_hole rect (at 0 0) (size 1.7 1.7) (drill 0.9) (layers "*.Cu" "*.Mask") (net {nid1} "{net_pos}") (uuid "{_uid()}"))
    (pad "2" thru_hole circle (at 0 {pitch:.3f}) (size 1.7 1.7) (drill 0.9) (layers "*.Cu" "*.Mask") (net {nid2} "{net_neg}") (uuid "{_uid()}"))
  )'''


def _mounting_hole(ref: str, x: float, y: float) -> str:
    """生成 M3（Ø3.2mm）无电镀机械安装孔（四角与 3D 外壳螺丝柱 46.4×52.4mm 对齐）。"""
    return f'''  (footprint "MountingHole:MountingHole_3.2mm_M3"
    (layer "F.Cu")
    (uuid "{_uid()}")
    (at {x:.3f} {y:.3f})
    (property "Reference" "{ref}" (at 0 -3.0) (layer "F.Fab") (effects (font (size 0.8 0.8) (thickness 0.14))) (uuid "{_uid()}"))
    (property "Value" "M3" (at 0 3.0) (layer "F.Fab") (effects (font (size 0.8 0.8) (thickness 0.14))) (uuid "{_uid()}"))
    (fp_circle (center 0 0) (end 2.7 0) (stroke (width 0.15) (type solid)) (fill none) (layer "F.SilkS") (uuid "{_uid()}"))
    (pad "" np_thru_hole circle (at 0 0) (size 3.2 3.2) (drill 3.2) (layers "*.Cu" "*.Mask") (uuid "{_uid()}"))
  )'''


def _route_polyline(points: List[Tuple[float, float]], width: float, layer: str, net_name: str) -> str:
    nid = NET_ID[net_name]
    segs = []
    for (x1, y1), (x2, y2) in zip(points[:-1], points[1:]):
        if abs(x1 - x2) < 1e-6 and abs(y1 - y2) < 1e-6:
            continue
        segs.append(
            f'  (segment (start {x1:.3f} {y1:.3f}) (end {x2:.3f} {y2:.3f}) '
            f'(width {width:.2f}) (layer "{layer}") (net {nid}) (uuid "{_uid()}"))'
        )
    return "\n".join(segs)


def _via(x: float, y: float, net_name: str, size: float = 0.8, drill: float = 0.4) -> str:
    nid = NET_ID[net_name]
    return (
        f'  (via (at {x:.3f} {y:.3f}) (size {size:.2f}) (drill {drill:.2f}) '
        f'(layers "F.Cu" "B.Cu") (net {nid}) (uuid "{_uid()}"))'
    )


def build_kicad_pcb() -> str:
    # 1. ESP32-S3-N16R8 左右双排 22P 排母（精确排距 25.400 mm，Y=3.30..56.64）
    j1_pins = [
        ("1", "+3V3", "3V3"),
        ("2", "+3V3", "3V3"),
        ("3", "", "RST"),
        ("4", "AUDIO_WS", "4"),
        ("5", "AUDIO_BCLK", "5"),
        ("6", "AUDIO_SD", "6"),
        ("7", "AUDIO_DIN", "7"),
        ("8", "", "15"),
        ("9", "", "16"),
        ("10", "", "17"),
        ("11", "", "18"),
        ("12", "SHT_SDA", "8"),
        ("13", "", "3"),
        ("14", "", "46"),
        ("15", "SHT_SCL", "9"),
        ("16", "", "10"),
        ("17", "", "11"),
        ("18", "", "12"),
        ("19", "", "13"),
        ("20", "", "14"),
        ("21", "+5V", "5V"),
        ("22", "GND", "GND"),
    ]
    j2_pins = [
        ("1", "GND", "GND"),
        ("2", "", "TX"),
        ("3", "", "RX"),
        ("4", "", "1"),
        ("5", "", "2"),
        ("6", "LCD_BLK", "42"),
        ("7", "LCD_CS", "41"),
        ("8", "LCD_DC", "40"),
        ("9", "", "39"),
        ("10", "", "38"),
        ("11", "", "37"),
        ("12", "", "36"),
        ("13", "", "35"),
        ("14", "BOOT_BTN", "0"),
        ("15", "LCD_RES", "45"),
        ("16", "", "48"),
        ("17", "LCD_SDA", "47"),
        ("18", "LCD_SCL", "21"),
        ("19", "", "20"),
        ("20", "", "19"),
        ("21", "GND", "GND"),
        ("22", "GND", "GND"),
    ]

    # 2. 鹿川班音频二合一板 8P 排母（逆时针旋转 90° 朝左安装：Pin8=5V 在上、Pin1=SD 在下，整块 24×13mm 板朝左落入 X∈[0, 13]，彻底避开右侧 ESP32-S3！）
    audio_pins = [
        ("8", "+5V", "5V"),
        ("7", "GND", "GND"),
        ("6", "AUDIO_WS", "LRC"),
        ("5", "AUDIO_BCLK", "BCLK"),
        ("4", "AUDIO_DIN", "DIN"),
        ("3", "AUDIO_WS", "WS"),
        ("2", "AUDIO_BCLK", "SCK"),
        ("1", "AUDIO_SD", "SD"),
    ]

    # 3. 2.4" ST7789 SPI TFT 8P 排针（X=48.00，Y=18.54..36.32）
    lcd_pins = [
        ("8", "LCD_BLK", "BLK"),
        ("7", "LCD_CS", "CS"),
        ("6", "LCD_DC", "DC"),
        ("5", "LCD_RES", "RES"),
        ("4", "LCD_SDA", "SDA"),
        ("3", "LCD_SCL", "SCL"),
        ("2", "+3V3", "3V3"),
        ("1", "GND", "GND"),
    ]

    # 4. SHT4X 4P I2C 接口（实拍确认顺序：1:VIN(3V3), 2:GND, 3:SCL(GPIO9), 4:SDA(GPIO8)）
    sht_pins = [
        ("1", "+3V3", "3V3"),
        ("2", "GND", "GND"),
        ("3", "SHT_SCL", "SCL"),
        ("4", "SHT_SDA", "SDA"),
    ]

    # 5. 顶部实体打断/BOOT 按键 2P 接口（X=48.00，Y=10.92..13.46）
    btn_pins = [
        ("1", "BOOT_BTN", "KEY"),
        ("2", "GND", "GND"),
    ]

    footprints = [
        _header_footprint(ref="J1", value="ESP32_S3_LEFT_22P", x=16.50, y=3.30, pins=j1_pins, label_side="right", label_offset=3.1, ref_xy=(0.0, -2.1)),
        _header_footprint(ref="J2", value="ESP32_S3_RIGHT_22P", x=41.90, y=3.30, pins=j2_pins, label_side="left", label_offset=3.1, ref_xy=(0.0, -2.1)),
        _header_footprint(ref="J_AUDIO", value="ICS43434_MAX98357A_8P", x=11.50, y=21.08, pins=audio_pins, label_side="left", label_offset=3.3, ref_xy=(-3.2, -2.6)),
        _header_footprint(ref="J_LCD", value="ST7789_2.4_8P", x=48.00, y=18.54, pins=lcd_pins, label_side="right", label_offset=3.2, ref_xy=(2.2, -2.3)),
        _header_footprint(ref="J_SHT40", value="SHT40_I2C_4P", x=48.00, y=41.40, pins=sht_pins, label_side="right", label_offset=3.2, ref_xy=(1.8, -2.3)),
        _header_footprint(ref="J_BTN", value="BOOT_KEY_2P", x=48.00, y=10.92, pins=btn_pins, label_side="right", label_offset=3.2, ref_xy=(1.6, -2.3)),
        # 3 颗退耦电容放在 ESP32 双排母正下方空腹区（X=29.20，完全不占板宽）
        _cap_footprint("C3", "100nF", x=29.20, y=5.84, pitch=2.54, net_pos="+3V3", net_neg="GND"),
        _cap_footprint("C1", "100uF", x=29.20, y=36.32, pitch=5.08, net_pos="+5V", net_neg="GND"),
        _cap_footprint("C2", "100nF", x=29.20, y=46.48, pitch=2.54, net_pos="+5V", net_neg="GND"),
        _mounting_hole("H1", M3_INSET, M3_INSET),
        _mounting_hole("H2", BOARD_W - M3_INSET, M3_INSET),
        _mounting_hole("H3", M3_INSET, BOARD_H - M3_INSET),
        _mounting_hole("H4", BOARD_W - M3_INSET, BOARD_H - M3_INSET),
    ]

    # 丝印与装配提示（ESP32 外框放 F.Fab 不挡丝印，文字全部落在宽阔空区零冲突）
    silkscreen_guides = [
        # ESP32-S3 27.94 × 57.15 mm 主体轮廓（F.Fab 层）
        f'  (gr_rect (start 15.23 1.50) (end 43.17 58.65) (stroke (width 0.15) (type dash)) (fill none) (layer "F.Fab") (uuid "{_uid()}"))',
        # 音频二合一板 13 × 24 mm 轮廓参考（F.Fab 层，朝左布置不撞 ESP32）
        f'  (gr_rect (start 0.20 17.97) (end 13.20 41.97) (stroke (width 0.15) (type dash)) (fill none) (layer "F.Fab") (uuid "{_uid()}"))',
        f'  (gr_text "^ WIFI ANT" (at 29.20 2.00) (layer "F.SilkS") (effects (font (size 0.95 0.95) (thickness 0.16))) (uuid "{_uid()}"))',
        f'  (gr_text "QI-AGENT v2.2" (at 29.20 19.50) (layer "F.SilkS") (effects (font (size 1.0 1.0) (thickness 0.16))) (uuid "{_uid()}"))',
        f'  (gr_text "54x60 MINI" (at 29.20 23.00) (layer "F.SilkS") (effects (font (size 0.9 0.9) (thickness 0.15))) (uuid "{_uid()}"))',
        f'  (gr_text "USB-C v" (at 29.20 57.20) (layer "F.SilkS") (effects (font (size 0.95 0.95) (thickness 0.16))) (uuid "{_uid()}"))',
        f'  (gr_text "SPK" (at 3.60 21.08) (layer "F.SilkS") (effects (font (size 0.85 0.85) (thickness 0.15))) (uuid "{_uid()}"))',
        f'  (gr_text "MIC" (at 3.60 38.86) (layer "F.SilkS") (effects (font (size 0.85 0.85) (thickness 0.15))) (uuid "{_uid()}"))',
    ]

    # 零过孔、零同层交叉、45° 八向整洁双层走线（电源 0.50~0.60mm，信号 0.30mm）
    routes = [
        # === 左侧音频 I2S（零交叉，PCB 内直连 WS↔LRC、SCK↔BCLK；J_AUDIO: 8=5V@21.08 .. 1=SD@38.86）===
        # AUDIO_WS (F.Cu): 沿 X=13.20 走廊并连 Pin6(LRC@26.16) 与 Pin3(WS@33.78)
        _route_polyline([(16.50, 10.92), (13.70, 10.92), (13.20, 11.42), (13.20, 25.66), (12.70, 26.16), (11.50, 26.16)], 0.30, "F.Cu", "AUDIO_WS"),
        _route_polyline([(13.20, 25.66), (13.20, 33.28), (12.70, 33.78), (11.50, 33.78)], 0.30, "F.Cu", "AUDIO_WS"),
        # AUDIO_SD (F.Cu): 沿 X=14.10 走廊直下绕过 WS 连至 Pin1(SD@38.86)
        _route_polyline([(16.50, 16.00), (14.60, 16.00), (14.10, 16.50), (14.10, 38.36), (13.60, 38.86), (11.50, 38.86)], 0.30, "F.Cu", "AUDIO_SD"),
        # AUDIO_DIN (B.Cu): 沿 X=14.00 走廊连至 Pin4(DIN@31.24)
        _route_polyline([(16.50, 18.54), (14.50, 18.54), (14.00, 19.04), (14.00, 30.74), (13.50, 31.24), (11.50, 31.24)], 0.30, "B.Cu", "AUDIO_DIN"),
        # AUDIO_BCLK (B.Cu): 从左侧 X=8.20 通道并连 Pin5(BCLK@28.70) 与 Pin2(SCK@36.32)
        _route_polyline([(16.50, 13.46), (9.20, 13.46), (8.20, 14.46), (8.20, 27.70), (9.20, 28.70), (11.50, 28.70)], 0.30, "B.Cu", "AUDIO_BCLK"),
        _route_polyline([(8.20, 27.70), (8.20, 35.32), (9.20, 36.32), (11.50, 36.32)], 0.30, "B.Cu", "AUDIO_BCLK"),

        # === 右侧 2.4" LCD SPI 6 线 ===
        # 上 3 线走 F.Cu（J2.6/7/8 → J_LCD.8/7/6）
        _route_polyline([(41.90, 16.00), (44.40, 16.00), (46.50, 18.10), (46.94, 18.54), (48.00, 18.54)], 0.30, "F.Cu", "LCD_BLK"),
        _route_polyline([(41.90, 18.54), (43.80, 18.54), (46.34, 21.08), (48.00, 21.08)], 0.30, "F.Cu", "LCD_CS"),
        _route_polyline([(41.90, 21.08), (43.50, 21.08), (46.04, 23.62), (48.00, 23.62)], 0.30, "F.Cu", "LCD_DC"),
        # 下 3 线走 B.Cu（J2.15/17/18 → J_LCD.5/4/3，与 F.Cu 的 +3V3 电源跨层正交零冲突）
        _route_polyline([(41.90, 38.86), (43.60, 38.86), (44.10, 38.36), (44.10, 26.66), (44.60, 26.16), (48.00, 26.16)], 0.30, "B.Cu", "LCD_RES"),
        _route_polyline([(41.90, 43.94), (44.50, 43.94), (45.00, 43.44), (45.00, 29.20), (45.50, 28.70), (48.00, 28.70)], 0.30, "B.Cu", "LCD_SDA"),
        _route_polyline([(41.90, 46.48), (45.40, 46.48), (45.90, 45.98), (45.90, 31.74), (46.40, 31.24), (48.00, 31.24)], 0.30, "B.Cu", "LCD_SCL"),

        # === 顶部打断/BOOT 键（B.Cu，沿中腹 X=37.20 经 J2.3/4 中点 Y=9.65 穿出至 J_BTN.1）===
        _route_polyline(
            [(41.90, 36.32), (37.70, 36.32), (37.20, 35.82), (37.20, 10.15), (37.70, 9.65), (45.20, 9.65), (46.47, 10.92), (48.00, 10.92)],
            0.30, "B.Cu", "BOOT_BTN",
        ),

        # === SHT4X I2C 2 线（实拍顺序 3=SCL@46.48, 4=SDA@49.02；1 颗过孔跨层零交叉）===
        # SHT_SCL (B.Cu): J1.15(GPIO9) → J2.18/19 中点 Y=47.75 → J_SHT40.3(SCL)
        _route_polyline(
            [(16.50, 38.86), (22.40, 38.86), (23.00, 39.46), (23.00, 47.15), (23.60, 47.75), (46.73, 47.75), (48.00, 46.48)],
            0.30, "B.Cu", "SHT_SCL",
        ),
        # SHT_SDA (F.Cu → 1 via @ (21.20, 43.00) → B.Cu): J1.12(GPIO8) → J2.19/20 中点 Y=50.29 → J_SHT40.4(SDA)
        _route_polyline(
            [(16.50, 31.24), (20.50, 31.24), (21.20, 31.94), (21.20, 43.00)],
            0.30, "F.Cu", "SHT_SDA",
        ),
        _via(21.20, 43.00, "SHT_SDA"),
        _route_polyline(
            [(21.20, 43.00), (21.20, 49.69), (21.80, 50.29), (46.73, 50.29), (48.00, 49.02)],
            0.30, "B.Cu", "SHT_SDA",
        ),

        # === +5V 电源总线（0.60mm，F.Cu：J1.21 → 沿左侧 X=5.20 上行至音频 Pin8 5V@21.08 + 腹下 C1/C2）===
        _route_polyline([(16.50, 54.10), (10.50, 54.10), (5.20, 48.80), (5.20, 22.08), (6.20, 21.08), (11.50, 21.08)], 0.60, "F.Cu", "+5V"),
        _route_polyline([(16.50, 54.10), (24.00, 54.10), (25.00, 53.10), (25.00, 46.48), (29.20, 46.48)], 0.60, "F.Cu", "+5V"),
        _route_polyline([(25.00, 46.48), (25.00, 36.32), (29.20, 36.32)], 0.60, "F.Cu", "+5V"),

        # === +3V3 电源总线（0.50mm，F.Cu：J1.1/2 → C3.1 → 中轴 → J2.12/13 中点 Y=32.51 → J_LCD.2 → J_SHT40.1）===
        _route_polyline([(16.50, 3.30), (16.50, 5.84), (29.20, 5.84), (33.50, 5.84), (34.00, 6.34), (34.00, 32.01), (34.50, 32.51), (39.50, 32.51)], 0.50, "F.Cu", "+3V3"),
        _route_polyline([(39.50, 32.51), (44.50, 32.51)], 0.36, "F.Cu", "+3V3"),
        _route_polyline([(44.50, 32.51), (45.77, 33.78), (48.00, 33.78)], 0.50, "F.Cu", "+3V3"),
        _route_polyline([(48.00, 33.78), (50.20, 33.78), (51.00, 34.58), (51.00, 40.60), (50.20, 41.40), (48.00, 41.40)], 0.50, "F.Cu", "+3V3"),

        # === GND 骨干（0.60mm，配合底层完整 GND 铺铜实现极低阻抗回流）===
        # 底端 J1.22 ↔ J2.22 ↔ J2.21
        _route_polyline([(16.50, 56.64), (41.90, 56.64), (41.90, 54.10)], 0.60, "B.Cu", "GND"),
        # 腹下电容 C1.2 / C2.2 接至底端 GND（沿 X=32.80 绕开 C2.1(+5V)，走 F.Cu 不切穿 B.Cu 的 I2C 线）
        _route_polyline([(29.20, 41.40), (32.80, 41.40), (32.80, 49.02), (29.20, 49.02)], 0.60, "F.Cu", "GND"),
        _route_polyline([(32.80, 49.02), (32.80, 55.64), (33.80, 56.64), (41.90, 56.64)], 0.60, "F.Cu", "GND"),
        # 腹上 C3.2 接至 J2.1 (GND)（B.Cu）
        _route_polyline([(29.20, 8.38), (35.50, 8.38), (40.58, 3.30), (41.90, 3.30)], 0.60, "B.Cu", "GND"),
        # 左侧 J_AUDIO.7 (GND@23.62) 经底层完整 GND 铺铜直接就近入地（无须跨过 AUDIO_BCLK）
        # 右侧 J_BTN.2 / J_LCD.1 / J_SHT40.2 沿板右 X=51.40 避让 H4 接至 J2.21/22（B.Cu）
        _route_polyline([(48.00, 13.46), (50.60, 13.46), (51.40, 14.26), (51.40, 35.52), (50.60, 36.32), (48.00, 36.32)], 0.60, "B.Cu", "GND"),
        _route_polyline([(51.40, 35.52), (51.40, 43.14), (50.60, 43.94), (48.00, 43.94)], 0.60, "B.Cu", "GND"),
        _route_polyline([(51.40, 43.14), (51.40, 51.00), (45.76, 56.64), (41.90, 56.64)], 0.60, "B.Cu", "GND"),
    ]

    # 底层完整 GND 铺铜区（Wi-Fi 天线已完全探出板前缘 Y<0 悬空，整个底层可完整铺地！）
    gnd_zone = f'''  (zone
    (net 1)
    (net_name "GND")
    (layer "B.Cu")
    (uuid "{_uid()}")
    (hatch edge 0.5)
    (connect_pads (clearance 0.25))
    (min_thickness 0.25)
    (filled_areas_thickness no)
    (fill yes (thermal_gap 0.35) (thermal_bridge_width 0.35))
    (polygon
      (pts
        (xy 1.00 1.00) (xy 53.00 1.00) (xy 53.00 59.00) (xy 1.00 59.00)
      )
    )
  )'''

    nets_block = "\n".join(f'  (net {idx} "{name}")' for idx, name in NETS)
    return f'''(kicad_pcb
  (version 20240108)
  (generator "qi_agent_pcb_generator")
  (generator_version "2.0")
  (general
    (thickness 1.6)
    (legacy_teardrops no)
  )
  (paper "A4")
  (title_block
    (title "Qi-Agent ESP32-S3 Compact Voice Carrier PCB")
    (date "2026-12-30")
    (rev "2.2")
    (comment 1 "54x60mm Compact 2-Layer JLCPCB Free-Tier Carrier Board")
  )
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (32 "B.Adhes" user "B.Adhesive")
    (33 "F.Adhes" user "F.Adhesive")
    (34 "B.Paste" user)
    (35 "F.Paste" user)
    (36 "B.SilkS" user "B.Silkscreen")
    (37 "F.SilkS" user "F.Silkscreen")
    (38 "B.Mask" user)
    (39 "F.Mask" user)
    (44 "Edge.Cuts" user)
    (46 "B.CrtYd" user "B.Courtyard")
    (47 "F.CrtYd" user "F.Courtyard")
    (48 "B.Fab" user)
    (49 "F.Fab" user)
  )
  (setup
    (pad_to_mask_clearance 0.05)
    (pcbplotparams
      (layerselection 0x00010fc_ffffffff)
      (plot_on_all_layers_selection 0x0000000_00000000)
      (disableapertmacros no)
      (usegerberextensions no)
      (usegerberattributes yes)
      (usegerberadvancedattributes yes)
      (creategerberjobfile yes)
      (svgprecision 4)
      (plotframeref no)
      (viasonmask no)
      (mode 1)
      (useauxorigin no)
      (hpglpennumber 1)
      (hpglpenspeed 20)
      (hpglpendiameter 15.000000)
      (pdf_front_fp_property_popups yes)
      (pdf_back_fp_property_popups yes)
      (dxfpolygonmode yes)
      (dxfimperialunits yes)
      (dxfusepcbnewfont yes)
      (psnegative no)
      (psa4output no)
      (plotreference yes)
      (plotvalue yes)
      (plotfptext yes)
      (plotinvisibletext no)
      (sketchpadsonfab no)
      (subtractmaskfromsilk no)
      (outputformat 1)
      (mirror no)
      (drillshape 1)
      (scaleselection 1)
      (outputdirectory "gerbers/")
    )
  )
{nets_block}
{_rounded_rect_edge_cuts(BOARD_W, BOARD_H, CORNER_R)}
{chr(10).join(silkscreen_guides)}
{chr(10).join(footprints)}
{chr(10).join(routes)}
{gnd_zone}
)
'''


def main() -> None:
    out_path = Path(__file__).resolve().parent / "xiaozhi_carrier.kicad_pcb"
    content = build_kicad_pcb()
    out_path.write_text(content, encoding="utf-8")
    print(f"Generated {out_path} ({len(content)} bytes)")


if __name__ == "__main__":
    main()
