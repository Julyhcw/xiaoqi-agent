"""小智 ESP32-S3 桌面语音助手 — 圆润复古小电视多色分件 3D 打印外壳（Build123d）

外观风格：圆润复古小电视（大圆角奶胖机身 + 独立薄荷蓝电视屏框 + 顶部黄色兔耳天线 + 右侧双复古旋钮 + 黄色格栅）
内部工程：100% 锁定你所有实测硬件尺寸，无需再改底板或屏幕安装方式：
1. front_housing（红色主壳）：
   - 124 × 82 × 88 mm 大圆角复古电视机身（四角 R18 + 前缘 R8 饱满倒圆，底面纯平稳放桌面）
   - 2.4" ST7789 屏幕精确视窗（49.6 × 37.4 mm，排针朝右，AA 偏心 +2.22 mm 补偿，4 颗 M3 柱 66 × 38 mm、高 2.75 mm）
   - 右侧独立 SHT40 温湿度隔热透气仓（全高 2 mm 隔热挡板 + 正面黄色格栅进气槽 + 右侧百叶槽 + 2 颗 M2 固定柱）
   - 底部 4 颗 M3 转接底板固定柱（62.0 × 58.0 mm，与 xiaozhi_carrier.kicad_pcb 1:1 对齐）+ 4 个脚垫沉槽
   - 顶部左前隐藏式 INMP441 三孔麦克风阵 + 右上预留纯平公仔摆放台（可粘盲盒公仔）
   - 右上旋钮位背通 Ø12.2 mm 孔（可装实体打断按键，把复古旋钮变成可按的打断键！）
2. rear_cover（红色后盖）：
   - 与机身齐平的大圆角背板 + 2 mm 定位止口（0.25 mm 打印间隙）+ 4 颗 M3 沉头螺丝孔
   - 背面 30.5 × 20.5 mm 腔体喇叭限位围框 + 5 槽出音格栅（背对麦克风降回声）
   - 底部 24 × 11 mm 双 Type-C 窗 + 顶部散热排气槽
3. 独立分色拼装装饰/功能件（单色打印机也能轻松分色打印后卡入/点胶）：
   - screen_bezel（薄荷蓝凸起圆角电视屏框）
   - antenna（黄色阶梯底座 + V 型兔耳天线）
   - knob_top / knob_bottom（白色复古双旋钮，右上旋钮可兼作打断键帽）
   - front_grille（黄色 4 条复古百叶装饰格栅，镂空直通 SHT40 隔热仓）
"""
from __future__ import annotations

import math
from build123d import (
    Align,
    Axis,
    Box,
    BuildLine,
    BuildPart,
    BuildSketch,
    Circle,
    Color,
    Compound,
    Cylinder,
    Edge,
    Locations,
    Mode,
    Plane,
    Rectangle,
    RectangleRounded,
    Rot,
    SlotOverall,
    Sphere,
    Spline,
    Vector,
    add,
    chamfer,
    extrude,
    fillet,
    loft,
    make_face,
    scale,
)

# ==============================================================================
# 可调参数区（单位：mm，已按你发来的实测厂图精确锁定）
# ==============================================================================

# 1. 复古电视机身总体尺寸
BODY_W = 124.0            # 外壳总宽 (X)
BODY_H = 88.0             # 外壳总高 (Z)
BODY_D = 74.0             # 外壳总深 (Y，同步紧凑版 54×60mm 底板从 82mm 减薄至 74mm，整机更小巧精致)
WALL = 3.0                # 主壳壁厚（保证大圆角过渡处壁厚充足）
REAR_THICK = 3.0          # 后盖厚度
CORNER_R = 18.0           # 电视正背面四角大圆角半径（圆润可爱关键参数）
FRONT_FILLET = 7.5        # 前缘饱满圆角半径
PRINT_CLEARANCE = 0.25    # FDM 拼装单边间隙

# 2. 2.4" ST7789 屏幕精确参数（原厂图：PCB 71×44mm，孔距 66×38mm，AA 48.96×36.72mm，排针朝右）
LCD_WIN_CENTER_X = -11.0  # 视窗中心 X（偏左，右侧排布双旋钮 + 黄色格栅）
LCD_WIN_CENTER_Z = 44.0   # 视窗中心 Z（垂直居中）
LCD_AA_OFFSET_X = 2.22    # AA 相对 4 孔中心偏移（排针朝右时 AA 偏右 +2.22mm）
LCD_PCB_CENTER_X = LCD_WIN_CENTER_X - LCD_AA_OFFSET_X  # 螺丝柱中心 X = -13.22mm
LCD_WIN_W = 49.6          # 正面可视视窗宽
LCD_WIN_H = 37.4          # 正面可视视窗高
LCD_HOLE_PITCH_X = 66.0   # 屏幕 PCB 横向孔距
LCD_HOLE_PITCH_Y = 38.0   # 屏幕 PCB 纵向孔距
LCD_BOSS_OD = 5.6         # 屏幕固定柱外径（距 58.9mm 玻璃留 0.75mm 安全间隙）
LCD_BOSS_ID = 2.7         # M3 自攻底孔
LCD_BOSS_H = 2.75         # 精准匹配 2.64mm LCM 厚度

# 3. 独立薄荷蓝屏框参数
BEZEL_OUT_W = 68.0
BEZEL_OUT_H = 54.0
BEZEL_OUT_R = 12.0
BEZEL_PROTRUDE = 3.2      # 向前凸出厚度
BEZEL_STEP_D = 1.0        # 嵌入前壳定位浅槽深度

# 4. 右侧双旋钮 & 黄色 SHT40 格栅坐标
CTRL_X = 39.0             # 右侧控制区中心 X
KNOB_TOP_Z = 60.5         # 上旋钮 Z（内背通 Ø12.2mm 孔，可装实体打断键）
KNOB_BOT_Z = 42.5         # 下旋钮 Z
KNOB_OD = 15.6            # 旋钮外径
GRILLE_Z = 24.5           # 黄色 4 条格栅中心 Z
GRILLE_W = 15.6
GRILLE_H = 14.4

# 5. 顶部兔耳天线、麦克风孔 & 右上趴电视可爱猫咪公仔头
ANT_X = -35.0
ANT_Y = 26.0
MIC_X = -11.0
MIC_Y = 22.0
MIC_HOLE_D = 2.2
KITTY_X = 22.0            # 猫咪头中心 X（右上位置，左侧完全避让麦克风孔与天线）
KITTY_Y = 28.0            # 猫咪头中心 Y（小爪子探到前缘上方）

# 6. 右侧 SHT40 独立隔热透气仓
SHT_BAFFLE_X = 29.0       # 隔热挡板中心 X（挡板右侧 X ∈ [30, 59] 为独立透气仓，主仓 X ∈ [-59, 28] 宽 87mm）
SHT_BAFFLE_T = 2.0
SHT_HOLE_PITCH = 10.0

# 7. 底部 54×60mm 紧凑版转接底板 PCB 安装柱（与 xiaozhi_carrier.kicad_pcb v2.0 1:1 对齐）& 双 Type-C 窗
PCB_CENTER_X = -10.0      # PCB 跨 [-37, +17]，宽裕位于左侧主仓内（左留 22mm，右距隔热板 11mm）
PCB_W = 54.0
PCB_D = 60.0
PCB_HOLE_PITCH_X = 46.4
PCB_HOLE_PITCH_Y = 52.4
PCB_STANDOFF_H = 4.5
PCB_STANDOFF_OD = 6.4
PCB_STANDOFF_ID = 2.7
USBC_CENTER_X = PCB_CENTER_X + 2.2  # ESP32 双排母中心距板中心偏移 +2.2mm，双 Type-C 窗精确对正接口
USBC_SLOT_W = 24.0
USBC_SLOT_H = 11.0
USBC_CENTER_Z = 18.5

# 8. 背面腔体喇叭（背对麦克风）
SPK_CENTER_X = -10.0
SPK_CENTER_Z = 50.0
SPK_W = 30.5
SPK_H = 20.5
SPK_CRADLE_D = 6.5

# 9. 四角后盖 M3 螺丝柱（避开 R18 大圆角，落在内部四角直线边缘内侧）
Y_SPLIT = BODY_D - REAR_THICK  # Y = 79.0mm
BOSS_X_OFF = BODY_W / 2.0 - 15.0  # ±47.0mm
BOSS_Z_BOT = 12.5
BOSS_Z_TOP = BODY_H - 12.5
BOSS_OD = 7.6
BOSS_ID = 2.7
BOSS_LEN = 12.0

CORNER_BOSS_XZ = [
    (-BOSS_X_OFF, BOSS_Z_BOT),
    (BOSS_X_OFF, BOSS_Z_BOT),
    (-BOSS_X_OFF, BOSS_Z_TOP),
    (BOSS_X_OFF, BOSS_Z_TOP),
]


def build_front_housing():
    """构建圆润复古红色电视前主壳（大圆角奶胖外形 + 全套精准内部安装柱与 SHT40 隔热仓）。"""
    # 注意：Plane.XZ 法向为 -Y，offset(-Y0) 在 Y=Y0，负 extrude 朝后 (+Y)，正 extrude 朝前 (-Y)
    # 1. 外壳实心体（Y = 0 .. Y_SPLIT，四角 R18 大圆角 + 前面四周 R7.5 饱满圆角）
    with BuildPart() as outer_bp:
        with BuildSketch(Plane.XZ):
            with Locations((0.0, BODY_H / 2.0)):
                RectangleRounded(BODY_W, BODY_H, radius=CORNER_R)
        extrude(amount=-Y_SPLIT)
        front_edges = outer_bp.edges().filter_by(lambda e: e.center().Y < 0.5)
        fillet(front_edges, radius=FRONT_FILLET)
    outer = outer_bp.part

    # 2. 内腔掏空（从 Y=WALL 向后完全贯穿到 Y_SPLIT+2，前内角同步倒圆保持壁厚均匀）
    with BuildPart() as cavity_bp:
        with BuildSketch(Plane.XZ.offset(-WALL)):
            with Locations((0.0, BODY_H / 2.0)):
                RectangleRounded(
                    BODY_W - 2.0 * WALL,
                    BODY_H - 2.0 * WALL,
                    radius=max(4.0, CORNER_R - WALL),
                )
        extrude(amount=-(Y_SPLIT - WALL + 2.0))
        cav_front_edges = cavity_bp.edges().filter_by(lambda e: e.center().Y < WALL + 0.5)
        fillet(cav_front_edges, radius=max(2.0, FRONT_FILLET - WALL))
    housing = outer - cavity_bp.part

    # 3. 内部实体加强结构（4 颗屏幕柱 + 4 颗后盖柱 + 4 颗 PCB 底板柱 + SHT40 全高隔热挡板 + SHT40 M2 柱）
    pcb_y_back = Y_SPLIT - 1.5  # 69.5mm → 54×60mm PCB 占 Y ∈ [9.5, 69.5]，ESP32 天线探出至 Y≈5.9 远离前壁与屏幕
    pcb_y_center = pcb_y_back - PCB_D / 2.0  # 39.5mm
    pcb_boss_xy = [
        (PCB_CENTER_X - PCB_HOLE_PITCH_X / 2.0, pcb_y_center - PCB_HOLE_PITCH_Y / 2.0),
        (PCB_CENTER_X + PCB_HOLE_PITCH_X / 2.0, pcb_y_center - PCB_HOLE_PITCH_Y / 2.0),
        (PCB_CENTER_X - PCB_HOLE_PITCH_X / 2.0, pcb_y_center + PCB_HOLE_PITCH_Y / 2.0),
        (PCB_CENTER_X + PCB_HOLE_PITCH_X / 2.0, pcb_y_center + PCB_HOLE_PITCH_Y / 2.0),
    ]
    lcd_boss_xz = [
        (LCD_PCB_CENTER_X - LCD_HOLE_PITCH_X / 2.0, LCD_WIN_CENTER_Z - LCD_HOLE_PITCH_Y / 2.0),
        (LCD_PCB_CENTER_X + LCD_HOLE_PITCH_X / 2.0, LCD_WIN_CENTER_Z - LCD_HOLE_PITCH_Y / 2.0),
        (LCD_PCB_CENTER_X - LCD_HOLE_PITCH_X / 2.0, LCD_WIN_CENTER_Z + LCD_HOLE_PITCH_Y / 2.0),
        (LCD_PCB_CENTER_X + LCD_HOLE_PITCH_X / 2.0, LCD_WIN_CENTER_Z + LCD_HOLE_PITCH_Y / 2.0),
    ]
    sht_mount_x = 40.0  # 匹配实拍 13×11mm SHT4X 单颗 M3 孔位（位于右侧隔热仓平底区）
    sht_mount_y = 38.0

    # 3a. 先单独生成 SHT40 隔热挡板并与内腔求交，保证贴合圆润顶底内壁绝不穿出外壳
    with BuildPart() as baffle_raw_bp:
        with Locations((SHT_BAFFLE_X, (WALL + Y_SPLIT - 2.5) / 2.0, BODY_H / 2.0)):
            Box(SHT_BAFFLE_T, (Y_SPLIT - 2.5) - WALL + 1.0, BODY_H - 2.0 * WALL + 1.2)
    # 裁剪挡板使其绝不突出外轮廓
    baffle_clean = baffle_raw_bp.part & outer

    with BuildPart() as internals:
        # 3b. 4 颗 2.4" 屏幕背面 M3 固定柱（从内前壁 Y=WALL 向后长出 LCD_BOSS_H=2.75mm）
        with BuildSketch(Plane.XZ.offset(-(WALL - 0.5))):
            with Locations(*lcd_boss_xz):
                Circle(LCD_BOSS_OD / 2.0)
        extrude(amount=-(LCD_BOSS_H + 0.5))

        # 3c. 4 颗后盖 M3 螺丝柱（从 Y_SPLIT 朝前 +extrude 伸出 BOSS_LEN）+ 连至内壁的加强筋
        with BuildSketch(Plane.XZ.offset(-Y_SPLIT)):
            with Locations(*CORNER_BOSS_XZ):
                Circle(BOSS_OD / 2.0)
        extrude(amount=BOSS_LEN)

        for bx, bz in CORNER_BOSS_XZ:
            sx = 1.0 if bx > 0 else -1.0
            sz = 1.0 if bz > BODY_H / 2.0 else -1.0
            # 水平连到侧壁、垂直连到顶/底壁，确保 100% 稳固连接
            with Locations((bx + sx * 6.0, Y_SPLIT - BOSS_LEN / 2.0, bz)):
                Box(12.0, BOSS_LEN, 3.6)
            with Locations((bx, Y_SPLIT - BOSS_LEN / 2.0, bz + sz * 5.0)):
                Box(3.6, BOSS_LEN, 10.0)

        # 3d. 底部 4 颗 54×60mm 紧凑版转接底板 PCB M3 固定柱（46.4 × 52.4 mm）
        with BuildSketch(Plane.XY.offset(WALL - 0.4)):
            with Locations(*pcb_boss_xy):
                Circle(PCB_STANDOFF_OD / 2.0)
        extrude(amount=PCB_STANDOFF_H + 0.4)

        # 3e. SHT4X（13×11mm 单 M3 孔）独立仓固定柱 + 对角防倾支撑台 + 侧边防转挡条
        with BuildSketch(Plane.XY.offset(WALL - 0.4)):
            with Locations((sht_mount_x, sht_mount_y)):
                Circle(2.8)  # Ø5.6mm M3 固定柱
            with Locations((sht_mount_x + 5.5, sht_mount_y + 6.5)):
                Circle(2.2)  # 对角平顶支撑台（拧紧单颗 M3 时不翘板）
        extrude(amount=4.8)
        with Locations((sht_mount_x - 4.0, sht_mount_y + 3.5, WALL + 3.1)):
            Box(1.6, 10.0, 6.2)  # 左侧防旋转限位条（单颗螺丝拧紧不打转）

        # 3f. 并入裁剪后的 SHT40 隔热挡板
        add(baffle_clean)

    # 仅保留位于外轮廓内部的加强结构，防止螺丝柱加强筋探出圆角外表面
    housing = housing + (internals.part & outer)

    # 4. 全部开孔、浅槽与散热/透气格栅
    with BuildPart() as cutouts:
        # 4a. 正面薄荷蓝屏框嵌入定位浅槽（深 BEZEL_STEP_D = 1.0mm，留 0.25mm 单边间隙）
        with BuildSketch(Plane.XZ.offset(0.1)):
            with Locations((LCD_WIN_CENTER_X, LCD_WIN_CENTER_Z)):
                RectangleRounded(
                    BEZEL_OUT_W - 2.0 + 2.0 * PRINT_CLEARANCE,
                    BEZEL_OUT_H - 2.0 + 2.0 * PRINT_CLEARANCE,
                    radius=BEZEL_OUT_R - 1.0,
                )
        extrude(amount=-(BEZEL_STEP_D + 0.1))

        # 4b. 2.4" 屏幕可视通孔（49.6 × 37.4 mm）
        with BuildSketch(Plane.XZ.offset(1.0)):
            with Locations((LCD_WIN_CENTER_X, LCD_WIN_CENTER_Z)):
                RectangleRounded(LCD_WIN_W, LCD_WIN_H, radius=2.0)
        extrude(amount=-(WALL + 3.0))

        # 4c. 4 颗屏幕柱 M3 自攻底孔（从内侧向前钻入柱体，不打穿前脸）
        with BuildSketch(Plane.XZ.offset(-(WALL + LCD_BOSS_H + 0.5))):
            with Locations(*lcd_boss_xz):
                Circle(LCD_BOSS_ID / 2.0)
        extrude(amount=LCD_BOSS_H + 0.3)

        # 4d. 右上旋钮位：Ø12.2mm 实体打断/BOOT 按键通孔（也可卡入旋钮当实体按键帽）
        with BuildSketch(Plane.XZ.offset(1.0)):
            with Locations((CTRL_X, KNOB_TOP_Z)):
                Circle(6.1)
        extrude(amount=-(WALL + 3.0))

        # 4e. 右中旋钮位：Ø6.5mm 定位盲孔（深 1.8mm，供下旋钮背柱精准定位）
        with BuildSketch(Plane.XZ.offset(0.2)):
            with Locations((CTRL_X, KNOB_BOT_Z)):
                Circle(3.25)
        extrude(amount=-2.0)

        # 4f. 右下黄色格栅位：3 条贯穿通气槽（直通内部 SHT40 隔热仓！）
        with BuildSketch(Plane.XZ.offset(1.0)):
            with Locations(
                (CTRL_X, GRILLE_Z - 3.6),
                (CTRL_X, GRILLE_Z),
                (CTRL_X, GRILLE_Z + 3.6),
            ):
                SlotOverall(width=12.6, height=1.8)
        extrude(amount=-(WALL + 3.0))

        # 4g. 右侧外墙 4 条 SHT40 侧面透气百叶槽（与正面格栅形成横向对流）
        with BuildSketch(Plane.YZ.offset(BODY_W / 2.0 + 1.0)):
            with Locations(
                (39.0, 26.0),
                (39.0, 34.0),
                (39.0, 42.0),
                (39.0, 50.0),
            ):
                SlotOverall(width=24.0, height=2.6)
        extrude(amount=-(WALL + 3.0))

        # 4h. 隔热挡板底后部 I2C 4 线小过孔（8 × 6 mm）
        with Locations((SHT_BAFFLE_X, Y_SPLIT - 12.0, WALL + 4.0)):
            Box(SHT_BAFFLE_T + 2.0, 8.0, 6.0)

        # 4i. 顶部兔耳天线定位盲孔（Ø10.0mm，深 2.0mm）+ 右上猫咪公仔头定位盲孔（Ø10.0mm，深 2.0mm）
        with BuildSketch(Plane.XY.offset(BODY_H + 0.2)):
            with Locations((ANT_X, ANT_Y), (KITTY_X, KITTY_Y)):
                Circle(5.0)
        extrude(amount=-2.2)

        # 4j. 顶部隐藏式 INMP441 麦克风 3 孔拾音阵
        with BuildSketch(Plane.XY.offset(BODY_H + 1.0)):
            with Locations((MIC_X - 3.8, MIC_Y), (MIC_X, MIC_Y), (MIC_X + 3.8, MIC_Y)):
                Circle(MIC_HOLE_D / 2.0)
        extrude(amount=-(WALL + 2.0))

        # 4k. 底部 4 颗 PCB 固定柱 M3 底孔 + SHT40 2 颗 M2 底孔
        with BuildSketch(Plane.XY.offset(WALL + PCB_STANDOFF_H + 0.5)):
            with Locations(*pcb_boss_xy):
                Circle(PCB_STANDOFF_ID / 2.0)
        extrude(amount=-(PCB_STANDOFF_H + 0.2))

        # SHT4X 单颗 M3 自攻底孔（Ø2.7mm，匹配实拍 Ø3.0mm 模块安装孔）
        with BuildSketch(Plane.XY.offset(WALL + 4.8)):
            with Locations((sht_mount_x, sht_mount_y)):
                Circle(1.35)
        extrude(amount=-4.2)

        # 4l. 后盖四角 M3 螺丝底孔（从 Y_SPLIT+0.5 朝前 +extrude 钻 10.5mm）
        with BuildSketch(Plane.XZ.offset(-(Y_SPLIT + 0.5))):
            with Locations(*CORNER_BOSS_XZ):
                Circle(BOSS_ID / 2.0)
        extrude(amount=BOSS_LEN - 1.0)

        # 4m. 底面 4 个 Ø10.2mm 硅胶脚垫浅沉槽（深 0.8mm，落在平底区域内）
        with BuildSketch(Plane.XY.offset(-0.1)):
            with Locations((-34.0, 16.0), (34.0, 16.0), (-34.0, 58.0), (34.0, 58.0)):
                Circle(5.1)
        extrude(amount=0.9)

    housing = housing - cutouts.part
    housing.label = "front_housing"
    housing.color = Color(0.84, 0.14, 0.14)  # 复古正红机身
    return housing


def build_rear_cover():
    """构建红色大圆角后盖板（与前壳完美平齐 + 止口 + 4 沉头孔 + 喇叭围框/格栅 + 双 Type-C 窗 + 散热槽）。"""
    with BuildPart() as cover_bp:
        # 1. 主背板（Y = Y_SPLIT .. BODY_D）
        with BuildSketch(Plane.XZ.offset(-Y_SPLIT)):
            with Locations((0.0, BODY_H / 2.0)):
                RectangleRounded(BODY_W, BODY_H, radius=CORNER_R)
        extrude(amount=-REAR_THICK)
        back_edges = cover_bp.edges().filter_by(lambda e: e.center().Y > BODY_D - 0.1)
        chamfer(back_edges, length=1.2)

        # 2. 内侧 2.0mm 阶梯定位止口（朝前 +extrude，单边留 0.25mm 间隙，同心圆角半径同步缩减防角部轻擦）
        lip_w = BODY_W - 2.0 * (WALL + PRINT_CLEARANCE)
        lip_h = BODY_H - 2.0 * (WALL + PRINT_CLEARANCE)
        lip_r = max(4.0, CORNER_R - WALL - PRINT_CLEARANCE)
        with BuildSketch(Plane.XZ.offset(-Y_SPLIT)):
            with Locations((0.0, BODY_H / 2.0)):
                RectangleRounded(lip_w, lip_h, radius=lip_r)
                RectangleRounded(lip_w - 4.0, lip_h - 4.0, radius=max(2.0, lip_r - 2.0), mode=Mode.SUBTRACT)
        extrude(amount=2.0)

        # 2b. 止口避让四角螺丝柱与加强筋（从 Y_SPLIT 朝前切除，彻底零干涉）
        with BuildSketch(Plane.XZ.offset(-Y_SPLIT)):
            with Locations(*CORNER_BOSS_XZ):
                Rectangle(26.0, 26.0)
        extrude(amount=2.5, mode=Mode.SUBTRACT)

        # 3. 背面内侧腔体喇叭限位围框（30.5 × 20.5mm，朝前伸出 6.5mm）
        with BuildSketch(Plane.XZ.offset(-Y_SPLIT)):
            with Locations((SPK_CENTER_X, SPK_CENTER_Z)):
                RectangleRounded(SPK_W + 4.0, SPK_H + 4.0, radius=2.5)
                RectangleRounded(SPK_W, SPK_H, radius=1.2, mode=Mode.SUBTRACT)
        extrude(amount=SPK_CRADLE_D)

        # 喇叭围框下缘走线缺口
        with Locations((SPK_CENTER_X, Y_SPLIT - SPK_CRADLE_D / 2.0, SPK_CENTER_Z - SPK_H / 2.0 - 1.0)):
            Box(6.0, SPK_CRADLE_D + 1.0, 4.0, mode=Mode.SUBTRACT)

        # 4. 四角 M3 沉头螺丝孔（与前壳四角柱同轴）
        with BuildSketch(Plane.XZ.offset(-(BODY_D + 0.5))):
            with Locations(*CORNER_BOSS_XZ):
                Circle(1.7)
        extrude(amount=REAR_THICK + 1.5, mode=Mode.SUBTRACT)
        with BuildSketch(Plane.XZ.offset(-(BODY_D + 0.1))):
            with Locations(*CORNER_BOSS_XZ):
                Circle(3.2)
        extrude(amount=1.7, mode=Mode.SUBTRACT)

        # 5. 背面喇叭 5 槽出音格栅
        with BuildSketch(Plane.XZ.offset(-(BODY_D + 0.5))):
            with Locations(
                (SPK_CENTER_X, SPK_CENTER_Z - 7.0),
                (SPK_CENTER_X, SPK_CENTER_Z - 3.5),
                (SPK_CENTER_X, SPK_CENTER_Z),
                (SPK_CENTER_X, SPK_CENTER_Z + 3.5),
                (SPK_CENTER_X, SPK_CENTER_Z + 7.0),
            ):
                SlotOverall(width=24.0, height=2.0)
        extrude(amount=REAR_THICK + 2.0, mode=Mode.SUBTRACT)

        # 6. 底部 24 × 11 mm 双 Type-C 供电/刷机窗（精确对正 ESP32 双 Type-C 中心线）
        with BuildSketch(Plane.XZ.offset(-(BODY_D + 0.5))):
            with Locations((USBC_CENTER_X, USBC_CENTER_Z)):
                SlotOverall(width=USBC_SLOT_W, height=USBC_SLOT_H)
        extrude(amount=REAR_THICK + 2.0, mode=Mode.SUBTRACT)

        # 7. 上部散热排气槽（偏向左侧主仓，远离右侧 SHT40）
        with BuildSketch(Plane.XZ.offset(-(BODY_D + 0.5))):
            with Locations((-18.0, BODY_H - 12.0), (10.0, BODY_H - 12.0)):
                SlotOverall(width=18.0, height=2.4)
        extrude(amount=REAR_THICK + 2.0, mode=Mode.SUBTRACT)

    cover = cover_bp.part
    cover.label = "rear_cover"
    cover.color = Color(0.76, 0.12, 0.12)  # 匹配深红背板
    return cover


def build_screen_bezel():
    """构建标志性薄荷蓝凸起复古电视屏框（独立分色打印件，带 1.0mm 后嵌定位台）。"""
    with BuildPart() as bp:
        # 向前凸出部分（Y = -BEZEL_PROTRUDE .. 0）
        with BuildSketch(Plane.XZ):
            with Locations((LCD_WIN_CENTER_X, LCD_WIN_CENTER_Z)):
                RectangleRounded(BEZEL_OUT_W, BEZEL_OUT_H, radius=BEZEL_OUT_R)
                RectangleRounded(LCD_WIN_W, LCD_WIN_H, radius=2.5, mode=Mode.SUBTRACT)
        extrude(amount=BEZEL_PROTRUDE)
        front_edges = bp.edges().filter_by(lambda e: e.center().Y < -BEZEL_PROTRUDE + 0.1)
        fillet(front_edges, radius=1.5)

        # 向后嵌入前壳浅槽的 1.0mm 定位台（Y = 0 .. +BEZEL_STEP_D，外廓缩进 1.0mm 严格零干涉）
        with BuildSketch(Plane.XZ):
            with Locations((LCD_WIN_CENTER_X, LCD_WIN_CENTER_Z)):
                RectangleRounded(BEZEL_OUT_W - 2.0, BEZEL_OUT_H - 2.0, radius=BEZEL_OUT_R - 1.0)
                RectangleRounded(LCD_WIN_W + 0.4, LCD_WIN_H + 0.4, radius=2.2, mode=Mode.SUBTRACT)
        extrude(amount=-BEZEL_STEP_D)

    bezel = bp.part
    bezel.label = "screen_bezel"
    bezel.color = Color(0.58, 0.89, 0.87)  # 复古薄荷蓝屏框
    return bezel


def build_antenna():
    """构建顶部左侧黄色阶梯底座 + V 型兔耳天线（独立分色打印件）。"""
    with BuildPart() as bp:
        # 底部定位插销（嵌入顶壳 Ø10.0 盲孔，直径 9.5mm 留 0.25mm 单边间隙，深 1.8mm）
        with BuildSketch(Plane.XY.offset(BODY_H)):
            with Locations((ANT_X, ANT_Y)):
                Circle(4.75)
        extrude(amount=-1.8)

        # 阶梯底座下层圆盘（Ø18mm × 2.4mm）
        with BuildSketch(Plane.XY.offset(BODY_H)):
            with Locations((ANT_X, ANT_Y)):
                Circle(9.0)
        extrude(amount=2.4)

        # 阶梯底座上层圆顶台（Ø14mm × 5.2mm）
        with BuildSketch(Plane.XY.offset(BODY_H + 2.4)):
            with Locations((ANT_X, ANT_Y)):
                Circle(7.0)
        extrude(amount=5.2)

        # 上圆顶倒大圆角呈现圆润帽盖感
        top_edges = bp.edges().filter_by(lambda e: e.center().Z > BODY_H + 7.4)
        fillet(top_edges, radius=3.0)

        # 左侧兔耳天线（斜向左上方 35°）+ 球形圆端头
        for angle_deg, length in ((-38.0, 14.5), (26.0, 16.0)):
            rad = math.radians(angle_deg)
            dx = math.sin(rad) * length
            dz = math.cos(rad) * length
            base_z = BODY_H + 5.5
            with Locations((ANT_X, ANT_Y, base_z)):
                with Locations(Rot(0.0, angle_deg, 0.0)):
                    Cylinder(radius=2.1, height=length, align=(Align.CENTER, Align.CENTER, Align.MIN))
            with Locations((ANT_X + dx, ANT_Y, base_z + dz)):
                Sphere(radius=2.1)

    ant = bp.part
    ant.label = "antenna"
    ant.color = Color(0.97, 0.78, 0.12)  # 明亮复古黄天线
    return ant


def _build_retro_knob(label: str, z_center: float, angle_deg: float, peg_d: float, peg_depth: float):
    """构建右侧复古电视旋转拨盘旋钮（白色圆盘 + 拨柄，可独立打印）。"""
    with BuildPart() as bp:
        # 白色圆盘主体（Y = -3.8 .. 0.0）
        with BuildSketch(Plane.XZ):
            with Locations((CTRL_X, z_center)):
                Circle(KNOB_OD / 2.0)
        extrude(amount=3.8)
        front_rim = bp.edges().filter_by(lambda e: e.center().Y < -3.7)
        fillet(front_rim, radius=1.2)

        # 内凹台 + 复古小拨柄（Y = -6.6 .. -3.8）
        with BuildSketch(Plane.XZ.offset(3.8)):
            with Locations((CTRL_X, z_center)):
                Circle(KNOB_OD / 2.0 - 2.6)
        extrude(amount=1.4)

        with BuildSketch(Plane.XZ.offset(5.0)):
            with Locations((CTRL_X, z_center)):
                with Locations(Rot(0.0, 0.0, angle_deg)):
                    SlotOverall(width=9.2, height=3.0)
        extrude(amount=2.2)

        # 背面定位插柱（贴合前壳开孔，留 0.25mm 单边间隙）
        with BuildSketch(Plane.XZ):
            with Locations((CTRL_X, z_center)):
                Circle(peg_d / 2.0)
        extrude(amount=-peg_depth)

    knob = bp.part
    knob.label = label
    knob.color = Color(0.95, 0.96, 0.95)  # 奶白色复古旋钮
    return knob


def build_front_grille():
    """构建右下角黄色 4 条复古百叶装饰格栅（与后方 3 条通气槽完全贯通，不挡 SHT40 气流）。"""
    with BuildPart() as bp:
        bar_zs = [GRILLE_Z - 5.4, GRILLE_Z - 1.8, GRILLE_Z + 1.8, GRILLE_Z + 5.4]
        # 4 条横向黄色凸起圆条（Y = -2.4 .. 0.0）
        with BuildSketch(Plane.XZ):
            for bz in bar_zs:
                with Locations((CTRL_X, bz)):
                    SlotOverall(width=GRILLE_W, height=2.2)
        extrude(amount=2.4)
        front_edges = bp.edges().filter_by(lambda e: e.center().Y < -2.3)
        fillet(front_edges, radius=0.6)

        # 左右两侧 1.2mm 细连筋把 4 条连成一个整体件，方便一次性打印安装（贴合 Y=0，不遮挡中间通气槽）
        with BuildSketch(Plane.XZ):
            with Locations((CTRL_X - GRILLE_W / 2.0 + 1.2, GRILLE_Z), (CTRL_X + GRILLE_W / 2.0 - 1.2, GRILLE_Z)):
                Rectangle(1.4, GRILLE_H - 1.0)
        extrude(amount=1.4)

    grille = bp.part
    grille.label = "front_grille"
    grille.color = Color(0.97, 0.78, 0.12)  # 明亮复古黄格栅
    return grille


def _ellipsoid(rx: float, ry: float, rz: float):
    """生成光滑三轴椭球体（用于圆润猫咪头、小爪子、蝴蝶结与五官）。"""
    return scale(Sphere(radius=1.0), by=(rx, ry, rz))


def _kitty_silhouette_points(ear_blend: float = 1.0, s_scale: float = 1.0):
    """生成左右严格对称的奶胖猫头轮廓：eb=0 时为纯解析光滑椭球面（额头零折痕、零平斑），eb>0 时无缝隆起圆润双耳。"""
    cz = 15.2
    rx = 24.4
    rz = 15.6
    # 基础纯椭圆 8 个右半采样角（-90° 到 +90°），保证额头与双颊像搪胶公仔一样绝对光滑
    angles_deg = [-90.0, -56.0, -24.0, 4.0, 30.0, 50.0, 70.0, 90.0]
    # 仅在耳廓对应的 3 个角（30°, 50°, 70°）平滑叠加圆润猫耳隆起量
    ear_deltas = [
        (0.0, 0.0),    # -90° 下巴底
        (0.0, 0.0),    # -56° 下脸颊
        (0.0, 0.0),    # -24° 鼓鼓奶腮
        (0.0, 0.0),    #   4° 侧脸最宽处
        (1.0, 2.2),    #  30° 耳外缘平滑过渡
        (0.6, 8.6),    #  50° 圆润高猫耳尖（Z 可达 ~35.8，右耳尖从红蝴蝶结上方自然露出）
        (0.4, 1.0),    #  70° 耳内侧与额头柔顺衔接
        (0.0, -0.4),   #  90° 头顶微平柔弧
    ]
    right_pts = []
    for ang_deg, (dx_e, dz_e) in zip(angles_deg, ear_deltas):
        rad = math.radians(ang_deg)
        bx = rx * math.cos(rad)
        bz = cz + rz * math.sin(rad)
        x = (bx + dx_e * ear_blend) * s_scale
        z = cz + ((bz + dz_e * ear_blend) - cz) * s_scale
        right_pts.append((x, z))
    left_pts = [(-x, z) for x, z in reversed(right_pts[1:-1])]
    return right_pts + left_pts


def _surface_front_y(solid, x: float, z: float) -> float:
    """用 OCCT 精确射线求交获取 NURBS 放样脸颊在 (x, z) 处的真实最前表面 Y 坐标。"""
    ray = Edge.make_line((x, -30.0, z), (x, 5.0, z))
    hit = solid.intersect(ray)
    if hit:
        ys = [float(s.bounding_box().min.Y) for s in hit if s.bounding_box() is not None]
        if ys:
            return min(ys)
    return -13.0


def build_kitty_topper():
    """构建高精度 NURBS 放样奶胖猫咪公仔头（纯光滑额头零折痕 + 无缝圆润双耳 + 饱满褶皱大红蝴蝶结 + 精确曲面贴合五官胡须 + 双小爪）。"""
    # 1. 15 层余弦极点加密切片：前后极点收口到 sc=0.05（彻底消除额头平斑），且 |t|>=0.62 区域 ear_blend=0（前脸 100% 光滑零折痕）
    t_vals = [-0.9985, -0.985, -0.94, -0.85, -0.72, -0.54, -0.30, 0.0, 0.30, 0.54, 0.72, 0.85, 0.94, 0.985, 0.9985]
    head_ry = 16.8
    slices = []
    for t in t_vals:
        y_pos = head_ry * t
        sc = math.sqrt(max(0.0025, 1.0 - t * t))
        u = abs(t) / 0.62
        eb = ((1.0 - u * u) ** 2) if u < 1.0 else 0.0
        slices.append((y_pos, sc, eb))

    with BuildPart() as head_bp:
        for y_pos, sc, eb in slices:
            pts = _kitty_silhouette_points(ear_blend=eb, s_scale=sc)
            with BuildSketch(Plane.XZ.offset(-y_pos)):
                with BuildLine():
                    Spline(*pts, periodic=True)
                make_face()
        loft()

    # 两只趴在电视顶缘前方的圆胖白小爪子（向后深入下巴 2mm 与猫头彻底融合为一体，前缘仍圆润探出）
    paw_l = _ellipsoid(5.4, 5.6, 4.4).translate((-11.8, -11.4, 1.5))
    paw_r = _ellipsoid(5.4, 5.6, 4.4).translate((11.8, -11.4, 1.5))
    raw_head = head_bp.part + paw_l + paw_r

    # 底部 Z >= 0 切平（下巴平贴电视顶面，彻底无悬空缝隙）
    with BuildPart() as clip_bp:
        with Locations((0.0, 0.0, 35.0)):
            Box(80.0, 80.0, 70.0)
    local_head = raw_head & clip_bp.part

    # 2. 饱满褶皱红色大蝴蝶结（0.88 精致比例，斜戴右耳前下侧：上方自然露出白右耳尖，下方与右胡须保留清晰白色脸颊间距）
    knot = _ellipsoid(3.8, 3.8, 4.0)
    wing_l = _ellipsoid(6.2, 4.4, 5.6).rotate(Axis.Y, -12.0).translate((-5.6, 0.5, 0.25))
    wing_r = _ellipsoid(6.2, 4.4, 5.6).rotate(Axis.Y, 12.0).translate((5.6, 0.5, -0.25))
    dimple_l = _ellipsoid(2.4, 2.0, 1.6).translate((-4.7, -4.5, 0.25))
    dimple_r = _ellipsoid(2.4, 2.0, 1.6).translate((4.7, -4.5, -0.25))
    inner_bead_l = _ellipsoid(2.0, 2.1, 1.9).translate((-3.7, -1.8, 0.2))
    inner_bead_r = _ellipsoid(2.0, 2.1, 1.9).translate((3.7, -1.8, -0.2))

    bow_raw = ((wing_l + wing_r) - dimple_l - dimple_r) + knot + inner_bead_l + inner_bead_r
    bow_raw = bow_raw.rotate(Axis.Y, 40.0).rotate(Axis.Z, -20.0).translate((14.8, -8.2, 25.0))
    local_bow = bow_raw - local_head

    # 3. 低位居中鹅黄色小鼻子（精确射线贴合前脸曲面）
    nose_y = _surface_front_y(local_head, 0.0, 8.4)
    local_nose = _ellipsoid(2.6, 2.2, 1.8).translate((0.0, nose_y + 0.5, 8.4)) - local_head

    # 4. 低位宽距黑豆豆眼 + 紧贴脸颊弧面的 6 根圆润粗胡须
    local_face_solids = []
    for side in (-1.0, 1.0):
        eye_x = side * 10.6
        eye_z = 10.8
        eye_y = _surface_front_y(local_head, eye_x, eye_z)
        eye = _ellipsoid(1.75, 2.2, 2.5).translate((eye_x, eye_y + 0.8, eye_z)) - local_head
        eye.label = "kitty_eye_l" if side < 0 else "kitty_eye_r"
        eye.color = Color(0.08, 0.08, 0.09)
        local_face_solids.append(eye)

        whisker_specs = [
            (13.0, side * 16.0, side * 20.4, -1.4),
            (9.6,  side * 16.2, side * 20.4,  0.0),
            (6.4,  side * 14.4, side * 18.2,  1.4),
        ]
        for idx, (wz_mid, x_in, x_out, dz_drop) in enumerate(whisker_specs):
            z_in = wz_mid + dz_drop * 0.5
            z_out = wz_mid - dz_drop * 0.5
            y_in = _surface_front_y(local_head, x_in, z_in)
            y_out = _surface_front_y(local_head, x_out, z_out)
            p1 = (x_in, y_in - 0.15, z_in)
            p2 = (x_out, y_out - 0.15, z_out)
            dx, dy, dz = p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]
            wlen = math.sqrt(dx * dx + dy * dy + dz * dz)
            mid = ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0, (p1[2] + p2[2]) / 2.0)
            w_plane = Plane(origin=mid, z_dir=Vector(dx, dy, dz))
            with BuildPart() as w_bp:
                with Locations(w_plane):
                    Cylinder(radius=0.92, height=wlen, align=(Align.CENTER, Align.CENTER, Align.CENTER))
                with Locations(p1):
                    Sphere(radius=0.92)
                with Locations(p2):
                    Sphere(radius=0.92)
            w_clean = w_bp.part - local_head
            w_clean.label = f"kitty_whisker_{'l' if side < 0 else 'r'}_{idx + 1}"
            w_clean.color = Color(0.08, 0.08, 0.09)
            local_face_solids.append(w_clean)

    # 5. 平移到电视顶面右侧 (KITTY_X, KITTY_Y, BODY_H) 并加底部 Ø9.5mm 定位插销（向上伸入头底 4mm 确保完全融合为一体）
    offset = (KITTY_X, KITTY_Y, BODY_H)
    with BuildPart() as peg_bp:
        with BuildSketch(Plane.XY.offset(BODY_H - 1.8)):
            with Locations((KITTY_X, KITTY_Y)):
                Circle(4.75)
        extrude(amount=5.8)

    kitty_head = local_head.translate(offset) + peg_bp.part
    kitty_head.label = "kitty_head"
    kitty_head.color = Color(0.98, 0.97, 0.95)

    kitty_bow = local_bow.translate(offset)
    kitty_bow.label = "kitty_bow"
    kitty_bow.color = Color(0.86, 0.08, 0.12)

    kitty_nose = local_nose.translate(offset)
    kitty_nose.label = "kitty_nose"
    kitty_nose.color = Color(0.98, 0.78, 0.10)

    face_solids = []
    for fs in local_face_solids:
        moved = fs.translate(offset)
        moved.label = fs.label
        moved.color = fs.color
        face_solids.append(moved)

    return kitty_head, kitty_bow, kitty_nose, face_solids


front_housing = build_front_housing()
rear_cover = build_rear_cover()
screen_bezel = build_screen_bezel()
antenna = build_antenna()
knob_top = _build_retro_knob("knob_top", KNOB_TOP_Z, angle_deg=30.0, peg_d=11.6, peg_depth=2.4)
knob_bottom = _build_retro_knob("knob_bottom", KNOB_BOT_Z, angle_deg=-25.0, peg_d=6.0, peg_depth=1.8)
front_grille = build_front_grille()
kitty_head, kitty_bow, kitty_nose, kitty_face_solids = build_kitty_topper()

model = Compound(
    label="xiaozhi_retro_tv_enclosure",
    children=[
        front_housing,
        rear_cover,
        screen_bezel,
        antenna,
        knob_top,
        knob_bottom,
        front_grille,
        kitty_head,
        kitty_bow,
        kitty_nose,
        *kitty_face_solids,
    ],
)
result = model
