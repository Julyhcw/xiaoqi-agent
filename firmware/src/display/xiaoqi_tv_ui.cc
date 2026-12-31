#include "xiaoqi_tv_ui.h"

#include "device_state.h"

#include <esp_log.h>
#include <esp_random.h>
#include <esp_timer.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>

#define TAG "XiaoqiTvUi"

LV_FONT_DECLARE(lv_font_montserrat_14);

namespace {

// Retro mini-TV palette
constexpr uint32_t kColBg = 0x0B101A;
constexpr uint32_t kColSurface = 0x131C2B;
constexpr uint32_t kColTile = 0x162133;
constexpr uint32_t kColBezel = 0x263854;
constexpr uint32_t kColBezelDim = 0x1C2A40;
constexpr uint32_t kColCyan = 0x4CE8FF;
constexpr uint32_t kColCyanDim = 0x154454;
constexpr uint32_t kColCream = 0xFFF4D6;
constexpr uint32_t kColCoral = 0xFF5D73;
constexpr uint32_t kColBlush = 0xFF7FA0;
constexpr uint32_t kColMint = 0x4EE69E;
constexpr uint32_t kColAmber = 0xFFBE3D;
constexpr uint32_t kColAmberDim = 0x3D3014;
constexpr uint32_t kColSlate = 0x7A8CA8;
constexpr uint32_t kColDimSeg = 0x1E2B42;
constexpr uint32_t kColVinyl = 0x0F141E;
constexpr uint32_t kColVinylGroove = 0x242D3E;

constexpr int64_t kTransitionDurationUs = 280000;  // 280ms CRT snow burst
constexpr float kPi = 3.14159265f;

// Standard 7-segment bitmask: bit0=a(top), bit1=b(tr), bit2=c(br), bit3=d(bot),
// bit4=e(bl), bit5=f(tl), bit6=g(mid)
uint8_t DigitMask(char ch) {
    switch (ch) {
        case '0': return 0x3F;
        case '1': return 0x06;
        case '2': return 0x5B;
        case '3': return 0x4F;
        case '4': return 0x66;
        case '5': return 0x6D;
        case '6': return 0x7D;
        case '7': return 0x07;
        case '8': return 0x7F;
        case '9': return 0x6F;
        case '-': return 0x40;
        default:  return 0x00;
    }
}

lv_obj_t* MakeBox(lv_obj_t* parent, int x, int y, int w, int h, uint32_t bg, int radius = 0) {
    lv_obj_t* obj = lv_obj_create(parent);
    lv_obj_remove_style_all(obj);
    lv_obj_remove_flag(obj, LV_OBJ_FLAG_SCROLLABLE);
    lv_obj_set_scrollbar_mode(obj, LV_SCROLLBAR_MODE_OFF);
    lv_obj_set_pos(obj, x, y);
    lv_obj_set_size(obj, w, h);
    lv_obj_set_style_bg_color(obj, lv_color_hex(bg), 0);
    lv_obj_set_style_bg_opa(obj, LV_OPA_COVER, 0);
    lv_obj_set_style_radius(obj, radius, 0);
    return obj;
}

lv_obj_t* MakeTransparentBox(lv_obj_t* parent, int x, int y, int w, int h) {
    lv_obj_t* obj = lv_obj_create(parent);
    lv_obj_remove_style_all(obj);
    lv_obj_remove_flag(obj, LV_OBJ_FLAG_SCROLLABLE);
    lv_obj_set_scrollbar_mode(obj, LV_SCROLLBAR_MODE_OFF);
    lv_obj_set_pos(obj, x, y);
    lv_obj_set_size(obj, w, h);
    lv_obj_set_style_bg_opa(obj, LV_OPA_TRANSP, 0);
    return obj;
}

const char* WeatherFallbackName(int code) {
    if (code < 0) return "阴";
    if (code == 0) return "晴";
    if (code <= 3) return "多云";
    if (code == 45 || code == 48) return "雾";
    if ((code >= 51 && code <= 67) || (code >= 80 && code <= 82)) return "雨";
    if ((code >= 71 && code <= 77) || code == 85 || code == 86) return "雪";
    if (code >= 95) return "雷雨";
    return "阴";
}

int WeatherIconKind(int code) {
    if (code < 0) return 2;                                              // cloud/unknown
    if (code == 0) return 0;                                             // sun
    if (code == 1 || code == 2) return 1;                                // partly cloudy
    if (code == 3) return 2;                                             // cloud
    if (code == 45 || code == 48) return 3;                              // fog
    if ((code >= 51 && code <= 67) || (code >= 80 && code <= 82)) return 4;  // rain
    if ((code >= 71 && code <= 77) || code == 85 || code == 86) return 5;    // snow
    if (code >= 95) return 6;                                            // storm
    return 2;
}

uint32_t SpectrumBarColor(int idx) {
    // Smooth retro gradient: cyan -> mint -> amber -> coral
    static constexpr uint32_t kPalette[16] = {
        0x4CE8FF, 0x4CE9EC, 0x4DE9D8, 0x4DEAC3,
        0x4EE69E, 0x6DE385, 0x91DF6E, 0xB8D858,
        0xE0CC44, 0xFFBE3D, 0xFFA744, 0xFF904D,
        0xFF7B57, 0xFF6B62, 0xFF616B, 0xFF5D73,
    };
    return kPalette[std::clamp(idx, 0, 15)];
}

// Log-spaced Goertzel center frequencies for 16 audio spectrum bands
constexpr float kBandFreqs[16] = {
    95.0f,  140.0f, 200.0f, 270.0f,
    360.0f, 470.0f, 610.0f, 790.0f,
    1020.0f, 1320.0f, 1700.0f, 2200.0f,
    2850.0f, 3700.0f, 4800.0f, 6200.0f,
};

}  // namespace

std::atomic<uint8_t> XiaoqiTvUi::audio_rms_{0};
std::atomic<uint8_t> XiaoqiTvUi::audio_bars_[XiaoqiTvUi::kNumSpectrumBars] = {};
std::atomic<int64_t> XiaoqiTvUi::last_audio_us_{0};

XiaoqiTvUi& XiaoqiTvUi::Instance() {
    static XiaoqiTvUi instance;
    return instance;
}

void XiaoqiTvUi::FeedOutputPcm(const int16_t* samples, size_t count, int sample_rate) {
    if (samples == nullptr || count == 0 || sample_rate <= 0) {
        return;
    }

    // Subsample up to 240 samples evenly to keep AudioOutputTask overhead < 0.05ms.
    // Use static storage (AudioOutputTask is the sole caller) to avoid 960B stack pressure.
    constexpr size_t kMaxWindow = 240;
    size_t step = (count > kMaxWindow) ? (count / kMaxWindow) : 1;
    size_t n = 0;
    float sum_sq = 0.0f;
    static float buf[kMaxWindow];

    for (size_t i = 0; i < count && n < kMaxWindow; i += step) {
        float s = static_cast<float>(samples[i]) * (1.0f / 32768.0f);
        buf[n++] = s;
        sum_sq += s * s;
    }
    if (n < 16) {
        return;
    }

    float rms = std::sqrt(sum_sq / static_cast<float>(n));
    int rms_pct = static_cast<int>(rms * 380.0f);
    rms_pct = std::clamp(rms_pct, 0, 100);
    audio_rms_.store(static_cast<uint8_t>(rms_pct), std::memory_order_relaxed);
    last_audio_us_.store(esp_timer_get_time(), std::memory_order_relaxed);

    float eff_sr = static_cast<float>(sample_rate) / static_cast<float>(step);
    float inv_n = 1.0f / static_cast<float>(n);

    // Lightweight 16-band Goertzel resonator bank (zero heap, zero lock)
    for (int b = 0; b < kNumSpectrumBars; ++b) {
        float freq = kBandFreqs[b];
        if (freq >= eff_sr * 0.45f) {
            audio_bars_[b].store(static_cast<uint8_t>(rms_pct * 3 / 5), std::memory_order_relaxed);
            continue;
        }
        float omega = 2.0f * kPi * freq / eff_sr;
        float coeff = 2.0f * std::cos(omega);
        float q0 = 0.0f;
        float q1 = 0.0f;
        float q2 = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            q0 = coeff * q1 - q2 + buf[i];
            q2 = q1;
            q1 = q0;
        }
        float power = q1 * q1 + q2 * q2 - q1 * q2 * coeff;
        if (power < 0.0f) {
            power = 0.0f;
        }
        float mag = std::sqrt(power) * inv_n;
        // Slight high-frequency tilt compensation so treble bars look lively
        float gain = 420.0f + static_cast<float>(b) * 55.0f;
        int val = static_cast<int>(std::sqrt(mag) * gain * 0.45f);
        val = std::clamp(val, 0, 100);
        audio_bars_[b].store(static_cast<uint8_t>(val), std::memory_order_relaxed);
    }
}

XiaoqiTvUi::EmotionId XiaoqiTvUi::ParseEmotion(const char* name) {
    if (name == nullptr) return EmotionId::kNeutral;
    if (strcmp(name, "happy") == 0) return EmotionId::kHappy;
    if (strcmp(name, "laughing") == 0) return EmotionId::kLaughing;
    if (strcmp(name, "funny") == 0) return EmotionId::kFunny;
    if (strcmp(name, "sad") == 0) return EmotionId::kSad;
    if (strcmp(name, "crying") == 0) return EmotionId::kCrying;
    if (strcmp(name, "angry") == 0) return EmotionId::kAngry;
    if (strcmp(name, "loving") == 0) return EmotionId::kLoving;
    if (strcmp(name, "embarrassed") == 0) return EmotionId::kEmbarrassed;
    if (strcmp(name, "surprised") == 0) return EmotionId::kSurprised;
    if (strcmp(name, "shocked") == 0) return EmotionId::kShocked;
    if (strcmp(name, "thinking") == 0) return EmotionId::kThinking;
    if (strcmp(name, "winking") == 0) return EmotionId::kWinking;
    if (strcmp(name, "cool") == 0) return EmotionId::kCool;
    if (strcmp(name, "relaxed") == 0) return EmotionId::kRelaxed;
    if (strcmp(name, "delicious") == 0) return EmotionId::kDelicious;
    if (strcmp(name, "confident") == 0) return EmotionId::kConfident;
    if (strcmp(name, "sleepy") == 0) return EmotionId::kSleepy;
    if (strcmp(name, "confused") == 0) return EmotionId::kConfused;
    return EmotionId::kNeutral;
}

void XiaoqiTvUi::SetChannel(XiaoqiChannel channel, bool with_transition) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (target_channel_ == channel && !music_active_) {
        return;
    }
    music_active_ = false;
    music_dirty_ = true;
    target_channel_ = channel;
    channel_dirty_ = true;
    if (with_transition) {
        transition_requested_ = true;
    }
}

void XiaoqiTvUi::CycleChannel() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (music_active_) {
        music_active_ = false;
        music_dirty_ = true;
    }
    uint8_t next = (static_cast<uint8_t>(target_channel_) + 1) % 3;
    target_channel_ = static_cast<XiaoqiChannel>(next);
    channel_dirty_ = true;
    transition_requested_ = true;
    ESP_LOGI(TAG, "CycleChannel -> CH%d", next + 1);
}

XiaoqiChannel XiaoqiTvUi::GetChannel() const {
    return active_channel_.load(std::memory_order_relaxed);
}

void XiaoqiTvUi::SetEmotion(const char* emotion) {
    EmotionId id = ParseEmotion(emotion);
    std::lock_guard<std::mutex> lock(mutex_);
    emotion_ = id;
    emotion_dirty_ = true;
}

void XiaoqiTvUi::SetDeviceState(int device_state) {
    std::lock_guard<std::mutex> lock(mutex_);
    device_state_ = device_state;
    state_dirty_ = true;
}

void XiaoqiTvUi::SetNetworkConnected(bool connected) {
    std::lock_guard<std::mutex> lock(mutex_);
    network_connected_ = connected;
    network_dirty_ = true;
}

void XiaoqiTvUi::SetSubtitle(const char* role, const char* content) {
    if (role == nullptr) return;
    const char* safe_content = (content != nullptr) ? content : "";
    if (strcmp(role, "system") == 0) {
        SetSystemToast(safe_content);
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    subtitle_role_ = role;
    subtitle_text_ = safe_content;
    subtitle_dirty_ = true;
}

void XiaoqiTvUi::ClearSubtitle() {
    std::lock_guard<std::mutex> lock(mutex_);
    subtitle_role_.clear();
    subtitle_text_.clear();
    subtitle_dirty_ = true;
}

void XiaoqiTvUi::RemoveSubtitleIfMatch(const char* content) {
    if (content == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (subtitle_text_ == content) {
        subtitle_role_.clear();
        subtitle_text_.clear();
        subtitle_dirty_ = true;
    }
}

void XiaoqiTvUi::SetSystemToast(const char* content) {
    std::lock_guard<std::mutex> lock(mutex_);
    system_toast_ = (content != nullptr) ? content : "";
    toast_dirty_ = true;
}

void XiaoqiTvUi::SetDashboard(const XiaoqiDashboardData& data) {
    std::lock_guard<std::mutex> lock(mutex_);
    dashboard_ = data;
    dashboard_.valid = true;
    dashboard_dirty_ = true;
}

void XiaoqiTvUi::StartPomodoro(int minutes, int seconds, const std::string& label) {
    int total = std::max(1, minutes * 60 + seconds);
    int64_t now_us = esp_timer_get_time();
    std::lock_guard<std::mutex> lock(mutex_);
    pomodoro_total_sec_ = total;
    pomodoro_end_us_ = now_us + static_cast<int64_t>(total) * 1000000LL;
    pomodoro_label_ = label.empty() ? "专注" : label;
    pomodoro_active_ = true;
    pomodoro_finished_ = false;
    pomodoro_dirty_ = true;
    music_active_ = false;
    music_dirty_ = true;
    target_channel_ = XiaoqiChannel::kPomodoro;
    channel_dirty_ = true;
    transition_requested_ = true;
}

void XiaoqiTvUi::StopPomodoro() {
    std::lock_guard<std::mutex> lock(mutex_);
    pomodoro_active_ = false;
    pomodoro_finished_ = false;
    pomodoro_dirty_ = true;
}

void XiaoqiTvUi::StartMusic(const std::string& title, const std::string& artist,
                            const std::string& display, bool is_trial) {
    std::lock_guard<std::mutex> lock(mutex_);
    music_title_ = !title.empty() ? title : (!display.empty() ? display : "Unknown Track");
    music_artist_ = artist;
    music_display_ = display;
    music_is_trial_ = is_trial;
    music_active_ = true;
    music_dirty_ = true;
    transition_requested_ = true;
}

void XiaoqiTvUi::StopMusic() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!music_active_) return;
    music_active_ = false;
    music_dirty_ = true;
    transition_requested_ = true;
}

void XiaoqiTvUi::SetOnPomodoroComplete(std::function<void()> callback) {
    std::lock_guard<std::mutex> lock(mutex_);
    on_pomodoro_complete_ = std::move(callback);
}

void XiaoqiTvUi::Attach(lv_display_t* display, const lv_font_t* text_font) {
    if (attached_ || display == nullptr) {
        return;
    }
    text_font_ = (text_font != nullptr) ? text_font : &lv_font_montserrat_14;

    lv_obj_t* screen = lv_display_get_screen_active(display);
    if (screen == nullptr) {
        return;
    }

    root_ = MakeBox(screen, 0, 0, kScreenW, kScreenH, kColBg, 0);
    lv_obj_set_style_border_width(root_, 3, 0);
    lv_obj_set_style_border_color(root_, lv_color_hex(kColBezel), 0);
    lv_obj_set_style_radius(root_, 10, 0);
    lv_obj_set_style_clip_corner(root_, true, 0);

    BuildPetPage();
    BuildClockPage();
    BuildPomodoroPage();
    BuildMusicPage();
    BuildHeader();
    BuildToast();
    BuildSnowOverlay();

    shown_channel_ = XiaoqiChannel::kPet;
    is_showing_music_ = false;
    UpdatePageVisibility();

    int64_t now_us = esp_timer_get_time();
    next_blink_us_ = now_us + 2200000LL;
    next_glance_us_ = now_us + 1800000LL;

    anim_timer_ = lv_timer_create(TimerCb, 33, this);
    attached_ = true;
    ESP_LOGI(TAG, "Xiaoqi Retro Mini-TV UI attached (320x240)");
}

void XiaoqiTvUi::ApplyTextFont(const lv_font_t* text_font) {
    if (!attached_ || text_font == nullptr) {
        return;
    }
    text_font_ = text_font;
    lv_obj_t* labels[] = {
        toast_label_,
        pet_sub_label_,
        weather_city_label_,
        lunar_label_,
        pomo_title_label_,
        pomo_hint_label_,
        music_title_label_,
        music_artist_label_,
        header_mid_label_,
    };
    for (lv_obj_t* lbl : labels) {
        if (lbl != nullptr) {
            lv_obj_set_style_text_font(lbl, text_font_, 0);
        }
    }
}

void XiaoqiTvUi::BuildHeader() {
    header_ = MakeTransparentBox(root_, 0, 0, kScreenW, 30);

    ch_pill_ = MakeBox(header_, 10, 6, 40, 18, kColCyanDim, 9);
    lv_obj_set_style_border_width(ch_pill_, 1, 0);
    lv_obj_set_style_border_color(ch_pill_, lv_color_hex(kColCyan), 0);
    ch_pill_label_ = lv_label_create(ch_pill_);
    lv_obj_set_style_text_font(ch_pill_label_, &lv_font_montserrat_14, 0);
    lv_obj_set_style_text_color(ch_pill_label_, lv_color_hex(kColCyan), 0);
    lv_label_set_text(ch_pill_label_, "CH1");
    lv_obj_center(ch_pill_label_);

    header_mid_label_ = lv_label_create(header_);
    lv_obj_set_style_text_font(header_mid_label_, text_font_, 0);
    lv_obj_set_style_text_color(header_mid_label_, lv_color_hex(kColSlate), 0);
    lv_label_set_text(header_mid_label_, "小柒 TV");
    lv_obj_align(header_mid_label_, LV_ALIGN_TOP_MID, 0, 7);

    wifi_dot_ = MakeBox(header_, kScreenW - 64, 11, 8, 8, kColCoral, 4);

    header_clock_label_ = lv_label_create(header_);
    lv_obj_set_style_text_font(header_clock_label_, &lv_font_montserrat_14, 0);
    lv_obj_set_style_text_color(header_clock_label_, lv_color_hex(kColCream), 0);
    lv_label_set_text(header_clock_label_, "--:--");
    lv_obj_set_pos(header_clock_label_, kScreenW - 50, 7);
}

void XiaoqiTvUi::BuildToast() {
    toast_box_ = MakeBox(root_, 14, 30, kScreenW - 28, 28, 0x1A2438, 8);
    lv_obj_set_style_border_width(toast_box_, 1, 0);
    lv_obj_set_style_border_color(toast_box_, lv_color_hex(kColAmber), 0);
    lv_obj_set_style_bg_opa(toast_box_, LV_OPA_90, 0);

    toast_label_ = lv_label_create(toast_box_);
    lv_obj_set_width(toast_label_, kScreenW - 44);
    lv_label_set_long_mode(toast_label_, LV_LABEL_LONG_SCROLL_CIRCULAR);
    lv_obj_set_style_text_font(toast_label_, text_font_, 0);
    lv_obj_set_style_text_color(toast_label_, lv_color_hex(kColAmber), 0);
    lv_obj_set_style_text_align(toast_label_, LV_TEXT_ALIGN_CENTER, 0);
    lv_label_set_text(toast_label_, "");
    lv_obj_center(toast_label_);

    lv_obj_add_flag(toast_box_, LV_OBJ_FLAG_HIDDEN);
}

lv_obj_t* XiaoqiTvUi::CreateHeart(lv_obj_t* parent, int size, lv_color_t color) {
    lv_obj_t* h = MakeTransparentBox(parent, 0, 0, size, size);
    int lobe = (size * 58) / 100;
    lv_obj_t* l = MakeBox(h, 0, size / 10, lobe, lobe, 0, lobe / 2);
    lv_obj_set_style_bg_color(l, color, 0);
    lv_obj_t* r = MakeBox(h, size - lobe, size / 10, lobe, lobe, 0, lobe / 2);
    lv_obj_set_style_bg_color(r, color, 0);
    int sq = (size * 60) / 100;
    lv_obj_t* bot = MakeBox(h, (size - sq) / 2, (size * 30) / 100, sq, sq, 0, 5);
    lv_obj_set_style_bg_color(bot, color, 0);
    lv_obj_set_style_transform_pivot_x(bot, sq / 2, 0);
    lv_obj_set_style_transform_pivot_y(bot, sq / 2, 0);
    lv_obj_set_style_transform_rotation(bot, 450, 0);
    return h;
}

void XiaoqiTvUi::BuildPetPage() {
    pet_page_ = MakeTransparentBox(root_, 0, 0, kScreenW, kScreenH);
    pet_face_ = MakeTransparentBox(pet_page_, 0, 32, kScreenW, 152);

    // Blush cheeks (behind eyes lower edge)
    blush_l_ = MakeBox(pet_face_, 32, 92, 34, 16, kColBlush, 8);
    blush_r_ = MakeBox(pet_face_, 254, 92, 34, 16, kColBlush, 8);
    lv_obj_set_style_bg_opa(blush_l_, LV_OPA_0, 0);
    lv_obj_set_style_bg_opa(blush_r_, LV_OPA_0, 0);

    // Symmetric glowing cyan vector eyes
    eye_l_ = MakeBox(pet_face_, 64, 30, 68, 72, kColCyan, 24);
    eye_r_ = MakeBox(pet_face_, 188, 30, 68, 72, kColCyan, 24);
    lv_obj_set_style_clip_corner(eye_l_, true, 0);
    lv_obj_set_style_clip_corner(eye_r_, true, 0);

    // Soft dark pupils (add depth & glancing life)
    pupil_l_ = MakeBox(eye_l_, 20, 20, 28, 32, 0x0A1D2B, 14);
    pupil_r_ = MakeBox(eye_r_, 20, 20, 28, 32, 0x0A1D2B, 14);

    // Crisp specular catchlights
    glint_l_ = MakeBox(eye_l_, 14, 12, 16, 16, 0xFFFFFF, 8);
    glint_r_ = MakeBox(eye_r_, 14, 12, 16, 16, 0xFFFFFF, 8);

    // Eyelid masks (for sleepy / relaxed / happy arc illusions)
    lid_l_ = MakeBox(eye_l_, 0, 0, 68, 0, kColBg, 0);
    lid_r_ = MakeBox(eye_r_, 0, 0, 68, 0, kColBg, 0);

    // Heart eyes for loving emotion
    heart_l_ = CreateHeart(pet_face_, 62, lv_color_hex(kColCoral));
    heart_r_ = CreateHeart(pet_face_, 62, lv_color_hex(kColCoral));
    lv_obj_set_pos(heart_l_, 67, 34);
    lv_obj_set_pos(heart_r_, 191, 34);
    lv_obj_add_flag(heart_l_, LV_OBJ_FLAG_HIDDEN);
    lv_obj_add_flag(heart_r_, LV_OBJ_FLAG_HIDDEN);

    // Retro sunglasses bar for cool emotion
    shades_ = MakeTransparentBox(pet_face_, 48, 40, 224, 50);
    lv_obj_t* lens_l = MakeBox(shades_, 6, 4, 86, 42, 0x0A0E14, 10);
    lv_obj_set_style_border_width(lens_l, 2, 0);
    lv_obj_set_style_border_color(lens_l, lv_color_hex(kColAmber), 0);
    lv_obj_t* lens_r = MakeBox(shades_, 132, 4, 86, 42, 0x0A0E14, 10);
    lv_obj_set_style_border_width(lens_r, 2, 0);
    lv_obj_set_style_border_color(lens_r, lv_color_hex(kColAmber), 0);
    MakeBox(shades_, 92, 14, 40, 8, kColAmber, 4);
    shades_sheen_l_ = MakeBox(lens_l, 16, 4, 10, 34, 0xFFFFFF, 5);
    shades_sheen_r_ = MakeBox(lens_r, 16, 4, 10, 34, 0xFFFFFF, 5);
    lv_obj_set_style_bg_opa(shades_sheen_l_, LV_OPA_40, 0);
    lv_obj_set_style_bg_opa(shades_sheen_r_, LV_OPA_40, 0);
    lv_obj_set_style_transform_pivot_x(shades_sheen_l_, 5, 0);
    lv_obj_set_style_transform_pivot_y(shades_sheen_l_, 17, 0);
    lv_obj_set_style_transform_rotation(shades_sheen_l_, 250, 0);
    lv_obj_set_style_transform_pivot_x(shades_sheen_r_, 5, 0);
    lv_obj_set_style_transform_pivot_y(shades_sheen_r_, 17, 0);
    lv_obj_set_style_transform_rotation(shades_sheen_r_, 250, 0);
    lv_obj_add_flag(shades_, LV_OBJ_FLAG_HIDDEN);

    // Expressive eyebrows
    brow_l_ = MakeBox(pet_face_, 68, 12, 58, 10, kColCyan, 5);
    brow_r_ = MakeBox(pet_face_, 194, 12, 58, 10, kColCyan, 5);
    lv_obj_set_style_transform_pivot_x(brow_l_, 29, 0);
    lv_obj_set_style_transform_pivot_y(brow_l_, 5, 0);
    lv_obj_set_style_transform_pivot_x(brow_r_, 29, 0);
    lv_obj_set_style_transform_pivot_y(brow_r_, 5, 0);
    lv_obj_add_flag(brow_l_, LV_OBJ_FLAG_HIDDEN);
    lv_obj_add_flag(brow_r_, LV_OBJ_FLAG_HIDDEN);

    // Tear drop for sad / crying
    tear_ = MakeBox(pet_face_, 116, 104, 12, 18, kColCyan, 6);
    lv_obj_add_flag(tear_, LV_OBJ_FLAG_HIDDEN);

    // Animated mouth / speaking bar
    mouth_ = MakeBox(pet_face_, 144, 122, 32, 6, kColCream, 3);

    // Thinking bouncing dots
    for (int i = 0; i < 3; ++i) {
        think_dots_[i] = MakeBox(pet_face_, 258 + i * 16, 26, 10, 10, kColAmber, 5);
        lv_obj_add_flag(think_dots_[i], LV_OBJ_FLAG_HIDDEN);
    }

    // Floating FX label (Zzz / ?)
    fx_label_ = lv_label_create(pet_face_);
    lv_obj_set_style_text_font(fx_label_, &lv_font_montserrat_14, 0);
    lv_obj_set_style_text_color(fx_label_, lv_color_hex(kColAmber), 0);
    lv_label_set_text(fx_label_, "");
    lv_obj_set_pos(fx_label_, 264, 16);
    lv_obj_add_flag(fx_label_, LV_OBJ_FLAG_HIDDEN);

    // Bottom translucent subtitle pill
    pet_sub_box_ = MakeBox(pet_page_, 14, 186, kScreenW - 28, 42, 0x111927, 10);
    lv_obj_set_style_bg_opa(pet_sub_box_, LV_OPA_80, 0);
    lv_obj_set_style_border_width(pet_sub_box_, 1, 0);
    lv_obj_set_style_border_color(pet_sub_box_, lv_color_hex(kColBezel), 0);

    pet_sub_label_ = lv_label_create(pet_sub_box_);
    lv_obj_set_width(pet_sub_label_, kScreenW - 48);
    lv_label_set_long_mode(pet_sub_label_, LV_LABEL_LONG_SCROLL_CIRCULAR);
    lv_obj_set_style_text_font(pet_sub_label_, text_font_, 0);
    lv_obj_set_style_text_color(pet_sub_label_, lv_color_hex(kColCream), 0);
    lv_obj_set_style_text_align(pet_sub_label_, LV_TEXT_ALIGN_CENTER, 0);
    lv_label_set_text(pet_sub_label_, "");
    lv_obj_center(pet_sub_label_);
    lv_obj_add_flag(pet_sub_box_, LV_OBJ_FLAG_HIDDEN);
}

XiaoqiTvUi::SevenSegDigit XiaoqiTvUi::CreateSevenSeg(lv_obj_t* parent, int x, int y, int w, int h,
                                                     int t, lv_color_t active_color,
                                                     lv_color_t dim_color) {
    SevenSegDigit d;
    d.w = static_cast<int16_t>(w);
    d.h = static_cast<int16_t>(h);
    d.t = static_cast<int16_t>(t);
    d.active_color = active_color;
    d.dim_color = dim_color;
    d.root = MakeTransparentBox(parent, x, y, w, h);

    int mid_y = (h - t) / 2;
    int v_len = (h - 3 * t) / 2;
    int h_len = w - 2 * t;
    int r = std::max(1, t / 2);

    // 0:a(top), 1:b(tr), 2:c(br), 3:d(bot), 4:e(bl), 5:f(tl), 6:g(mid)
    d.seg[0] = MakeBox(d.root, t, 0, h_len, t, 0, r);
    d.seg[1] = MakeBox(d.root, w - t, t, t, v_len, 0, r);
    d.seg[2] = MakeBox(d.root, w - t, mid_y + t, t, v_len, 0, r);
    d.seg[3] = MakeBox(d.root, t, h - t, h_len, t, 0, r);
    d.seg[4] = MakeBox(d.root, 0, mid_y + t, t, v_len, 0, r);
    d.seg[5] = MakeBox(d.root, 0, t, t, v_len, 0, r);
    d.seg[6] = MakeBox(d.root, t, mid_y, h_len, t, 0, r);

    for (int i = 0; i < 7; ++i) {
        lv_obj_set_style_bg_color(d.seg[i], dim_color, 0);
    }
    return d;
}

void XiaoqiTvUi::SetSevenSegChar(SevenSegDigit& d, char ch) {
    if (d.last_val == static_cast<int8_t>(ch)) {
        return;
    }
    d.last_val = static_cast<int8_t>(ch);
    uint8_t mask = DigitMask(ch);
    for (int i = 0; i < 7; ++i) {
        lv_obj_set_style_bg_color(d.seg[i], (mask & (1 << i)) ? d.active_color : d.dim_color, 0);
    }
}

void XiaoqiTvUi::SetSevenSegColor(SevenSegDigit& d, lv_color_t color) {
    d.active_color = color;
    if (d.last_val >= 0) {
        uint8_t mask = DigitMask(static_cast<char>(d.last_val));
        for (int i = 0; i < 7; ++i) {
            if (mask & (1 << i)) {
                lv_obj_set_style_bg_color(d.seg[i], color, 0);
            }
        }
    }
}

void XiaoqiTvUi::DrawWeatherIcon(int wmo_code) {
    int kind = WeatherIconKind(wmo_code);
    if (kind == last_weather_icon_kind_ || weather_icon_box_ == nullptr) {
        return;
    }
    last_weather_icon_kind_ = kind;
    lv_obj_clean(weather_icon_box_);

    auto draw_cloud = [&](int ox, int oy, uint32_t col) {
        MakeBox(weather_icon_box_, ox + 8, oy + 4, 18, 16, col, 8);
        MakeBox(weather_icon_box_, ox, oy + 10, 16, 12, col, 6);
        MakeBox(weather_icon_box_, ox + 16, oy + 10, 16, 12, col, 6);
        MakeBox(weather_icon_box_, ox + 6, oy + 14, 20, 8, col, 4);
    };

    if (kind == 0) {
        // Sun with radiating ticks
        MakeBox(weather_icon_box_, 14, 9, 22, 22, kColAmber, 11);
        MakeBox(weather_icon_box_, 23, 1, 4, 6, kColAmber, 2);
        MakeBox(weather_icon_box_, 23, 33, 4, 6, kColAmber, 2);
        MakeBox(weather_icon_box_, 4, 18, 6, 4, kColAmber, 2);
        MakeBox(weather_icon_box_, 40, 18, 6, 4, kColAmber, 2);
        MakeBox(weather_icon_box_, 9, 5, 5, 5, kColAmber, 2);
        MakeBox(weather_icon_box_, 36, 5, 5, 5, kColAmber, 2);
        MakeBox(weather_icon_box_, 9, 30, 5, 5, kColAmber, 2);
        MakeBox(weather_icon_box_, 36, 30, 5, 5, kColAmber, 2);
    } else if (kind == 1) {
        // Sun peeking behind cloud
        MakeBox(weather_icon_box_, 23, 4, 18, 18, kColAmber, 9);
        draw_cloud(6, 10, 0xDCE6F2);
    } else if (kind == 2) {
        // Fluffy cloud
        draw_cloud(9, 8, 0xCBD8EA);
    } else if (kind == 3) {
        // Fog bars
        MakeBox(weather_icon_box_, 6, 8, 36, 5, kColSlate, 2);
        MakeBox(weather_icon_box_, 12, 17, 32, 5, 0x9BB0CC, 2);
        MakeBox(weather_icon_box_, 4, 26, 38, 5, kColSlate, 2);
    } else if (kind == 4) {
        // Rain cloud + cyan drops
        draw_cloud(9, 2, 0xB8C7DC);
        MakeBox(weather_icon_box_, 14, 27, 4, 9, kColCyan, 2);
        MakeBox(weather_icon_box_, 24, 29, 4, 9, kColCyan, 2);
        MakeBox(weather_icon_box_, 34, 26, 4, 9, kColCyan, 2);
    } else if (kind == 5) {
        // Snow cloud + white flakes
        draw_cloud(9, 2, 0xD2DEEE);
        MakeBox(weather_icon_box_, 13, 28, 6, 6, 0xFFFFFF, 3);
        MakeBox(weather_icon_box_, 23, 31, 6, 6, 0xFFFFFF, 3);
        MakeBox(weather_icon_box_, 33, 27, 6, 6, 0xFFFFFF, 3);
    } else {
        // Storm cloud + amber lightning bolt
        draw_cloud(9, 2, 0x8F9FB8);
        lv_obj_t* bolt1 = MakeBox(weather_icon_box_, 22, 23, 10, 5, kColAmber, 1);
        lv_obj_set_style_transform_rotation(bolt1, -300, 0);
        lv_obj_t* bolt2 = MakeBox(weather_icon_box_, 20, 29, 10, 5, kColAmber, 1);
        lv_obj_set_style_transform_rotation(bolt2, -300, 0);
    }
}

void XiaoqiTvUi::BuildClockPage() {
    clock_page_ = MakeTransparentBox(root_, 0, 0, kScreenW, kScreenH);

    // Left flip-clock HH tile
    lv_obj_t* tile_h = MakeBox(clock_page_, 12, 38, 82, 118, kColTile, 10);
    lv_obj_set_style_border_width(tile_h, 2, 0);
    lv_obj_set_style_border_color(tile_h, lv_color_hex(kColBezel), 0);
    clock_dig_[0] = CreateSevenSeg(tile_h, 8, 22, 30, 72, 6, lv_color_hex(kColCream), lv_color_hex(kColDimSeg));
    clock_dig_[1] = CreateSevenSeg(tile_h, 44, 22, 30, 72, 6, lv_color_hex(kColCream), lv_color_hex(kColDimSeg));
    // Retro flip-card horizontal split seam
    MakeBox(tile_h, 0, 58, 82, 2, kColBg, 0);

    // Blinking amber colon
    clock_colon_top_ = MakeBox(clock_page_, 98, 76, 8, 8, kColAmber, 4);
    clock_colon_bot_ = MakeBox(clock_page_, 98, 108, 8, 8, kColAmber, 4);

    // Right flip-clock MM tile
    lv_obj_t* tile_m = MakeBox(clock_page_, 110, 38, 82, 118, kColTile, 10);
    lv_obj_set_style_border_width(tile_m, 2, 0);
    lv_obj_set_style_border_color(tile_m, lv_color_hex(kColBezel), 0);
    clock_dig_[2] = CreateSevenSeg(tile_m, 8, 22, 30, 72, 6, lv_color_hex(kColCream), lv_color_hex(kColDimSeg));
    clock_dig_[3] = CreateSevenSeg(tile_m, 44, 22, 30, 72, 6, lv_color_hex(kColCream), lv_color_hex(kColDimSeg));
    MakeBox(tile_m, 0, 58, 82, 2, kColBg, 0);

    // Small seconds badge in bottom-right corner of MM tile
    lv_obj_t* sec_pill = MakeBox(tile_m, 50, 96, 26, 17, kColAmberDim, 4);
    clock_sec_label_ = lv_label_create(sec_pill);
    lv_obj_set_style_text_font(clock_sec_label_, &lv_font_montserrat_14, 0);
    lv_obj_set_style_text_color(clock_sec_label_, lv_color_hex(kColAmber), 0);
    lv_label_set_text(clock_sec_label_, "00");
    lv_obj_center(clock_sec_label_);

    // Weather card on the right
    weather_card_ = MakeBox(clock_page_, 200, 38, 108, 118, kColSurface, 10);
    lv_obj_set_style_border_width(weather_card_, 1, 0);
    lv_obj_set_style_border_color(weather_card_, lv_color_hex(kColBezel), 0);

    weather_icon_box_ = MakeTransparentBox(weather_card_, 29, 8, 50, 42);
    DrawWeatherIcon(-1);

    weather_temp_label_ = lv_label_create(weather_card_);
    lv_obj_set_style_text_font(weather_temp_label_, &lv_font_montserrat_14, 0);
    lv_obj_set_style_text_color(weather_temp_label_, lv_color_hex(kColCyan), 0);
    lv_label_set_text(weather_temp_label_, "--°C");
    lv_obj_align(weather_temp_label_, LV_ALIGN_TOP_MID, 0, 54);

    weather_minmax_label_ = lv_label_create(weather_card_);
    lv_obj_set_style_text_font(weather_minmax_label_, &lv_font_montserrat_14, 0);
    lv_obj_set_style_text_color(weather_minmax_label_, lv_color_hex(kColSlate), 0);
    lv_label_set_text(weather_minmax_label_, "-- / --");
    lv_obj_align(weather_minmax_label_, LV_ALIGN_TOP_MID, 0, 74);

    weather_city_label_ = lv_label_create(weather_card_);
    lv_obj_set_width(weather_city_label_, 98);
    lv_label_set_long_mode(weather_city_label_, LV_LABEL_LONG_SCROLL_CIRCULAR);
    lv_obj_set_style_text_font(weather_city_label_, text_font_, 0);
    lv_obj_set_style_text_color(weather_city_label_, lv_color_hex(kColCream), 0);
    lv_obj_set_style_text_align(weather_city_label_, LV_TEXT_ALIGN_CENTER, 0);
    lv_label_set_text(weather_city_label_, "等待同步");
    lv_obj_align(weather_city_label_, LV_ALIGN_BOTTOM_MID, 0, -6);

    // Bottom info strip: lunar/solar term + Wave-2 reserved indoor SHT4X pill
    lv_obj_t* info_strip = MakeBox(clock_page_, 12, 166, 296, 28, kColSurface, 8);
    lv_obj_set_style_border_width(info_strip, 1, 0);
    lv_obj_set_style_border_color(info_strip, lv_color_hex(kColBezelDim), 0);

    lunar_label_ = lv_label_create(info_strip);
    lv_obj_set_width(lunar_label_, 186);
    lv_label_set_long_mode(lunar_label_, LV_LABEL_LONG_SCROLL_CIRCULAR);
    lv_obj_set_style_text_font(lunar_label_, text_font_, 0);
    lv_obj_set_style_text_color(lunar_label_, lv_color_hex(kColAmber), 0);
    lv_label_set_text(lunar_label_, "农历同步中...");
    lv_obj_align(lunar_label_, LV_ALIGN_LEFT_MID, 8, 0);

    lv_obj_t* indoor_pill = MakeBox(info_strip, 200, 4, 90, 20, 0x102824, 6);
    lv_obj_set_style_border_width(indoor_pill, 1, 0);
    lv_obj_set_style_border_color(indoor_pill, lv_color_hex(kColMint), 0);
    indoor_pill_label_ = lv_label_create(indoor_pill);
    lv_obj_set_style_text_font(indoor_pill_label_, &lv_font_montserrat_14, 0);
    lv_obj_set_style_text_color(indoor_pill_label_, lv_color_hex(kColMint), 0);
    lv_label_set_text(indoor_pill_label_, "IN --° --%");
    lv_obj_center(indoor_pill_label_);

    // Walking pixel cat track
    MakeBox(clock_page_, 12, 224, 296, 2, kColBezel, 1);

    // Cute retro walking pixel cat sprite (faces right by default)
    cat_sprite_ = MakeTransparentBox(clock_page_, 20, 201, 34, 24);
    cat_tail_ = MakeBox(cat_sprite_, 0, 5, 8, 4, kColCyan, 2);
    lv_obj_set_style_transform_pivot_x(cat_tail_, 8, 0);
    lv_obj_set_style_transform_pivot_y(cat_tail_, 2, 0);
    // Body
    MakeBox(cat_sprite_, 6, 9, 18, 10, kColCream, 4);
    // Head + ears
    MakeBox(cat_sprite_, 20, 3, 12, 11, kColCream, 3);
    MakeBox(cat_sprite_, 21, 0, 4, 4, kColCream, 1);
    MakeBox(cat_sprite_, 27, 0, 4, 4, kColCream, 1);
    MakeBox(cat_sprite_, 27, 7, 2, 2, kColBg, 1);  // eye
    MakeBox(cat_sprite_, 30, 9, 2, 2, kColBlush, 1);  // nose
    // Legs
    cat_leg_fl_ = MakeBox(cat_sprite_, 20, 18, 3, 5, kColCream, 1);
    cat_leg_fr_ = MakeBox(cat_sprite_, 24, 18, 3, 5, kColCream, 1);
    cat_leg_bl_ = MakeBox(cat_sprite_, 7, 18, 3, 5, kColCream, 1);
    cat_leg_br_ = MakeBox(cat_sprite_, 11, 18, 3, 5, kColCream, 1);
}

void XiaoqiTvUi::BuildPomodoroPage() {
    pomo_page_ = MakeTransparentBox(root_, 0, 0, kScreenW, kScreenH);

    // Label pill above ring
    lv_obj_t* title_pill = MakeBox(pomo_page_, 90, 34, 140, 24, kColSurface, 12);
    lv_obj_set_style_border_width(title_pill, 1, 0);
    lv_obj_set_style_border_color(title_pill, lv_color_hex(kColCoral), 0);
    pomo_title_label_ = lv_label_create(title_pill);
    lv_obj_set_style_text_font(pomo_title_label_, text_font_, 0);
    lv_obj_set_style_text_color(pomo_title_label_, lv_color_hex(kColCream), 0);
    lv_label_set_text(pomo_title_label_, "专注");
    lv_obj_center(pomo_title_label_);

    // Centered glowing progress arc
    pomo_arc_ = lv_arc_create(pomo_page_);
    lv_obj_set_size(pomo_arc_, 146, 146);
    lv_obj_set_pos(pomo_arc_, (kScreenW - 146) / 2, 62);
    lv_arc_set_rotation(pomo_arc_, 270);
    lv_arc_set_bg_angles(pomo_arc_, 0, 360);
    lv_arc_set_range(pomo_arc_, 0, 1000);
    lv_arc_set_value(pomo_arc_, 1000);
    lv_obj_remove_style(pomo_arc_, nullptr, LV_PART_KNOB);
    lv_obj_remove_flag(pomo_arc_, LV_OBJ_FLAG_CLICKABLE);
    lv_obj_set_style_arc_width(pomo_arc_, 10, LV_PART_MAIN);
    lv_obj_set_style_arc_color(pomo_arc_, lv_color_hex(kColBezelDim), LV_PART_MAIN);
    lv_obj_set_style_arc_width(pomo_arc_, 10, LV_PART_INDICATOR);
    lv_obj_set_style_arc_color(pomo_arc_, lv_color_hex(kColCoral), LV_PART_INDICATOR);
    lv_obj_set_style_arc_rounded(pomo_arc_, true, LV_PART_INDICATOR);

    // Big vector 7-segment MM:SS centered inside the ring
    int ox = (kScreenW - 104) / 2;
    int oy = 115;
    pomo_dig_[0] = CreateSevenSeg(pomo_page_, ox,      oy, 22, 42, 4, lv_color_hex(kColCream), lv_color_hex(kColDimSeg));
    pomo_dig_[1] = CreateSevenSeg(pomo_page_, ox + 26, oy, 22, 42, 4, lv_color_hex(kColCream), lv_color_hex(kColDimSeg));
    pomo_colon_top_ = MakeBox(pomo_page_, ox + 51, oy + 12, 4, 4, kColAmber, 2);
    pomo_colon_bot_ = MakeBox(pomo_page_, ox + 51, oy + 26, 4, 4, kColAmber, 2);
    pomo_dig_[2] = CreateSevenSeg(pomo_page_, ox + 58, oy, 22, 42, 4, lv_color_hex(kColCream), lv_color_hex(kColDimSeg));
    pomo_dig_[3] = CreateSevenSeg(pomo_page_, ox + 84, oy, 22, 42, 4, lv_color_hex(kColCream), lv_color_hex(kColDimSeg));

    // Hint label below ring
    pomo_hint_label_ = lv_label_create(pomo_page_);
    lv_obj_set_style_text_font(pomo_hint_label_, text_font_, 0);
    lv_obj_set_style_text_color(pomo_hint_label_, lv_color_hex(kColSlate), 0);
    lv_label_set_text(pomo_hint_label_, "BOOTx2 换台");
    lv_obj_align(pomo_hint_label_, LV_ALIGN_BOTTOM_MID, 0, -10);
}

void XiaoqiTvUi::BuildMusicPage() {
    music_page_ = MakeTransparentBox(root_, 0, 0, kScreenW, kScreenH);

    // Left: retro rotating vinyl record disc
    vinyl_disc_ = MakeBox(music_page_, 16, 42, 112, 112, kColVinyl, 56);
    lv_obj_set_style_border_width(vinyl_disc_, 2, 0);
    lv_obj_set_style_border_color(vinyl_disc_, lv_color_hex(kColBezel), 0);

    // Concentric grooves
    lv_obj_t* g1 = MakeTransparentBox(vinyl_disc_, 10, 10, 92, 92);
    lv_obj_set_style_border_width(g1, 2, 0);
    lv_obj_set_style_border_color(g1, lv_color_hex(kColVinylGroove), 0);
    lv_obj_set_style_radius(g1, 46, 0);

    lv_obj_t* g2 = MakeTransparentBox(vinyl_disc_, 22, 22, 68, 68);
    lv_obj_set_style_border_width(g2, 2, 0);
    lv_obj_set_style_border_color(g2, lv_color_hex(kColVinylGroove), 0);
    lv_obj_set_style_radius(g2, 34, 0);

    // Coral/gold center label
    lv_obj_t* label_disc = MakeBox(vinyl_disc_, 36, 36, 40, 40, kColCoral, 20);
    lv_obj_set_style_border_width(label_disc, 2, 0);
    lv_obj_set_style_border_color(label_disc, lv_color_hex(kColAmber), 0);
    MakeBox(label_disc, 16, 16, 8, 8, kColBg, 4);  // spindle hole

    // Rotating shine dot orbiting the groove
    vinyl_shine_ = MakeBox(vinyl_disc_, 52, 14, 10, 10, kColCream, 5);
    lv_obj_set_style_bg_opa(vinyl_shine_, LV_OPA_70, 0);

    // Retro tonearm
    vinyl_arm_ = MakeBox(music_page_, 112, 38, 6, 56, kColSlate, 3);
    lv_obj_set_style_transform_pivot_x(vinyl_arm_, 3, 0);
    lv_obj_set_style_transform_pivot_y(vinyl_arm_, 4, 0);
    lv_obj_set_style_transform_rotation(vinyl_arm_, 280, 0);
    MakeBox(music_page_, 109, 34, 12, 12, kColAmber, 6);

    // Right: NOW PLAYING pill + optional 30s TRIAL badge + scrolling title & artist
    lv_obj_t* np_pill = MakeBox(music_page_, 142, 46, 104, 20, kColAmberDim, 10);
    lv_obj_set_style_border_width(np_pill, 1, 0);
    lv_obj_set_style_border_color(np_pill, lv_color_hex(kColAmber), 0);
    music_badge_label_ = lv_label_create(np_pill);
    lv_obj_set_style_text_font(music_badge_label_, &lv_font_montserrat_14, 0);
    lv_obj_set_style_text_color(music_badge_label_, lv_color_hex(kColAmber), 0);
    lv_label_set_text(music_badge_label_, "PLAYING");
    lv_obj_center(music_badge_label_);

    music_trial_pill_ = MakeBox(music_page_, 252, 46, 54, 20, 0x3D1A26, 10);
    lv_obj_set_style_border_width(music_trial_pill_, 1, 0);
    lv_obj_set_style_border_color(music_trial_pill_, lv_color_hex(kColCoral), 0);
    lv_obj_t* trial_lbl = lv_label_create(music_trial_pill_);
    lv_obj_set_style_text_font(trial_lbl, &lv_font_montserrat_14, 0);
    lv_obj_set_style_text_color(trial_lbl, lv_color_hex(kColCoral), 0);
    lv_label_set_text(trial_lbl, "30s");
    lv_obj_center(trial_lbl);
    lv_obj_add_flag(music_trial_pill_, LV_OBJ_FLAG_HIDDEN);

    music_title_label_ = lv_label_create(music_page_);
    lv_obj_set_pos(music_title_label_, 142, 78);
    lv_obj_set_width(music_title_label_, 164);
    lv_label_set_long_mode(music_title_label_, LV_LABEL_LONG_SCROLL_CIRCULAR);
    lv_obj_set_style_text_font(music_title_label_, text_font_, 0);
    lv_obj_set_style_text_color(music_title_label_, lv_color_hex(kColCream), 0);
    lv_label_set_text(music_title_label_, "Music");

    music_artist_label_ = lv_label_create(music_page_);
    lv_obj_set_pos(music_artist_label_, 142, 108);
    lv_obj_set_width(music_artist_label_, 164);
    lv_label_set_long_mode(music_artist_label_, LV_LABEL_LONG_SCROLL_CIRCULAR);
    lv_obj_set_style_text_font(music_artist_label_, text_font_, 0);
    lv_obj_set_style_text_color(music_artist_label_, lv_color_hex(kColCyan), 0);
    lv_label_set_text(music_artist_label_, "");

    // Bottom: 16-bar live colorful spectrum analyzer with peak-hold caps
    lv_obj_t* spec_bg = MakeBox(music_page_, 14, 166, 292, 60, kColSurface, 8);
    lv_obj_set_style_border_width(spec_bg, 1, 0);
    lv_obj_set_style_border_color(spec_bg, lv_color_hex(kColBezelDim), 0);

    for (int i = 0; i < kNumSpectrumBars; ++i) {
        int bx = 12 + i * 17;
        spec_bars_[i] = MakeBox(spec_bg, bx, 52, 13, 3, SpectrumBarColor(i), 2);
        spec_peaks_[i] = MakeBox(spec_bg, bx, 50, 13, 2, 0xFFFFFF, 1);
        spec_smooth_[i] = 0.0f;
        spec_peak_[i] = 0.0f;
    }
}

void XiaoqiTvUi::BuildSnowOverlay() {
    snow_layer_ = MakeBox(root_, 0, 0, kScreenW, kScreenH, 0x090C12, 0);
    lv_obj_set_style_bg_opa(snow_layer_, LV_OPA_90, 0);
    for (int i = 0; i < kNumSnowBars; ++i) {
        snow_bars_[i] = MakeBox(snow_layer_, 0, i * 20, kScreenW, 12, 0x9BB0CC, 0);
    }
    snow_flash_ = MakeBox(snow_layer_, 0, kScreenH / 2 - 2, kScreenW, 4, 0xFFFFFF, 0);
    lv_obj_add_flag(snow_layer_, LV_OBJ_FLAG_HIDDEN);
}

void XiaoqiTvUi::UpdatePageVisibility() {
    lv_obj_add_flag(pet_page_, LV_OBJ_FLAG_HIDDEN);
    lv_obj_add_flag(clock_page_, LV_OBJ_FLAG_HIDDEN);
    lv_obj_add_flag(pomo_page_, LV_OBJ_FLAG_HIDDEN);
    lv_obj_add_flag(music_page_, LV_OBJ_FLAG_HIDDEN);

    if (is_showing_music_) {
        lv_obj_remove_flag(music_page_, LV_OBJ_FLAG_HIDDEN);
        lv_label_set_text(ch_pill_label_, "FM");
        lv_obj_set_style_text_color(ch_pill_label_, lv_color_hex(kColCoral), 0);
        lv_obj_set_style_border_color(ch_pill_, lv_color_hex(kColCoral), 0);
        lv_obj_set_style_bg_color(ch_pill_, lv_color_hex(0x3D1A26), 0);
        lv_label_set_text(header_mid_label_, "音乐频道");
        return;
    }

    switch (shown_channel_) {
        case XiaoqiChannel::kPet:
            lv_obj_remove_flag(pet_page_, LV_OBJ_FLAG_HIDDEN);
            lv_label_set_text(ch_pill_label_, "CH1");
            lv_obj_set_style_text_color(ch_pill_label_, lv_color_hex(kColCyan), 0);
            lv_obj_set_style_border_color(ch_pill_, lv_color_hex(kColCyan), 0);
            lv_obj_set_style_bg_color(ch_pill_, lv_color_hex(kColCyanDim), 0);
            lv_label_set_text(header_mid_label_, "小柒 TV");
            break;
        case XiaoqiChannel::kClock:
            lv_obj_remove_flag(clock_page_, LV_OBJ_FLAG_HIDDEN);
            lv_label_set_text(ch_pill_label_, "CH2");
            lv_obj_set_style_text_color(ch_pill_label_, lv_color_hex(kColAmber), 0);
            lv_obj_set_style_border_color(ch_pill_, lv_color_hex(kColAmber), 0);
            lv_obj_set_style_bg_color(ch_pill_, lv_color_hex(kColAmberDim), 0);
            last_clock_sec_ = -1;
            break;
        case XiaoqiChannel::kPomodoro:
            lv_obj_remove_flag(pomo_page_, LV_OBJ_FLAG_HIDDEN);
            lv_label_set_text(ch_pill_label_, "CH3");
            lv_obj_set_style_text_color(ch_pill_label_, lv_color_hex(kColCoral), 0);
            lv_obj_set_style_border_color(ch_pill_, lv_color_hex(kColCoral), 0);
            lv_obj_set_style_bg_color(ch_pill_, lv_color_hex(0x3D1A26), 0);
            lv_label_set_text(header_mid_label_, "番茄钟");
            break;
    }
}

void XiaoqiTvUi::TimerCb(lv_timer_t* timer) {
    auto* self = static_cast<XiaoqiTvUi*>(lv_timer_get_user_data(timer));
    if (self != nullptr) {
        self->OnTimer();
    }
}

void XiaoqiTvUi::OnTimer() {
    if (!attached_) return;
    tick_++;
    int64_t now_us = esp_timer_get_time();

    // Snapshot pending thread-safe updates quickly under mutex
    bool want_transition = false;
    bool ch_dirty = false;
    bool m_dirty = false;
    bool target_music = is_showing_music_;
    XiaoqiChannel target_ch = shown_channel_;

    bool emo_dirty = false;
    bool st_dirty = false;
    bool net_dirty = false;
    bool net_conn = false;
    bool sub_dirty = false;
    std::string sub_role, sub_text;
    bool t_dirty = false;
    std::string toast_text;
    bool d_dirty = false;
    XiaoqiDashboardData dash;
    bool p_dirty = false;
    bool p_active = false;
    int p_total = 1500;
    int64_t p_end = 0;
    std::string p_label;
    std::string m_title, m_artist;
    bool m_trial = false;
    std::function<void()> pomo_cb;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (transition_requested_) {
            want_transition = true;
            transition_requested_ = false;
        }
        if (channel_dirty_) {
            ch_dirty = true;
            channel_dirty_ = false;
        }
        target_ch = target_channel_;
        if (music_dirty_) {
            m_dirty = true;
            music_dirty_ = false;
        }
        target_music = music_active_;
        m_title = music_title_;
        m_artist = music_artist_;
        m_trial = music_is_trial_;

        if (emotion_dirty_) {
            emo_dirty = true;
            cur_emotion_ = emotion_;
            emotion_dirty_ = false;
        }
        if (state_dirty_) {
            st_dirty = true;
            cur_state_ = device_state_;
            state_dirty_ = false;
        }
        if (network_dirty_) {
            net_dirty = true;
            net_conn = network_connected_;
            network_dirty_ = false;
        }
        if (subtitle_dirty_) {
            sub_dirty = true;
            sub_role = subtitle_role_;
            sub_text = subtitle_text_;
            subtitle_dirty_ = false;
        }
        if (toast_dirty_) {
            t_dirty = true;
            toast_text = system_toast_;
            toast_dirty_ = false;
        }
        if (dashboard_dirty_) {
            d_dirty = true;
            dash = dashboard_;
            dashboard_dirty_ = false;
        }
        if (pomodoro_dirty_) {
            p_dirty = true;
            pomodoro_dirty_ = false;
        }
        p_active = pomodoro_active_;
        p_total = pomodoro_total_sec_;
        p_end = pomodoro_end_us_;
        p_label = pomodoro_label_;

        // Check pomodoro completion inside lock to fire callback exactly once
        if (pomodoro_active_ && !pomodoro_finished_ && now_us >= pomodoro_end_us_) {
            pomodoro_finished_ = true;
            pomo_celebrate_until_us_ = now_us + 6000000LL;
            pomo_cb = on_pomodoro_complete_;
        }
    }

    if (pomo_cb) {
        pomo_cb();
    }

    if (want_transition) {
        transition_active_ = true;
        transition_swapped_ = false;
        transition_start_us_ = now_us;
        lv_obj_remove_flag(snow_layer_, LV_OBJ_FLAG_HIDDEN);
        lv_obj_move_foreground(snow_layer_);
    } else if ((ch_dirty || m_dirty) && !transition_active_) {
        shown_channel_ = target_ch;
        active_channel_.store(target_ch, std::memory_order_relaxed);
        is_showing_music_ = target_music;
        UpdatePageVisibility();
    }

    if (m_dirty) {
        lv_label_set_text(music_title_label_, m_title.c_str());
        lv_label_set_text(music_artist_label_, m_artist.c_str());
        if (m_trial) {
            lv_obj_remove_flag(music_trial_pill_, LV_OBJ_FLAG_HIDDEN);
        } else {
            lv_obj_add_flag(music_trial_pill_, LV_OBJ_FLAG_HIDDEN);
        }
    }

    if (net_dirty) {
        lv_obj_set_style_bg_color(wifi_dot_, lv_color_hex(net_conn ? kColMint : kColCoral), 0);
    }

    if (t_dirty) {
        if (toast_text.empty()) {
            lv_obj_add_flag(toast_box_, LV_OBJ_FLAG_HIDDEN);
        } else {
            lv_label_set_text(toast_label_, toast_text.c_str());
            lv_obj_remove_flag(toast_box_, LV_OBJ_FLAG_HIDDEN);
            lv_obj_move_foreground(toast_box_);
        }
    }

    if (sub_dirty) {
        if (sub_text.empty()) {
            lv_obj_add_flag(pet_sub_box_, LV_OBJ_FLAG_HIDDEN);
        } else {
            bool is_user = (sub_role == "user");
            std::string formatted = is_user ? (std::string("我: ") + sub_text) : sub_text;
            lv_label_set_text(pet_sub_label_, formatted.c_str());
            lv_obj_set_style_border_color(pet_sub_box_,
                                          lv_color_hex(is_user ? kColCyan : kColBezel), 0);
            lv_obj_set_style_text_color(pet_sub_label_,
                                        lv_color_hex(is_user ? kColCyan : kColCream), 0);
            lv_obj_remove_flag(pet_sub_box_, LV_OBJ_FLAG_HIDDEN);
        }
    }

    if (d_dirty && dash.valid) {
        cur_dash_ = dash;
        if (cur_dash_.weather_code < 0) {
            lv_label_set_text(weather_temp_label_, "--°C");
            lv_label_set_text(weather_minmax_label_, "-- / --");
        } else {
            char tbuf[24];
            snprintf(tbuf, sizeof(tbuf), "%.0f°C", cur_dash_.temp_c);
            lv_label_set_text(weather_temp_label_, tbuf);

            char mmbuf[32];
            snprintf(mmbuf, sizeof(mmbuf), "%.0f° / %.0f°", cur_dash_.temp_min_c, cur_dash_.temp_max_c);
            lv_label_set_text(weather_minmax_label_, mmbuf);
        }

        std::string wtext = cur_dash_.weather.empty()
                                ? WeatherFallbackName(cur_dash_.weather_code)
                                : cur_dash_.weather;
        std::string city_line = cur_dash_.city.empty() ? wtext : (cur_dash_.city + " · " + wtext);
        lv_label_set_text(weather_city_label_, city_line.c_str());
        DrawWeatherIcon(cur_dash_.weather_code);

        std::string lline = cur_dash_.lunar;
        if (!cur_dash_.solar_term.empty()) {
            if (!lline.empty()) lline += " · ";
            lline += cur_dash_.solar_term;
        }
        if (lline.empty()) lline = "今日宜开心";
        lv_label_set_text(lunar_label_, lline.c_str());
    }

    if (p_dirty) {
        lv_label_set_text(pomo_title_label_, p_label.c_str());
    }

    // Update header clock once per minute (and CH2 weekday/date)
    time_t now_t = time(nullptr);
    struct tm tm_now = {};
    localtime_r(&now_t, &tm_now);
    bool time_synced = (tm_now.tm_year >= 2025 - 1900);
    if (time_synced && tm_now.tm_min != last_header_min_) {
        last_header_min_ = tm_now.tm_min;
        char hbuf[16];
        snprintf(hbuf, sizeof(hbuf), "%02d:%02d", tm_now.tm_hour, tm_now.tm_min);
        lv_label_set_text(header_clock_label_, hbuf);
    }

    // Listening aura & Pomodoro celebration border
    if (now_us < pomo_celebrate_until_us_) {
        bool flash = ((tick_ / 6) % 2) == 0;
        lv_obj_set_style_border_color(root_, lv_color_hex(flash ? kColMint : kColAmber), 0);
    } else if (cur_state_ == kDeviceStateListening) {
        bool pulse = ((tick_ / 10) % 2) == 0;
        lv_obj_set_style_border_color(root_, lv_color_hex(pulse ? kColCyan : 0x2080A0), 0);
    } else if (cur_state_ == kDeviceStateSpeaking) {
        lv_obj_set_style_border_color(root_, lv_color_hex(kColMint), 0);
    } else {
        lv_obj_set_style_border_color(root_, lv_color_hex(kColBezel), 0);
    }

    // Handle active CRT static snow transition
    if (transition_active_) {
        int64_t elapsed = now_us - transition_start_us_;
        if (!transition_swapped_ && elapsed >= kTransitionDurationUs / 2) {
            transition_swapped_ = true;
            shown_channel_ = target_ch;
            active_channel_.store(target_ch, std::memory_order_relaxed);
            is_showing_music_ = target_music;
            UpdatePageVisibility();
        }
        UpdateTransitionFrame(now_us);
    }

    // Update visible page only (saves CPU & SPI bandwidth)
    if (is_showing_music_) {
        UpdateMusicFrame(now_us);
    } else if (shown_channel_ == XiaoqiChannel::kPet) {
        UpdatePetFrame(now_us);
    } else if (shown_channel_ == XiaoqiChannel::kClock) {
        UpdateClockFrame(now_us);
    } else if (shown_channel_ == XiaoqiChannel::kPomodoro) {
        UpdatePomodoroFrame(now_us);
    }
    (void)emo_dirty;
    (void)st_dirty;
    (void)p_active;
    (void)p_total;
    (void)p_end;
}

void XiaoqiTvUi::UpdateTransitionFrame(int64_t now_us) {
    int64_t elapsed = now_us - transition_start_us_;
    if (elapsed >= kTransitionDurationUs) {
        transition_active_ = false;
        lv_obj_add_flag(snow_layer_, LV_OBJ_FLAG_HIDDEN);
        return;
    }

    float progress = static_cast<float>(elapsed) / static_cast<float>(kTransitionDurationUs);
    uint32_t rnd = esp_random();
    for (int i = 0; i < kNumSnowBars; ++i) {
        rnd = rnd * 1664525u + 1013904223u;
        int w = 60 + (rnd % (kScreenW - 40));
        int x = (rnd >> 12) % (kScreenW - w + 1);
        int h = 3 + ((rnd >> 20) % 10);
        uint32_t shades[3] = {0x445066, 0x8C9CB5, 0xDCE6F5};
        lv_obj_set_pos(snow_bars_[i], x, i * 20 + ((rnd >> 8) % 6));
        lv_obj_set_size(snow_bars_[i], w, h);
        lv_obj_set_style_bg_color(snow_bars_[i], lv_color_hex(shades[rnd % 3]), 0);
    }

    // Center white CRT scanline flash peaking at midpoint
    float peak = 1.0f - std::fabs(progress - 0.5f) * 2.0f;
    int flash_h = std::max(2, static_cast<int>(peak * 24.0f));
    lv_obj_set_pos(snow_flash_, 0, (kScreenH - flash_h) / 2);
    lv_obj_set_size(snow_flash_, kScreenW, flash_h);
    lv_obj_set_style_bg_opa(snow_flash_, static_cast<lv_opa_t>(peak * 220.0f), 0);
}

void XiaoqiTvUi::UpdatePetFrame(int64_t now_us) {
    // Auto sleepy between 23:00 and 06:30 when idle & neutral
    EmotionId eff = cur_emotion_;
    if (eff == EmotionId::kNeutral && cur_state_ == kDeviceStateIdle) {
        time_t now_t = time(nullptr);
        struct tm tm_now = {};
        localtime_r(&now_t, &tm_now);
        if (tm_now.tm_year >= 2025 - 1900) {
            int mins = tm_now.tm_hour * 60 + tm_now.tm_min;
            if (mins >= 23 * 60 || mins < 6 * 60 + 30) {
                eff = EmotionId::kSleepy;
            }
        }
    }

    // Natural blinking timer
    if (now_us >= next_blink_us_) {
        blink_end_us_ = now_us + 135000LL;
        next_blink_us_ = now_us + 2500000LL + static_cast<int64_t>(esp_random() % 2500000u);
    }
    bool blinking = (now_us < blink_end_us_);

    // Smooth random glancing
    if (eff == EmotionId::kThinking) {
        glance_target_x_ = 9;
        glance_target_y_ = -9;
    } else if (eff == EmotionId::kEmbarrassed) {
        glance_target_x_ = -9;
        glance_target_y_ = 4;
    } else if (eff == EmotionId::kSad || eff == EmotionId::kCrying) {
        glance_target_x_ = 0;
        glance_target_y_ = 7;
    } else if (now_us >= next_glance_us_) {
        int r = static_cast<int>(esp_random() % 5);
        glance_target_x_ = (r == 0) ? -9 : (r == 1 ? 9 : 0);
        glance_target_y_ = (r == 2) ? -4 : (r == 3 ? 3 : 0);
        next_glance_us_ = now_us + 2200000LL + static_cast<int64_t>(esp_random() % 2400000u);
    }
    glance_x_ += (static_cast<float>(glance_target_x_) - glance_x_) * 0.22f;
    glance_y_ += (static_cast<float>(glance_target_y_) - glance_y_) * 0.22f;

    // Default reset of optional props
    lv_obj_remove_flag(eye_l_, LV_OBJ_FLAG_HIDDEN);
    lv_obj_remove_flag(eye_r_, LV_OBJ_FLAG_HIDDEN);
    lv_obj_add_flag(heart_l_, LV_OBJ_FLAG_HIDDEN);
    lv_obj_add_flag(heart_r_, LV_OBJ_FLAG_HIDDEN);
    lv_obj_add_flag(shades_, LV_OBJ_FLAG_HIDDEN);
    lv_obj_add_flag(brow_l_, LV_OBJ_FLAG_HIDDEN);
    lv_obj_add_flag(brow_r_, LV_OBJ_FLAG_HIDDEN);
    lv_obj_add_flag(tear_, LV_OBJ_FLAG_HIDDEN);
    lv_obj_add_flag(fx_label_, LV_OBJ_FLAG_HIDDEN);
    for (int i = 0; i < 3; ++i) lv_obj_add_flag(think_dots_[i], LV_OBJ_FLAG_HIDDEN);

    // Base eye geometry (listening makes eyes alert & slightly larger)
    int ew = 68;
    int eh = 72;
    int ey = 30;
    int rad = 24;
    uint32_t eye_col = kColCyan;
    int lid_lh = 0, lid_rh = 0;
    int lid_ly = 0, lid_ry = 0;
    int lid_rad = 0;
    bool lid_from_bottom = false;
    lv_opa_t blush_opa = LV_OPA_0;
    bool show_pupil = true;
    int mouth_w = 32, mouth_h = 6, mouth_y = 122, mouth_r = 3;
    uint32_t mouth_col = kColCream;

    if (cur_state_ == kDeviceStateListening) {
        ew = 72;
        eh = 78;
        ey = 26;
    }

    switch (eff) {
        case EmotionId::kHappy:
        case EmotionId::kLaughing:
            eye_col = kColMint;
            blush_opa = (eff == EmotionId::kLaughing) ? LV_OPA_80 : LV_OPA_60;
            ey = 34;
            eh = 56;
            rad = 28;
            // Carve bottom half with a rounded background cap for bright smiling arcs (◠ ◠)
            lid_from_bottom = true;
            lid_ly = 18;
            lid_ry = 18;
            lid_lh = ew;
            lid_rh = ew;
            lid_rad = ew / 2;
            show_pupil = false;
            mouth_w = (eff == EmotionId::kLaughing) ? 56 : 46;
            mouth_h = (eff == EmotionId::kLaughing) ? 20 : 12;
            mouth_r = 10;
            mouth_col = kColCoral;
            break;
        case EmotionId::kFunny:
            eye_col = kColAmber;
            blush_opa = LV_OPA_40;
            lid_lh = 36;
            mouth_w = 48;
            mouth_h = 14;
            mouth_r = 7;
            mouth_col = kColAmber;
            break;
        case EmotionId::kSad:
        case EmotionId::kCrying:
            eye_col = 0x5BA8FF;
            lv_obj_remove_flag(brow_l_, LV_OBJ_FLAG_HIDDEN);
            lv_obj_remove_flag(brow_r_, LV_OBJ_FLAG_HIDDEN);
            lv_obj_set_style_bg_color(brow_l_, lv_color_hex(0x5BA8FF), 0);
            lv_obj_set_style_bg_color(brow_r_, lv_color_hex(0x5BA8FF), 0);
            lv_obj_set_style_transform_rotation(brow_l_, -200, 0);
            lv_obj_set_style_transform_rotation(brow_r_, 200, 0);
            lv_obj_remove_flag(tear_, LV_OBJ_FLAG_HIDDEN);
            {
                int ty = 98 + ((tick_ * 2) % 34);
                lv_obj_set_pos(tear_, 114, ty);
            }
            mouth_w = 28;
            mouth_h = 6;
            mouth_y = 128;
            break;
        case EmotionId::kAngry:
            eye_col = kColCoral;
            lv_obj_remove_flag(brow_l_, LV_OBJ_FLAG_HIDDEN);
            lv_obj_remove_flag(brow_r_, LV_OBJ_FLAG_HIDDEN);
            lv_obj_set_style_bg_color(brow_l_, lv_color_hex(kColCoral), 0);
            lv_obj_set_style_bg_color(brow_r_, lv_color_hex(kColCoral), 0);
            lv_obj_set_style_transform_rotation(brow_l_, 230, 0);
            lv_obj_set_style_transform_rotation(brow_r_, -230, 0);
            eh = 52;
            ey = 38;
            mouth_w = 38;
            mouth_h = 8;
            mouth_col = kColCoral;
            break;
        case EmotionId::kLoving: {
            lv_obj_add_flag(eye_l_, LV_OBJ_FLAG_HIDDEN);
            lv_obj_add_flag(eye_r_, LV_OBJ_FLAG_HIDDEN);
            lv_obj_remove_flag(heart_l_, LV_OBJ_FLAG_HIDDEN);
            lv_obj_remove_flag(heart_r_, LV_OBJ_FLAG_HIDDEN);
            int dy = static_cast<int>(std::sin(static_cast<float>(tick_) * 0.25f) * 3.0f);
            lv_obj_set_pos(heart_l_, 67, 34 + dy);
            lv_obj_set_pos(heart_r_, 191, 34 + dy);
            blush_opa = LV_OPA_80;
            mouth_w = 36;
            mouth_h = 10;
            mouth_col = kColCoral;
            break;
        }
        case EmotionId::kEmbarrassed:
            blush_opa = LV_OPA_COVER;
            eye_col = kColBlush;
            mouth_w = 20;
            mouth_h = 6;
            break;
        case EmotionId::kSurprised:
        case EmotionId::kShocked:
            ew = 78;
            eh = 82;
            ey = 22;
            rad = 39;
            eye_col = (eff == EmotionId::kShocked) ? kColAmber : kColCyan;
            mouth_w = 24;
            mouth_h = 24;
            mouth_y = 114;
            mouth_r = 12;
            mouth_col = kColCoral;
            break;
        case EmotionId::kThinking:
            for (int i = 0; i < 3; ++i) {
                lv_obj_remove_flag(think_dots_[i], LV_OBJ_FLAG_HIDDEN);
                int by = 22 + static_cast<int>(std::sin(static_cast<float>(tick_) * 0.22f - i * 1.1f) * 6.0f);
                lv_obj_set_pos(think_dots_[i], 256 + i * 16, by);
            }
            mouth_w = 20;
            mouth_h = 6;
            break;
        case EmotionId::kWinking:
            lid_lh = 58;
            blush_opa = LV_OPA_50;
            mouth_w = 38;
            mouth_h = 10;
            mouth_col = kColAmber;
            break;
        case EmotionId::kCool:
            lv_obj_add_flag(eye_l_, LV_OBJ_FLAG_HIDDEN);
            lv_obj_add_flag(eye_r_, LV_OBJ_FLAG_HIDDEN);
            lv_obj_remove_flag(shades_, LV_OBJ_FLAG_HIDDEN);
            mouth_w = 36;
            mouth_h = 5;
            mouth_col = kColAmber;
            break;
        case EmotionId::kRelaxed:
        case EmotionId::kDelicious:
            eye_col = kColMint;
            ey = 40;
            eh = 48;
            rad = 24;
            // Gentle smiling upward crescent arcs
            lid_from_bottom = true;
            lid_ly = 14;
            lid_ry = 14;
            lid_lh = ew;
            lid_rh = ew;
            lid_rad = ew / 2;
            show_pupil = false;
            blush_opa = LV_OPA_40;
            mouth_w = (eff == EmotionId::kDelicious) ? 30 : 38;
            mouth_h = (eff == EmotionId::kDelicious) ? 14 : 8;
            mouth_col = (eff == EmotionId::kDelicious) ? kColCoral : kColCream;
            break;
        case EmotionId::kConfident:
            lv_obj_remove_flag(brow_l_, LV_OBJ_FLAG_HIDDEN);
            lv_obj_set_style_bg_color(brow_l_, lv_color_hex(kColAmber), 0);
            lv_obj_set_style_transform_rotation(brow_l_, -160, 0);
            mouth_w = 40;
            mouth_h = 7;
            mouth_col = kColAmber;
            break;
        case EmotionId::kSleepy: {
            eye_col = 0x7BA4D9;
            lid_lh = 44;
            lid_rh = 44;
            show_pupil = false;
            lv_obj_remove_flag(fx_label_, LV_OBJ_FLAG_HIDDEN);
            if (strcmp(lv_label_get_text(fx_label_), "Zzz") != 0) {
                lv_label_set_text(fx_label_, "Zzz");
            }
            lv_obj_set_style_text_color(fx_label_, lv_color_hex(0x7BA4D9), 0);
            int zy = 20 - ((tick_ / 2) % 14);
            lv_obj_set_pos(fx_label_, 262, zy);
            mouth_w = 18;
            mouth_h = 8;
            mouth_r = 4;
            break;
        }
        case EmotionId::kConfused:
            lv_obj_remove_flag(brow_l_, LV_OBJ_FLAG_HIDDEN);
            lv_obj_remove_flag(brow_r_, LV_OBJ_FLAG_HIDDEN);
            lv_obj_set_style_bg_color(brow_l_, lv_color_hex(kColAmber), 0);
            lv_obj_set_style_bg_color(brow_r_, lv_color_hex(kColAmber), 0);
            lv_obj_set_style_transform_rotation(brow_l_, -200, 0);
            lv_obj_set_style_transform_rotation(brow_r_, 80, 0);
            lv_obj_remove_flag(fx_label_, LV_OBJ_FLAG_HIDDEN);
            if (strcmp(lv_label_get_text(fx_label_), "?") != 0) {
                lv_label_set_text(fx_label_, "?");
            }
            lv_obj_set_style_text_color(fx_label_, lv_color_hex(kColAmber), 0);
            lv_obj_set_pos(fx_label_, 270, 14 + static_cast<int>(std::sin(tick_ * 0.2f) * 3.0f));
            mouth_w = 22;
            mouth_h = 6;
            break;
        case EmotionId::kNeutral:
        default:
            break;
    }

    if (blinking && eff != EmotionId::kLoving && eff != EmotionId::kCool) {
        eh = 8;
        ey = 64;
        rad = 4;
        show_pupil = false;
        lid_from_bottom = false;
        lid_lh = 0;
        lid_rh = 0;
        lid_ly = 0;
        lid_ry = 0;
        lid_rad = 0;
    }

    // Apply eyes
    lv_obj_set_pos(eye_l_, 98 - ew / 2, ey);
    lv_obj_set_size(eye_l_, ew, eh);
    lv_obj_set_style_radius(eye_l_, rad, 0);
    lv_obj_set_style_bg_color(eye_l_, lv_color_hex(eye_col), 0);

    lv_obj_set_pos(eye_r_, 222 - ew / 2, ey);
    lv_obj_set_size(eye_r_, ew, eh);
    lv_obj_set_style_radius(eye_r_, rad, 0);
    lv_obj_set_style_bg_color(eye_r_, lv_color_hex(eye_col), 0);

    if (lid_from_bottom) {
        lv_obj_set_pos(lid_l_, 0, lid_ly);
        lv_obj_set_size(lid_l_, ew, lid_lh);
        lv_obj_set_style_radius(lid_l_, lid_rad, 0);
        lv_obj_set_pos(lid_r_, 0, lid_ry);
        lv_obj_set_size(lid_r_, ew, lid_rh);
        lv_obj_set_style_radius(lid_r_, lid_rad, 0);
    } else {
        lv_obj_set_pos(lid_l_, 0, 0);
        lv_obj_set_size(lid_l_, ew, std::min(lid_lh, eh));
        lv_obj_set_style_radius(lid_l_, 0, 0);
        lv_obj_set_pos(lid_r_, 0, 0);
        lv_obj_set_size(lid_r_, ew, std::min(lid_rh, eh));
        lv_obj_set_style_radius(lid_r_, 0, 0);
    }

    if (show_pupil) {
        int px = ew / 2 - 14 + static_cast<int>(glance_x_);
        int py = eh / 2 - 16 + static_cast<int>(glance_y_);
        lv_obj_remove_flag(pupil_l_, LV_OBJ_FLAG_HIDDEN);
        lv_obj_remove_flag(pupil_r_, LV_OBJ_FLAG_HIDDEN);
        lv_obj_remove_flag(glint_l_, LV_OBJ_FLAG_HIDDEN);
        lv_obj_remove_flag(glint_r_, LV_OBJ_FLAG_HIDDEN);
        lv_obj_set_pos(pupil_l_, std::clamp(px, 4, ew - 32), std::clamp(py, 4, eh - 34));
        lv_obj_set_pos(pupil_r_, std::clamp(px, 4, ew - 32), std::clamp(py, 4, eh - 34));
        lv_obj_set_pos(glint_l_, std::clamp(px + 2, 6, ew - 20), std::clamp(py - 4, 4, eh - 20));
        lv_obj_set_pos(glint_r_, std::clamp(px + 2, 6, ew - 20), std::clamp(py - 4, 4, eh - 20));
    } else {
        lv_obj_add_flag(pupil_l_, LV_OBJ_FLAG_HIDDEN);
        lv_obj_add_flag(pupil_r_, LV_OBJ_FLAG_HIDDEN);
        lv_obj_add_flag(glint_l_, LV_OBJ_FLAG_HIDDEN);
        lv_obj_add_flag(glint_r_, LV_OBJ_FLAG_HIDDEN);
    }

    lv_obj_set_style_bg_opa(blush_l_, blush_opa, 0);
    lv_obj_set_style_bg_opa(blush_r_, blush_opa, 0);

    // Speaking mouth reacts smoothly to real-time audio RMS energy
    float rms = 0.0f;
    if (now_us - last_audio_us_.load(std::memory_order_relaxed) < 250000LL) {
        rms = static_cast<float>(audio_rms_.load(std::memory_order_relaxed));
    }
    mouth_smooth_ += (rms - mouth_smooth_) * 0.45f;
    if (cur_state_ == kDeviceStateSpeaking || mouth_smooth_ > 8.0f) {
        int extra_h = static_cast<int>(mouth_smooth_ * 0.24f);
        mouth_h = std::clamp(8 + extra_h, 6, 26);
        mouth_w = std::clamp(28 + static_cast<int>(mouth_smooth_ * 0.22f), 26, 56);
        mouth_r = std::min(mouth_h / 2, 12);
        mouth_y = 126 - mouth_h / 2;
        mouth_col = kColMint;
    }

    lv_obj_set_pos(mouth_, (kScreenW - mouth_w) / 2, mouth_y);
    lv_obj_set_size(mouth_, mouth_w, mouth_h);
    lv_obj_set_style_radius(mouth_, mouth_r, 0);
    lv_obj_set_style_bg_color(mouth_, lv_color_hex(mouth_col), 0);
}

void XiaoqiTvUi::UpdateClockFrame(int64_t now_us) {
    (void)now_us;
    time_t now_t = time(nullptr);
    struct tm tm_now = {};
    localtime_r(&now_t, &tm_now);
    bool synced = (tm_now.tm_year >= 2025 - 1900);

    if (tm_now.tm_sec != last_clock_sec_) {
        last_clock_sec_ = tm_now.tm_sec;
        if (synced) {
            char hh[4], mm[4], ss[4];
            snprintf(hh, sizeof(hh), "%02d", tm_now.tm_hour);
            snprintf(mm, sizeof(mm), "%02d", tm_now.tm_min);
            snprintf(ss, sizeof(ss), "%02d", tm_now.tm_sec);
            SetSevenSegChar(clock_dig_[0], hh[0]);
            SetSevenSegChar(clock_dig_[1], hh[1]);
            SetSevenSegChar(clock_dig_[2], mm[0]);
            SetSevenSegChar(clock_dig_[3], mm[1]);
            lv_label_set_text(clock_sec_label_, ss);

            static const char* kWeekdays[7] = {"周日", "周一", "周二", "周三", "周四", "周五", "周六"};
            const char* wd = cur_dash_.weekday.empty() ? kWeekdays[tm_now.tm_wday]
                                                       : cur_dash_.weekday.c_str();
            char mid[32];
            snprintf(mid, sizeof(mid), "%02d-%02d %s", tm_now.tm_mon + 1, tm_now.tm_mday, wd);
            lv_label_set_text(header_mid_label_, mid);
        } else {
            for (int i = 0; i < 4; ++i) SetSevenSegChar(clock_dig_[i], '-');
            lv_label_set_text(clock_sec_label_, "--");
            lv_label_set_text(header_mid_label_, "校时中...");
        }

        // Blinking amber colon
        bool on = (tm_now.tm_sec % 2) == 0;
        lv_obj_set_style_bg_color(clock_colon_top_, lv_color_hex(on ? kColAmber : kColDimSeg), 0);
        lv_obj_set_style_bg_color(clock_colon_bot_, lv_color_hex(on ? kColAmber : kColDimSeg), 0);
    }

    // Walking pixel cat animation across bottom track
    cat_x_ += static_cast<float>(cat_dir_) * 0.9f;
    if (cat_x_ >= kScreenW - 48) {
        cat_x_ = kScreenW - 48;
        cat_dir_ = -1;
    } else if (cat_x_ <= 14) {
        cat_x_ = 14;
        cat_dir_ = 1;
    }
    int bob = ((tick_ / 5) % 2 == 0) ? 0 : -1;
    lv_obj_set_pos(cat_sprite_, static_cast<int>(cat_x_), 201 + bob);

    int step = ((tick_ / 4) % 2 == 0) ? 2 : -2;
    lv_obj_set_pos(cat_leg_fl_, 20 + step, 18);
    lv_obj_set_pos(cat_leg_fr_, 24 - step, 18);
    lv_obj_set_pos(cat_leg_bl_, 7 - step, 18);
    lv_obj_set_pos(cat_leg_br_, 11 + step, 18);

    int wag = static_cast<int>(std::sin(static_cast<float>(tick_) * 0.25f) * 260.0f);
    lv_obj_set_style_transform_rotation(cat_tail_, wag, 0);
}

void XiaoqiTvUi::UpdatePomodoroFrame(int64_t now_us) {
    bool active = false;
    bool finished = false;
    int total = 1500;
    int64_t end_us = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        active = pomodoro_active_;
        finished = pomodoro_finished_;
        total = std::max(1, pomodoro_total_sec_);
        end_us = pomodoro_end_us_;
    }

    int rem_sec = total;
    int arc_val = 1000;
    lv_color_t accent = lv_color_hex(kColCoral);

    const char* hint_text = "对小柒说开始番茄钟";
    if (active && !finished) {
        int64_t rem_us = std::max<int64_t>(0, end_us - now_us);
        rem_sec = static_cast<int>((rem_us + 999999LL) / 1000000LL);
        arc_val = static_cast<int>((rem_us * 1000LL) / (static_cast<int64_t>(total) * 1000000LL));
        arc_val = std::clamp(arc_val, 0, 1000);
        if (arc_val < 250) {
            accent = lv_color_hex(kColMint);
        } else if (arc_val < 600) {
            accent = lv_color_hex(kColAmber);
        } else {
            accent = lv_color_hex(kColCoral);
        }
        hint_text = "BOOTx2 换台";
    } else if (finished) {
        rem_sec = 0;
        arc_val = 1000;
        accent = lv_color_hex(kColMint);
        hint_text = "已完成!";
    } else {
        rem_sec = total;
        arc_val = 1000;
        accent = lv_color_hex(kColSlate);
    }

    if (strcmp(lv_label_get_text(pomo_hint_label_), hint_text) != 0) {
        lv_label_set_text(pomo_hint_label_, hint_text);
    }
    if (lv_arc_get_value(pomo_arc_) != arc_val) {
        lv_arc_set_value(pomo_arc_, arc_val);
    }
    lv_obj_set_style_arc_color(pomo_arc_, accent, LV_PART_INDICATOR);

    int safe_sec = std::max(0, rem_sec);
    int mm = std::min(99, safe_sec / 60);
    int ss = (safe_sec >= 100 * 60) ? 59 : (safe_sec % 60);
    char buf[4] = {
        static_cast<char>('0' + (mm / 10)),
        static_cast<char>('0' + (mm % 10)),
        static_cast<char>('0' + (ss / 10)),
        static_cast<char>('0' + (ss % 10)),
    };
    for (int i = 0; i < 4; ++i) {
        SetSevenSegChar(pomo_dig_[i], buf[i]);
        SetSevenSegColor(pomo_dig_[i], finished ? lv_color_hex(kColMint) : lv_color_hex(kColCream));
    }

    bool blink = !active || finished || ((tick_ / 15) % 2 == 0);
    lv_obj_set_style_bg_color(pomo_colon_top_, lv_color_hex(blink ? kColAmber : kColDimSeg), 0);
    lv_obj_set_style_bg_color(pomo_colon_bot_, lv_color_hex(blink ? kColAmber : kColDimSeg), 0);
}

void XiaoqiTvUi::UpdateMusicFrame(int64_t now_us) {
    bool playing = (now_us - last_audio_us_.load(std::memory_order_relaxed) < 350000LL);

    // Spin vinyl shine dot smoothly while audio is playing
    if (playing) {
        vinyl_angle_ = (vinyl_angle_ + 5) % 360;
    }
    float rad = static_cast<float>(vinyl_angle_) * (kPi / 180.0f);
    int sx = 56 + static_cast<int>(std::cos(rad) * 38.0f) - 5;
    int sy = 56 + static_cast<int>(std::sin(rad) * 38.0f) - 5;
    lv_obj_set_pos(vinyl_shine_, sx, sy);

    // Update 16-band spectrum bars with smooth decay + peak-hold cap
    for (int i = 0; i < kNumSpectrumBars; ++i) {
        float target = playing ? static_cast<float>(audio_bars_[i].load(std::memory_order_relaxed)) : 0.0f;
        if (target > spec_smooth_[i]) {
            spec_smooth_[i] += (target - spec_smooth_[i]) * 0.58f;
        } else {
            spec_smooth_[i] *= 0.82f;
        }
        if (spec_smooth_[i] > spec_peak_[i]) {
            spec_peak_[i] = spec_smooth_[i];
        } else {
            spec_peak_[i] = std::max(0.0f, spec_peak_[i] - 1.8f);
        }

        int h = std::clamp(static_cast<int>(spec_smooth_[i] * 0.48f), 3, 48);
        int y = 55 - h;
        lv_obj_set_pos(spec_bars_[i], 12 + i * 17, y);
        lv_obj_set_size(spec_bars_[i], 13, h);

        int py = std::clamp(53 - static_cast<int>(spec_peak_[i] * 0.48f), 4, 51);
        lv_obj_set_pos(spec_peaks_[i], 12 + i * 17, py);
    }
}
