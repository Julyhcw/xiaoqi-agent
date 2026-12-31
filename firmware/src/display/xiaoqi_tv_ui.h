#pragma once

#include <lvgl.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>

enum class XiaoqiChannel : uint8_t {
    kPet = 0,
    kClock = 1,
    kPomodoro = 2,
};

struct XiaoqiDashboardData {
    std::string city;
    std::string weather;
    int weather_code = 0;
    float temp_c = 0.0f;
    float temp_min_c = 0.0f;
    float temp_max_c = 0.0f;
    std::string lunar;
    std::string solar_term;
    std::string weekday;
    bool valid = false;
};

class XiaoqiTvUi {
public:
    static XiaoqiTvUi& Instance();

    // Must be called while LVGL display lock is held (e.g. LcdDisplay::SetupUI).
    void Attach(lv_display_t* display, const lv_font_t* text_font);

    // Must be called while LVGL display lock is held (e.g. LcdDisplay::SetTheme).
    void ApplyTextFont(const lv_font_t* text_font);

    // Thread-safe state setters (never call LVGL directly; picked up by LVGL timer).
    void SetChannel(XiaoqiChannel channel, bool with_transition = true);
    void CycleChannel();
    XiaoqiChannel GetChannel() const;

    void SetEmotion(const char* emotion);
    void SetDeviceState(int device_state);
    void SetNetworkConnected(bool connected);
    void SetSubtitle(const char* role, const char* content);
    void ClearSubtitle();
    void RemoveSubtitleIfMatch(const char* content);
    void SetSystemToast(const char* content);

    void SetDashboard(const XiaoqiDashboardData& data);
    void StartPomodoro(int minutes, int seconds, const std::string& label);
    void StopPomodoro();
    void StartMusic(const std::string& title, const std::string& artist,
                    const std::string& display, bool is_trial);
    void StopMusic();

    void SetOnPomodoroComplete(std::function<void()> callback);

    // Lock-free, zero-allocation PCM audio energy & 16-band spectrum tap.
    // Safe to call directly from AudioOutputTask right before codec_->OutputData().
    static void FeedOutputPcm(const int16_t* samples, size_t count, int sample_rate);

private:
    XiaoqiTvUi() = default;
    XiaoqiTvUi(const XiaoqiTvUi&) = delete;
    XiaoqiTvUi& operator=(const XiaoqiTvUi&) = delete;

    static constexpr int kScreenW = 320;
    static constexpr int kScreenH = 240;
    static constexpr int kNumSpectrumBars = 16;
    static constexpr int kNumSnowBars = 12;

    enum class EmotionId : uint8_t {
        kNeutral = 0,
        kHappy,
        kLaughing,
        kFunny,
        kSad,
        kCrying,
        kAngry,
        kLoving,
        kEmbarrassed,
        kSurprised,
        kShocked,
        kThinking,
        kWinking,
        kCool,
        kRelaxed,
        kDelicious,
        kConfident,
        kSleepy,
        kConfused,
    };

    struct SevenSegDigit {
        lv_obj_t* root = nullptr;
        lv_obj_t* seg[7] = {};
        int16_t w = 0;
        int16_t h = 0;
        int16_t t = 0;
        int8_t last_val = -2;
        lv_color_t active_color = {};
        lv_color_t dim_color = {};
    };

    // Thread-safe shared state (guarded by mutex_)
    std::mutex mutex_;
    XiaoqiChannel target_channel_ = XiaoqiChannel::kPet;
    std::atomic<XiaoqiChannel> active_channel_{XiaoqiChannel::kPet};
    bool music_active_ = false;
    bool music_dirty_ = false;
    std::string music_title_;
    std::string music_artist_;
    std::string music_display_;
    bool music_is_trial_ = false;

    bool channel_dirty_ = false;
    bool transition_requested_ = false;

    EmotionId emotion_ = EmotionId::kNeutral;
    bool emotion_dirty_ = true;

    int device_state_ = 0;
    bool state_dirty_ = true;

    bool network_connected_ = false;
    bool network_dirty_ = true;

    std::string subtitle_role_;
    std::string subtitle_text_;
    bool subtitle_dirty_ = true;

    std::string system_toast_;
    bool toast_dirty_ = true;

    XiaoqiDashboardData dashboard_;
    bool dashboard_dirty_ = true;

    bool pomodoro_active_ = false;
    bool pomodoro_finished_ = false;
    bool pomodoro_dirty_ = true;
    int pomodoro_total_sec_ = 25 * 60;
    int64_t pomodoro_end_us_ = 0;
    std::string pomodoro_label_ = "专注";

    std::function<void()> on_pomodoro_complete_;

    // Lock-free audio telemetry written by AudioOutputTask
    static std::atomic<uint8_t> audio_rms_;
    static std::atomic<uint8_t> audio_bars_[kNumSpectrumBars];
    static std::atomic<int64_t> last_audio_us_;

    // LVGL handles (accessed strictly under LVGL lock / timer)
    bool attached_ = false;
    const lv_font_t* text_font_ = nullptr;
    lv_timer_t* anim_timer_ = nullptr;
    lv_obj_t* root_ = nullptr;

    // Header
    lv_obj_t* header_ = nullptr;
    lv_obj_t* ch_pill_ = nullptr;
    lv_obj_t* ch_pill_label_ = nullptr;
    lv_obj_t* header_mid_label_ = nullptr;
    lv_obj_t* wifi_dot_ = nullptr;
    lv_obj_t* header_clock_label_ = nullptr;

    // Toast banner for system messages (Wi-Fi config / OTA / IP / alerts)
    lv_obj_t* toast_box_ = nullptr;
    lv_obj_t* toast_label_ = nullptr;

    // Pages
    lv_obj_t* pet_page_ = nullptr;
    lv_obj_t* clock_page_ = nullptr;
    lv_obj_t* pomo_page_ = nullptr;
    lv_obj_t* music_page_ = nullptr;
    lv_obj_t* snow_layer_ = nullptr;

    // CH1 Pet widgets
    lv_obj_t* pet_face_ = nullptr;
    lv_obj_t* eye_l_ = nullptr;
    lv_obj_t* eye_r_ = nullptr;
    lv_obj_t* pupil_l_ = nullptr;
    lv_obj_t* pupil_r_ = nullptr;
    lv_obj_t* glint_l_ = nullptr;
    lv_obj_t* glint_r_ = nullptr;
    lv_obj_t* lid_l_ = nullptr;
    lv_obj_t* lid_r_ = nullptr;
    lv_obj_t* brow_l_ = nullptr;
    lv_obj_t* brow_r_ = nullptr;
    lv_obj_t* blush_l_ = nullptr;
    lv_obj_t* blush_r_ = nullptr;
    lv_obj_t* heart_l_ = nullptr;
    lv_obj_t* heart_r_ = nullptr;
    lv_obj_t* shades_ = nullptr;
    lv_obj_t* shades_sheen_l_ = nullptr;
    lv_obj_t* shades_sheen_r_ = nullptr;
    lv_obj_t* tear_ = nullptr;
    lv_obj_t* mouth_ = nullptr;
    lv_obj_t* think_dots_[3] = {};
    lv_obj_t* fx_label_ = nullptr;
    lv_obj_t* pet_sub_box_ = nullptr;
    lv_obj_t* pet_sub_label_ = nullptr;

    // CH2 Clock dashboard widgets
    SevenSegDigit clock_dig_[4];
    lv_obj_t* clock_colon_top_ = nullptr;
    lv_obj_t* clock_colon_bot_ = nullptr;
    lv_obj_t* clock_sec_label_ = nullptr;
    lv_obj_t* weather_card_ = nullptr;
    lv_obj_t* weather_icon_box_ = nullptr;
    lv_obj_t* weather_temp_label_ = nullptr;
    lv_obj_t* weather_minmax_label_ = nullptr;
    lv_obj_t* weather_city_label_ = nullptr;
    lv_obj_t* lunar_label_ = nullptr;
    lv_obj_t* indoor_pill_label_ = nullptr;
    lv_obj_t* cat_sprite_ = nullptr;
    lv_obj_t* cat_tail_ = nullptr;
    lv_obj_t* cat_leg_fl_ = nullptr;
    lv_obj_t* cat_leg_fr_ = nullptr;
    lv_obj_t* cat_leg_bl_ = nullptr;
    lv_obj_t* cat_leg_br_ = nullptr;
    int last_weather_icon_kind_ = -1;

    // CH3 Pomodoro widgets
    lv_obj_t* pomo_arc_ = nullptr;
    lv_obj_t* pomo_title_label_ = nullptr;
    SevenSegDigit pomo_dig_[4];
    lv_obj_t* pomo_colon_top_ = nullptr;
    lv_obj_t* pomo_colon_bot_ = nullptr;
    lv_obj_t* pomo_hint_label_ = nullptr;

    // Music overlay widgets
    lv_obj_t* vinyl_disc_ = nullptr;
    lv_obj_t* vinyl_shine_ = nullptr;
    lv_obj_t* vinyl_arm_ = nullptr;
    lv_obj_t* music_badge_label_ = nullptr;
    lv_obj_t* music_trial_pill_ = nullptr;
    lv_obj_t* music_title_label_ = nullptr;
    lv_obj_t* music_artist_label_ = nullptr;
    lv_obj_t* spec_bars_[kNumSpectrumBars] = {};
    lv_obj_t* spec_peaks_[kNumSpectrumBars] = {};
    float spec_smooth_[kNumSpectrumBars] = {};
    float spec_peak_[kNumSpectrumBars] = {};

    // Static snow transition widgets
    lv_obj_t* snow_bars_[kNumSnowBars] = {};
    lv_obj_t* snow_flash_ = nullptr;

    // Animation state (LVGL thread only)
    uint32_t tick_ = 0;
    int64_t next_blink_us_ = 0;
    int64_t blink_end_us_ = 0;
    int64_t next_glance_us_ = 0;
    int8_t glance_target_x_ = 0;
    int8_t glance_target_y_ = 0;
    float glance_x_ = 0.0f;
    float glance_y_ = 0.0f;
    float mouth_smooth_ = 0.0f;
    int64_t transition_start_us_ = 0;
    bool transition_active_ = false;
    bool transition_swapped_ = false;
    int64_t pomo_celebrate_until_us_ = 0;
    float cat_x_ = 20.0f;
    int8_t cat_dir_ = 1;
    uint16_t vinyl_angle_ = 0;
    int last_clock_sec_ = -1;
    int last_header_min_ = -1;
    bool is_showing_music_ = false;
    XiaoqiChannel shown_channel_ = XiaoqiChannel::kPet;
    EmotionId cur_emotion_ = EmotionId::kNeutral;
    int cur_state_ = 0;
    XiaoqiDashboardData cur_dash_;

    // Builders
    void BuildHeader();
    void BuildToast();
    void BuildPetPage();
    void BuildClockPage();
    void BuildPomodoroPage();
    void BuildMusicPage();
    void BuildSnowOverlay();

    SevenSegDigit CreateSevenSeg(lv_obj_t* parent, int x, int y, int w, int h, int thickness,
                                 lv_color_t active_color, lv_color_t dim_color);
    void SetSevenSegChar(SevenSegDigit& d, char ch);
    void SetSevenSegColor(SevenSegDigit& d, lv_color_t color);
    void DrawWeatherIcon(int wmo_code);
    lv_obj_t* CreateHeart(lv_obj_t* parent, int size, lv_color_t color);
    void UpdatePageVisibility();

    // Per-frame updaters
    void OnTimer();
    void UpdatePetFrame(int64_t now_us);
    void UpdateClockFrame(int64_t now_us);
    void UpdatePomodoroFrame(int64_t now_us);
    void UpdateMusicFrame(int64_t now_us);
    void UpdateTransitionFrame(int64_t now_us);

    static EmotionId ParseEmotion(const char* name);
    static void TimerCb(lv_timer_t* timer);
};
