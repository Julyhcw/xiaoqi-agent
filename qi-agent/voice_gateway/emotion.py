"""ESP32 小柒 Retro Mini-TV 动态表情引擎（严格约束在 19 个协议合法表情内）。"""
from __future__ import annotations

import re
from typing import Tuple

ALLOWED_EMOTIONS: Tuple[str, ...] = (
    "neutral",
    "happy",
    "laughing",
    "funny",
    "sad",
    "angry",
    "crying",
    "loving",
    "embarrassed",
    "surprised",
    "shocked",
    "thinking",
    "winking",
    "cool",
    "relaxed",
    "delicious",
    "confident",
    "sleepy",
    "confused",
)
ALLOWED_EMOTIONS_SET = frozenset(ALLOWED_EMOTIONS)

# 角色切换 -> 默认代表表情
_ROLE_EMOTION_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("sleepy", re.compile(r"温柔|哄睡|睡前|深夜电台|治愈|sleep", re.IGNORECASE)),
    ("funny", re.compile(r"段子手|搞笑|幽默|相声|开心果|comedian", re.IGNORECASE)),
    ("cool", re.compile(r"工程师|技术专家|硬核|严谨|程序员|engineer", re.IGNORECASE)),
    ("confident", re.compile(r"英语|口语老师|英文老师|english", re.IGNORECASE)),
    ("happy", re.compile(r"默认小柒|默认|小柒|default", re.IGNORECASE)),
)

# 按语义优先级排列（更强烈/具体的表情优先于泛化词）
_EMOTION_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("crying", re.compile(r"哭了|好想哭|想哭|大哭|呜呜|哭唧唧|流泪|眼泪|泪目|好委屈|太委屈|\bcry(?:ing)?\b", re.IGNORECASE)),
    (
        "sleepy",
        re.compile(
            r"晚安|好梦|睡觉|去睡|早点睡|该睡了|好困|困了|犯困|打瞌睡|哄睡|睡前|入睡|失眠"
            r"|休息吧|去休息|先休息|休眠|再见|拜拜|退下|下去吧|先这样|就这样"
            r"|good\s*night|sleepy|bedtime|\bbye(?:\s*bye)?\b|\bgoodbye\b",
            re.IGNORECASE,
        ),
    ),
    ("laughing", re.compile(r"哈哈+|嘻嘻+|笑死|太好笑|真好笑|好笑|爆笑|捧腹|哈哈大笑|\bhaha+\b|\blol\b|\blmao\b", re.IGNORECASE)),
    ("funny", re.compile(r"笑话|段子|搞笑|幽默|逗我|相声|脱口秀|冷笑话|有梗|\bjoke(?:s)?\b|\bfunny\b", re.IGNORECASE)),
    ("embarrassed", re.compile(r"害羞|脸红|不好意思|羞涩|尴尬|社死|别夸|夸得我|受宠若惊|\bembarrass(?:ed|ing)?\b|\bblush(?:ing)?\b", re.IGNORECASE)),
    (
        "loving",
        re.compile(
            r"爱你|好爱你|喜欢你|最喜欢|真可爱|好可爱|可爱|抱抱|么么哒|贴贴|想你|比心|亲亲|摸摸头|暖心|贴心|辛苦了|真乖|好乖|宠你"
            r"|\blove(?:\s+you|\s+u)?\b|\bloving\b|\bcute\b",
            re.IGNORECASE,
        ),
    ),
    ("angry", re.compile(r"生气|气死|好气|烦死|真烦|讨厌|可恶|滚开|闭嘴|太过分|恼火|愤怒|抓狂|\bangry\b|\bannoying\b|\bmad\b|\bhate\b", re.IGNORECASE)),
    (
        "sad",
        re.compile(
            r"难过|伤心|不开心|失落|沮丧|郁闷|低落|心塞|难受|抱歉|对不起|遗憾|可惜|超时|出错|失败了"
            r"|\bsad\b|\bsorry\b|\bunhappy\b",
            re.IGNORECASE,
        ),
    ),
    ("shocked", re.compile(r"天哪|天啊|我的天|不会吧|离谱|震惊|吓一跳|吓死|吓我一跳|惊呆|难以置信|\bshocked\b|\bomg\b|\bunbelievable\b", re.IGNORECASE)),
    ("surprised", re.compile(r"哇塞?|居然|竟然|真的吗|真的假的|没想到|太意外|意外|不可思议|哦豁|哎呀|\bwow\b|\bsurprised\b|\bno\s+way\b", re.IGNORECASE)),
    (
        "delicious",
        re.compile(
            r"好吃|美味|美食|真香|好香|火锅|烧烤|奶茶|咖啡|宵夜|早餐|早饭|午餐|午饭|晚餐|晚饭|吃什么|好饿|饿了|馋了|甜点|蛋糕|拉面"
            r"|\byummy\b|\bdelicious\b|\btasty\b",
            re.IGNORECASE,
        ),
    ),
    ("confused", re.compile(r"听不懂|不明白|没听懂|没懂|搞不懂|好晕|晕了|懵了|啥意思|什么意思|迷糊|困惑|疑惑|搞混|一头雾水|不太确定|\bconfused\b", re.IGNORECASE)),
    (
        "relaxed",
        re.compile(
            r"放歌|放首歌|来首歌|听歌|音乐|轻音乐|白噪音|雨声|海浪|放松|治愈|安静|舒服|惬意|发呆|喝茶|散步|慢慢来|深呼吸"
            r"|\bmusic\b|\brelax(?:ed|ing)?\b|\bchill\b",
            re.IGNORECASE,
        ),
    ),
    ("winking", re.compile(r"眨眼|调侃|开玩笑|逗你|猜猜|小秘密|秘密|嘿嘿|懂得都懂|偷偷|你猜|坏笑|\bwink(?:ing)?\b|\bteas(?:e|ing)\b", re.IGNORECASE)),
    ("cool", re.compile(r"太酷|酷毙|好酷|炫酷|帅呆|好帅|硬核|神操作|厉害了|牛掰|牛逼|太强了|酷炫|\bcool\b|\bawesome\b|\bbadass\b", re.IGNORECASE)),
    ("confident", re.compile(r"放心吧?|交给我|没问题|包在我身上|必须的|当然|稳妥|搞定|妥妥|一定能|自信|拿捏|\bconfident\b|\bno\s+problem\b|\bgot\s+it\b", re.IGNORECASE)),
    (
        "happy",
        re.compile(
            r"开心|高兴|快乐|太好了|太棒了|真棒|好棒|好耶|恭喜|祝贺|你好|嗨|早安|早上好|下午好|晚上好|谢谢|感谢|多谢|不客气|欢迎|乐意|没关系|挺好|不错"
            r"|\bhappy\b|\bgreat\b|\byay\b|\bhello\b|\bhi\b|\bthanks?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "thinking",
        re.compile(
            r"天气|温度|气温|下雨|下雪|预报|新闻|热搜|头条|搜一下|搜索|查一下|查询|帮我查"
            r"|怎么|为什么|为何|如何|多少|几点|星期几|几号|日期|农历|节气|历史|科普|原理|区别|对比|计算|换算|翻译"
            r"|是什么|哪个|哪位|谁是|哪里|什么时候|[？?]"
            r"|\bhow\b|\bwhy\b|\bwhat\b|\bwhen\b|\bwhere\b|\bweather\b|\bnews\b|\bsearch\b|\bcalculate\b",
            re.IGNORECASE,
        ),
    ),
)

_STRONG_EMOTION_PATTERNS = tuple(
    (name, pat) for name, pat in _EMOTION_PATTERNS if name not in ("happy", "thinking")
)
_HAPPY_PATTERN = dict(_EMOTION_PATTERNS)["happy"]
_THINKING_PATTERN = dict(_EMOTION_PATTERNS)["thinking"]


def sanitize_emotion(emotion: str, default: str = "neutral") -> str:
    """将任意表情名校验并归一化到 19 个协议合法值。"""
    candidate = str(emotion or "").strip().lower()
    if candidate in ALLOWED_EMOTIONS_SET:
        return candidate
    return default if default in ALLOWED_EMOTIONS_SET else "neutral"


def emotion_for_role(role_name: str, default: str = "happy") -> str:
    """根据切换后的角色名返回对应表情。"""
    text = str(role_name or "").strip()
    if text:
        for emotion, pattern in _ROLE_EMOTION_PATTERNS:
            if pattern.search(text):
                return emotion
    return sanitize_emotion(default, "happy")


def _match_patterns(text: str, patterns: Tuple[Tuple[str, re.Pattern[str]], ...]) -> str:
    if not text:
        return ""
    for emotion, pattern in patterns:
        if pattern.search(text):
            return emotion
    return ""


def detect_emotion(user_text: str, assistant_text: str = "", role_name: str = "") -> str:
    """结合用户输入、助手回复与当前角色动态推断最贴切的 19 选 1 表情。"""
    u = str(user_text or "").strip()
    a = str(assistant_text or "").strip()
    r = str(role_name or "").strip()

    # 1. 助手回复中的强烈情绪最直接反映屏幕当前应展示的表情
    matched = _match_patterns(a, _STRONG_EMOTION_PATTERNS)
    if matched:
        return matched

    # 2. 用户输入中的强烈情绪
    matched = _match_patterns(u, _STRONG_EMOTION_PATTERNS)
    if matched:
        return matched

    # 3. 助手回复呈现积极/友好语气
    if a and _HAPPY_PATTERN.search(a):
        return "happy"

    # 4. 仅用户文本阶段（pre-emotion）：问题或工具查询显示 thinking
    if not a and u and _THINKING_PATTERN.search(u):
        return "thinking"

    # 5. 用户打招呼/感谢等积极表达
    if u and _HAPPY_PATTERN.search(u):
        return "happy"

    # 6. 非默认角色人设兜底
    if r:
        for emotion, pattern in _ROLE_EMOTION_PATTERNS:
            if emotion != "happy" and pattern.search(r):
                return emotion

    # 7. 问答阶段中助手暂无更强情绪词时，若回复是提问则 thinking，感叹号给 happy，其余 neutral
    if a:
        if _THINKING_PATTERN.search(a):
            return "thinking"
        if u and _THINKING_PATTERN.search(u):
            return "thinking"
        if "!" in a or "！" in a:
            return "happy"
        return "neutral"

    return "happy" if u else "neutral"
