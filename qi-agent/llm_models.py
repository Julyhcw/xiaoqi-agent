"""
模型配置。dev、test、prod 写在同一个文件里。仓库中的地址和密钥是占位符，
服务器上改成真实值后不要提交回去。

CONFIGS 的键由环境变量 LLM_MODELS_ENV 选择，写在对应的环境文件里：
- .env 写 LLM_MODELS_ENV=dev
- .env.test 写 LLM_MODELS_ENV=test
- .env.prod 写 LLM_MODELS_ENV=prod
没写这个变量时进程不会启动。

每个环境：
- default_model：请求不传 model 时使用的模型，必须是 models 里的键。
- models：键是请求里传的 model。base_url、api_key 用来建客户端，其余字段按
  OpenAI Chat Completions 参数原样发给模型，没写的字段不发送。
- 模型服务不认的字段不要写，例如 qwen3.8_27b 不支持 thinking_token_budget、top_k。
- reasoning_effort 只填 "low" 或 "medium"。
- thinking_params / non_thinking_params（可选）：按最终思考开关自动切换采样参数，不会原样发给模型接口。
- 内部任务（裁判、摘要、分类等）会按 config.py 的任务画像覆盖思考开关、temperature、max_tokens。
- 修改后需要重启服务。
"""

import os


def _qwen4_amd_config(*, enable_thinking: bool = False) -> dict:
    """Qwen4-35B-A3B（AMD Radeon 接口）配置：同时保留思考/非思考两套推荐采样参数。"""
    thinking_params = {
        "temperature": 1.0,
        "top_p": 0.95,
        "extra_body": {
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        },
    }
    non_thinking_params = {
        "temperature": 0.7,
        "top_p": 0.80,
        "extra_body": {
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
        },
    }
    active = thinking_params if enable_thinking else non_thinking_params
    return {
        "base_url": "https://developer.amd.com.cn/radeon/api/v1",
        "api_key": os.getenv("AMD_RADEON_API_KEY", ""),
        "temperature": active["temperature"],
        "top_p": active["top_p"],
        "extra_body": {
            **active["extra_body"],
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking,
            },
        },
        "thinking_params": thinking_params,
        "non_thinking_params": non_thinking_params,
    }


def _qwen4_bailian_config(*, enable_thinking: bool = False) -> dict:
    """阿里云百炼 qwen4-35b-a3b（实测 TTFT ~325ms，同时保留思考/非思考两套推荐采样参数）。"""
    thinking_params = {
        "temperature": 1.0,
        "top_p": 0.95,
        "presence_penalty": 0.0,
        "extra_body": {
            "top_k": 20,
            "repetition_penalty": 1.0,
        },
    }
    non_thinking_params = {
        "temperature": 0.7,
        "top_p": 0.80,
        "presence_penalty": 1.5,
        "extra_body": {
            "top_k": 20,
            "repetition_penalty": 1.0,
        },
    }
    active = thinking_params if enable_thinking else non_thinking_params
    return {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": os.getenv("DASHSCOPE_API_KEY", ""),
        "temperature": active["temperature"],
        "top_p": active["top_p"],
        "presence_penalty": active["presence_penalty"],
        "extra_body": {
            **active["extra_body"],
            "enable_thinking": enable_thinking,
        },
        "thinking_params": thinking_params,
        "non_thinking_params": non_thinking_params,
    }


def _qwen35_flash_bailian_config(*, enable_thinking: bool = False) -> dict:
    """阿里云百炼 qwen3.5-flash（低延迟语音场景首选，百炼顶层 enable_thinking 格式）。"""
    thinking_params = {
        "temperature": 1.0,
        "top_p": 0.95,
    }
    non_thinking_params = {
        "temperature": 0.7,
        "top_p": 0.80,
    }
    active = thinking_params if enable_thinking else non_thinking_params
    return {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": os.getenv("DASHSCOPE_API_KEY", ""),
        "temperature": active["temperature"],
        "top_p": active["top_p"],
        "extra_body": {
            "enable_thinking": enable_thinking,
        },
        "thinking_params": thinking_params,
        "non_thinking_params": non_thinking_params,
    }


CONFIGS = {
    "dev": {
        "default_model": "Qwen4-35B-A3B",
        "models": {
            "qwen3.6_35b_a3b": {
                "base_url": "http://10.0.0.11:8000/v1",
                "api_key": "your_api_key_here",
                "temperature": 0.7,
                "top_p": 0.8,
                "max_tokens": 2048,
                "extra_body": {
                    "top_k": 20,
                    "min_p": 0.0,
                    "presence_penalty": 1.5,
                    "repetition_penalty": 1.0,
                    "thinking_token_budget": 256,
                    "chat_template_kwargs": {
                        "enable_thinking": False,
                        "preserve_thinking": True,
                    },
                },
            },
            "qwen3.8_27b": {
                "base_url": "http://10.0.0.12:8000/v1",
                "api_key": "EMPTY",
                "temperature": 0.7,
                "max_tokens": 2048,
                "extra_body": {
                    "reasoning_effort": "low",
                    "chat_template_kwargs": {
                        "enable_thinking": True,
                    },
                },
            },
            "Qwen/Qwen4-35B-A3B": {
                "base_url": "https://api-inference.modelscope.cn/v1",
                "api_key": os.getenv("MODELSCOPE_API_KEY", ""),
            },
            "Qwen4-35B-A3B": _qwen4_amd_config(enable_thinking=False),
            "qwen4-35b-a3b": _qwen4_bailian_config(enable_thinking=False),
            "qwen3.5-flash": _qwen35_flash_bailian_config(enable_thinking=False),
            # 百炼格式：思考开关直接写在 extra_body 里，不放 chat_template_kwargs。
            # "qwen3.5-plus": {
            #     "base_url": "https://coding.dashscope.aliyuncs.com/v1",
            #     "api_key": "your_api_key_here",
            #     "extra_body": {"enable_thinking": True},
            # },
        },
    },
    "test": {
        "default_model": "qwen3.6_35b_a3b",
        "models": {
            "qwen3.6_35b_a3b": {
                "base_url": "http://10.0.0.11:8000/v1",
                "api_key": "your_test_api_key_here",
            },
        },
    },
    "prod": {
        "default_model": "qwen4-35b-a3b",
        "models": {
            "qwen4-35b-a3b": _qwen4_bailian_config(enable_thinking=False),
            "qwen3.5-flash": _qwen35_flash_bailian_config(enable_thinking=False),
            "Qwen4-35B-A3B": _qwen4_amd_config(enable_thinking=False),
            "qwen3.6_35b_a3b": {
                "base_url": "http://10.0.0.11:8000/v1",
                "api_key": "your_prod_api_key_here",
            },
        },
    },
}
