"""Memory-only credential resolution (macOS Keychain & environment variables; zero secrets in code/Git)."""
from __future__ import annotations

import os
import subprocess
import sys

PROVIDERS: dict[str, dict[str, str]] = {
    "qianwen": {
        "base_url": "https://maas.qianwenaiapi.com/compatible-mode/v1",
        "default_model": "deepseek-v4.1-flash",
    },
    "aliyun": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-plus",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "default_model": "deepseek-chat",
    },
}


def _macos_keychain_read(service: str, account: str = "default") -> str:
    if sys.platform != "darwin":
        return ""
    try:
        res = subprocess.run(
            ["security", "find-generic-password", "-s", service, "-a", account, "-w"],
            capture_output=True,
            text=True,
            timeout=4,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ""


def get_api_key(provider: str = "qianwen") -> tuple[str | None, str]:
    if os.environ.get("ONTOGPT_API_KEY"):
        return os.environ["ONTOGPT_API_KEY"], "env:ONTOGPT_API_KEY"
    prov_svc = f"local.ontology-agent.{provider}"
    saved = _macos_keychain_read(prov_svc)
    if saved:
        return saved, f"keychain:{prov_svc}"
    if provider in ("aliyun", "qianwen") and os.environ.get("DASHSCOPE_API_KEY"):
        return os.environ["DASHSCOPE_API_KEY"], "env:DASHSCOPE_API_KEY"
    fallback_svc = os.environ.get("ONTOGPT_KEYCHAIN_SERVICE", "local.ontogpt-webapp")
    saved = _macos_keychain_read(fallback_svc)
    if saved:
        return saved, f"keychain:{fallback_svc}"
    return None, "none"


def get_any_api_key() -> tuple[str | None, str, str]:
    """Return the first available `(api_key, source, provider)` across supported providers."""
    for prov in ("qianwen", "aliyun", "deepseek"):
        key, src = get_api_key(prov)
        if key:
            return key, src, prov
    return None, "none", "qianwen"


def resolve_provider_config(provider: str | None = None, model: str | None = None) -> tuple[str, str, str]:
    prov = provider if provider in PROVIDERS else "qianwen"
    cfg = PROVIDERS[prov]
    return prov, cfg["base_url"], model or cfg["default_model"]
