"""仓库级 wiki_plan.yaml 加载（S40a，优化架构 v1.2 §18.2）。

复用 StrictLoader（YAML only、安全加载、重复键报错），返回 WikiPlanConfig。
缺文件 = 空结构（sections=None），由确定性骨架补齐（架构 §3.5）。
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from codingwiki.config.loader import ALLOWED_SUFFIXES, StrictLoader, _format_validation_error
from codingwiki.domain.wiki_plan import WikiPlanConfig
from codingwiki.errors import ConfigFormatError, ConfigValidationError


def wiki_plan_path(repo_id: str, config_dir: str | Path = "configs/repos") -> Path:
    """仓库级结构配置路径：configs/repos/<repo>/wiki_plan.yaml。"""
    return Path(config_dir) / repo_id / "wiki_plan.yaml"


def load_wiki_plan(path: str | Path) -> WikiPlanConfig:
    """加载 wiki_plan.yaml；文件不存在时返回空结构。"""
    p = Path(path)
    if not p.exists():
        return WikiPlanConfig()
    if not p.is_file():
        raise ConfigFormatError(f"wiki_plan 路径不是文件: {p}")
    suffix = p.suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ConfigFormatError(f"wiki_plan 必须是 .yaml 或 .yml（收到 {suffix}）: {p}")
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigFormatError(f"wiki_plan 不是 UTF-8: {p}") from exc
    except OSError as exc:
        raise ConfigFormatError(f"无法读取 wiki_plan: {p}: {exc}") from exc
    if not text.strip():
        raise ConfigFormatError(f"wiki_plan 为空: {p}")
    try:
        data = yaml.load(text, Loader=StrictLoader)
    except ConfigFormatError:
        raise
    except yaml.YAMLError as exc:
        raise ConfigFormatError(f"wiki_plan YAML 语法错误: {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigFormatError(f"wiki_plan 顶层必须是键值对: {p}")
    try:
        return WikiPlanConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigValidationError(_format_validation_error(exc, str(p))) from exc


__all__ = ["load_wiki_plan", "wiki_plan_path"]
