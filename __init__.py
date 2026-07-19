"""
LinxiAgent
==========

目录（对齐 TinyAgent / TinyRAG 分模块风格）::

    LinxiAgent/
      core/          配置、LLM 客户端
      rag/           文档加载、向量化、索引、检索
      tools/         工具实现与注册
      agent/         Agent 主循环
      app/           命令行入口
      data/          知识库原文
      storage/       持久化索引
"""

from LinxiAgent.agent import Agent

__all__ = ["Agent"]
