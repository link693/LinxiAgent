# 命令行入口
from __future__ import annotations

import sys

from LinxiAgent.agent import Agent
from LinxiAgent.agent import history as hist
from LinxiAgent.agent.media import parse_cli_images
from LinxiAgent.core.config import load_config
from LinxiAgent.core.log import setup_logging
from LinxiAgent.rag import build_index, rag_stats


def _print_help() -> None:
    print(
        "命令:\n"
        "  quit                 退出\n"
        "  help                 帮助\n"
        "  list                 查看所有会话（* 为当前）\n"
        "  new [标题]           开启新话题\n"
        "  switch <序号>        回到旧会话，如 switch 2\n"
        "  rename <标题>        重命名当前会话\n"
        "  delete <序号>        删除某个会话\n"
        "  clear                清空当前会话内容（会话还在）\n"
        "  rebuild              重建知识库索引\n"
        "  /img <路径> [问题]   传图提问（也可用 @图片路径）\n"
    )


def main() -> None:
    # Windows 控制台默认 GBK，打印知识库里的生僻字符会抛 UnicodeEncodeError
    # 直接中断对话；stdin 一并处理，否则管道喂入的 UTF-8 输入会被按 GBK
    # 解码出孤立代理字符，发给 API 时编码失败。无 reconfigure 的环境则跳过。
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    setup_logging()

    cfg = load_config()
    serper = str(cfg.get("SERPER_API_KEY", "")).strip()
    if not serper or serper.startswith("你的"):
        print(
            "[提示] 未配置 SERPER_API_KEY，google_search 暂不可用。\n"
            "  请写入 LinxiAgent/.config\n"
        )

    try:
        build_index()
    except Exception as e:
        print(f"[RAG] 索引构建失败：{e}\n  仍可继续对话，知识库检索暂不可用。")

    agent = Agent(persist=True, load_history=True)
    info = hist.get_session(agent.session_id) or {}
    title = info.get("title", agent.session_id)
    turns = agent._history_turns()
    print()
    print("Linxi Agent 已启动")
    print(f"  知识库  {rag_stats()}")
    print(f"  会话    {title} ({agent.session_id})" + (f" · {turns} 轮" if turns else ""))
    print(f"  目录    {hist.sessions_dir()}")
    print()
    _print_help()

    while True:
        user = input("user> ").strip()

        if user.lower() in {"quit", "exit", "q"}:
            agent._persist()
            break
        if not user:
            continue

        low = user.lower()

        if low in {"help", "h", "?"}:
            _print_help()
            continue

        if low == "rebuild":
            try:
                build_index(force_rebuild=True)
                print(f"[RAG] {rag_stats()}\n")
            except Exception as e:
                print(f"[RAG] 重建失败：{e}\n")
            continue

        if low == "list" or low == "ls":
            print(hist.format_session_list(agent.session_id))
            print()
            continue

        if low == "new" or low.startswith("new "):
            title = user[3:].strip() or "新对话"
            agent.new_session(title)
            print(f"[已开启新话题] {title} ({agent.session_id})\n")
            continue

        if low in {"switch", "use"} or low.startswith("switch ") or low.startswith("use "):
            parts = user.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                print("[用法] switch <序号>，先 list 查看\n")
                continue
            part = parts[1].strip()
            if part.isdigit():
                sid = hist.switch_by_index(int(part))
            else:
                sid = part if hist.switch_session(part) else None
            if not sid:
                print("[失败] 序号或 id 无效，先输入 list 查看\n")
                continue
            agent.switch_to(sid)
            info = hist.get_session(sid) or {}
            print(
                f"[已切换] {info.get('title')} ({sid})"
                f" · {agent._history_turns()} 轮\n"
            )
            continue

        if low == "rename" or low.startswith("rename "):
            parts = user.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                print("[用法] rename <标题>\n")
                continue
            title = parts[1].strip()
            if hist.rename_session(agent.session_id, title):
                print(f"[已重命名] {title}\n")
            else:
                print("[失败] 重命名失败\n")
            continue

        if low in {"delete", "del"} or low.startswith("delete ") or low.startswith("del "):
            parts = user.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                print("[用法] delete <序号>，先 list 查看\n")
                continue
            part = parts[1].strip()
            if not part.isdigit():
                print("[失败] 用法：delete <序号>\n")
                continue
            idx = int(part)
            sessions = hist.list_sessions()
            if idx < 1 or idx > len(sessions):
                print("[失败] 序号无效\n")
                continue
            target = sessions[idx - 1]["id"]
            was_current = target == agent.session_id
            hist.delete_by_index(idx)
            if was_current:
                # 切到新的当前会话，没有则新建
                cur = hist.current_session_id() or hist.create_session("新对话")
                agent.switch_to(cur)
            print("[已删除会话]\n")
            print(hist.format_session_list(agent.session_id))
            print()
            continue

        if low == "clear":
            agent.clear_history()
            print("[当前会话内容已清空]\n")
            continue

        try:
            text, images = parse_cli_images(user)
        except ValueError as e:
            print(f"[失败] {e}\n")
            continue
        try:
            agent.chat(text, images=images or None)
        except FileNotFoundError as e:
            print(f"[失败] {e}\n")
            continue
        except ValueError as e:
            print(f"[失败] {e}\n")
            continue
        print("\n")


if __name__ == "__main__":
    main()
