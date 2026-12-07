"""
=============================================================================
外部数据源：邮件（IMAP，只读）
=============================================================================
定位：给"主动式助理"提供第一条真实的数据流——早上问它"今天有什么要处理的"，
它能真的看到收件箱，而不是编。

三条硬约束（写进 README，也是面试时的加分项）：
  1. **只读**：`select(folder, readonly=True)`，全程不写、不删、不标记已读；
  2. **只取 HEADER**：BODY.PEEK[HEADER.FIELDS (...)]，不下载正文，快且不落隐私；
  3. **不碰凭证落盘**：账号授权码只从 .env 读取，不写库、不打日志。

凭证配置（.env）：
    IMAP_HOST=imap.qq.com
    IMAP_PORT=993
    IMAP_USER=you@qq.com
    IMAP_PASSWORD=授权码        # QQ/163 要在网页端开启 IMAP 并生成授权码
    IMAP_FOLDER=INBOX
    EMAIL_LOOKBACK_DAYS=1

自检：
    python -m sources.email_imap --check     # 只连一次，列出最近 5 封的标题
=============================================================================
"""
from __future__ import annotations

import email
import imaplib
from datetime import datetime, timedelta
from email.header import decode_header, make_header
from email.utils import parseaddr, parsedate_to_datetime

from config import (
    EMAIL_LOOKBACK_DAYS,
    IMAP_FOLDER,
    IMAP_HOST,
    IMAP_PASSWORD,
    IMAP_PORT,
    IMAP_USER,
)

MAX_FETCH = 20


class EmailNotConfigured(RuntimeError):
    """没有配置邮箱——属于正常状态，不是错误。"""


def is_configured() -> bool:
    return bool(IMAP_HOST and IMAP_USER and IMAP_PASSWORD)


def _decode(value: str | None) -> str:
    """邮件头里的中文是 MIME 编码的（=?utf-8?B?...?=），必须解一次。"""
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value))).strip()
    except Exception:
        return str(value).strip()


def _connect() -> imaplib.IMAP4_SSL:
    if not is_configured():
        raise EmailNotConfigured("未配置 IMAP（IMAP_HOST / IMAP_USER / IMAP_PASSWORD）")
    client = imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT, timeout=20)
    client.login(IMAP_USER, IMAP_PASSWORD)
    return client


def _parse_sent(raw: str | None) -> datetime | None:
    """解析邮件 Date 头；统一转成本地朴素时间，方便和 cutoff 比较。"""
    if not raw:
        return None
    try:
        moment = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if moment is None:
        return None
    if moment.tzinfo is not None:
        moment = moment.astimezone().replace(tzinfo=None)
    return moment


def fetch_recent(limit: int = 5, days: int | None = None) -> list[dict]:
    """
    取最近 N 天的邮件头（标题 / 发件人 / 时间），最新的在前。

    为什么不完全信 IMAP 的 SINCE：
      不同服务端对 SINCE 的处理和返回顺序并不一致（QQ 邮箱实测会带出
      更早的邮件，且顺序不保证）。所以这里多取一些候选，**在客户端按
      Date 头过滤 + 排序**，结果才是确定的。
    """
    limit = max(1, min(int(limit or 5), MAX_FETCH))
    days = days or EMAIL_LOOKBACK_DAYS
    cutoff = datetime.now() - timedelta(days=days)

    client = _connect()
    try:
        client.select(IMAP_FOLDER, readonly=True)          # 只读，不会把邮件标成已读
        since = cutoff.strftime("%d-%b-%Y")
        status, data = client.uid("search", None, f"(SINCE {since})")
        if status != "OK" or not data or not data[0]:
            return []

        uids = data[0].split()
        candidates = list(reversed(uids))[:MAX_FETCH]      # 多取候选，下面再筛

        mails: list[dict] = []
        for uid in candidates:
            status, fetched = client.uid(
                "fetch", uid, "(BODY.PEEK[HEADER.FIELDS (SUBJECT FROM DATE)])"
            )
            if status != "OK" or not fetched or not fetched[0]:
                continue
            raw = fetched[0][1] if isinstance(fetched[0], tuple) else b""
            message = email.message_from_bytes(raw)

            sender_name, sender_addr = parseaddr(_decode(message.get("From")))
            sent = _parse_sent(message.get("Date"))

            # 客户端二次过滤：IMAP 的 SINCE 可能不精确
            if sent is not None and sent < cutoff:
                continue

            mails.append(
                {
                    "uid": uid.decode() if isinstance(uid, bytes) else str(uid),
                    "subject": _decode(message.get("Subject")) or "(无主题)",
                    "sender": sender_name or sender_addr,
                    "sender_addr": sender_addr,
                    "date": sent.strftime("%m-%d %H:%M") if sent else "",
                    "_sent": sent,
                }
            )

        # 按真实时间倒序，再截断——顺序由我们决定，不由服务端决定
        mails.sort(key=lambda mail: mail["_sent"] or datetime.min, reverse=True)
        for mail in mails:
            mail.pop("_sent", None)
        return mails[:limit]
    finally:
        try:
            client.close()
        except Exception:
            pass
        try:
            client.logout()
        except Exception:
            pass


def format_digest(mails: list[dict]) -> str:
    """把邮件列表排版成给 LLM / 用户看的文本。"""
    if not mails:
        return "📭 最近没有新邮件。"
    lines = [f"📬 最近 {len(mails)} 封邮件（只读标题与发件人）："]
    for index, mail in enumerate(mails, 1):
        lines.append(
            f"{index}. [{mail['date']}] {mail['sender']} — {mail['subject']}"
        )
    return "\n".join(lines)


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="IMAP 只读自检")
    parser.add_argument("--check", action="store_true", help="连一次邮箱，打印最近 5 封")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    if not args.check:
        parser.print_help()
        return

    if not is_configured():
        print("未配置邮箱：请在 .env 里填 IMAP_HOST / IMAP_USER / IMAP_PASSWORD（授权码）")
        return

    try:
        print(format_digest(fetch_recent(limit=args.limit)))
    except EmailNotConfigured as exc:
        print(f"配置不完整：{exc}")
    except Exception as exc:
        print(f"连接失败：{type(exc).__name__}: {exc}")
        print("常见原因：1) 未开启 IMAP 2) 用了登录密码而不是授权码 3) 端口/服务器填错")


if __name__ == "__main__":
    _main()
