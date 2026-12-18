# -*- coding: utf-8 -*-
"""实验二邮件发送服务（SMTP + 本地 Outbox 沙箱双模式）。"""

import csv
import html
import json
import smtplib
from datetime import datetime
from email.header import Header
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr
from typing import Any, Dict, Optional

from config import (
    EMAIL_LOG_CSV,
    EMAIL_MODE,
    OUTBOX_DIR,
    SMTP_FROM_NAME,
    SMTP_HOST,
    SMTP_PASSWORD,
    SMTP_PORT,
    SMTP_USE_SSL,
    SMTP_USER,
)


def render_email_html(
    subject: str,
    recipient_name: str,
    content: str,
    details: Optional[Dict[str, Any]] = None,
    login_url: Optional[str] = None,
) -> str:
    rows_html = ""
    if details:
        items = [
            f'<div style="display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px dashed #e2e8f0;">'
            f'<span style="color:#64748b;font-size:14px;">{html.escape(str(k))}</span>'
            f'<span style="color:#0f172a;font-weight:600;font-size:14px;">{html.escape(str(v))}</span>'
            f"</div>"
            for k, v in details.items()
        ]
        rows_html = (
            '<div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:14px 18px;margin:18px 0;">'
            + "".join(items)
            + "</div>"
        )

    btn_html = ""
    if login_url:
        btn_html = (
            f'<div style="text-align:center;margin-top:22px;">'
            f'<a href="{html.escape(login_url)}" style="display:inline-block;background:#2563eb;color:#ffffff;'
            f'text-decoration:none;padding:12px 28px;border-radius:8px;font-weight:600;">立即登录系统</a>'
            f"</div>"
        )

    safe_content = html.escape(content).replace("\n", "<br>")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="UTF-8"><title>{html.escape(subject)}</title></head>
<body style="margin:0;padding:24px;background:#f1f5f9;font-family:'Microsoft YaHei',sans-serif;">
  <div style="max-width:560px;margin:0 auto;background:#ffffff;border-radius:14px;overflow:hidden;box-shadow:0 10px 25px rgba(15,23,42,0.08);">
    <div style="background:linear-gradient(135deg,#0f766e,#0d9488);color:#ffffff;padding:22px 26px;">
      <div style="font-size:18px;font-weight:700;">{html.escape(subject)}</div>
      <div style="font-size:12px;opacity:0.85;margin-top:4px;">Agent 自主规划开户与邮件通知系统</div>
    </div>
    <div style="padding:26px;color:#1e293b;line-height:1.7;font-size:14px;">
      <p style="margin-top:0;">尊敬的 <strong>{html.escape(recipient_name)}</strong>，您好！</p>
      <p>{safe_content}</p>
      {rows_html}
      {btn_html}
      <p style="margin-top:24px;font-size:12px;color:#94a3b8;">本邮件由智能体自动规划发送，请妥善保管您的初始凭据。</p>
    </div>
  </div>
</body>
</html>"""


def _append_audit_log(to_email: str, subject: str, mode: str, status: str, detail: str) -> None:
    EMAIL_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    file_exists = EMAIL_LOG_CSV.exists()
    with EMAIL_LOG_CSV.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "to_email", "subject", "mode", "status", "detail"])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), to_email, subject, mode, status, detail])


def send_notification_email(
    to_email: str,
    subject: str,
    content: str,
    recipient_name: str = "用户",
    details: Optional[Dict[str, Any]] = None,
    login_url: Optional[str] = None,
) -> Dict[str, Any]:
    clean_to = (to_email or "").strip()
    if "@" not in clean_to:
        return {"success": False, "error": f"无效收件邮箱: {to_email}"}

    html_body = render_email_html(subject, recipient_name, content, details=details, login_url=login_url)
    use_real_smtp = EMAIL_MODE == "smtp" or (EMAIL_MODE == "auto" and bool(SMTP_USER and SMTP_PASSWORD))

    if use_real_smtp:
        if not SMTP_USER or not SMTP_PASSWORD:
            return {"success": False, "error": "SMTP_USER 或 SMTP_PASSWORD 未配置"}
        try:
            msg = MIMEMultipart("alternative")
            msg["From"] = formataddr((Header(SMTP_FROM_NAME, "utf-8").encode(), SMTP_USER))
            msg["To"] = formataddr((Header(recipient_name, "utf-8").encode(), clean_to))
            msg["Subject"] = Header(subject, "utf-8").encode()
            msg.attach(MIMEText(content, "plain", "utf-8"))
            msg.attach(MIMEText(html_body, "html", "utf-8"))

            if SMTP_USE_SSL:
                server = smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=15)
            else:
                server = smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=15)
                server.starttls()
            server.login(SMTP_USER, SMTP_PASSWORD)
            server.sendmail(SMTP_USER, [clean_to], msg.as_string())
            try:
                server.quit()
            except Exception:
                pass

            _append_audit_log(clean_to, subject, "SMTP", "SUCCESS", f"via {SMTP_HOST}:{SMTP_PORT}")
            return {"success": True, "mode": "SMTP", "to_email": clean_to, "message": f"已通过 SMTP 投递至 {clean_to}"}
        except Exception as exc:
            _append_audit_log(clean_to, subject, "SMTP", "FAILED", str(exc))
            return {"success": False, "mode": "SMTP", "error": f"SMTP 发送失败: {exc}"}

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_addr = clean_to.replace("@", "_at_").replace(".", "_")
    html_file = OUTBOX_DIR / f"{stamp}_{safe_addr}.html"
    meta_file = OUTBOX_DIR / f"{stamp}_{safe_addr}.json"

    html_file.write_text(html_body, encoding="utf-8")
    meta_file.write_text(
        json.dumps(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "to_email": clean_to,
                "recipient_name": recipient_name,
                "subject": subject,
                "content": content,
                "details": details or {},
                "login_url": login_url,
                "html_file": str(html_file),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    _append_audit_log(clean_to, subject, "MOCK_OUTBOX", "SUCCESS", html_file.name)
    return {
        "success": True,
        "mode": "MOCK_OUTBOX",
        "to_email": clean_to,
        "outbox_html": str(html_file),
        "message": f"已通过本地沙箱保存邮件至 {html_file.name}",
    }
