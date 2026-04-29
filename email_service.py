import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
from typing import Optional
import json

SMTP_HOST = os.getenv('SMTP_HOST', 'smtp.gmail.com')
SMTP_PORT = int(os.getenv('SMTP_PORT', '587'))
SMTP_USER = os.getenv('SMTP_USER', '')
SMTP_PASS = os.getenv('SMTP_PASS', '')
FROM_EMAIL = os.getenv('FROM_EMAIL', '')
TO_EMAILS = os.getenv('TO_EMAILS', '')  # comma-separated
SMTP_USE_SSL = os.getenv('SMTP_USE_SSL', 'false').strip().lower() in ('1','true','yes','y')
EMAIL_SUBJECT_PREFIX = os.getenv('EMAIL_SUBJECT_PREFIX', '')
REPLY_TO = os.getenv('REPLY_TO', '')
CONFIG_FILE = os.path.join(os.path.dirname(__file__), 'config', 'email_config.json')

def _load_file_config() -> dict:
    try:
        if os.path.exists(CONFIG_FILE):
            with open(CONFIG_FILE, 'r') as f:
                return json.load(f) or {}
    except Exception:
        pass
    return {}

def get_email_config() -> dict:
    # Start with file config (admin-saved), then override with env if provided
    cfg = _load_file_config()
    defaults = {
        'SMTP_HOST': SMTP_HOST,
        'SMTP_PORT': SMTP_PORT,
        'SMTP_USER': SMTP_USER,
        'SMTP_PASS': SMTP_PASS,
        'FROM_EMAIL': FROM_EMAIL,
        'TO_EMAILS': TO_EMAILS,
        'SMTP_USE_SSL': SMTP_USE_SSL,
        'EMAIL_SUBJECT_PREFIX': EMAIL_SUBJECT_PREFIX,
        'REPLY_TO': REPLY_TO,
    }
    for k, v in defaults.items():
        if k not in cfg or cfg.get(k) in (None, ''):
            cfg[k] = v
    # Env overrides take precedence if set
    env_overrides = {
        'SMTP_HOST': os.getenv('SMTP_HOST'),
        'SMTP_PORT': os.getenv('SMTP_PORT'),
        'SMTP_USER': os.getenv('SMTP_USER'),
        'SMTP_PASS': os.getenv('SMTP_PASS'),
        'FROM_EMAIL': os.getenv('FROM_EMAIL'),
        'TO_EMAILS': os.getenv('TO_EMAILS'),
        'SMTP_USE_SSL': os.getenv('SMTP_USE_SSL'),
        'EMAIL_SUBJECT_PREFIX': os.getenv('EMAIL_SUBJECT_PREFIX'),
        'REPLY_TO': os.getenv('REPLY_TO'),
    }
    for k, v in env_overrides.items():
        if v not in (None, ''):
            if k == 'SMTP_PORT':
                try:
                    cfg[k] = int(v)
                except Exception:
                    pass
            elif k == 'SMTP_USE_SSL':
                cfg[k] = v.strip().lower() in ('1','true','yes','y')
            else:
                cfg[k] = v
    return cfg

def set_email_config(conf: dict) -> bool:
    try:
        existing = _load_file_config()
        merged = existing.copy()
        for k, v in conf.items():
            if v in (None, '') and k == 'SMTP_PASS':
                continue
            if v not in (None, ''):
                merged[k] = v
        base_dir = os.path.dirname(CONFIG_FILE)
        os.makedirs(base_dir, exist_ok=True)
        with open(CONFIG_FILE, 'w') as f:
            json.dump(merged, f, indent=2)
        for k, v in merged.items():
            os.environ[k] = str(v)
        return True
    except Exception:
        return False


def send_violation_alert(violation_type: str, image_path: Optional[str], timestamp: str,
                         location: Optional[str] = None, plate_image_path: Optional[str] = None) -> bool:
    cfg = get_email_config()  # Reload config every time
    try:
        recipients = [email.strip() for email in cfg.get('TO_EMAILS', '').split(',') if email.strip()]
        from_email = cfg.get('FROM_EMAIL') or cfg.get('SMTP_USER')
        if not (cfg.get('SMTP_HOST') and cfg.get('SMTP_USER') and cfg.get('SMTP_PASS') and from_email and recipients):
            print('Email config incomplete; ensure all SMTP fields are set.')
            return False
        prefix = cfg.get('EMAIL_SUBJECT_PREFIX', '').strip()
        subject = f"{(prefix + ' ') if prefix else ''}Traffic Violation Alert: {violation_type}"
        body = f"""
        A traffic violation was detected.
        
        Type: {violation_type}
        Timestamp: {timestamp}
        Location: {location or 'N/A'}
        
        This is an automated message.
        """
        msg = MIMEMultipart()
        msg['From'] = from_email
        msg['To'] = ', '.join(recipients)
        msg['Subject'] = subject
        if cfg.get('REPLY_TO'):
            msg.add_header('Reply-To', cfg.get('REPLY_TO'))
        msg.attach(MIMEText(body, 'plain'))
        if image_path and os.path.exists(image_path):
            with open(image_path, 'rb') as f:
                part = MIMEBase('application', 'octet-stream')
                part.set_payload(f.read())
            encoders.encode_base64(part)
            part.add_header('Content-Disposition', f'attachment; filename="{os.path.basename(image_path)}"')
            msg.attach(part)
        if plate_image_path and os.path.exists(plate_image_path):
            with open(plate_image_path, 'rb') as f:
                part2 = MIMEBase('application', 'octet-stream')
                part2.set_payload(f.read())
            encoders.encode_base64(part2)
            part2.add_header('Content-Disposition', f'attachment; filename="{os.path.basename(plate_image_path)}"')
            msg.attach(part2)
        if cfg.get('SMTP_USE_SSL'):
            server = smtplib.SMTP_SSL(cfg.get('SMTP_HOST'), cfg.get('SMTP_PORT'))
        else:
            server = smtplib.SMTP(cfg.get('SMTP_HOST'), cfg.get('SMTP_PORT'))
            server.ehlo()
            server.starttls()
            server.ehlo()
        server.login(cfg.get('SMTP_USER'), cfg.get('SMTP_PASS'))
        server.sendmail(from_email, recipients, msg.as_string())
        server.quit()
        return True
    except Exception as e:
        print(f"Error sending email: {e}")
        return False