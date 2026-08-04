"""
SMS Alert System using Twilio.
Sends phone alerts when fault severity crosses critical thresholds.
"""
import os
from datetime import datetime
from typing import Optional
import time

try:
    from dotenv import load_dotenv
    load_dotenv()   # loads .env into os.environ if present; no-op otherwise
except ImportError:
    pass

try:
    import streamlit as st
    _HAS_STREAMLIT = True
except ImportError:
    _HAS_STREAMLIT = False


ALERT_LEVELS = {
    "CRITICAL": {"emoji": "🔴", "min_severity": 3, "cooldown": 300},
    "WARNING":  {"emoji": "🟡", "min_severity": 2, "cooldown": 600},
    "INFO":     {"emoji": "🟢", "min_severity": 1, "cooldown": 1800},
}


class AlertSystem:
    """
    Manages SMS alerts via Twilio with cooldown to prevent spam.
    Falls back gracefully if Twilio credentials are not configured.
    """

    def __init__(self):
        self._last_alert_time: dict = {}
        self._alert_log: list = []
        self._twilio_ok: bool = False
        self._client = None
        self._from_num: str = ""
        self._to_num: str = ""
        self._init_twilio()

    def _get_config(self, key: str) -> str:
        """
        Read a config value, preferring Streamlit secrets (used by app.py)
        and falling back to environment variables / .env (used when
        AlertSystem runs standalone, e.g. under the FastAPI backend).
        """
        if _HAS_STREAMLIT:
            try:
                val = st.secrets.get(key, "")
                if val:
                    return val
            except Exception:
                pass
        return os.environ.get(key, "")

    def _init_twilio(self):
        """Try to initialise Twilio client from secrets.toml or .env."""
        try:
            sid   = self._get_config("TWILIO_ACCOUNT_SID")
            token = self._get_config("TWILIO_AUTH_TOKEN")
            self._from_num = self._get_config("TWILIO_FROM_NUMBER")
            self._to_num   = self._get_config("ALERT_PHONE_NUMBER")

            placeholder_values = {"your_account_sid", "your_auth_token", ""}
            if (sid not in placeholder_values and token not in placeholder_values
                    and self._from_num and self._to_num):
                from twilio.rest import Client
                self._client    = Client(sid, token)
                self._twilio_ok = True
        except Exception:
            self._twilio_ok = False

    def _can_send(self, level: str) -> bool:
        cooldown = ALERT_LEVELS[level]["cooldown"]
        last     = self._last_alert_time.get(level, 0)
        return (time.time() - last) >= cooldown

    def send(self, level: str, fault_type: str, action: str,
             belief_critical: float, sensor_info: str,
             phone_override: Optional[str] = None) -> dict:
        """
        Send SMS alert if conditions met and cooldown elapsed.
        Returns dict with status and message.
        """
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        emoji   = ALERT_LEVELS.get(level, {}).get("emoji", "⚠")

        body = (
            f"{emoji} HydraulicPDM ALERT [{level}]\n"
            f"Time: {now_str}\n"
            f"Fault: {fault_type}\n"
            f"Critical probability: {belief_critical:.0%}\n"
            f"Sensor: {sensor_info}\n"
            f"Action: {action}\n"
            f"— Hydraulic PDM System"
        )

        log_entry = {
            "time":    now_str,
            "level":   level,
            "fault":   fault_type,
            "action":  action,
            "sent":    False,
            "reason":  "",
            "message": body,
        }

        if not self._can_send(level):
            log_entry["reason"] = "Cooldown active"
            self._alert_log.append(log_entry)
            return {"sent": False, "reason": "Cooldown active", "body": body}

        to_num = phone_override or self._to_num

        if self._twilio_ok and self._client and to_num:
            try:
                self._client.messages.create(
                    body=body, from_=self._from_num, to=to_num
                )
                self._last_alert_time[level] = time.time()
                log_entry["sent"]   = True
                log_entry["reason"] = f"Sent to {to_num}"
                self._alert_log.append(log_entry)
                return {"sent": True, "reason": f"SMS sent to {to_num}", "body": body}
            except Exception as e:
                log_entry["reason"] = f"Twilio error: {str(e)[:60]}"
                self._alert_log.append(log_entry)
                return {"sent": False, "reason": str(e)[:80], "body": body}
        else:
            reason = "Twilio not configured" if not self._twilio_ok else "No phone number"
            log_entry["reason"] = reason
            self._alert_log.append(log_entry)
            return {"sent": False, "reason": reason, "body": body}

    def check_and_alert(self, result: dict, phone_override: Optional[str] = None):
        """
        Automatically decide alert level from pipeline result and send if needed.
        Call this after every pipeline.run().
        """
        belief   = result.get("belief", [1, 0, 0, 0, 0])
        p_crit   = belief[4]
        p_prog   = belief[2]
        sev      = result.get("severity_idx", 0)
        action   = result.get("action_name", "Continue")
        attr     = result.get("attribution", {})
        top_s    = max(attr, key=attr.get) if attr else "unknown"
        fault_lbl = ["Healthy","Early Degradation","Progressive Fault",
                      "Sensor Anomaly","CRITICAL FAILURE"][result.get("dominant_state",0)]

        if p_crit > 0.35 or sev == 3:
            return self.send("CRITICAL", fault_lbl, action, p_crit, top_s, phone_override)
        elif p_prog > 0.45 or sev == 2:
            return self.send("WARNING", fault_lbl, action, p_crit, top_s, phone_override)
        return {"sent": False, "reason": "Below threshold"}

    @property
    def log(self) -> list:
        return list(reversed(self._alert_log[-50:]))

    @property
    def is_configured(self) -> bool:
        return self._twilio_ok

    def update_phone(self, phone: str):
        """Allow runtime update of target phone number."""
        self._to_num = phone

    def get_status(self) -> dict:
        return {
            "configured": self._twilio_ok,
            "from":       self._from_num if self._twilio_ok else "Not set",
            "to":         self._to_num   if self._twilio_ok else "Not set",
            "alerts_sent": sum(1 for e in self._alert_log if e["sent"]),
            "total_checked": len(self._alert_log),
        }
