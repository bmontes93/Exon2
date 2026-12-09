"use client";

import { useEffect } from "react";
import { API_BASE_URL } from "@/services/api";

const API_BASE = `${API_BASE_URL}/system`;

/**
 * Keeps the silent background launcher informed while at least one EXON-FACE tab is open.
 * When the last tab is closed, sends a beacon so the launcher kills backend + frontend
 * and releases GPU VRAM automatically.
 */
export function SessionHeartbeat() {
  useEffect(() => {
    const ping = () => {
      fetch(`${API_BASE}/heartbeat`, { method: "POST", keepalive: true }).catch(() => {});
    };

    const notifyClose = () => {
      try {
        if (navigator.sendBeacon) {
          navigator.sendBeacon(`${API_BASE}/tab-closed`);
        } else {
          fetch(`${API_BASE}/tab-closed`, { method: "POST", keepalive: true }).catch(() => {});
        }
      } catch {
        // Ignore network errors during unload
      }
    };

    const onVisible = () => {
      if (document.visibilityState === "visible") {
        ping();
      }
    };

    ping();
    const timer = window.setInterval(ping, 5000);
    window.addEventListener("focus", ping);
    document.addEventListener("visibilitychange", onVisible);
    window.addEventListener("pagehide", notifyClose);
    window.addEventListener("beforeunload", notifyClose);

    return () => {
      window.clearInterval(timer);
      window.removeEventListener("focus", ping);
      document.removeEventListener("visibilitychange", onVisible);
      window.removeEventListener("pagehide", notifyClose);
      window.removeEventListener("beforeunload", notifyClose);
    };
  }, []);

  return null;
}
