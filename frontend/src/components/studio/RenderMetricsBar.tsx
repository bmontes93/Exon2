"use client";

import React from "react";
import { Activity, Clock, Compass, Sparkles, Shield, Smile } from "lucide-react";

export interface RenderMetrics {
  pose_3d?: {
    yaw: number;
    pitch: number;
    roll: number;
    quadrant: string;
  };
  similarity_score?: number | null;
  extreme_angle_refined?: boolean;
  expression_restored?: boolean;
  xseg_applied?: boolean;
  faces_detected?: number;
  target_face_index?: number;
  render_time_ms?: number;
}

export const RenderMetricsBar: React.FC<{ metrics?: RenderMetrics | null }> = ({ metrics }) => {
  if (!metrics) return null;

  const simPct =
    typeof metrics.similarity_score === "number"
      ? `${Math.round(metrics.similarity_score * 100)}%`
      : "N/A";
  const timeSec =
    typeof metrics.render_time_ms === "number"
      ? `${(metrics.render_time_ms / 1000).toFixed(1)}s`
      : "—";

  return (
    <div className="p-3 bg-exon-panel border-2 border-black flex flex-wrap items-center gap-2 text-[11px] font-mono">
      {metrics.pose_3d && (
        <span className="px-2 py-1 bg-exon-card border border-slate-700 text-slate-200 flex items-center gap-1.5">
          <Compass className="w-3.5 h-3.5 text-exon-cyan" />
          Y:{metrics.pose_3d.yaw.toFixed(0)}° P:{metrics.pose_3d.pitch.toFixed(0)}° R:{metrics.pose_3d.roll.toFixed(0)}°
          <span className="text-exon-cyan font-bold">({metrics.pose_3d.quadrant})</span>
        </span>
      )}

      <span className="px-2 py-1 bg-exon-card border border-slate-700 text-exon-lime font-bold flex items-center gap-1.5">
        <Activity className="w-3.5 h-3.5" />
        Similitud: {simPct}
      </span>

      <span className="px-2 py-1 bg-exon-card border border-slate-700 text-slate-300 flex items-center gap-1.5">
        <Clock className="w-3.5 h-3.5 text-exon-orange" />
        {timeSec}
      </span>

      {metrics.expression_restored && (
        <span className="px-2 py-1 bg-emerald-950/70 border border-emerald-600 text-emerald-300 flex items-center gap-1">
          <Smile className="w-3 h-3" /> LivePortrait
        </span>
      )}

      {metrics.xseg_applied && (
        <span className="px-2 py-1 bg-cyan-950/70 border border-cyan-600 text-cyan-300 flex items-center gap-1">
          <Shield className="w-3 h-3" /> XSeg v3
        </span>
      )}

      {metrics.extreme_angle_refined && (
        <span className="px-2 py-1 bg-orange-950/70 border border-exon-orange text-exon-orange flex items-center gap-1">
          <Sparkles className="w-3 h-3" /> InstantID Auto
        </span>
      )}
    </div>
  );
};
