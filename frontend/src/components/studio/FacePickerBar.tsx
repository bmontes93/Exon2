"use client";

import React from "react";
import { Users } from "lucide-react";
import { DetectedFace } from "@/services/api";

interface FacePickerBarProps {
  faces: DetectedFace[];
  selectedIndex: number;
  onSelect: (index: number) => void;
  accent?: "lime" | "cyan" | "orange";
}

export const FacePickerBar: React.FC<FacePickerBarProps> = ({
  faces,
  selectedIndex,
  onSelect,
  accent = "cyan",
}) => {
  if (faces.length <= 1) return null;

  const activeBorder =
    accent === "cyan"
      ? "border-exon-cyan ring-2 ring-exon-cyan"
      : accent === "lime"
      ? "border-exon-lime ring-2 ring-exon-lime"
      : "border-exon-orange ring-2 ring-exon-orange";

  return (
    <div className="p-3 bg-exon-card border-2 border-black space-y-2">
      <div className="flex items-center justify-between text-xs font-mono">
        <span className="font-bold text-white uppercase flex items-center gap-1.5">
          <Users className="w-4 h-4 text-exon-cyan" />
          {faces.length} Rostros Detectados — Elige cuál cambiar:
        </span>
        <span className="text-[10px] text-slate-400">Rostro #{selectedIndex + 1}</span>
      </div>
      <div className="flex flex-wrap gap-2">
        {faces.map((f) => {
          const isSelected = f.index === selectedIndex;
          return (
            <button
              key={f.index}
              type="button"
              onClick={() => onSelect(f.index)}
              className={`p-1 bg-exon-panel border-2 transition-all flex flex-col items-center gap-1 ${
                isSelected ? activeBorder : "border-black opacity-70 hover:opacity-100"
              }`}
            >
              <img
                src={f.thumbnail_b64}
                alt={`Rostro ${f.index + 1}`}
                className="w-14 h-14 object-cover"
              />
              <span className="text-[10px] font-mono font-bold text-white">
                #{f.index + 1} · {Math.round(f.yaw)}°
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
};
