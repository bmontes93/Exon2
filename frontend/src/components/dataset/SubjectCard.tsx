import React, { useRef } from "react";
import { User, Calendar, CheckCircle, Trash2, ImagePlus, Loader2 } from "lucide-react";
import { SubjectProfile } from "@/services/api";
import { BrutalCard } from "@/components/ui/BrutalCard";
import { BrutalBadge } from "@/components/ui/BrutalBadge";

interface SubjectCardProps {
  subject: SubjectProfile;
  isSelected: boolean;
  onSelect: () => void;
  onDelete?: (subjectId: string) => void;
  onAppendPhotos?: (subjectId: string, files: File[]) => void;
  isBusy?: boolean;
}

export const SubjectCard: React.FC<SubjectCardProps> = ({
  subject,
  isSelected,
  onSelect,
  onDelete,
  onAppendPhotos,
  isBusy = false,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);

  return (
    <div
      onClick={onSelect}
      className={`cursor-pointer transition-all duration-150 ${
        isSelected ? "scale-[1.01]" : "hover:scale-[1.005]"
      }`}
    >
      <BrutalCard
        accent={isSelected ? "orange" : "none"}
        className={isSelected ? "bg-slate-900 ring-2 ring-exon-orange" : ""}
      >
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-center gap-3">
            <div className="bg-exon-panel p-2.5 border-2 border-black">
              <User className="w-5 h-5 text-exon-orange" />
            </div>
            <div>
              <h4 className="font-mono font-black text-base text-white">
                {subject.name}
              </h4>
              <p className="font-mono text-xs text-slate-400">
                ID: {subject.subject_id}
                {typeof subject.pose_sample_count === "number" && subject.pose_sample_count > 0
                  ? ` · ${subject.pose_sample_count} muestras 3D`
                  : ""}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-1.5" onClick={(e) => e.stopPropagation()}>
            {isSelected && (
              <BrutalBadge variant="orange">ACTIVO</BrutalBadge>
            )}
            {onAppendPhotos && (
              <>
                <input
                  ref={fileInputRef}
                  type="file"
                  multiple
                  accept="image/png,image/jpeg,image/webp"
                  className="hidden"
                  onChange={(e) => {
                    if (e.target.files && e.target.files.length > 0) {
                      onAppendPhotos(subject.subject_id, Array.from(e.target.files));
                      e.target.value = "";
                    }
                  }}
                />
                <button
                  type="button"
                  disabled={isBusy}
                  title="Añadir más fotos a este perfil"
                  onClick={() => fileInputRef.current?.click()}
                  className="p-1.5 bg-exon-panel border-2 border-black text-exon-lime hover:bg-exon-lime hover:text-black transition-colors disabled:opacity-50"
                >
                  {isBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <ImagePlus className="w-3.5 h-3.5" />}
                </button>
              </>
            )}
            {onDelete && (
              <button
                type="button"
                disabled={isBusy}
                title="Eliminar perfil"
                onClick={() => onDelete(subject.subject_id)}
                className="p-1.5 bg-exon-panel border-2 border-black text-red-400 hover:bg-red-600 hover:text-white transition-colors disabled:opacity-50"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </div>

        {/* Quadrant sample counts if available */}
        {subject.quadrant_counts && Object.keys(subject.quadrant_counts).length > 0 && (
          <div className="mt-3 flex flex-wrap gap-1">
            {Object.entries(subject.quadrant_counts).map(([q, count]) => (
              <span
                key={q}
                className="px-1.5 py-0.5 bg-exon-panel border border-slate-700 text-[10px] font-mono text-slate-300"
              >
                {q.replace("THREE_QUARTER_", "3/4_").replace("PROFILE_", "PERF_")}:{" "}
                <span className="text-exon-lime font-bold">{count}</span>
              </span>
            ))}
          </div>
        )}

        <div className="mt-3 pt-2.5 border-t-2 border-black flex items-center justify-between text-xs font-mono text-slate-400">
          <div className="flex items-center gap-1.5">
            <CheckCircle className="w-3.5 h-3.5 text-exon-lime" />
            <span>{subject.available_quadrants.length} Poses 3D</span>
          </div>
          <div className="flex items-center gap-1">
            <Calendar className="w-3.5 h-3.5 text-slate-500" />
            <span>{new Date(subject.created_at).toLocaleDateString()}</span>
          </div>
        </div>
      </BrutalCard>
    </div>
  );
};
