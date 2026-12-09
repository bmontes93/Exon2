"use client";

import React, { useState, useEffect } from "react";
import { useAppStore } from "@/stores/useAppStore";
import { api, DetectedFace, RenderJobResult } from "@/services/api";
import { BrutalCard } from "@/components/ui/BrutalCard";
import { BrutalButton } from "@/components/ui/BrutalButton";
import { BrutalBadge } from "@/components/ui/BrutalBadge";
import { BrutalSlider } from "@/components/ui/BrutalSlider";
import { SplitViewSlider } from "@/components/studio/SplitViewSlider";
import { MaskDrawingCanvas } from "@/components/studio/MaskDrawingCanvas";
import { RenderParamSliders } from "@/components/studio/RenderParamSliders";
import { DownloadResultBar } from "@/components/studio/DownloadResultBar";
import { RenderMetricsBar } from "@/components/studio/RenderMetricsBar";
import { FacePickerBar } from "@/components/studio/FacePickerBar";
import {
  Sparkles,
  Upload,
  Layers,
  Wand2,
  AlertCircle,
  Loader2,
  SlidersHorizontal,
  Zap,
} from "lucide-react";

const STEP_LABELS: Record<string, string> = {
  "3D_DETECTION": "Detectando rostro y pose 3D...",
  IDENTITY_MATCHING: "Interpolando identidad 3D continua...",
  DIFFUSION_SYNTHESIS: "Sintetizando rostro en GPU CUDA...",
  CANONICAL_ALIGNMENT: "Alineando rostro en espacio canónico Umeyama...",
  EXTREME_ANGLE_3D_REFINEMENT: "Refinando ángulo extremo con InstantID + LoRA...",
  EXPRESSION_RESTORE: "Copiando gesto de boca y mirada (LivePortrait)...",
  FACE_RESTORATION: "Restaurando textura HD con GPEN-512...",
  FLUX_LORA_REFINEMENT: "Refinando identidad con LoRA...",
  OCCLUSION_MASKING: "Protegiendo pelo, oclusiones y fusionando color CIELAB...",
  COMPLETED: "Síntesis Finalizada",
  FAILED: "Error en síntesis",
};

export default function StudioPage() {
  const { subjects, selectedSubjectId, selectSubject, fetchSubjects } = useAppStore();

  const [mode, setMode] = useState<"EXPRESS" | "STUDIO_PRO">("EXPRESS");
  const [targetFile, setTargetFile] = useState<File | null>(null);
  const [targetPreview, setTargetPreview] = useState<string | null>(null);
  const [customMaskDataUrl, setCustomMaskDataUrl] = useState<string>("");
  const [detectedFaces, setDetectedFaces] = useState<DetectedFace[]>([]);
  const [targetFaceIndex, setTargetFaceIndex] = useState<number>(0);
  const [expressionRestore, setExpressionRestore] = useState<number>(0.0);
  const [isDraggingTarget, setIsDraggingTarget] = useState<boolean>(false);
  const [isDraggingViewport, setIsDraggingViewport] = useState<boolean>(false);
  const [activeTab, setActiveTab] = useState<"split" | "mask">("split");
  const [isRendering, setIsRendering] = useState<boolean>(false);
  const [currentProgress, setCurrentProgress] = useState<number>(0);
  const [currentStep, setCurrentStep] = useState<string>("");
  const [renderResult, setRenderResult] = useState<RenderJobResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [params, setParams] = useState({
    identityWeight: 1.0,
    waveletHighPass: 0.0,
    codeformerFidelity: 0.88,
    occlusionMasking: true,
    sourceQuadrant: "",
  });

  useEffect(() => {
    fetchSubjects();
  }, [fetchSubjects]);

  const selectedSubject = subjects.find((s) => s.subject_id === selectedSubjectId);

  const applyTargetFile = React.useCallback((file: File) => {
    if (!file.type.startsWith("image/")) {
      setError("Formato no soportado. Arrastra o selecciona una imagen PNG, JPEG o WebP.");
      return;
    }
    setTargetPreview((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return URL.createObjectURL(file);
    });
    setTargetFile(file);
    setCustomMaskDataUrl("");
    setRenderResult(null);
    setError(null);
    setDetectedFaces([]);
    setTargetFaceIndex(0);
    setActiveTab("split");
    api.detectTargetFaces(file).then(setDetectedFaces).catch(() => {});
  }, []);

  const handleTargetFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      applyTargetFile(e.target.files[0]);
    }
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
  };

  const handleTargetDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDraggingTarget(false);
    setIsDraggingViewport(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      applyTargetFile(file);
    }
  };

  // Allow pasting an image directly with Ctrl+V anywhere in Studio
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (let i = 0; i < items.length; i++) {
        if (items[i].type.startsWith("image/")) {
          const file = items[i].getAsFile();
          if (file) {
            applyTargetFile(file);
            break;
          }
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [applyTargetFile]);

  const [renderTimestamp, setRenderTimestamp] = useState<number>(Date.now());

  const handleExecuteRender = async () => {
    if (!selectedSubjectId) {
      setError("Por favor selecciona un sujeto del catálogo primero.");
      return;
    }
    if (!targetFile) {
      setError("Por favor sube una imagen destino donde colocar el rostro.");
      return;
    }

    const clientJobId = `job_${Math.random().toString(16).slice(2, 12)}`;
    let evtSource: EventSource | null = null;
    try {
      setIsRendering(true);
      setError(null);
      setCurrentProgress(0.05);
      setCurrentStep("Conectando telemetría en vivo...");

      evtSource = new EventSource(api.getSSEUrl(clientJobId));
      evtSource.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data);
          if (typeof payload.progress === "number") {
            setCurrentProgress(payload.progress);
          }
          if (payload.step_name) {
            setCurrentStep(STEP_LABELS[payload.step_name] || payload.message || payload.step_name);
          }
        } catch {
          // ignore malformed SSE chunk
        }
      };

      let customMaskBlob: Blob | null = null;
      if (customMaskDataUrl) {
        customMaskBlob = await (await fetch(customMaskDataUrl)).blob();
      }

      const result = await api.executeRender(
        selectedSubjectId,
        targetFile,
        mode,
        {
          identity_weight: params.identityWeight,
          wavelet_high_pass: params.waveletHighPass,
          codeformer_fidelity: params.codeformerFidelity,
          occlusion_masking: params.occlusionMasking,
          source_quadrant: params.sourceQuadrant || null,
          expression_restore_factor: expressionRestore,
          target_face_index: targetFaceIndex,
          client_job_id: clientJobId,
          custom_mask_blob: customMaskBlob,
        }
      );

      setRenderResult(result);
      setRenderTimestamp(Date.now());
      setCurrentProgress(1.0);
      setCurrentStep("Síntesis Finalizada");
      setActiveTab("split");
    } catch (err: any) {
      setError(err?.response?.data?.message || err?.message || "Error durante el render");
    } finally {
      if (evtSource) evtSource.close();
      setIsRendering(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Studio Header & Mode Switch */}
      <div className="border-b-4 border-black pb-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-mono font-black text-white uppercase flex items-center gap-3">
            <Sparkles className="w-8 h-8 text-exon-orange" />
            Estudio Dual de Síntesis Facial
          </h1>
          <p className="text-xs font-sans text-slate-400 mt-1">
            Reemplazo tridimensional de ultra-fidelidad con control de frecuencias Wavelet y máscara de oclusiones.
          </p>
        </div>

        {/* Dual Mode Switcher */}
        <div className="flex items-center gap-2 bg-exon-panel border-2 border-black p-1 shadow-brutal-sm">
          <button
            onClick={() => setMode("EXPRESS")}
            className={`px-4 py-2 font-mono text-xs font-bold uppercase transition-all flex items-center gap-1.5 ${
              mode === "EXPRESS"
                ? "bg-exon-lime text-black shadow-brutal-sm -translate-x-0.5 -translate-y-0.5"
                : "text-slate-300 hover:text-white"
            }`}
          >
            <Zap className="w-4 h-4" /> Modo Express (1-Click)
          </button>
          <button
            onClick={() => setMode("STUDIO_PRO")}
            className={`px-4 py-2 font-mono text-xs font-bold uppercase transition-all flex items-center gap-1.5 ${
              mode === "STUDIO_PRO"
                ? "bg-exon-orange text-white shadow-brutal-sm -translate-x-0.5 -translate-y-0.5"
                : "text-slate-300 hover:text-white"
            }`}
          >
            <SlidersHorizontal className="w-4 h-4" /> Modo Studio Pro
          </button>
        </div>
      </div>

      {/* Main Studio Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Left Control Column (Subject + Target + Params) */}
        <div className="lg:col-span-5 space-y-6">
          {/* Subject Picker */}
          <BrutalCard accent="lime" className="space-y-3">
            <label className="text-xs font-mono font-bold uppercase text-slate-300 block">
              1. Sujeto Fuente (Identidad a Inyectar)
            </label>
            <select
              value={selectedSubjectId || ""}
              onChange={(e) => selectSubject(e.target.value)}
              className="w-full bg-exon-panel border-2 border-black p-2.5 text-sm font-mono text-white focus:outline-none focus:border-exon-lime"
            >
              {subjects.length === 0 && <option value="">No hay sujetos registrados</option>}
              {subjects.map((s) => (
                <option key={s.subject_id} value={s.subject_id}>
                  {s.name} ({s.available_quadrants.length} Poses 3D)
                </option>
              ))}
            </select>
          </BrutalCard>

          {/* Target Image Dropzone */}
          <BrutalCard accent="orange" className="space-y-3">
            <label className="text-xs font-mono font-bold uppercase text-slate-300 block">
              2. Imagen Destino (Cualquier Ángulo / Expresión)
            </label>
            <div
              onDragEnter={(e) => {
                handleDragOver(e);
                setIsDraggingTarget(true);
              }}
              onDragOver={handleDragOver}
              onDragLeave={(e) => {
                if (!e.currentTarget.contains(e.relatedTarget as Node)) {
                  setIsDraggingTarget(false);
                }
              }}
              onDrop={handleTargetDrop}
              className={`border-2 border-dashed p-4 text-center transition-all duration-150 ${
                isDraggingTarget
                  ? "border-exon-orange bg-exon-orange/15 scale-[1.01]"
                  : "border-slate-600 hover:border-exon-orange bg-exon-panel/40"
              }`}
            >
              <input
                type="file"
                accept="image/png,image/jpeg,image/webp"
                id="target-upload"
                onChange={handleTargetFileChange}
                className="hidden"
              />
              <label htmlFor="target-upload" className="cursor-pointer block space-y-1.5">
                <Upload className={`w-6 h-6 mx-auto transition-transform duration-150 ${isDraggingTarget ? "text-white -translate-y-0.5 scale-110" : "text-exon-orange"}`} />
                <p className="font-mono text-xs font-bold text-white uppercase">
                  {isDraggingTarget
                    ? "Suelta la foto aquí"
                    : targetFile
                    ? `Cargada: ${targetFile.name}`
                    : "Arrastra o Haz Clic para Subir Foto"}
                </p>
                <p className="text-[10px] text-slate-400">
                  PNG, JPEG o WebP · También puedes pegar con Ctrl+V
                </p>
              </label>
            </div>
          </BrutalCard>

          {/* Multi-Face Selector (appears automatically on group photos) */}
          <FacePickerBar
            faces={detectedFaces}
            selectedIndex={targetFaceIndex}
            onSelect={setTargetFaceIndex}
            accent="orange"
          />

          {/* LivePortrait Expression / Mouth Gesture Slider */}
          <BrutalCard accent="lime" className="space-y-2">
            <BrutalSlider
              label="Copiado de Gesto / Boca (LivePortrait)"
              description="0.0 = máximo parecido puro; súbelo a 0.50-0.80 solo para copiar sonrisas o pucheros fuertes"
              value={expressionRestore}
              min={0.0}
              max={1.0}
              step={0.05}
              accent="lime"
              onChange={setExpressionRestore}
            />
          </BrutalCard>

          {/* Studio Pro Parameter Sliders (Only in STUDIO_PRO mode) */}
          {mode === "STUDIO_PRO" && (
            <RenderParamSliders
              params={params}
              onChange={setParams}
              availableQuadrants={selectedSubject?.available_quadrants}
            />
          )}

          {/* Render Action Button */}
          <BrutalButton
            variant={mode === "EXPRESS" ? "lime" : "orange"}
            size="lg"
            className="w-full text-lg py-4"
            disabled={isRendering || !targetFile || !selectedSubjectId}
            onClick={handleExecuteRender}
          >
            {isRendering ? (
              <>
                <Loader2 className="w-6 h-6 animate-spin" /> Renderizando Síntesis...
              </>
            ) : (
              <>
                <Wand2 className="w-6 h-6" />{" "}
                {mode === "EXPRESS" ? "Ejecutar Swap Express" : "Renderizar Síntesis Pro"}
              </>
            )}
          </BrutalButton>

          {/* Progress / Error alerts */}
          {isRendering && (
            <div className="p-4 bg-exon-card border-2 border-exon-orange space-y-2">
              <div className="flex justify-between text-xs font-mono">
                <span className="font-bold text-exon-orange uppercase">{currentStep}</span>
                <span className="font-black text-white">{Math.round(currentProgress * 100)}%</span>
              </div>
              <div className="w-full bg-black h-3 border border-black overflow-hidden">
                <div
                  className="bg-exon-orange h-full transition-all duration-300"
                  style={{ width: `${currentProgress * 100}%` }}
                />
              </div>
            </div>
          )}

          {error && (
            <div className="p-3 bg-red-950/80 border-2 border-red-600 text-red-200 text-xs font-mono flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}
        </div>

        {/* Right Preview Column (Viewport & Comparators) */}
        <div className="lg:col-span-7 space-y-4">
          {/* Tabs */}
          <div className="flex items-center gap-2 border-b-2 border-black pb-2">
            <button
              onClick={() => setActiveTab("split")}
              className={`px-4 py-2 font-mono text-xs font-bold uppercase transition-all ${
                activeTab === "split"
                  ? "bg-exon-orange text-white shadow-brutal-sm"
                  : "bg-exon-panel text-slate-400 hover:text-white"
              }`}
            >
              Comparador Split-Screen
            </button>
            {targetPreview && (
              <button
                onClick={() => setActiveTab("mask")}
                className={`px-4 py-2 font-mono text-xs font-bold uppercase transition-all flex items-center gap-2 ${
                  activeTab === "mask"
                    ? "bg-exon-cyan text-black shadow-brutal-sm"
                    : "bg-exon-panel text-slate-400 hover:text-white"
                }`}
              >
                Pintor de Máscaras
                {customMaskDataUrl && (
                  <BrutalBadge variant="lime">ACTIVA</BrutalBadge>
                )}
              </button>
            )}
          </div>

          {/* Viewport content */}
          {activeTab === "split" && (
            <div
              className="relative"
              onDragEnter={(e) => {
                handleDragOver(e);
                setIsDraggingViewport(true);
              }}
              onDragOver={handleDragOver}
              onDragLeave={(e) => {
                if (!e.currentTarget.contains(e.relatedTarget as Node)) {
                  setIsDraggingViewport(false);
                }
              }}
              onDrop={handleTargetDrop}
            >
              {isDraggingViewport && (
                <div className="absolute inset-0 z-30 border-4 border-dashed border-exon-orange bg-black/80 backdrop-blur-sm flex flex-col items-center justify-center pointer-events-none transition-opacity duration-150">
                  <Upload className="w-12 h-12 text-exon-orange mb-3 animate-bounce" />
                  <p className="font-mono font-black text-sm text-white uppercase">
                    Suelta la imagen aquí para cargarla
                  </p>
                </div>
              )}
              {targetPreview ? (
                <div className="space-y-3">
                  <SplitViewSlider
                    beforeImage={targetPreview}
                    afterImage={
                      renderResult?.output_path
                        ? `http://127.0.0.1:8000/api/v1/outputs/${renderResult.output_path
                            .replace(/\\/g, "/")
                            .split("/")
                            .pop()}?t=${renderTimestamp}`
                        : targetPreview
                    }
                    afterLabel={renderResult ? "Síntesis EXON-FACE" : "Esperando Render..."}
                  />
                  {renderResult?.output_path && (
                    <>
                      <RenderMetricsBar metrics={renderResult.metrics} />
                      <DownloadResultBar
                        imageUrl={`http://127.0.0.1:8000/api/v1/outputs/${renderResult.output_path
                          .replace(/\\/g, "/")
                          .split("/")
                          .pop()}?t=${renderTimestamp}`}
                        suggestedName={`${(targetFile?.name || renderResult.job_id).replace(/\.[^/.]+$/, "")}_EXON.png`}
                        accent="lime"
                      />
                    </>
                  )}
                </div>
              ) : (
                <label
                  htmlFor="target-upload"
                  className={`aspect-square max-h-[550px] border-4 border-black bg-exon-card flex flex-col items-center justify-center text-slate-500 font-mono text-xs p-6 text-center shadow-brutal-lg cursor-pointer transition-colors ${
                    isDraggingViewport ? "border-exon-orange bg-exon-orange/10" : "hover:border-exon-orange"
                  }`}
                >
                  <Layers className="w-12 h-12 text-slate-600 mb-3" />
                  <p className="font-bold uppercase text-slate-300">
                    Arrastra una foto aquí o haz clic
                  </p>
                  <p className="text-[11px] mt-1 text-slate-400">
                    También puedes arrastrarla al panel izquierdo o pegarla con Ctrl+V.
                  </p>
                </label>
              )}
            </div>
          )}

          {activeTab === "mask" && targetPreview && (
            <div>
              <MaskDrawingCanvas
                imageSrc={targetPreview}
                onMaskChange={setCustomMaskDataUrl}
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
