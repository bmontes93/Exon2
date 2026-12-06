"use client";

import React, { useState, useEffect, useCallback } from "react";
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
  Zap,
  Upload,
  Layers,
  Wand2,
  AlertCircle,
  Loader2,
  SlidersHorizontal,
} from "lucide-react";

const STEP_LABELS: Record<string, string> = {
  DETECTING_FACE: "Pasada 1: Detectando rostro y pose 3D...",
  ESTIMATING_POSE: "Pasada 1: Analizando ángulos 3D...",
  ROUTING_IDENTITY: "Pasada 1: Interpolando identidad 3D...",
  SYNTHESIZING_SWAP: "Pasada 1: Alineando con HyperSwap 256...",
  ENHANCING_FACE: "Pasada 1: Restauración base GPEN-512...",
  RESTORING_EXPRESSION: "Pasada 1: Copiando gesto de boca (LivePortrait)...",
  FLUX_LORA_REFINEMENT: "Pasada 2: Refinando identidad real con SDXL + LoRA...",
  PARSING_OCCLUSION: "Protegiendo pelo, manos y máscara (BiSeNet + XSeg)...",
  WAVELET_BLENDING: "Fusionando color CIELAB y frecuencias Wavelet...",
  COMPLETED: "Síntesis Ultra LoRA Finalizada",
  FAILED: "Error en síntesis",
};

export default function FluxLoraPage() {
  const { subjects, selectedSubjectId, selectSubject, fetchSubjects } = useAppStore();

  const [targetFile, setTargetFile] = useState<File | null>(null);
  const [targetPreview, setTargetPreview] = useState<string | null>(null);
  const [customMaskDataUrl, setCustomMaskDataUrl] = useState<string>("");
  const [activeTab, setActiveTab] = useState<"split" | "mask">("split");
  const [detectedFaces, setDetectedFaces] = useState<DetectedFace[]>([]);
  const [targetFaceIndex, setTargetFaceIndex] = useState<number>(0);
  const [engine, setEngine] = useState<"sdxl_lora" | "flux">("sdxl_lora");
  const [expressionRestore, setExpressionRestore] = useState<number>(0.75);
  const [fluxDenoise, setFluxDenoise] = useState<number>(0.26);
  const [loraScale, setLoraScale] = useState<number>(0.90);
  const [fluxSteps, setFluxSteps] = useState<number>(20);
  const [isDraggingTarget, setIsDraggingTarget] = useState<boolean>(false);
  const [isDraggingViewport, setIsDraggingViewport] = useState<boolean>(false);
  const [showProControls, setShowProControls] = useState<boolean>(false);
  const [isRendering, setIsRendering] = useState<boolean>(false);
  const [currentProgress, setCurrentProgress] = useState<number>(0);
  const [currentStep, setCurrentStep] = useState<string>("");
  const [renderResult, setRenderResult] = useState<RenderJobResult | null>(null);
  const [renderTimestamp, setRenderTimestamp] = useState<number>(Date.now());
  const [error, setError] = useState<string | null>(null);

  const [params, setParams] = useState({
    identityWeight: 1.0,
    waveletHighPass: 0.9,
    codeformerFidelity: 0.78,
    occlusionMasking: true,
    sourceQuadrant: "",
  });

  useEffect(() => {
    fetchSubjects();
  }, [fetchSubjects]);

  const selectedSubject = subjects.find((s) => s.subject_id === selectedSubjectId);

  const applyTargetFile = useCallback((file: File) => {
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

  const handleExecuteFlux = async () => {
    if (!selectedSubjectId) {
      setError("Por favor selecciona un sujeto del catálogo primero.");
      return;
    }
    if (!targetFile) {
      setError("Por favor sube o arrastra una imagen destino.");
      return;
    }

    const clientJobId = `flux_${Math.random().toString(16).slice(2, 12)}`;
    let evtSource: EventSource | null = null;
    try {
      setIsRendering(true);
      setError(null);
      setCurrentProgress(0.05);
      setCurrentStep("Iniciando motor FLUX.1-dev NF4 + LoRA...");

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

      const result = await api.executeFluxRender(selectedSubjectId, targetFile, {
        engine,
        identity_weight: params.identityWeight,
        wavelet_high_pass: params.waveletHighPass,
        codeformer_fidelity: params.codeformerFidelity,
        occlusion_masking: params.occlusionMasking,
        source_quadrant: params.sourceQuadrant || null,
        expression_restore_factor: expressionRestore,
        target_face_index: targetFaceIndex,
        flux_denoise: fluxDenoise,
        lora_scale: loraScale,
        flux_steps: fluxSteps,
        client_job_id: clientJobId,
        custom_mask_blob: customMaskBlob,
      });

      setRenderResult(result);
      setRenderTimestamp(Date.now());
      setCurrentProgress(1.0);
      setCurrentStep("Síntesis FLUX + LoRA Finalizada");
      setActiveTab("split");
    } catch (err: any) {
      setError(err?.response?.data?.message || err?.message || "Error durante el render FLUX + LoRA");
    } finally {
      if (evtSource) evtSource.close();
      setIsRendering(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="border-b-4 border-black pb-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-mono font-black text-white uppercase flex items-center gap-3">
            <Zap className="w-8 h-8 text-exon-lime" />
            Módulo Ultra LoRA (2 Pasadas)
            <BrutalBadge variant="lime">
              {engine === "sdxl_lora" ? "SDXL + LORA LOCAL" : "FLUX.1 NF4"}
            </BrutalBadge>
          </h1>
          <p className="text-xs font-sans text-slate-400 mt-1">
            Pasada 1 (HyperSwap 256 + LivePortrait) fija pose y gesto exacto; Pasada 2 ({engine === "sdxl_lora" ? "SDXL Base + LoRA 1000 pasos, ~18s" : "FLUX.1-dev NF4"}) refina rasgos y piel fotorrealista.
          </p>
        </div>

        <button
          onClick={() => setShowProControls((v) => !v)}
          className={`px-4 py-2 border-2 border-black font-mono text-xs font-bold uppercase transition-all flex items-center gap-1.5 ${
            showProControls
              ? "bg-exon-lime text-black shadow-brutal-sm"
              : "bg-exon-panel text-slate-300 hover:text-white"
          }`}
        >
          <SlidersHorizontal className="w-4 h-4" />
          {showProControls ? "Ocultar Ajustes Base" : "Ajustes Base"}
        </button>
      </div>

      {/* Main Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Left Column */}
        <div className="lg:col-span-5 space-y-6">
          {/* Subject Picker */}
          <BrutalCard accent="lime" className="space-y-3">
            <label className="text-xs font-mono font-bold uppercase text-slate-300 block">
              1. Sujeto Fuente (Identidad + QLoRA FLUX)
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
              2. Imagen Destino (Arrastra, Clic o Ctrl+V)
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
                  ? "border-exon-lime bg-exon-lime/15 scale-[1.01]"
                  : "border-slate-600 hover:border-exon-lime bg-exon-panel/40"
              }`}
            >
              <input
                type="file"
                accept="image/png,image/jpeg,image/webp"
                id="flux-target-upload"
                onChange={handleTargetFileChange}
                className="hidden"
              />
              <label htmlFor="flux-target-upload" className="cursor-pointer block space-y-1.5">
                <Upload className={`w-6 h-6 mx-auto transition-transform duration-150 ${isDraggingTarget ? "text-white -translate-y-0.5 scale-110" : "text-exon-lime"}`} />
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

          {/* Multi-Face Selector */}
          <FacePickerBar
            faces={detectedFaces}
            selectedIndex={targetFaceIndex}
            onSelect={setTargetFaceIndex}
            accent="orange"
          />

          {/* Refiner Engine & LoRA Controls */}
          <BrutalCard accent="lime" className="space-y-4">
            <div className="space-y-1.5">
              <label className="text-xs font-mono font-bold uppercase text-slate-300 block">
                Motor de Pasada 2 (Refinado Generativo)
              </label>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => setEngine("sdxl_lora")}
                  className={`px-3 py-2 border-2 border-black font-mono text-xs font-bold uppercase transition-all ${
                    engine === "sdxl_lora"
                      ? "bg-exon-lime text-black shadow-brutal-sm"
                      : "bg-exon-panel text-slate-300 hover:text-white"
                  }`}
                >
                  SDXL + LoRA (~18s)
                </button>
                <button
                  type="button"
                  onClick={() => setEngine("flux")}
                  className={`px-3 py-2 border-2 border-black font-mono text-xs font-bold uppercase transition-all ${
                    engine === "flux"
                      ? "bg-exon-cyan text-black shadow-brutal-sm"
                      : "bg-exon-panel text-slate-300 hover:text-white"
                  }`}
                >
                  FLUX.1 NF4
                </button>
              </div>
            </div>
            <BrutalSlider
              label="Fuerza de Refinado (Denoise)"
              description="0.28-0.38 mantiene gesto exacto y sube parecido; 0.42-0.55 redibuja más fuerte"
              value={fluxDenoise}
              min={0.20}
              max={0.60}
              step={0.02}
              accent="lime"
              onChange={setFluxDenoise}
            />
            <BrutalSlider
              label="Peso del LoRA de Identidad"
              description="Intensidad de los rasgos aprendidos de Masiel (recomendado 0.85 - 1.00)"
              value={loraScale}
              min={0.40}
              max={1.20}
              step={0.05}
              accent="cyan"
              onChange={setLoraScale}
            />
            <BrutalSlider
              label="Pasos de Difusión"
              description="20-26 pasos es el punto óptimo de detalle y velocidad en RTX 3070"
              value={fluxSteps}
              min={14}
              max={34}
              step={2}
              accent="orange"
              onChange={setFluxSteps}
            />
            <BrutalSlider
              label="Copiado de Gesto / Boca (LivePortrait)"
              description="Fija la expresión de labios y mirada antes del refinado FLUX"
              value={expressionRestore}
              min={0.0}
              max={1.0}
              step={0.05}
              accent="lime"
              onChange={setExpressionRestore}
            />
          </BrutalCard>

          {showProControls && (
            <RenderParamSliders
              params={params}
              onChange={setParams}
              availableQuadrants={selectedSubject?.available_quadrants}
            />
          )}

          {/* Action Button */}
          <BrutalButton
            variant="lime"
            size="lg"
            className="w-full text-lg py-4"
            disabled={isRendering || !targetFile || !selectedSubjectId}
            onClick={handleExecuteFlux}
          >
            {isRendering ? (
              <>
                <Loader2 className="w-6 h-6 animate-spin" /> Refinando con LoRA...
              </>
            ) : (
              <>
                <Wand2 className="w-6 h-6" /> Ejecutar Ultra LoRA
              </>
            )}
          </BrutalButton>

          {isRendering && (
            <div className="p-4 bg-exon-card border-2 border-exon-lime space-y-2">
              <div className="flex justify-between text-xs font-mono">
                <span className="font-bold text-exon-lime uppercase">{currentStep}</span>
                <span className="font-black text-white">{Math.round(currentProgress * 100)}%</span>
              </div>
              <div className="w-full bg-black h-3 border border-black overflow-hidden">
                <div
                  className="bg-exon-lime h-full transition-all duration-300"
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

        {/* Right Column: Comparator & Mask Painter */}
        <div className="lg:col-span-7 space-y-4">
          <div className="flex items-center justify-between border-b-2 border-black pb-2 flex-wrap gap-2">
            <div className="flex items-center gap-2">
              <button
                onClick={() => setActiveTab("split")}
                className={`px-4 py-2 font-mono text-xs font-bold uppercase transition-all ${
                  activeTab === "split"
                    ? "bg-exon-lime text-black shadow-brutal-sm"
                    : "bg-exon-panel text-slate-400 hover:text-white"
                }`}
              >
                Comparador FLUX + LoRA
              </button>
              {targetPreview && (
                <button
                  onClick={() => setActiveTab("mask")}
                  className={`px-4 py-2 font-mono text-xs font-bold uppercase transition-all flex items-center gap-2 ${
                    activeTab === "mask"
                      ? "bg-exon-orange text-white shadow-brutal-sm"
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
            <span className="text-[11px] font-mono text-slate-400">
              Motor aislado · Studio Dual &amp; HyperSwap intactos
            </span>
          </div>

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
                <div className="absolute inset-0 z-30 border-4 border-dashed border-exon-lime bg-black/80 backdrop-blur-sm flex flex-col items-center justify-center pointer-events-none">
                  <Upload className="w-12 h-12 text-exon-lime mb-3 animate-bounce" />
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
                    afterLabel={renderResult ? (engine === "sdxl_lora" ? "SDXL + LoRA" : "FLUX.1 + LoRA") : "Esperando Render..."}
                  />
                  {renderResult?.output_path && (
                    <>
                      <RenderMetricsBar metrics={renderResult.metrics} />
                      <DownloadResultBar
                        imageUrl={`http://127.0.0.1:8000/api/v1/outputs/${renderResult.output_path
                          .replace(/\\/g, "/")
                          .split("/")
                          .pop()}?t=${renderTimestamp}`}
                        suggestedName={`${(targetFile?.name || renderResult.job_id).replace(/\.[^/.]+$/, "")}_EXON_LORA.png`}
                        accent="lime"
                      />
                    </>
                  )}
                </div>
              ) : (
                <label
                  htmlFor="flux-target-upload"
                  className={`aspect-square max-h-[550px] border-4 border-black bg-exon-card flex flex-col items-center justify-center text-slate-500 font-mono text-xs p-6 text-center shadow-brutal-lg cursor-pointer transition-colors ${
                    isDraggingViewport ? "border-exon-lime bg-exon-lime/10" : "hover:border-exon-lime"
                  }`}
                >
                  <Layers className="w-12 h-12 text-slate-600 mb-3" />
                  <p className="font-bold uppercase text-slate-300">
                    Arrastra una foto aquí o haz clic
                  </p>
                  <p className="text-[11px] mt-1 text-slate-400">
                    Refinado fotorrealista FLUX.1-dev NF4 + QLoRA para tus fotos estrella.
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
