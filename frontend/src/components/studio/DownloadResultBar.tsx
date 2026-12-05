"use client";

import React, { useState } from "react";
import { Download, FolderOpen, Check } from "lucide-react";
import { BrutalButton } from "@/components/ui/BrutalButton";

interface DownloadResultBarProps {
  imageUrl: string;
  suggestedName: string;
  accent?: "lime" | "cyan" | "orange";
}

export const DownloadResultBar: React.FC<DownloadResultBarProps> = ({
  imageUrl,
  suggestedName,
  accent = "lime",
}) => {
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState<boolean>(false);

  const fetchBlob = async (): Promise<Blob> => {
    const res = await fetch(imageUrl);
    if (!res.ok) throw new Error("No se pudo obtener la imagen generada.");
    return await res.blob();
  };

  // 1. Direct download to system Downloads folder
  const handleQuickDownload = async () => {
    try {
      setBusy(true);
      setStatusMsg(null);
      const blob = await fetchBlob();
      const blobUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = blobUrl;
      a.download = suggestedName;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(blobUrl);
      setStatusMsg("Guardada en Descargas");
      window.setTimeout(() => setStatusMsg(null), 3000);
    } catch {
      setStatusMsg("Error al descargar");
    } finally {
      setBusy(false);
    }
  };

  // 2. Native "Save As..." dialog to choose any folder/path on disk
  const handleSaveAs = async () => {
    try {
      setBusy(true);
      setStatusMsg(null);
      const blob = await fetchBlob();
      const picker = (window as any).showSaveFilePicker;
      if (typeof picker === "function") {
        const handle = await picker({
          suggestedName,
          types: [
            {
              description: "Imagen PNG",
              accept: { "image/png": [".png"] },
            },
          ],
        });
        const writable = await handle.createWritable();
        await writable.write(blob);
        await writable.close();
        setStatusMsg("Guardada en la ruta seleccionada");
        window.setTimeout(() => setStatusMsg(null), 3000);
      } else {
        // Fallback for browsers without File System Access API (e.g. Firefox)
        await handleQuickDownload();
      }
    } catch (err: any) {
      if (err?.name !== "AbortError") {
        setStatusMsg("Error al guardar");
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="p-3 bg-exon-card border-2 border-black shadow-brutal-sm flex flex-wrap items-center justify-between gap-3">
      <div className="flex flex-wrap items-center gap-2">
        <BrutalButton
          variant={accent}
          size="md"
          disabled={busy}
          onClick={handleQuickDownload}
          className="text-xs"
        >
          <Download className="w-4 h-4" />
          Descargar (Descargas)
        </BrutalButton>

        <BrutalButton
          variant="dark"
          size="md"
          disabled={busy}
          onClick={handleSaveAs}
          className="text-xs"
        >
          <FolderOpen className="w-4 h-4" />
          Guardar Como (Elegir Ruta)
        </BrutalButton>
      </div>

      {statusMsg && (
        <span className="text-xs font-mono font-bold text-exon-lime flex items-center gap-1">
          <Check className="w-4 h-4" />
          {statusMsg}
        </span>
      )}
    </div>
  );
};
