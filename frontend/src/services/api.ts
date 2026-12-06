import axios from "axios";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000/api/v1";

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
});

export interface SubjectProfile {
  subject_id: string;
  name: string;
  available_quadrants: string[];
  pose_sample_count?: number;
  quadrant_counts?: Record<string, number>;
  created_at: string;
}

export interface DatasetIngestResult {
  subject_id: string;
  name: string;
  processed_count: number;
  valid_faces_count: number;
  discarded_count: number;
  quadrants_covered: string[];
}

export interface DetectedFace {
  index: number;
  bbox: number[];
  confidence: number;
  yaw: number;
  pitch: number;
  roll: number;
  quadrant: string;
  thumbnail_b64: string;
}

export interface RenderJobResult {
  job_id: string;
  subject_id: string;
  target_image_path: string;
  mode: string;
  params: {
    identity_weight: number;
    wavelet_high_pass: number;
    codeformer_fidelity: number;
    occlusion_masking: boolean;
    source_quadrant: string | null;
    expression_restore_factor?: number;
    target_face_index?: number;
  };
  status: string;
  progress: number;
  current_step: string;
  output_path: string | null;
  error_message: string | null;
  metrics?: {
    pose_3d?: { yaw: number; pitch: number; roll: number; quadrant: string };
    similarity_score?: number | null;
    extreme_angle_refined?: boolean;
    expression_restored?: boolean;
    xseg_applied?: boolean;
    faces_detected?: number;
    target_face_index?: number;
    render_time_ms?: number;
  } | null;
  created_at: string;
  completed_at: string | null;
}

export interface SystemStatus {
  status: string;
  vram: {
    total_mb: number;
    allocated_mb: number;
    reserved_mb: number;
    free_mb: number;
  };
  disk: {
    total_gb: number;
    used_gb: number;
    free_gb: number;
  };
  models_dir: string;
  datasets_dir: string;
  outputs_dir: string;
}

export const api = {
  getSystemStatus: async (): Promise<SystemStatus> => {
    const res = await apiClient.get<SystemStatus>("/system/status");
    return res.data;
  },

  updateSystemPaths: async (paths: {
    models_dir?: string;
    datasets_dir?: string;
    outputs_dir?: string;
  }): Promise<SystemStatus> => {
    const res = await apiClient.post<SystemStatus>("/system/config/paths", paths);
    return res.data;
  },

  listSubjects: async (): Promise<SubjectProfile[]> => {
    const res = await apiClient.get<SubjectProfile[]>("/dataset/subjects");
    return res.data;
  },

  deleteSubject: async (subjectId: string): Promise<void> => {
    await apiClient.delete(`/dataset/subjects/${encodeURIComponent(subjectId)}`);
  },

  appendSubjectImages: async (
    subjectId: string,
    files: File[],
    minSharpness: number = 60.0
  ): Promise<DatasetIngestResult> => {
    const formData = new FormData();
    formData.append("min_sharpness", minSharpness.toString());
    files.forEach((file) => formData.append("images", file));
    const res = await apiClient.post<DatasetIngestResult>(
      `/dataset/subjects/${encodeURIComponent(subjectId)}/append`,
      formData,
      { headers: { "Content-Type": "multipart/form-data" }, timeout: 180000 }
    );
    return res.data;
  },

  ingestDataset: async (
    subjectId: string,
    name: string,
    minSharpness: number,
    files: File[]
  ): Promise<DatasetIngestResult> => {
    const formData = new FormData();
    formData.append("subject_id", subjectId);
    formData.append("name", name);
    formData.append("min_sharpness", minSharpness.toString());
    files.forEach((file) => formData.append("images", file));

    const res = await apiClient.post<DatasetIngestResult>(
      "/dataset/ingest",
      formData,
      {
        headers: { "Content-Type": "multipart/form-data" },
      }
    );
    return res.data;
  },

  detectTargetFaces: async (targetFile: File): Promise<DetectedFace[]> => {
    const formData = new FormData();
    formData.append("target_image", targetFile);
    const res = await apiClient.post<{ faces: DetectedFace[] }>(
      "/render/detect-faces",
      formData,
      { headers: { "Content-Type": "multipart/form-data" } }
    );
    return res.data.faces || [];
  },

  executeRender: async (
    subjectId: string,
    targetFile: File,
    mode: "EXPRESS" | "STUDIO_PRO",
    params: {
      identity_weight: number;
      wavelet_high_pass: number;
      codeformer_fidelity: number;
      occlusion_masking: boolean;
      source_quadrant?: string | null;
      expression_restore_factor?: number;
      target_face_index?: number;
      client_job_id?: string;
      custom_mask_blob?: Blob | null;
    }
  ): Promise<RenderJobResult> => {
    const formData = new FormData();
    formData.append("subject_id", subjectId);
    formData.append("mode", mode);
    formData.append("identity_weight", params.identity_weight.toString());
    formData.append("wavelet_high_pass", params.wavelet_high_pass.toString());
    formData.append("codeformer_fidelity", params.codeformer_fidelity.toString());
    formData.append("occlusion_masking", params.occlusion_masking ? "true" : "false");
    if (params.source_quadrant) {
      formData.append("source_quadrant", params.source_quadrant);
    }
    if (params.expression_restore_factor !== undefined) {
      formData.append("expression_restore_factor", params.expression_restore_factor.toString());
    }
    if (params.target_face_index !== undefined) {
      formData.append("target_face_index", params.target_face_index.toString());
    }
    if (params.client_job_id) {
      formData.append("client_job_id", params.client_job_id);
    }
    if (params.custom_mask_blob) {
      formData.append("custom_mask_image", params.custom_mask_blob, "custom_mask.png");
    }
    formData.append("target_image", targetFile);

    const res = await apiClient.post<RenderJobResult>("/render/execute", formData, {
      headers: { "Content-Type": "multipart/form-data" },
      timeout: 180000,
    });
    return res.data;
  },

  executeHyperSwap: async (
    subjectId: string,
    targetFile: File,
    params: {
      identity_weight: number;
      wavelet_high_pass: number;
      codeformer_fidelity: number;
      occlusion_masking: boolean;
      source_quadrant?: string | null;
      expression_restore_factor?: number;
      target_face_index?: number;
      client_job_id?: string;
      custom_mask_blob?: Blob | null;
    }
  ): Promise<RenderJobResult> => {
    const formData = new FormData();
    formData.append("subject_id", subjectId);
    formData.append("identity_weight", params.identity_weight.toString());
    formData.append("wavelet_high_pass", params.wavelet_high_pass.toString());
    formData.append("codeformer_fidelity", params.codeformer_fidelity.toString());
    formData.append("occlusion_masking", params.occlusion_masking ? "true" : "false");
    if (params.source_quadrant) {
      formData.append("source_quadrant", params.source_quadrant);
    }
    if (params.expression_restore_factor !== undefined) {
      formData.append("expression_restore_factor", params.expression_restore_factor.toString());
    }
    if (params.target_face_index !== undefined) {
      formData.append("target_face_index", params.target_face_index.toString());
    }
    if (params.client_job_id) {
      formData.append("client_job_id", params.client_job_id);
    }
    if (params.custom_mask_blob) {
      formData.append("custom_mask_image", params.custom_mask_blob, "custom_mask.png");
    }
    formData.append("target_image", targetFile);

    const res = await apiClient.post<RenderJobResult>("/render/hyperswap", formData, {
      headers: { "Content-Type": "multipart/form-data" },
      timeout: 180000,
    });
    return res.data;
  },

  executeFluxRender: async (
    subjectId: string,
    targetFile: File,
    params: {
      engine?: "sdxl_lora" | "flux";
      identity_weight: number;
      wavelet_high_pass: number;
      codeformer_fidelity: number;
      occlusion_masking: boolean;
      source_quadrant?: string | null;
      expression_restore_factor?: number;
      target_face_index?: number;
      flux_denoise?: number;
      lora_scale?: number;
      flux_steps?: number;
      client_job_id?: string;
      custom_mask_blob?: Blob | null;
    }
  ): Promise<RenderJobResult> => {
    const formData = new FormData();
    formData.append("subject_id", subjectId);
    formData.append("engine", params.engine || "sdxl_lora");
    formData.append("identity_weight", params.identity_weight.toString());
    formData.append("wavelet_high_pass", params.wavelet_high_pass.toString());
    formData.append("codeformer_fidelity", params.codeformer_fidelity.toString());
    formData.append("occlusion_masking", params.occlusion_masking.toString());
    if (params.source_quadrant) {
      formData.append("source_quadrant", params.source_quadrant);
    }
    if (params.expression_restore_factor !== undefined) {
      formData.append("expression_restore_factor", params.expression_restore_factor.toString());
    }
    if (params.target_face_index !== undefined) {
      formData.append("target_face_index", params.target_face_index.toString());
    }
    if (params.flux_denoise !== undefined) {
      formData.append("flux_denoise", params.flux_denoise.toString());
    }
    if (params.lora_scale !== undefined) {
      formData.append("lora_scale", params.lora_scale.toString());
    }
    if (params.flux_steps !== undefined) {
      formData.append("flux_steps", params.flux_steps.toString());
    }
    if (params.client_job_id) {
      formData.append("client_job_id", params.client_job_id);
    }
    if (params.custom_mask_blob) {
      formData.append("custom_mask_image", params.custom_mask_blob, "custom_mask.png");
    }
    formData.append("target_image", targetFile);

    const res = await apiClient.post<RenderJobResult>("/render/flux", formData, {
      headers: { "Content-Type": "multipart/form-data" },
      timeout: 300000,
    });
    return res.data;
  },

  getJobStatus: async (jobId: string): Promise<RenderJobResult> => {
    const res = await apiClient.get<RenderJobResult>(`/render/job/${jobId}`);
    return res.data;
  },

  getSSEUrl: (jobId: string): string => `${API_BASE_URL}/render/stream/${jobId}`,
};
