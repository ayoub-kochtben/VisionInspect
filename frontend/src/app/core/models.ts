/** Modèles TypeScript alignés sur les schémas Pydantic du backend. */

export type InspectionStatus = 'pending' | 'running' | 'done' | 'failed';
export type Severity = 'low' | 'medium' | 'high' | 'critical';
export type StepName = 'vision' | 'classification' | 'rag' | 'evaluation' | 'report';
export type BBox = [number, number, number, number];

export interface InspectionCreated {
  id: string;
  status: InspectionStatus;
}

export interface InspectionSummary {
  id: string;
  kind: 'image' | 'video';
  filename: string;
  status: InspectionStatus;
  current_step: StepName | null;
  anomaly_count: number;
  max_severity: Severity | null;
  low_confidence: boolean;
  created_at: string;
  updated_at: string;
}

export interface Anomaly {
  id: string;
  label: string;
  confidence: number;
  bbox: BBox;
  area_px: number;
  length_px: number | null;
  severity: Severity | null;
  severity_reason: string | null;
  timestamp?: number | null;
  /** 'vlm' : localisé par le modèle de vision quand le détecteur n'a rien trouvé */
  source?: 'detector' | 'vlm';
}

export interface Reference {
  source: string;
  page: number | null;
  excerpt: string;
  score: number;
}

export interface Recommendation {
  anomaly_id: string;
  action: string;
  delay: string | null;
  priority: number;
  sources: string[];
  quote: string | null;
  grounded: boolean;
}

export interface EvaluationIssue {
  check: string;
  message: string;
  blocking: boolean;
  target: 'classification' | 'rag' | null;
  anomaly_id: string | null;
}

export interface Evaluation {
  valid: boolean;
  issues: EvaluationIssue[];
  target: 'classification' | 'rag' | null;
  action: 'retry' | 'report';
  attempt: number;
}

export interface InspectionResult {
  image_size: [number, number] | null;
  image_description: string | null;
  anomalies: Anomaly[];
  references: Record<string, Reference[]>;
  recommendations: Recommendation[];
  evaluation: Evaluation | null;
  retry_count: number;
  low_confidence: boolean;
  errors: string[];
  has_annotated_image: boolean;
  has_report: boolean;
  frames?: { index: number; timestamp: number; anomaly_count: number }[];
  duration?: number;
}

export interface InspectionDetail extends InspectionSummary {
  progress_note: string | null;
  steps: StepName[];
  steps_completed: StepName[];
  error: string | null;
  result: InspectionResult | null;
}

export interface Health {
  status: 'ok';
  version: string;
  mock_llm: boolean;
  components_loaded: boolean;
  detector: string | null;
  llm: string | null;
  documents_indexed: number | null;
}
