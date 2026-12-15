import { InspectionStatus, Severity, StepName } from './models';

export const SEVERITY_ORDER: Severity[] = ['low', 'medium', 'high', 'critical'];

export const SEVERITY_LABELS: Record<Severity, string> = {
  low: 'Faible',
  medium: 'Modérée',
  high: 'Élevée',
  critical: 'Critique',
};

/** Code couleur de gravité : vert, jaune, orange, rouge. */
export const SEVERITY_COLORS: Record<Severity, string> = {
  low: '#4caf50',
  medium: '#ffeb3b',
  high: '#ff9800',
  critical: '#f44336',
};

export const STEPS: { name: StepName; label: string }[] = [
  { name: 'vision', label: 'Vision' },
  { name: 'classification', label: 'Classification' },
  { name: 'rag', label: 'RAG' },
  { name: 'evaluation', label: 'Évaluation' },
  { name: 'report', label: 'Rapport' },
];

export const STATUS_LABELS: Record<InspectionStatus, string> = {
  pending: 'En attente',
  running: 'En cours',
  done: 'Terminée',
  failed: 'Échec',
};

const ANOMALY_LABELS: Record<string, string> = {
  longitudinal_crack: 'Fissure longitudinale',
  transverse_crack: 'Fissure transversale',
  alligator_crack: 'Faïençage',
  pothole: 'Nid-de-poule',
  rutting: 'Orniérage',
  depression: 'Affaissement',
};

export function anomalyLabel(label: string): string {
  return ANOMALY_LABELS[label] ?? label.replaceAll('_', ' ');
}

export function severityColor(severity: Severity | null | undefined): string {
  return severity ? SEVERITY_COLORS[severity] : '#9e9e9e';
}

export function severityLabel(severity: Severity | null | undefined): string {
  return severity ? SEVERITY_LABELS[severity] : 'Non classée';
}

export type StepState = 'done' | 'active' | 'todo' | 'failed';

/** État d'une étape dans la barre de progression. */
export function stepState(
  step: StepName,
  status: InspectionStatus,
  completed: StepName[],
  current: StepName | null,
): StepState {
  if (completed.includes(step)) {
    return 'done';
  }
  if (step === current) {
    return status === 'failed' ? 'failed' : status === 'done' ? 'done' : 'active';
  }
  return status === 'done' ? 'done' : 'todo';
}

/** Pourcentage d'avancement (0 à 100). */
export function progressPercent(status: InspectionStatus, completed: StepName[]): number {
  if (status === 'done') {
    return 100;
  }
  return Math.round((new Set(completed).size / STEPS.length) * 100);
}

export const ACCEPTED_IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
export const ACCEPTED_VIDEO_TYPES = ['video/mp4', 'video/quicktime', 'video/x-msvideo', 'video/webm'];
export const MAX_IMAGE_MB = 10;
export const MAX_VIDEO_MB = 100;

/** Validation côté client (le backend revalide le type réel du fichier). */
export function validateFile(file: File): string | null {
  const isImage = ACCEPTED_IMAGE_TYPES.includes(file.type);
  const isVideo = ACCEPTED_VIDEO_TYPES.includes(file.type);
  if (!isImage && !isVideo) {
    return 'Format non supporté : JPEG, PNG ou WEBP (ou vidéo MP4/MOV/AVI/WEBM).';
  }
  const maxMb = isImage ? MAX_IMAGE_MB : MAX_VIDEO_MB;
  if (file.size > maxMb * 1024 * 1024) {
    return `Fichier trop volumineux (maximum ${maxMb} Mo).`;
  }
  return null;
}
