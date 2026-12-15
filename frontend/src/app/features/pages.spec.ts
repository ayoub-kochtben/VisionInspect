import { TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { of, throwError } from 'rxjs';

import { InspectionApiService } from '../core/inspection-api.service';
import { InspectionDetail } from '../core/models';
import { HistoryPage } from './history/history.page';
import { ProgressPage } from './progress/progress.page';
import { ResultPage } from './result/result.page';
import { UploadPage } from './upload/upload.page';

const DETAIL: InspectionDetail = {
  id: 'insp1',
  kind: 'image',
  filename: 'route.jpg',
  status: 'done',
  current_step: null,
  anomaly_count: 1,
  max_severity: 'high',
  low_confidence: false,
  created_at: '2026-12-15T10:00:00Z',
  updated_at: '2026-12-15T10:00:05Z',
  progress_note: null,
  steps: ['vision', 'classification', 'rag', 'evaluation', 'report'],
  steps_completed: ['vision', 'classification', 'rag', 'evaluation', 'report'],
  error: null,
  result: {
    image_size: [960, 720],
    image_description: 'Chaussée avec un nid-de-poule.',
    anomalies: [
      {
        id: 'A1', label: 'pothole', confidence: 0.9, bbox: [10, 10, 100, 100], area_px: 8100,
        length_px: null, severity: 'high', severity_reason: 'Surface relative élevée.',
      },
    ],
    references: {
      A1: [{ source: 'fiche_nids_de_poule.md', page: null, excerpt: 'Gravité élevée : réparer.', score: 0.4 }],
    },
    recommendations: [
      {
        anomaly_id: 'A1', action: 'Réparation provisoire', delay: '1 semaine', priority: 2,
        sources: ['fiche_nids_de_poule.md'], quote: 'Gravité élevée : réparer.', grounded: true,
      },
    ],
    evaluation: { valid: true, issues: [], target: null, action: 'report', attempt: 0 },
    retry_count: 0,
    low_confidence: false,
    errors: [],
    has_annotated_image: true,
    has_report: true,
  },
};

function apiStub(overrides: Partial<Record<keyof InspectionApiService, unknown>> = {}) {
  return {
    get: vi.fn(() => of(DETAIL)),
    list: vi.fn(() => of([DETAIL])),
    create: vi.fn(() => of({ id: 'new', status: 'pending' })),
    createVideo: vi.fn(() => of({ id: 'vid', status: 'pending' })),
    imageUrl: vi.fn(() => '/api/inspections/insp1/image'),
    reportUrl: vi.fn((id: string, f: string) => `/api/inspections/${id}/report?format=${f}`),
    ...overrides,
  };
}

function setup(api: ReturnType<typeof apiStub>) {
  TestBed.configureTestingModule({
    providers: [provideRouter([]), { provide: InspectionApiService, useValue: api }],
  });
  const router = TestBed.inject(Router);
  const navigate = vi.spyOn(router, 'navigate').mockResolvedValue(true);
  return { navigate };
}

describe('UploadPage', () => {
  it('refuse un format non supporté', async () => {
    setup(apiStub());
    const fixture = TestBed.createComponent(UploadPage);
    fixture.componentInstance.select(new File(['x'], 'doc.pdf', { type: 'application/pdf' }));
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.alert.error')?.textContent).toContain('Format non supporté');
    expect((el.querySelector('[data-testid=submit]') as HTMLButtonElement).disabled).toBe(true);
  });

  it('envoie l’image puis ouvre le suivi', async () => {
    const api = apiStub();
    const { navigate } = setup(api);
    globalThis.URL.createObjectURL = vi.fn(() => 'blob:preview');
    globalThis.URL.revokeObjectURL = vi.fn();
    const fixture = TestBed.createComponent(UploadPage);
    fixture.componentInstance.select(new File(['x'], 'route.jpg', { type: 'image/jpeg' }));
    await fixture.whenStable();
    const button = (fixture.nativeElement as HTMLElement).querySelector(
      '[data-testid=submit]',
    ) as HTMLButtonElement;
    expect(button.disabled).toBe(false);
    button.click();
    expect(api.create).toHaveBeenCalled();
    expect(navigate).toHaveBeenCalledWith(['/inspections', 'new', 'suivi']);
  });
});

describe('ProgressPage', () => {
  it('redirige vers le résultat quand l’inspection est terminée', async () => {
    const api = apiStub();
    const { navigate } = setup(api);
    const fixture = TestBed.createComponent(ProgressPage);
    fixture.componentRef.setInput('id', 'insp1');
    fixture.detectChanges();
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(api.get).toHaveBeenCalledWith('insp1');
    expect(navigate).toHaveBeenCalledWith(['/inspections', 'insp1']);
  });

  it('affiche les étapes et l’erreur en cas d’échec', async () => {
    const failed: InspectionDetail = {
      ...DETAIL, status: 'failed', current_step: 'rag',
      steps_completed: ['vision', 'classification'], error: 'Échec à l’étape « rag »',
    };
    setup(apiStub({ get: vi.fn(() => of(failed)) }));
    const fixture = TestBed.createComponent(ProgressPage);
    fixture.componentRef.setInput('id', 'insp1');
    fixture.detectChanges();
    await new Promise((resolve) => setTimeout(resolve, 10));
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelectorAll('.step')).toHaveLength(5);
    expect(el.querySelectorAll('.step.done')).toHaveLength(2);
    expect(el.querySelector('.step.failed')?.textContent).toContain('RAG');
    expect(el.querySelector('.alert.error')?.textContent).toContain('rag');
  });
});

describe('ResultPage', () => {
  it('affiche anomalies, recommandations, références et téléchargements', async () => {
    setup(apiStub());
    const fixture = TestBed.createComponent(ResultPage);
    fixture.componentRef.setInput('id', 'insp1');
    fixture.detectChanges();
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;
    expect(el.textContent).toContain('Nid-de-poule');
    expect(el.querySelector('.badge')?.textContent).toContain('Élevée');
    expect(el.querySelectorAll('svg rect')).toHaveLength(1);
    expect(el.textContent).toContain('Réparation provisoire');
    expect(el.textContent).toContain('fiche_nids_de_poule.md');
    // pas de citation sous l'action ; extraits transmis au modèle listés par anomalie
    expect(el.querySelector('.quote')).toBeNull();
    expect(el.querySelector('.excerpt-group')?.textContent).toContain('A1 · Nid-de-poule');
    expect(el.querySelector('details summary')?.textContent).toContain('[1] fiche_nids_de_poule.md');
    expect(el.querySelector('.cited')?.textContent).toContain('source de l');
    expect(el.textContent).toContain('confiance 90 %');
    expect(el.querySelector('.vlm-source')).toBeNull();
  });

  it('signale un défaut localisé par le modèle de vision', async () => {
    const anomaly = { ...DETAIL.result!.anomalies[0], source: 'vlm' as const };
    const detail = { ...DETAIL, result: { ...DETAIL.result!, anomalies: [anomaly] } };
    setup(apiStub({ get: vi.fn(() => of(detail)) }));
    const fixture = TestBed.createComponent(ResultPage);
    fixture.componentRef.setInput('id', 'insp1');
    fixture.detectChanges();
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('.vlm-source')?.textContent).toContain('modèle de vision');
    expect(el.textContent).not.toContain('confiance 90 %');
    const links = Array.from(el.querySelectorAll('a.button')).map((a) => a.getAttribute('href'));
    expect(links).toContain('/api/inspections/insp1/report?format=pdf');
  });

  it('affiche une erreur si l’inspection est introuvable', async () => {
    setup(apiStub({ get: vi.fn(() => throwError(() => new Error('Inspection introuvable.'))) }));
    const fixture = TestBed.createComponent(ResultPage);
    fixture.componentRef.setInput('id', 'zzz');
    fixture.detectChanges();
    await fixture.whenStable();
    expect((fixture.nativeElement as HTMLElement).textContent).toContain('introuvable');
  });
});

describe('HistoryPage', () => {
  it('liste les inspections', async () => {
    setup(apiStub());
    const fixture = TestBed.createComponent(HistoryPage);
    fixture.detectChanges();
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelectorAll('tbody tr')).toHaveLength(1);
    expect(el.textContent).toContain('route.jpg');
    expect(el.textContent).toContain('Terminée');
  });

  it('affiche un état vide', async () => {
    setup(apiStub({ list: vi.fn(() => of([])) }));
    const fixture = TestBed.createComponent(HistoryPage);
    fixture.detectChanges();
    await fixture.whenStable();
    expect((fixture.nativeElement as HTMLElement).textContent).toContain('Aucune inspection');
  });
});
