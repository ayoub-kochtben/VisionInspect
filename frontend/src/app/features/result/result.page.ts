import { ChangeDetectionStrategy, Component, OnInit, computed, inject, input, signal } from '@angular/core';
import { DatePipe, DecimalPipe } from '@angular/common';
import { RouterLink } from '@angular/router';

import { InspectionApiService } from '../../core/inspection-api.service';
import { anomalyLabel, severityColor } from '../../core/labels';
import { Anomaly, InspectionDetail, Reference } from '../../core/models';
import { SeverityBadge } from '../../shared/severity-badge';

/** Extraits trouvés par la recherche pour une anomalie : ceux envoyés au LLM. */
export interface ExcerptGroup {
  anomalyId: string;
  label: string;
  excerpts: { index: number; ref: Reference; cited: boolean; text: string }[];
}

@Component({
  selector: 'app-result-page',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [SeverityBadge, RouterLink, DecimalPipe, DatePipe],
  templateUrl: './result.page.html',
})
export class ResultPage implements OnInit {
  readonly id = input.required<string>();

  private readonly api = inject(InspectionApiService);

  protected readonly detail = signal<InspectionDetail | null>(null);
  protected readonly error = signal<string | null>(null);
  protected readonly highlighted = signal<string | null>(null);
  protected readonly anomalyLabel = anomalyLabel;
  protected readonly severityColor = severityColor;

  protected readonly result = computed(() => this.detail()?.result ?? null);
  protected readonly anomalies = computed(() => this.result()?.anomalies ?? []);
  protected readonly viewBox = computed(() => {
    const size = this.result()?.image_size;
    return size ? `0 0 ${size[0]} ${size[1]}` : '0 0 1 1';
  });
  protected readonly imageUrl = computed(() => {
    const d = this.detail();
    return d?.result?.has_annotated_image ? this.api.imageUrl(d.id, d.updated_at) : null;
  });
  protected readonly recommendations = computed(() =>
    [...(this.result()?.recommendations ?? [])].sort(
      (a, b) => a.priority - b.priority || a.anomaly_id.localeCompare(b.anomaly_id),
    ),
  );
  protected readonly issues = computed(() => this.result()?.evaluation?.issues ?? []);

  /** Pour chaque anomalie (ordre des priorités), les extraits numérotés comme le LLM les a reçus. */
  protected readonly excerptGroups = computed<ExcerptGroup[]>(() => {
    const result = this.result();
    if (!result) {
      return [];
    }
    const labels = new Map(result.anomalies.map((a) => [a.id, a.label]));
    return this.recommendations().map((reco) => ({
      anomalyId: reco.anomaly_id,
      label: anomalyLabel(labels.get(reco.anomaly_id) ?? ''),
      excerpts: (result.references[reco.anomaly_id] ?? []).map((ref, i) => ({
        index: i + 1,
        ref,
        cited: reco.sources.includes(ref.source),
        text: ref.excerpt.replaceAll('**', ''),
      })),
    }));
  });

  ngOnInit(): void {
    this.api.get(this.id()).subscribe({
      next: (detail) => this.detail.set(detail),
      error: (err: Error) => this.error.set(err.message),
    });
  }

  protected reportUrl(format: 'pdf' | 'html'): string {
    return this.api.reportUrl(this.id(), format);
  }

  protected boxWidth(a: Anomaly): number {
    return a.bbox[2] - a.bbox[0];
  }

  protected boxHeight(a: Anomaly): number {
    return a.bbox[3] - a.bbox[1];
  }
}
