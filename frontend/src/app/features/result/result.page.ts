import { ChangeDetectionStrategy, Component, OnInit, computed, inject, input, signal } from '@angular/core';
import { DatePipe, DecimalPipe } from '@angular/common';
import { RouterLink } from '@angular/router';

import { InspectionApiService } from '../../core/inspection-api.service';
import { anomalyLabel, severityColor } from '../../core/labels';
import { Anomaly, InspectionDetail, Reference } from '../../core/models';
import { SeverityBadge } from '../../shared/severity-badge';

interface CitedReference extends Reference {
  anomalies: string[];
  quote: string | null;
}

/** Extrait centré sur la citation quand elle y figure (sinon début du texte). */
export function focusExcerpt(excerpt: string, quote: string | null, limit = 420): string {
  const plain = excerpt.replaceAll('**', '');
  const index = quote ? plain.indexOf(quote.replaceAll('**', '').slice(0, 40)) : -1;
  const shorten = (text: string) =>
    text.length > limit ? `${text.slice(0, limit).replace(/\s+\S*$/, '')} […]` : text;
  if (index <= 0) {
    return shorten(plain);
  }
  const start = plain.indexOf(' ', Math.max(0, index - 150)) + 1;
  return `[…] ${shorten(plain.slice(start))}`;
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

  /** Références citées par au moins une recommandation, dédupliquées. */
  protected readonly citedReferences = computed<CitedReference[]>(() => {
    const result = this.result();
    if (!result) {
      return [];
    }
    const byKey = new Map<string, CitedReference>();
    for (const reco of result.recommendations) {
      for (const ref of result.references[reco.anomaly_id] ?? []) {
        if (!reco.sources.includes(ref.source)) {
          continue;
        }
        const key = `${ref.source}|${ref.page}|${ref.excerpt.slice(0, 60)}`;
        const entry = byKey.get(key) ?? { ...ref, anomalies: [], quote: reco.quote };
        if (!entry.anomalies.includes(reco.anomaly_id)) {
          entry.anomalies.push(reco.anomaly_id);
        }
        byKey.set(key, entry);
      }
    }
    return [...byKey.values()].sort((a, b) => b.score - a.score);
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

  protected excerpt(ref: CitedReference): string {
    return focusExcerpt(ref.excerpt, ref.quote);
  }
}
