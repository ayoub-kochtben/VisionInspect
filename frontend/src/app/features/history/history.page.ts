import { ChangeDetectionStrategy, Component, OnInit, inject, signal } from '@angular/core';
import { DatePipe } from '@angular/common';
import { RouterLink } from '@angular/router';

import { InspectionApiService } from '../../core/inspection-api.service';
import { STATUS_LABELS } from '../../core/labels';
import { InspectionSummary } from '../../core/models';
import { SeverityBadge } from '../../shared/severity-badge';

@Component({
  selector: 'app-history-page',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [RouterLink, DatePipe, SeverityBadge],
  template: `
    <section class="page">
      <div class="result-header">
        <h1>Historique des inspections</h1>
        <button type="button" (click)="load()" [disabled]="loading()">Actualiser</button>
      </div>
      @if (error(); as message) {
        <p class="alert error" role="alert">{{ message }}</p>
      }
      @if (loading() && !items().length) {
        <p class="muted">Chargement…</p>
      } @else if (!items().length && !error()) {
        <p class="empty">Aucune inspection pour l'instant. <a routerLink="/upload">Lancer une inspection</a></p>
      } @else {
        <table class="table">
          <thead>
            <tr><th>Date</th><th>Fichier</th><th>Statut</th><th>Anomalies</th><th>Gravité max.</th><th></th></tr>
          </thead>
          <tbody>
            @for (item of items(); track item.id) {
              <tr>
                <td>{{ item.created_at | date: 'dd/MM/yyyy HH:mm' }}</td>
                <td>
                  {{ item.filename }}
                  @if (item.kind === 'video') { <span class="tag">vidéo</span> }
                </td>
                <td>
                  <span class="status {{ item.status }}">{{ statusLabels[item.status] }}</span>
                  @if (item.low_confidence) { <span class="tag warn">faible confiance</span> }
                </td>
                <td>{{ item.anomaly_count }}</td>
                <td>
                  @if (item.max_severity) { <app-severity-badge [severity]="item.max_severity" /> } @else { — }
                </td>
                <td>
                  @if (item.status === 'pending' || item.status === 'running') {
                    <a [routerLink]="['/inspections', item.id, 'suivi']">Suivre</a>
                  } @else {
                    <a [routerLink]="['/inspections', item.id]">Ouvrir</a>
                  }
                </td>
              </tr>
            }
          </tbody>
        </table>
      }
    </section>
  `,
})
export class HistoryPage implements OnInit {
  private readonly api = inject(InspectionApiService);

  protected readonly items = signal<InspectionSummary[]>([]);
  protected readonly loading = signal(false);
  protected readonly error = signal<string | null>(null);
  protected readonly statusLabels = STATUS_LABELS;

  ngOnInit(): void {
    this.load();
  }

  load(): void {
    this.loading.set(true);
    this.error.set(null);
    this.api.list().subscribe({
      next: (items) => {
        this.items.set(items);
        this.loading.set(false);
      },
      error: (err: Error) => {
        this.error.set(err.message);
        this.loading.set(false);
      },
    });
  }
}
