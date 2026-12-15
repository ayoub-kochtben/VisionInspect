import { ChangeDetectionStrategy, Component, DestroyRef, OnInit, inject, input, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { Router, RouterLink } from '@angular/router';
import { switchMap, takeWhile, timer } from 'rxjs';

import { InspectionApiService } from '../../core/inspection-api.service';
import { STATUS_LABELS } from '../../core/labels';
import { InspectionDetail } from '../../core/models';
import { StepProgress } from '../../shared/step-progress';

export const POLL_INTERVAL_MS = 2000;

/** Suivi : polling toutes les 2 secondes jusqu'à la fin de l'inspection. */
@Component({
  selector: 'app-progress-page',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [StepProgress, RouterLink],
  template: `
    <section class="page">
      <h1>Suivi de l'inspection</h1>
      @if (detail(); as d) {
        <p class="muted">
          {{ d.filename }} — <strong>{{ statusLabels[d.status] }}</strong>
          @if (d.kind === 'video') { <span class="tag">vidéo</span> }
        </p>
        <app-step-progress
          [status]="d.status"
          [completed]="d.steps_completed"
          [current]="d.current_step"
        />
        @if (d.status === 'failed') {
          <p class="alert error" role="alert">{{ d.error || "L'inspection a échoué." }}</p>
          <a class="button" [routerLink]="['/inspections', d.id]">Voir les résultats partiels</a>
        } @else if (d.status !== 'done') {
          @if (d.progress_note) { <p><strong>{{ d.progress_note }}</strong></p> }
          <p class="muted pulse">Analyse en cours… mise à jour automatique toutes les 2 secondes.</p>
        }
      } @else if (error()) {
        <p class="alert error" role="alert">{{ error() }}</p>
      } @else {
        <p class="muted">Chargement…</p>
      }
    </section>
  `,
})
export class ProgressPage implements OnInit {
  readonly id = input.required<string>();

  private readonly api = inject(InspectionApiService);
  private readonly router = inject(Router);
  private readonly destroyRef = inject(DestroyRef);

  protected readonly detail = signal<InspectionDetail | null>(null);
  protected readonly error = signal<string | null>(null);
  protected readonly statusLabels = STATUS_LABELS;

  ngOnInit(): void {
    timer(0, POLL_INTERVAL_MS)
      .pipe(
        switchMap(() => this.api.get(this.id())),
        takeWhile((d) => d.status === 'pending' || d.status === 'running', true),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe({
        next: (detail) => {
          this.detail.set(detail);
          if (detail.status === 'done') {
            void this.router.navigate(['/inspections', detail.id]);
          }
        },
        error: (err: Error) => this.error.set(err.message),
      });
  }
}
