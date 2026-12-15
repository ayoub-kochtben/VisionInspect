import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';

import { InspectionStatus, StepName } from '../core/models';
import { STEPS, progressPercent, stepState } from '../core/labels';

/** Barre de progression des 5 agents. */
@Component({
  selector: 'app-step-progress',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <div class="progress-bar" role="progressbar" [attr.aria-valuenow]="percent()"
         aria-valuemin="0" aria-valuemax="100">
      <div class="progress-fill" [style.width.%]="percent()"></div>
    </div>
    <ol class="steps">
      @for (step of steps(); track step.name; let i = $index) {
        <li class="step" [class]="'step ' + step.state">
          <span class="step-index">{{ step.state === 'done' ? '✓' : step.state === 'failed' ? '✕' : i + 1 }}</span>
          <span class="step-label">{{ step.label }}</span>
        </li>
      }
    </ol>
  `,
})
export class StepProgress {
  readonly status = input.required<InspectionStatus>();
  readonly completed = input<StepName[]>([]);
  readonly current = input<StepName | null>(null);

  protected readonly percent = computed(() => progressPercent(this.status(), this.completed()));
  protected readonly steps = computed(() =>
    STEPS.map((step) => ({
      ...step,
      state: stepState(step.name, this.status(), this.completed(), this.current()),
    })),
  );
}
