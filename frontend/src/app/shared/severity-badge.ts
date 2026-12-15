import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';

import { Severity } from '../core/models';
import { severityColor, severityLabel } from '../core/labels';

@Component({
  selector: 'app-severity-badge',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `<span class="badge" [style.background]="color()">{{ label() }}</span>`,
})
export class SeverityBadge {
  readonly severity = input<Severity | null | undefined>(null);
  protected readonly color = computed(() => severityColor(this.severity()));
  protected readonly label = computed(() => severityLabel(this.severity()));
}
