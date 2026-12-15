import { ChangeDetectionStrategy, Component, OnInit, inject, signal } from '@angular/core';
import { RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';

import { InspectionApiService } from './core/inspection-api.service';
import { Health } from './core/models';

/** Libellé du fournisseur de modèles, d'après /api/health (ex. « ollama:qwen2.5vl:3b+… »). */
export function providerLabel(health: Health): string {
  if (health.mock_llm) {
    return 'mode simulé';
  }
  const llm = health.llm ?? '';
  if (llm.startsWith('ollama:')) {
    return 'Ollama local';
  }
  return llm.startsWith('claude') ? 'Claude' : llm || 'modèle inconnu';
}

@Component({
  selector: 'app-root',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [RouterOutlet, RouterLink, RouterLinkActive],
  templateUrl: './app.html',
})
export class App implements OnInit {
  private readonly api = inject(InspectionApiService);
  protected readonly health = signal<Health | null>(null);
  protected readonly offline = signal(false);
  protected readonly providerLabel = providerLabel;

  ngOnInit(): void {
    this.api.health().subscribe({
      next: (health) => this.health.set(health),
      error: () => this.offline.set(true),
    });
  }
}
