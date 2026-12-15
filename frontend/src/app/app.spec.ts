import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';

import { App, providerLabel } from './app';
import { Health } from './core/models';

describe('App', () => {
  let http: HttpTestingController;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [App],
      providers: [provideRouter([]), provideHttpClient(), provideHttpClientTesting()],
    }).compileComponents();
    http = TestBed.inject(HttpTestingController);
  });

  it('affiche la navigation et le statut de l’API', async () => {
    const fixture = TestBed.createComponent(App);
    fixture.detectChanges();
    http.expectOne('/api/health').flush({
      status: 'ok', version: '1.0.0', mock_llm: true, components_loaded: false,
      detector: null, llm: null, documents_indexed: null,
    });
    await fixture.whenStable();
    const element = fixture.nativeElement as HTMLElement;
    expect(element.querySelector('.brand')?.textContent).toContain('VisionInspect');
    expect(element.textContent).toContain('Historique');
    expect(element.querySelector('.api-status')?.textContent).toContain('mode simulé');
  });

  it('signale une API hors ligne', async () => {
    const fixture = TestBed.createComponent(App);
    fixture.detectChanges();
    http.expectOne('/api/health').error(new ProgressEvent('error'), { status: 0 });
    await fixture.whenStable();
    expect((fixture.nativeElement as HTMLElement).textContent).toContain('API hors ligne');
  });

  it('nomme le fournisseur de modèles', () => {
    const base: Health = {
      status: 'ok', version: '1', mock_llm: false, components_loaded: true,
      detector: 'yolo:best.pt', llm: null, documents_indexed: 5,
    };
    expect(providerLabel({ ...base, mock_llm: true })).toBe('mode simulé');
    expect(providerLabel({ ...base, llm: 'ollama:qwen2.5vl:3b+qwen2.5:7b' })).toBe('Ollama local');
    expect(providerLabel({ ...base, llm: 'claude:claude-opus-5-5' })).toBe('Claude');
  });
});
