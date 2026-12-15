import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';

import { InspectionApiService } from './inspection-api.service';

describe('InspectionApiService', () => {
  let api: InspectionApiService;
  let http: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    api = TestBed.inject(InspectionApiService);
    http = TestBed.inject(HttpTestingController);
  });

  afterEach(() => http.verify());

  it('envoie l’image en multipart', () => {
    const file = new File(['data'], 'route.jpg', { type: 'image/jpeg' });
    let id = '';
    api.create(file).subscribe((created) => (id = created.id));
    const req = http.expectOne('/api/inspections');
    expect(req.request.method).toBe('POST');
    expect(req.request.body instanceof FormData).toBe(true);
    expect((req.request.body as FormData).get('file')).toBeTruthy();
    req.flush({ id: 'abc', status: 'pending' });
    expect(id).toBe('abc');
  });

  it('liste l’historique avec une limite', () => {
    api.list(10).subscribe();
    const req = http.expectOne((r) => r.url === '/api/inspections');
    expect(req.request.params.get('limit')).toBe('10');
    req.flush([]);
  });

  it('transmet le message d’erreur du backend', () => {
    let message = '';
    api.get('x').subscribe({ error: (err: Error) => (message = err.message) });
    http.expectOne('/api/inspections/x').flush(
      { detail: 'Inspection introuvable.' },
      { status: 404, statusText: 'Not Found' },
    );
    expect(message).toBe('Inspection introuvable.');
  });

  it('signale un serveur injoignable', () => {
    let message = '';
    api.list().subscribe({ error: (err: Error) => (message = err.message) });
    http.expectOne((r) => r.url === '/api/inspections').error(new ProgressEvent('error'), { status: 0 });
    expect(message).toContain('injoignable');
  });

  it('construit les URL d’image et de rapport', () => {
    expect(api.imageUrl('a b', 'v1')).toBe('/api/inspections/a%20b/image?v=v1');
    expect(api.reportUrl('id', 'pdf')).toBe('/api/inspections/id/report?format=pdf');
  });
});
