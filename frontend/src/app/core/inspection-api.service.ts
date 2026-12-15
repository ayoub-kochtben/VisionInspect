import { HttpClient, HttpErrorResponse, HttpParams } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable, catchError, throwError } from 'rxjs';

import {
  Health,
  InspectionCreated,
  InspectionDetail,
  InspectionSummary,
} from './models';

export const API_BASE = '/api';

/** Service typé d'accès à l'API FastAPI. */
@Injectable({ providedIn: 'root' })
export class InspectionApiService {
  private readonly http = inject(HttpClient);

  health(): Observable<Health> {
    return this.http.get<Health>(`${API_BASE}/health`).pipe(catchError(toReadableError));
  }

  create(file: File): Observable<InspectionCreated> {
    const form = new FormData();
    form.append('file', file, file.name);
    return this.http
      .post<InspectionCreated>(`${API_BASE}/inspections`, form)
      .pipe(catchError(toReadableError));
  }

  createVideo(file: File): Observable<InspectionCreated> {
    const form = new FormData();
    form.append('file', file, file.name);
    return this.http
      .post<InspectionCreated>(`${API_BASE}/inspections/video`, form)
      .pipe(catchError(toReadableError));
  }

  get(id: string): Observable<InspectionDetail> {
    return this.http
      .get<InspectionDetail>(`${API_BASE}/inspections/${encodeURIComponent(id)}`)
      .pipe(catchError(toReadableError));
  }

  list(limit = 50): Observable<InspectionSummary[]> {
    const params = new HttpParams().set('limit', limit);
    return this.http
      .get<InspectionSummary[]>(`${API_BASE}/inspections`, { params })
      .pipe(catchError(toReadableError));
  }

  imageUrl(id: string, version?: string): string {
    const suffix = version ? `?v=${encodeURIComponent(version)}` : '';
    return `${API_BASE}/inspections/${encodeURIComponent(id)}/image${suffix}`;
  }

  reportUrl(id: string, format: 'pdf' | 'html'): string {
    return `${API_BASE}/inspections/${encodeURIComponent(id)}/report?format=${format}`;
  }
}

/** Convertit une erreur HTTP en message lisible (le backend renvoie `{detail}`). */
export function toReadableError(error: HttpErrorResponse): Observable<never> {
  let message: string;
  if (error.status === 0) {
    message = 'Serveur injoignable. Vérifiez que le backend est démarré.';
  } else if (typeof error.error?.detail === 'string') {
    message = error.error.detail;
  } else {
    message = `Erreur ${error.status} : ${error.statusText || 'requête refusée'}`;
  }
  return throwError(() => new Error(message));
}
