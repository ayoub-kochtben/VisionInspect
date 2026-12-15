import { Routes } from '@angular/router';

export const routes: Routes = [
  { path: '', pathMatch: 'full', redirectTo: 'upload' },
  {
    path: 'upload',
    title: 'Nouvelle inspection · VisionInspect AI',
    loadComponent: () => import('./features/upload/upload.page').then((m) => m.UploadPage),
  },
  {
    path: 'inspections/:id/suivi',
    title: 'Suivi · VisionInspect AI',
    loadComponent: () => import('./features/progress/progress.page').then((m) => m.ProgressPage),
  },
  {
    path: 'inspections/:id',
    title: 'Résultat · VisionInspect AI',
    loadComponent: () => import('./features/result/result.page').then((m) => m.ResultPage),
  },
  {
    path: 'historique',
    title: 'Historique · VisionInspect AI',
    loadComponent: () => import('./features/history/history.page').then((m) => m.HistoryPage),
  },
  { path: '**', redirectTo: 'upload' },
];
