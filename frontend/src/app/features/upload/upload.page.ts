import { ChangeDetectionStrategy, Component, OnDestroy, computed, inject, signal } from '@angular/core';
import { Router } from '@angular/router';

import { InspectionApiService } from '../../core/inspection-api.service';
import { ACCEPTED_VIDEO_TYPES, validateFile } from '../../core/labels';

@Component({
  selector: 'app-upload-page',
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './upload.page.html',
})
export class UploadPage implements OnDestroy {
  private readonly api = inject(InspectionApiService);
  private readonly router = inject(Router);

  protected readonly file = signal<File | null>(null);
  protected readonly previewUrl = signal<string | null>(null);
  protected readonly error = signal<string | null>(null);
  protected readonly dragging = signal(false);
  protected readonly submitting = signal(false);
  protected readonly isVideo = computed(() => {
    const file = this.file();
    return !!file && ACCEPTED_VIDEO_TYPES.includes(file.type);
  });

  protected onDragOver(event: DragEvent): void {
    event.preventDefault();
    this.dragging.set(true);
  }

  protected onDragLeave(): void {
    this.dragging.set(false);
  }

  protected onDrop(event: DragEvent): void {
    event.preventDefault();
    this.dragging.set(false);
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      this.select(file);
    }
  }

  protected onFileInput(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (file) {
      this.select(file);
    }
    input.value = '';
  }

  select(file: File): void {
    this.revokePreview();
    const problem = validateFile(file);
    this.error.set(problem);
    if (problem) {
      this.file.set(null);
      return;
    }
    this.file.set(file);
    this.previewUrl.set(URL.createObjectURL(file));
  }

  protected clear(): void {
    this.revokePreview();
    this.file.set(null);
    this.error.set(null);
  }

  protected submit(): void {
    const file = this.file();
    if (!file || this.submitting()) {
      return;
    }
    this.submitting.set(true);
    this.error.set(null);
    const request = this.isVideo() ? this.api.createVideo(file) : this.api.create(file);
    request.subscribe({
      next: (created) => void this.router.navigate(['/inspections', created.id, 'suivi']),
      error: (err: Error) => {
        this.error.set(err.message);
        this.submitting.set(false);
      },
    });
  }

  private revokePreview(): void {
    const url = this.previewUrl();
    if (url) {
      URL.revokeObjectURL(url);
    }
    this.previewUrl.set(null);
  }

  ngOnDestroy(): void {
    this.revokePreview();
  }
}
