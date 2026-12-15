"""Routes HTTP des inspections."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse

from app.api.schemas import HealthResponse, InspectionCreated, InspectionDetail, InspectionSummary
from app.services.inspection_service import InspectionService, UploadError

router = APIRouter(prefix="/api")

VERSION = "1.0.0"


def get_service(request: Request) -> InspectionService:
    return request.app.state.inspection_service  # type: ignore[no-any-return]


async def read_limited(file: UploadFile, limit: int) -> bytes:
    """Lit au plus `limit + 1` octets pour détecter un dépassement sans tout charger."""
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"Fichier trop volumineux (max {limit // (1024 * 1024)} Mo).")
    return data


@router.get("/health", response_model=HealthResponse)
def health(service: InspectionService = Depends(get_service)) -> HealthResponse:
    response = HealthResponse(
        status="ok",
        version=VERSION,
        mock_llm=service.settings.use_mock_llm,
        components_loaded=service.components_loaded,
    )
    if service.components_loaded:
        components = service.components
        response.detector = components.detector.name
        response.llm = components.vlm.name
        response.documents_indexed = components.retriever.store.count()
    return response


@router.post("/inspections", response_model=InspectionCreated, status_code=202)
async def create_inspection(
    file: UploadFile,
    background_tasks: BackgroundTasks,
    service: InspectionService = Depends(get_service),
) -> InspectionCreated:
    data = await read_limited(file, service.settings.max_upload_bytes)
    try:
        record = service.create(data, file.filename, file.content_type)
    except UploadError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    background_tasks.add_task(service.run, record.id)
    return InspectionCreated(id=record.id, status="pending")


@router.post("/inspections/video", response_model=InspectionCreated, status_code=202)
def create_video_inspection(
    file: UploadFile,
    background_tasks: BackgroundTasks,
    service: InspectionService = Depends(get_service),
) -> InspectionCreated:
    """Phase 9 : vidéo (drone, caméra embarquée) analysée image par image."""
    try:
        record = service.create_video(file.file, file.filename, file.content_type)
    except UploadError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    background_tasks.add_task(service.run_video, record.id)
    return InspectionCreated(id=record.id, status="pending")


@router.get("/inspections", response_model=list[InspectionSummary])
def list_inspections(
    limit: int = Query(default=50, ge=1, le=500),
    service: InspectionService = Depends(get_service),
) -> list[InspectionSummary]:
    return [InspectionSummary.from_record(r) for r in service.list(limit)]


@router.get("/inspections/{inspection_id}", response_model=InspectionDetail)
def get_inspection(
    inspection_id: str, service: InspectionService = Depends(get_service)
) -> InspectionDetail:
    record = service.get(inspection_id)
    if record is None:
        raise HTTPException(404, "Inspection introuvable.")
    return InspectionDetail.from_record(record)


@router.get("/inspections/{inspection_id}/image")
def get_annotated_image(
    inspection_id: str, service: InspectionService = Depends(get_service)
) -> FileResponse:
    if service.get(inspection_id) is None:
        raise HTTPException(404, "Inspection introuvable.")
    path = service.output_file(inspection_id, "annotated.jpg")
    if path is None:
        raise HTTPException(404, "Image annotée pas encore disponible.")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


@router.get("/inspections/{inspection_id}/report")
def get_report(
    inspection_id: str,
    format: Literal["pdf", "html"] = Query(default="pdf"),
    service: InspectionService = Depends(get_service),
) -> FileResponse:
    if service.get(inspection_id) is None:
        raise HTTPException(404, "Inspection introuvable.")
    path = service.output_file(inspection_id, f"report.{format}")
    if path is None:
        raise HTTPException(404, "Rapport pas encore disponible.")
    media_type = "application/pdf" if format == "pdf" else "text/html; charset=utf-8"
    return FileResponse(
        path,
        media_type=media_type,
        filename=f"inspection-{inspection_id[:8]}.{format}",
        content_disposition_type="attachment" if format == "pdf" else "inline",
    )
