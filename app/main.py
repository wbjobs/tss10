from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.api import deidentify, annotation
from app.api.logs import router as logs_router
from app.api.collaboration import router as collaboration_router

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="DICOM medical image de-identification API with face blurring, annotation, and collaborative review capabilities"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(deidentify.router)
app.include_router(annotation.router)
app.include_router(logs_router)
app.include_router(collaboration_router)


@app.get("/")
async def root():
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "status": "running"
    }


@app.get("/health")
async def health_check():
    from app.services.face_detection import face_detection_service
    from app.services.es_logger import es_logger
    from app.services.dicom_service import dicom_service

    return {
        "status": "healthy",
        "dicom_available": dicom_service.is_available(),
        "face_detection_available": face_detection_service.is_available(),
        "elasticsearch_available": es_logger.is_available()
    }
