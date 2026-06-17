import os
from pydantic import BaseModel


class Settings(BaseModel):
    app_name: str = "DICOM De-identification API"
    app_version: str = "1.0.0"

    elasticsearch_host: str = "http://localhost:9200"
    elasticsearch_index: str = "dicom_operation_logs"
    elasticsearch_enabled: bool = True

    face_cascade_path: str = "data/haarcascade_frontalface_default.xml"

    output_format: str = "png"

    @classmethod
    def from_env(cls):
        return cls(
            app_name=os.getenv("APP_NAME", "DICOM De-identification API"),
            app_version=os.getenv("APP_VERSION", "1.0.0"),
            elasticsearch_host=os.getenv("ELASTICSEARCH_HOST", "http://localhost:9200"),
            elasticsearch_index=os.getenv("ELASTICSEARCH_INDEX", "dicom_operation_logs"),
            elasticsearch_enabled=os.getenv("ELASTICSEARCH_ENABLED", "true").lower() == "true",
            face_cascade_path=os.getenv("FACE_CASCADE_PATH", "data/haarcascade_frontalface_default.xml"),
            output_format=os.getenv("OUTPUT_FORMAT", "png"),
        )


settings = Settings.from_env()
