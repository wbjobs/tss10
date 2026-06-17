@echo off
echo Starting DICOM De-identification API...
echo.

if not exist ".env" (
    if exist ".env.example" (
        copy ".env.example" ".env"
        echo Created .env from .env.example
    )
)

if not exist "data" (
    mkdir data
    echo Created data directory
)

echo Starting server on http://localhost:8000
echo API docs: http://localhost:8000/docs
echo.

uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
