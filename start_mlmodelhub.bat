@echo off
echo Starting MLModelHub...
echo.

echo Checking if Docker is running...
docker version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Docker is not running or not installed!
    echo Please start Docker Desktop and try again.
    pause
    exit /b 1
)

echo Docker is running. Starting services...
echo.

echo Building and starting containers...
docker-compose up --build -d

echo.
echo Waiting for services to start...
timeout /t 30 /nobreak >nul

echo.
echo Checking service health...
python quick_test.py

echo.
echo Services started! Access points:
echo - API: http://localhost:8000
echo - Grafana: http://localhost:3000 (admin/admin123)
echo - Prometheus: http://localhost:9090
echo.
echo To stop services: docker-compose down
echo To view logs: docker-compose logs -f
echo.
pause
