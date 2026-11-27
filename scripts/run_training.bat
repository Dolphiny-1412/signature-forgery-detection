@echo off
REM Training script for AI-Powered Signature Verification System (Windows)
REM Provides easy commands for training with different configurations

setlocal enabledelayedexpansion

REM Default values
set DATA_DIR=training_data/signatures
set BATCH_SIZE=32
set EPOCHS=100
set LEARNING_RATE=0.001
set DEVICE=auto
set SAVE_DIR=checkpoints
set LOG_DIR=logs
set RESUME=
set QUICK=false
set FULL=false
set FORCE_GPU=false
set FORCE_CPU=false

REM Parse command line arguments
:parse_args
if "%~1"=="" goto :end_parse
if "%~1"=="-d" (
    set DATA_DIR=%~2
    shift
    shift
    goto :parse_args
)
if "%~1"=="--data-dir" (
    set DATA_DIR=%~2
    shift
    shift
    goto :parse_args
)
if "%~1"=="-b" (
    set BATCH_SIZE=%~2
    shift
    shift
    goto :parse_args
)
if "%~1"=="--batch-size" (
    set BATCH_SIZE=%~2
    shift
    shift
    goto :parse_args
)
if "%~1"=="-e" (
    set EPOCHS=%~2
    shift
    shift
    goto :parse_args
)
if "%~1"=="--epochs" (
    set EPOCHS=%~2
    shift
    shift
    goto :parse_args
)
if "%~1"=="-l" (
    set LEARNING_RATE=%~2
    shift
    shift
    goto :parse_args
)
if "%~1"=="--learning-rate" (
    set LEARNING_RATE=%~2
    shift
    shift
    goto :parse_args
)
if "%~1"=="--device" (
    set DEVICE=%~2
    shift
    shift
    goto :parse_args
)
if "%~1"=="--save-dir" (
    set SAVE_DIR=%~2
    shift
    shift
    goto :parse_args
)
if "%~1"=="--log-dir" (
    set LOG_DIR=%~2
    shift
    shift
    goto :parse_args
)
if "%~1"=="--resume" (
    set RESUME=%~2
    shift
    shift
    goto :parse_args
)
if "%~1"=="--quick" (
    set QUICK=true
    shift
    goto :parse_args
)
if "%~1"=="--full" (
    set FULL=true
    shift
    goto :parse_args
)
if "%~1"=="--gpu" (
    set FORCE_GPU=true
    shift
    goto :parse_args
)
if "%~1"=="--cpu" (
    set FORCE_CPU=true
    shift
    goto :parse_args
)
if "%~1"=="-h" goto :show_usage
if "%~1"=="--help" goto :show_usage
echo Unknown option: %~1
goto :show_usage

:end_parse

REM Apply quick training settings
if "%QUICK%"=="true" (
    echo [INFO] Quick training mode enabled
    set EPOCHS=10
    set BATCH_SIZE=16
    set LEARNING_RATE=0.01
)

REM Apply full training settings
if "%FULL%"=="true" (
    echo [INFO] Full training mode enabled
    set EPOCHS=200
    set BATCH_SIZE=64
    set LEARNING_RATE=0.0005
)

REM Handle device selection
if "%FORCE_GPU%"=="true" set DEVICE=cuda
if "%FORCE_CPU%"=="true" set DEVICE=cpu

REM Check if data directory exists
if not exist "%DATA_DIR%" (
    echo [ERROR] Data directory not found: %DATA_DIR%
    echo [INFO] Please run: python src/data/synthetic_generator.py
    exit /b 1
)

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python 3.9+
    exit /b 1
)

REM Check if required packages are installed
echo [INFO] Checking dependencies...
python -c "import torch, streamlit, fastapi" 2>nul
if errorlevel 1 (
    echo [ERROR] Required packages not found. Please run: pip install -r requirements.txt
    exit /b 1
)

REM Create directories
if not exist "%SAVE_DIR%" mkdir "%SAVE_DIR%"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

REM Display training configuration
echo [INFO] Training Configuration:
echo   Data Directory: %DATA_DIR%
echo   Batch Size: %BATCH_SIZE%
echo   Epochs: %EPOCHS%
echo   Learning Rate: %LEARNING_RATE%
echo   Device: %DEVICE%
echo   Save Directory: %SAVE_DIR%
echo   Log Directory: %LOG_DIR%
if not "%RESUME%"=="" echo   Resume from: %RESUME%

REM Check GPU availability if using CUDA
if "%DEVICE%"=="cuda" (
    python -c "import torch; print('CUDA available:', torch.cuda.is_available())" | findstr "True" >nul
    if errorlevel 1 (
        echo [WARNING] CUDA not available, falling back to CPU
        set DEVICE=cpu
    ) else (
        echo [SUCCESS] CUDA is available
    )
)

REM Build training command
set TRAIN_CMD=python src/training/train.py
set TRAIN_CMD=%TRAIN_CMD% --data_dir %DATA_DIR%
set TRAIN_CMD=%TRAIN_CMD% --batch_size %BATCH_SIZE%
set TRAIN_CMD=%TRAIN_CMD% --num_epochs %EPOCHS%
set TRAIN_CMD=%TRAIN_CMD% --learning_rate %LEARNING_RATE%
set TRAIN_CMD=%TRAIN_CMD% --device %DEVICE%
set TRAIN_CMD=%TRAIN_CMD% --save_dir %SAVE_DIR%
set TRAIN_CMD=%TRAIN_CMD% --log_dir %LOG_DIR%

if not "%RESUME%"=="" set TRAIN_CMD=%TRAIN_CMD% --resume %RESUME%

REM Start training
echo [INFO] Starting training...
echo [INFO] Command: %TRAIN_CMD%
echo.

REM Run training
%TRAIN_CMD%
if errorlevel 1 (
    echo [ERROR] Training failed!
    exit /b 1
)

echo [SUCCESS] Training completed successfully!

REM Show results
if exist "%SAVE_DIR%\best_checkpoint.pth" (
    echo [SUCCESS] Best model saved to: %SAVE_DIR%\best_checkpoint.pth
)

if exist "%SAVE_DIR%\training_curves.png" (
    echo [SUCCESS] Training curves saved to: %SAVE_DIR%\training_curves.png
)

echo [INFO] You can now:
echo   1. Run evaluation: python src/evaluation/evaluate.py --checkpoint %SAVE_DIR%\best_checkpoint.pth
echo   2. Start API server: python api_server.py
echo   3. Start Streamlit app: streamlit run streamlit_app.py

exit /b 0

:show_usage
echo Usage: %~nx0 [OPTIONS]
echo.
echo Options:
echo   -d, --data-dir DIR        Data directory (default: %DATA_DIR%)
echo   -b, --batch-size SIZE     Batch size (default: %BATCH_SIZE%)
echo   -e, --epochs EPOCHS       Number of epochs (default: %EPOCHS%)
echo   -l, --learning-rate LR    Learning rate (default: %LEARNING_RATE%)
echo   --device DEVICE           Device: cpu, cuda, or auto (default: %DEVICE%)
echo   --save-dir DIR            Save directory (default: %SAVE_DIR%)
echo   --log-dir DIR             Log directory (default: %LOG_DIR%)
echo   --resume CHECKPOINT       Resume from checkpoint
echo   --quick                   Quick training (10 epochs, small batch)
echo   --full                    Full training (200 epochs, large batch)
echo   --gpu                     Force GPU training
echo   --cpu                     Force CPU training
echo   -h, --help                Show this help message
echo.
echo Examples:
echo   %~nx0 --quick                # Quick training for testing
echo   %~nx0 --full --gpu           # Full training on GPU
echo   %~nx0 --resume checkpoints\latest_checkpoint.pth
echo   %~nx0 -e 50 -b 16 --cpu      # 50 epochs, batch size 16, CPU only
exit /b 0
