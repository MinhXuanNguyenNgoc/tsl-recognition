@echo off
setlocal EnableExtensions EnableDelayedExpansion

if "%~1"=="" goto :usage
if "%~2"=="" goto :usage

set "INPUT_DIR=%~1"
set "GLOSS=%~2"
set "SIGNER_ID=%~3"
set "SPLIT=%~4"

if not exist "%INPUT_DIR%\" (
  echo Input folder not found: %INPUT_DIR%
  exit /b 1
)

if "%SIGNER_ID%"=="" (
  for %%D in ("%INPUT_DIR%") do set "SIGNER_ID=%%~nxD"
)

if "%SPLIT%"=="" set "SPLIT=train"

set "PYTHON_EXE=py -3.11"
if exist ".venv311\Scripts\python.exe" set "PYTHON_EXE=.venv311\Scripts\python.exe"

set /a COUNT=0
set /a FAILURES=0

echo Labeling JSON files in: %INPUT_DIR%
echo Signer: %SIGNER_ID%
echo Gloss: %GLOSS%
echo Split: %SPLIT%
echo.

for %%F in ("%INPUT_DIR%\*.json") do (
  if exist "%%~fF" (
    set /a COUNT+=1
    echo [!COUNT!] %%~nxF
    %PYTHON_EXE% -m training.tools.label_sessions --input "%%~fF" --signer-id "%SIGNER_ID%" --segment-label "segment-1=%GLOSS%" --split "%SPLIT%"
    if errorlevel 1 (
      echo Failed: %%~fF
      set /a FAILURES+=1
    )
    echo.
  )
)

if "%COUNT%"=="0" (
  echo No JSON files found in: %INPUT_DIR%
  exit /b 1
)

if not "%FAILURES%"=="0" (
  echo Completed with %FAILURES% failure(s) out of %COUNT% file(s).
  exit /b 1
)

echo Labeled %COUNT% JSON file(s).
exit /b 0

:usage
echo Usage:
echo   train_json.bat FOLDER GLOSS [SIGNER_ID] [SPLIT]
echo.
echo Example:
echo   train_json.bat "tsl_data\1-Taipei101\signer_1" HOW_TO_GO_TAIPEI_101_STATION signer_1 train
exit /b 2
