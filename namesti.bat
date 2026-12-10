@echo off
setlocal
rem ==========================================================================
rem  Namesti vzporedno testiranje modelov v Orange (3.40 / 3.41).
rem
rem  Kaj ta datoteka naredi: poisce mapo Orange in z Orangeovim lastnim
rem  python.exe zazene namesti.py (iz iste mape kot ta .bat). Sama ne prenasa
rem  nicesar z interneta in ne spreminja nicesar izven mape Orange.
rem  namesti.py spremeni 3 datoteke v Lib\site-packages\Orange\ in prej
rem  shrani originale kot *.py.orig-vzporedno.
rem
rem  Uporaba: dvoklik, ali:  namesti.bat ["pot\do\Orange"] [--odstrani] [--preveri]
rem ==========================================================================
set "ORANGE="
set "ARGS="
:args
if "%~1"=="" goto search
if "%~1"=="--odstrani" (set "ARGS=%ARGS% --odstrani" & shift & goto args)
if "%~1"=="--preveri" (set "ARGS=%ARGS% --preveri" & shift & goto args)
call :try "%~1"
shift
goto args

:search
if not defined ORANGE call :try "%~dp0.."
if not defined ORANGE call :try "%LOCALAPPDATA%\Programs\Orange"
if not defined ORANGE call :try "%ProgramFiles%\Orange"
if not defined ORANGE (
  echo Orange ni bil najden samodejno.
  set /p "IN=Vpisi pot do mape Orange (tam, kjer je python.exe): "
)
if not defined ORANGE if defined IN call :try "%IN%"
if not defined ORANGE (
  echo Orange ni najden. Nic ni bilo spremenjeno.
  pause
  exit /b 1
)
echo Uporabljam: %ORANGE%\python.exe
echo Pred namestitvijo zapri Orange.
echo.
"%ORANGE%\python.exe" -I "%~dp0namesti.py" %ARGS%
set "RC=%errorlevel%"
if "%RC%"=="3" (
  echo.
  echo Za to mapo so potrebne skrbniske pravice:
  echo desni klik na namesti.bat ^> Zazeni kot skrbnik ^(Run as administrator^).
)
echo.
pause
exit /b %RC%

:try
if defined ORANGE exit /b 0
if exist "%~1\python.exe" if exist "%~1\Lib\site-packages\Orange\evaluation\testing.py" (set "ORANGE=%~f1" & exit /b 0)
if exist "%~1\Orange\python.exe" if exist "%~1\Orange\Lib\site-packages\Orange\evaluation\testing.py" (set "ORANGE=%~f1\Orange" & exit /b 0)
exit /b 0
