@echo off
:: Lanza EXON-FACE completamente en segundo plano (sin ventanas CMD negras).
:: Al cerrar la ventana de EXON-FACE Studio, todos los procesos (Python CUDA + Node)
:: se cierran automaticamente y liberan la VRAM y RAM de inmediato.
start "" "D:\EXON2\backend\.venv_cuda\Scripts\pythonw.exe" "D:\EXON2\exon_launcher.pyw"
exit
