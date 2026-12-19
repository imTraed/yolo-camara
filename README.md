# YOLO · Detección de objetos en tiempo real con la cámara

Script en Python para probar **YOLO26** (Ultralytics) con la cámara web, una cámara USB o un video. Dibuja las detecciones con los nombres de las clases en español.

## Funciones

- Usa la **GPU (CUDA)** si hay una disponible; si no, pasa a la CPU con el modelo ligero.
- Recuerda la última cámara que usaste.
- **Modo vial** (`--vial`): solo detecta lo útil en la vía (personas, bicicletas, autos, motos, buses, camiones, semáforos, señales de pare, animales y balones).
- Umbral de confianza configurable.
- Teclas: **Q/ESC** salir · **G** guardar captura · **C** cambiar de cámara.

## Uso

```bash
pip install -r requirements.txt
python probar_camara.py                    # última cámara usada (o la 0)
python probar_camara.py --fuente 1         # otra cámara
python probar_camara.py --fuente video.mp4 # un video grabado
python probar_camara.py --vial --conf 0.5
python probar_camara.py --modelo yolo26x.pt
```

Los pesos del modelo (`yolo26n.pt` / `yolo26s.pt`) los descarga Ultralytics automáticamente la primera vez.

## Tecnologías

Python · Ultralytics YOLO26 · OpenCV · PyTorch
