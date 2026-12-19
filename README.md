# YOLO Camera

Real-time object detection with YOLO26 and your webcam, USB camera or a video file, with class names in Spanish.

[English](#english) | [Español](#español)

<p align="center">
  <img src="screenshots/deteccion-bus.jpg" alt="YOLO26 detection example" width="55%">
</p>

---

## English

### Features

- Uses the **GPU (CUDA)** when available and falls back to the CPU with the lightweight model.
- Remembers the last camera you used.
- **Road mode** (`--vial`): only detects what matters on the road (people, bicycles, cars, motorcycles, buses, trucks, traffic lights, stop signs, animals and balls).
- Configurable confidence threshold and model size.
- Live FPS and object count on screen.
- Keys: **Q/ESC** quit, **G** save a capture, **C** switch camera.
- Prints a summary at the end with how often each object appeared.

### Usage

```bash
pip install -r requirements.txt
python probar_camara.py                    # last camera used (or 0)
python probar_camara.py --fuente 1         # another camera
python probar_camara.py --fuente video.mp4 # a recorded video
python probar_camara.py --vial --conf 0.5
python probar_camara.py --modelo yolo26x.pt
```

Ultralytics downloads the model weights (`yolo26n.pt` / `yolo26s.pt`) automatically the first time.

### Tech stack

Python, Ultralytics YOLO26, OpenCV, PyTorch

---

## Español

### Funciones

- Usa la **GPU (CUDA)** si hay una disponible y, si no, pasa a la CPU con el modelo ligero.
- Recuerda la última cámara que usaste.
- **Modo vial** (`--vial`): solo detecta lo útil en la vía (personas, bicicletas, autos, motos, buses, camiones, semáforos, señales de pare, animales y balones).
- Umbral de confianza y tamaño de modelo configurables.
- FPS y número de objetos en pantalla.
- Teclas: **Q/ESC** salir, **G** guardar captura, **C** cambiar de cámara.
- Al terminar muestra un resumen de cuántas veces apareció cada objeto.

### Uso

```bash
pip install -r requirements.txt
python probar_camara.py                    # última cámara usada (o la 0)
python probar_camara.py --fuente 1         # otra cámara
python probar_camara.py --fuente video.mp4 # un video grabado
python probar_camara.py --vial --conf 0.5
python probar_camara.py --modelo yolo26x.pt
```

Los pesos del modelo (`yolo26n.pt` / `yolo26s.pt`) los descarga Ultralytics automáticamente la primera vez.

### Tecnologías

Python, Ultralytics YOLO26, OpenCV, PyTorch
