"""Prueba de reconocimiento con YOLO26 y la camara.

Uso:
  python probar_camara.py                    # ultima camara usada (o la 0)
  python probar_camara.py --fuente 1         # otra camara (USB)
  python probar_camara.py --fuente video.mp4 # un video grabado
  python probar_camara.py --vial             # solo personas, vehiculos, perros, balones...

Teclas en la ventana:  Q o ESC = salir   |   G = guardar captura   |   C = cambiar de camara
"""
import argparse
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

# Nombres en espanol en el orden de COCO (sin tildes: OpenCV no las dibuja)
NOMBRES = (
    "persona,bicicleta,auto,moto,avion,bus,tren,camion,bote,semaforo,hidrante,"
    "senal de pare,parquimetro,banca,pajaro,gato,perro,caballo,oveja,vaca,elefante,"
    "oso,cebra,jirafa,mochila,paraguas,bolso,corbata,maleta,frisbee,esquis,snowboard,"
    "balon,cometa,bate,guante de beisbol,patineta,tabla de surf,raqueta,botella,"
    "copa,taza,tenedor,cuchillo,cuchara,tazon,banana,manzana,sanduche,naranja,"
    "brocoli,zanahoria,hot dog,pizza,dona,pastel,silla,sofa,planta,cama,mesa,"
    "inodoro,televisor,laptop,mouse,control remoto,teclado,celular,microondas,horno,"
    "tostadora,lavabo,refrigeradora,libro,reloj,florero,tijeras,oso de peluche,"
    "secador,cepillo de dientes"
).split(",")

# persona, bicicleta, auto, moto, bus, camion, semaforo, pare, gato, perro, caballo, oveja, vaca, balon
MAX_CAMARAS = 6  # cuantos numeros de camara recorre la tecla C
ARCHIVO_CAMARA = Path(__file__).with_name("camara.txt")  # recuerda la ultima camara elegida

CLASES_VIALES = [0, 1, 2, 3, 5, 7, 9, 11, 15, 16, 17, 18, 19, 32]


def abrir_fuente(fuente: str) -> cv2.VideoCapture:
    """Abre una camara (numero) o un archivo de video (ruta)."""
    if not fuente.isdigit():
        return cv2.VideoCapture(fuente)
    cap = cv2.VideoCapture(int(fuente), cv2.CAP_DSHOW)  # DirectShow abre mas rapido en Windows
    if not cap.isOpened():
        cap = cv2.VideoCapture(int(fuente))  # respaldo: que OpenCV elija (tambien Linux)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def siguiente_camara(actual: int) -> tuple[cv2.VideoCapture | None, int]:
    """Busca la proxima camara que entregue imagen; si no hay otra, vuelve a la actual."""
    for paso in range(1, MAX_CAMARAS + 1):
        n = (actual + paso) % MAX_CAMARAS
        cap = abrir_fuente(str(n))
        if cap.isOpened() and cap.read()[0]:
            return cap, n
        cap.release()
    return None, actual


def main() -> None:
    ap = argparse.ArgumentParser(description="Prueba de YOLO con camara")
    ap.add_argument("--fuente", default=None, help="numero de camara o ruta de video")
    ap.add_argument("--modelo", default=None, help="yolo26n.pt (rapido) ... yolo26x.pt (preciso)")
    ap.add_argument("--conf", type=float, default=0.4, help="confianza minima, de 0 a 1")
    ap.add_argument("--vial", action="store_true", help="solo clases utiles en la via")
    args = ap.parse_args()
    if args.fuente is None:
        guardada = ARCHIVO_CAMARA.read_text().strip() if ARCHIVO_CAMARA.exists() else ""
        args.fuente = guardada if guardada.isdigit() else "0"
    es_camara = args.fuente.isdigit()

    # Con GPU NVIDIA usa el modelo "s" (mas preciso); en CPU el "n" (mas liviano)
    gpu = torch.cuda.is_available()
    dispositivo = 0 if gpu else "cpu"
    modelo = YOLO(args.modelo or ("yolo26s.pt" if gpu else "yolo26n.pt"))
    print("Procesando en:", torch.cuda.get_device_name(0) if gpu else "CPU")

    cap = abrir_fuente(args.fuente)
    if es_camara and not (cap.isOpened() and cap.read()[0]):
        print(f"La camara {args.fuente} no da imagen; busco otra...")
        cap.release()
        cap, n = siguiente_camara(int(args.fuente))
        args.fuente = str(n)
    if cap is None or not cap.isOpened():
        raise SystemExit(f"No se pudo abrir '{args.fuente}'. Cierra las apps que usen la camara")

    capturas = Path("capturas")
    vistos: dict[str, int] = {}  # en cuantos cuadros aparecio cada clase
    cuadros, fps, t_prev = 0, 0.0, time.perf_counter()

    try:
        while True:
            ok, cuadro = cap.read()
            if not ok:
                print("No llegan mas imagenes de la fuente.")
                break

            r = modelo.predict(cuadro, conf=args.conf, device=dispositivo, verbose=False,
                               classes=CLASES_VIALES if args.vial else None)[0]
            if len(r.names) == len(NOMBRES):  # solo traduce modelos COCO, no uno propio
                r.names = dict(enumerate(NOMBRES))

            cuadros += 1
            for c in {int(c) for c in r.boxes.cls}:
                vistos[r.names[c]] = vistos.get(r.names[c], 0) + 1

            # FPS suavizado
            ahora = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(ahora - t_prev, 1e-6) if fps else 1 / max(ahora - t_prev, 1e-6)
            t_prev = ahora

            salida = r.plot()
            texto = f"{fps:.0f} FPS | {len(r.boxes)} objetos"
            if es_camara:
                texto += f" | camara {args.fuente} (C = cambiar)"
            cv2.putText(salida, texto, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.imshow("Prueba YOLO (Q = salir, G = guardar, C = camara)", salida)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):
                break
            if tecla == ord("g"):
                capturas.mkdir(exist_ok=True)
                ruta = capturas / f"captura_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(str(ruta), salida)
                print("Guardada:", ruta)
            if tecla == ord("c") and es_camara:
                cap.release()  # liberar antes de abrir la siguiente
                cap, n = siguiente_camara(int(args.fuente))
                if cap is None:
                    print("Ninguna camara da imagen.")
                    break
                args.fuente = str(n)
                ARCHIVO_CAMARA.write_text(args.fuente)
                print("Usando la camara", n)
                fps, t_prev = 0.0, time.perf_counter()
                cuadros = 0
                vistos.clear()  # el resumen es de la camara actual
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()

    if not cuadros:
        return
    print(f"\nResumen ({cuadros} cuadros):")
    for nombre, n in sorted(vistos.items(), key=lambda x: -x[1]):
        print(f"  {nombre:<20} visto en {100 * n / cuadros:.0f}% de los cuadros")


if __name__ == "__main__":
    main()
