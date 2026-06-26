from picamera2 import Picamera2
import cv2
import numpy as np
import onnxruntime as ort
from collections import Counter
import time
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "yolov8n.onnx")
session = ort.InferenceSession(MODEL_PATH)
input_name = session.get_inputs()[0].name

CLASES = {
    0: ("persona", "f"), 1: ("bicicleta", "f"), 2: ("auto", "m"),
    3: ("moto", "f"), 4: ("avion", "m"), 5: ("bus", "m"),
    6: ("tren", "m"), 7: ("camion", "m"), 8: ("barco", "m"),
    9: ("semaforo", "m"), 10: ("boca de incendio", "f"), 11: ("senal de stop", "f"),
    12: ("parquimetro", "m"), 13: ("banco", "m"), 14: ("pajaro", "m"),
    15: ("gato", "m"), 16: ("perro", "m"), 17: ("caballo", "m"),
    18: ("oveja", "f"), 19: ("vaca", "f"), 20: ("elefante", "m"),
    21: ("oso", "m"), 22: ("cebra", "f"), 23: ("jirafa", "f"),
    24: ("mochila", "f"), 25: ("paraguas", "m"), 26: ("bolso", "m"),
    27: ("corbata", "f"), 28: ("maleta", "f"), 29: ("frisbee", "m"),
    30: ("esquis", "m"), 31: ("snowboard", "m"), 32: ("balon", "m"),
    33: ("cometa", "f"), 34: ("bate", "m"), 35: ("guante", "m"),
    36: ("patineta", "f"), 37: ("tabla de surf", "f"), 38: ("raqueta", "f"),
    39: ("botella", "f"), 40: ("copa", "f"), 41: ("taza", "f"),
    42: ("tenedor", "m"), 43: ("cuchillo", "m"), 44: ("cuchara", "f"),
    45: ("tazon", "m"), 46: ("banana", "f"), 47: ("manzana", "f"),
    48: ("sandwich", "m"), 49: ("naranja", "f"), 50: ("brocoli", "m"),
    51: ("zanahoria", "f"), 52: ("perro caliente", "m"), 53: ("pizza", "f"),
    54: ("dona", "f"), 55: ("torta", "f"), 56: ("silla", "f"),
    57: ("sofa", "m"), 58: ("planta", "f"), 59: ("cama", "f"),
    60: ("mesa", "f"), 61: ("inodoro", "m"), 62: ("televisor", "m"),
    63: ("laptop", "f"), 64: ("raton", "m"), 65: ("control remoto", "m"),
    66: ("teclado", "m"), 67: ("celular", "m"), 68: ("microondas", "m"),
    69: ("horno", "m"), 70: ("tostadora", "f"), 71: ("lavaplatos", "m"),
    72: ("refrigerador", "m"), 73: ("libro", "m"), 74: ("reloj", "m"),
    75: ("florero", "m"), 76: ("tijeras", "f"), 77: ("peluche", "m"),
    78: ("secador", "m"), 79: ("cepillo", "m")
}

def get_scene_description():
    picam2 = Picamera2()
    picam2.configure(picam2.create_preview_configuration(main={"size": (640, 480)}))
    picam2.start()
    time.sleep(2)
    frame = picam2.capture_array()
    picam2.stop()

    img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    img_resized = cv2.resize(img, (320, 320))
    img_input = img_resized.astype(np.float32) / 255.0
    img_input = np.transpose(img_input, (2, 0, 1))
    img_input = np.expand_dims(img_input, axis=0)

    outputs = session.run(None, {input_name: img_input})
    predictions = outputs[0][0].T

    cajas, confianzas, clases = [], [], []
    for pred in predictions:
        confianza = float(np.max(pred[4:]))
        if confianza > 0.35:
            clase_id = int(np.argmax(pred[4:]))
            x, y, w, h = pred[0], pred[1], pred[2], pred[3]
            cajas.append([int(x - w/2), int(y - h/2), int(w), int(h)])
            confianzas.append(confianza)
            clases.append(clase_id)

    objetos = []
    if len(cajas) > 0:
        indices = cv2.dnn.NMSBoxes(cajas, confianzas, 0.35, 0.45)
        if len(indices) > 0:
            for i in indices.flatten():
                objetos.append(CLASES[clases[i]])

    if not objetos:
        return "No detecto objetos frente a ti."

    conteo = Counter(objetos)
    partes = []
    for (nombre, genero), cantidad in conteo.items():
        articulo_s = "una" if genero == "f" else "un"
        articulo_p = "unas" if genero == "f" else "unos"
        if cantidad == 1:
            partes.append(f"{articulo_s} {nombre}")
        else:
            partes.append(f"{cantidad} {nombre}s")

    return "Frente a ti hay: " + ", ".join(partes) + "."

if __name__ == "__main__":
    descripcion = get_scene_description()
    print(descripcion)
