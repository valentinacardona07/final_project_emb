from picamera2 import Picamera2
import cv2
import numpy as np
import onnxruntime as ort
from flask import Flask, Response

app = Flask(__name__)

# Cargar modelo ONNX
session = ort.InferenceSession("yolov8n.onnx")
input_name = session.get_inputs()[0].name

CLASES = [
    "persona","bicicleta","auto","moto","avion","bus","tren","camion","barco",
    "semaforo","boca_incendio","stop","parquimetro","banco","pajaro","gato",
    "perro","caballo","oveja","vaca","elefante","oso","cebra","jirafa","mochila",
    "paraguas","bolso","corbata","maleta","frisbee","esquis","snowboard","balon",
    "cometa","bate","guante","patineta","surf","raqueta","botella","copa",
    "taza","tenedor","cuchillo","cuchara","tazon","banana","manzana","sandwich",
    "naranja","brocoli","zanahoria","perro_caliente","pizza","dona","torta",
    "silla","sofa","planta","cama","mesa","inodoro","tv","laptop","raton",
    "control","teclado","celular","microondas","horno","tostadora","lavaplatos",
    "refrigerador","libro","reloj","florero","tijeras","peluche","secador","cepillo"
]

picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"size": (640, 480)}))
picam2.start()

def detectar(img):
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

    indices = cv2.dnn.NMSBoxes(cajas, confianzas, 0.35, 0.45)
    resultado = []
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = cajas[i]
            label = f"{CLASES[clases[i]]} {confianzas[i]:.2f}"
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(img, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            resultado.append(CLASES[clases[i]])
    return img, resultado

def generar_frames():
    while True:
        frame = picam2.capture_array()
        img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        img, objetos = detectar(img)
        _, buffer = cv2.imencode('.jpg', img)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    return '<html><body><img src="/video" width="640"></body></html>'

@app.route('/video')
def video():
    return Response(generar_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
