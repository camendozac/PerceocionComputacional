from ultralytics import YOLO

# 1. Cargar un modelo preentrenado de detección de objetos (ej. COCO)
model = YOLO("yolo26n.pt")  # También puedes usar "yolo11n.pt" o "yolov8n.pt"

# 2. Ejecutar inferencia controlando umbral de confianza (conf) y solapamiento (iou)
source_image = "https://ultralytics.com/images/bus.jpg"
results = model.predict(source=source_image, conf=0.35, iou=0.50, save=True)

# 3. Inspeccionar cada objeto detectado y reconocido
for result in results:
    names = result.names  # Diccionario {id_clase: nombre_clase}
    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        print("No se detectaron objetos con el umbral configurado.")
        continue

    xyxy = boxes.xyxy.cpu().numpy()   # Coordenadas [x1, y1, x2, y2] en píxeles
    confs = boxes.conf.cpu().numpy()  # Puntaje de confianza por detección
    clss = boxes.cls.cpu().int().numpy()  # ID numérico de la categoría

    print(f"Total de objetos detectados: {len(boxes)}")
    for i in range(len(boxes)):
        label = names[int(clss[i])]
        score = float(confs[i])
        x1, y1, x2, y2 = [round(float(v), 1) for v in xyxy[i]]
        print(
            f"[{i + 1}] Objeto: {label} | Confianza: {score:.2f} | "
            f"Caja (x1, y1, x2, y2): ({x1}, {y1}, {x2}, {y2})"
        )