import cv2
from ultralytics import YOLO


def main() -> None:
    # 1. Cargar modelo preentrenado de detección de objetos
    model = YOLO("yolo26n.pt")  # También puedes usar "yolo11n.pt" o "yolov8n.pt"

    # 2. Ejecutar inferencia controlando umbral de confianza (conf) y solapamiento (iou)
    #source_image = "https://ultralytics.com/images/bus.jpg"
    source_image = "D:\Programacion\Python\PercepcionComputacional\S15\images_02.jpg"
    results = model.predict(source=source_image, conf=0.35, iou=0.50, save=True)

    # 3. Inspeccionar detecciones y mostrar la imagen en ventana
    for idx, result in enumerate(results, start=1):
        names = result.names
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            print("No se detectaron objetos con el umbral configurado.")
            continue

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().int().numpy()

        print(f"\n=== Resultado {idx} | Total de objetos detectados: {len(boxes)} ===")
        for i in range(len(boxes)):
            label = names[int(clss[i])]
            score = float(confs[i])
            x1, y1, x2, y2 = [round(float(v), 1) for v in xyxy[i]]
            print(
                f"[{i + 1}] Objeto: {label} | Confianza: {score:.2f} | "
                f"Caja (x1, y1, x2, y2): ({x1}, {y1}, {x2}, {y2})"
            )

        # Opción A: Ventana con OpenCV sobre la imagen anotada (result.plot())
        annotated_bgr = result.plot()
        window_title = f"Deteccion de objetos - Resultado {idx}"
        cv2.imshow(window_title, annotated_bgr)
        print("Presiona cualquier tecla en la ventana de imagen para cerrar...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # Opción B (alternativa directa de Ultralytics):
        # result.show()


if __name__ == "__main__":
    main()