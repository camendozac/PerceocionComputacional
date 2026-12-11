import cv2
from PIL import Image
from ultralytics import YOLO


def mostrar_imagen_en_consola(img_bgr, ancho_cols: int = 80) -> None:
    """Renderiza una imagen BGR (numpy array) en consola usando bloques ANSI."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    # Cada carácter vertical representa 2 filas de píxeles (mitad superior y mitad inferior)
    aspect_ratio = pil_img.height / pil_img.width
    alto_filas = max(2, int(ancho_cols * aspect_ratio * 0.5))
    resized = pil_img.resize((ancho_cols, alto_filas * 2), Image.Resampling.BILINEAR)
    pixels = resized.load()

    reset = "\033[0m"
    lineas = []

    for y in range(0, alto_filas * 2, 2):
        fila = []
        for x in range(ancho_cols):
            r1, g1, b1 = pixels[x, y][:3]
            r2, g2, b2 = pixels[x, y + 1][:3]
            # Color de primer plano = píxel superior (▀), color de fondo = píxel inferior
            fila.append(
                f"\033[38;2;{r1};{g1};{b1}m\033[48;2;{r2};{g2};{b2}m▀"
            )
        lineas.append("".join(fila) + reset)

    print("\n".join(lineas))


def main() -> None:
    # 1. Cargar modelo preentrenado de detección de objetos
    model = YOLO("yolo26n.pt")  # También puedes usar "yolo11n.pt" o "yolov8n.pt"

    # 2. Ejecutar inferencia controlando umbral de confianza (conf) y solapamiento (iou)
    source_image = "https://ultralytics.com/images/bus.jpg"
    results = model.predict(source=source_image, conf=0.35, iou=0.50, save=True)

    # 3. Inspeccionar detecciones y mostrar imagen anotada en consola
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

        # Generar imagen con bounding boxes y etiquetas dibujadas
        annotated_bgr = result.plot()
        ruta_consola = f"deteccion_consola_{idx}.jpg"
        cv2.imwrite(ruta_consola, annotated_bgr)
        print(f"\nImagen anotada guardada en: {ruta_consola}")

        # Mostrar vista previa directamente en consola
        print("\n--- Vista previa en consola ---")
        mostrar_imagen_en_consola(annotated_bgr, ancho_cols=90)


if __name__ == "__main__":
    main()