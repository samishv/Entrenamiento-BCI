import pyxdf

# 1. Cargar el archivo XDF
ruta_archivo = r"C:\Users\lrl13\OneDrive - Instituto Politecnico Nacional\TT1\Entrenamiento-BCI\Protocolo CMC\Signals\SK1\D0_B1.xdf"
streams, header = pyxdf.load_xdf(ruta_archivo)

# 2. Inspeccionar el encabezado general del archivo
print("=== ENCABEZADO DEL ARCHIVO (HEADER) ===")
print(header)
print(f"\nTotal de streams encontrados: {len(streams)}\n")

# 3. Recorrer cada stream para ver su contenido y estructura
for i, stream in enumerate(streams):
    info = stream['info']
    
    # Extraer metadatos básicos (vienen en listas de 1 elemento)
    nombre = info['name'][0] if 'name' in info else 'Sin nombre'
    tipo = info['type'][0] if 'type' in info else 'Desconocido'
    frecuencia = info['nominal_srate'][0] if 'nominal_srate' in info else '0'
    canales = info['channel_count'][0] if 'channel_count' in info else '0'
    formato_datos = info['channel_format'][0] if 'channel_format' in info else 'N/A'
    
    print(f"--- STREAM #{i + 1}: {nombre} ---")
    print(f"  Tipo: {tipo}")
    print(f"  Frecuencia de muestreo: {frecuencia} Hz")
    print(f"  Cantidad de canales: {canales}")
    print(f"  Formato de datos: {formato_datos}")
    
    # Revisar las dimensiones de los datos reales (time_series y time_stamps)
    datos = stream['time_series']
    tiempos = stream['time_stamps']
    
    print(f"  Muestras registradas: {len(tiempos)}")
    if len(datos) > 0:
        # Si es un array de numpy (datos numéricos como EEG/EMG)
        if hasattr(datos, 'shape'):
            print(f"  Forma de los datos (filas, columnas): {datos.shape}")
        # Si es una lista (por ejemplo, marcadores de texto o eventos)
        else:
            print(f"  Primeros 3 eventos/marcadores: {datos[:3]}")
            
    # Ver etiquetas de los canales si existen en el XML de descripción
    try:
        desc_canales = info['desc'][0]['channels'][0]['channel']
        nombres_canales = [ch['label'][0] for ch in desc_canales]
        print(f"  Etiquetas de canales: {nombres_canales}")
    except (KeyError, IndexError, TypeError):
        print("  Etiquetas de canales: No especificadas en los metadatos")
        
    print("-" * 40 + "\n")
