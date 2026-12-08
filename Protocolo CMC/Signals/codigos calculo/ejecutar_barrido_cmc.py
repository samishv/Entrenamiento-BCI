from CMC_Coherencia_barrido import barrido_parametros_cmc

RUTA_NPZ = r"C:\Users\lrl13\OneDrive - Instituto Politecnico Nacional\TT1\Entrenamiento-BCI\Protocolo CMC\Signals\SV3\D0_B1_sync.npz"

resultados = barrido_parametros_cmc(
    RUTA_NPZ,
    metodo_espectro="Multitaper",  # también admite "Welch"
    electrodo_lateral="C3",        # también admite "C4"
    add_start_values=[0.0, 0.5, 1.0, 1.5, 2.0],
    epoch_dur_values=[0.5, 1.0, 1.5, 2.0],
    epoch_overlap_values=[0.0, 0.25, 0.5, 0.75],
    alpha=0.05,
    carpeta_salida="resultados_cmc",
)

print("\nCinco mejores combinaciones globales:")
print(resultados["top5_combinaciones"].to_string(index=False))
print("\nArchivos creados:")
print(resultados["csv_top5"])
print(resultados["grafica_mejor"])
print(resultados["archivo_excel"])
