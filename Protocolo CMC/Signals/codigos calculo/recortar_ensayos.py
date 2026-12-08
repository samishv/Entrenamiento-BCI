# from Procesamiento_Funciones import recortar_cue_reposo, graficar_concatenado
# import matplotlib.pyplot as plt

# eeg_cat, emg_cat, info = recortar_cue_reposo(R"C:\Users\lrl13\OneDrive - Instituto Politecnico Nacional\TT1\Entrenamiento-BCI\Protocolo CMC\Signals\SK1\D0_B1_sync.npz", 
#                                              rectificar_emg=False,add_start=1.0, add_end=-1.0)
# graficar_concatenado(eeg_cat, emg_cat, info)
# print(eeg_cat.shape)
# print(emg_cat.shape)
# plt.show()

from CMC_Coherencia import calcula_cmc
import matplotlib.pyplot as plt


res = calcula_cmc(r"C:\Users\lrl13\OneDrive - Instituto Politecnico Nacional\TT1\Entrenamiento-BCI\Protocolo CMC\Signals\SV3\D0_B1_sync.npz",
                  metodo_espectro='Multitaper',
                  usar_instar=False ,
                  usar_laplaciano=True,
                  electrodo_lateral='C3',
                  add_start=1.50,
                  add_end=0.0,
                  modo_grafica='ambas',
                  epoch_dur=1.0,
                  epoch_overlap=0.250
                  )   # 'separadas' | 'superpuestas' | 'ambas' | None
plt.show()