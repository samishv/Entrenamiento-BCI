import sys
import numpy as np
import matplotlib.pyplot as plt

d = np.load(r"Protocolo CMC\Signals\SV1\D0_B1_sync.npz")

mk_t, mk_l = d['mk_t'], d['mk_label']
tiene_emg = 'emg' in d.files

alturas = [3, 1] + ([2] if tiene_emg else [])
fig, axs = plt.subplots(len(alturas), 1, sharex=True, figsize=(14, 10),
                        gridspec_kw={'height_ratios': alturas})
ax_eeg, ax_frz = axs[0], axs[1]


def apilar(ax, t, x, nombres):
    """Dibuja cada canal desplazado verticalmente."""
    paso = 4 * np.std(x)
    for i in range(x.shape[1]):
        ax.plot(t, x[:, i] - x[:, i].mean() - i * paso, lw=0.5)
    ax.set_yticks([-i * paso for i in range(x.shape[1])])
    ax.set_yticklabels(nombres)


apilar(ax_eeg, d['t_eeg'], d['eeg'], d['ch_names'])
ax_eeg.set_title('EEG')

ax_frz.plot(d['t_force'], d['force'], lw=0.8, color='k')
ax_frz.set_title('Dinamómetro (crudo)')

if tiene_emg:
    apilar(axs[2], d['t_emg'], d['emg'], d['emg_names'])
    axs[2].set_title('EMG (crudo, sincronizado)')
axs[-1].set_xlabel('Tiempo (s)  — 0 = inicio del bloque')

# Marcadores como líneas verticales (los importantes con texto)
clave = ('sync', 'block', 'cue_start', 'reposo_start')
for t, l in zip(mk_t, mk_l):
    for ax in axs:
        ax.axvline(t, color='r', lw=0.5, alpha=0.4)
    if l.startswith(clave):
        ax_eeg.text(t, ax_eeg.get_ylim()[1], l, rotation=90, va='top', fontsize=7, color='r')

plt.tight_layout()
plt.show()