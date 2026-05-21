import numpy as np
import math
# Module to display T/F matrix
import matplotlib.pyplot as plt
from matplotlib import ticker, cm
# Module for Unit testing
import pytest
# Module for convolutionnal decoder
import sk_dsp_comm.fec_conv as fec
import sk_dsp_comm.fec_conv as fec
import crc
from qam16_demod import qam16_demod
from binary_transformation import bitToByte, cesarDecode, toASCII

cc1 = fec.FECConv(('1011011', '1111001'), 6)



my_data = np.genfromtxt('./tfMatrix.csv', delimiter=';')
mat_complex = my_data[:,0::2] +1j*my_data[:,1::2]

tfMatrix = mat_complex

# --- Getting allocated subcarriers
tfMatrix_short = np.hstack([tfMatrix[:, 1:313], tfMatrix[:, 712:]])

print("tfMatrix_short.shape : ", tfMatrix_short.shape)

print(len(tfMatrix_short))
print(len(tfMatrix_short[0]))

# --- Removing PSCH and SSCH channels
qamMatrix = tfMatrix_short[2:, :]

def powerDistributionGraph(Z):
    """
    Draw the power distribution graph
    Z: Matrix of shape (624, 14)
    """
    fig, ax = plt.subplots()
    
    # np.abs(Z)**2 calcule la puissance de chaque symbole complexe
    cs = ax.contourf(np.linspace(0, len(Z[0]), len(Z[0])), np.linspace(0,len(Z), len(Z)), np.abs(Z)**2)
    cbar = fig.colorbar(cs)
    ax.set_title('Répartition de la puissance dans la grille Temps-Fréquence')
    ax.set_xlabel('Symboles OFDM (Temps)')
    ax.set_ylabel('Sous-porteuses (Fréquence)')
    plt.show()

#powerDistributionGraph(qamMatrix)




# on isole le PBCH (symboles 0 à 47 du header)
# ensuitie, on se place sur la colonne 0 de qamMatrix
# prendre les 240 sous-porteuses centrales (de 192 à 431)
# on ne veut que les 48 premiers pour le test BPSK
#qamSeq = qamMatrix[192 : 192 + 48, 0]
qamSeq = qamMatrix[0,0 : 48]

plt.figure(figsize=(6, 6))
plt.scatter(np.real(qamSeq), np.imag(qamSeq), color='red', marker='x')
plt.axhline(0, color='black', linewidth=1)
plt.axvline(0, color='black', linewidth=1)
plt.grid(True, linestyle='--')
plt.title('Constellation des symboles PBCH (BPSK)')
plt.xlabel('Partie Réelle')
plt.ylabel('Partie Imaginaire')
plt.axis([-1.5, 1.5, -1.5, 1.5])
#plt.show()

def bpsk_demod(qamSeq):
    """
    Démoule une séquence de symboles complexes en un flux de bits (BPSK).
    """
    bits = []
    for s in qamSeq:
        if np.real(s) > 0:
            bits.append(1)
        else:
            bits.append(0)
    return bits

bitSeq = bpsk_demod(qamSeq)
print(qamMatrix.shape)

print("Bits encodés extraits du PBCH (48 bits) :")
print(bitSeq)

def hamming748_decode(bitSeq):
    H = np.array([
        [0,0,0,1,1,1,1],
        [0,1,1,0,0,1,1],
        [1,0,1,0,1,0,1]
    ])

    bitDec = []

    for i in range(0, len(bitSeq), 8):
        y = list(bitSeq[i:i+8])
        y74 = np.array(y[:7])

        s = (H @ y74) % 2
        pos = int(s[0]*4 + s[1]*2 + s[2])
        parity_ok = (sum(y[:7]) % 2) == y[7]

        if pos != 0 and not parity_ok:
            y[pos-1] ^= 1

        bitDec += y[:4]

    return bitDec

bitDec = hamming748_decode(bitSeq)

print("Header du PBCH décodé (24 bits) :")
print(bitDec)

def bin2dec(nb):
    """
    Transform a binary list to an integer
    """
    n = "0b"
    for b in nb:
        n = n + str(b)
    return int(n, 2)

cell_bits = bitDec[:18]
nb_users_bits = bitDec[18:24]

cell_id = bin2dec(cell_bits)
nb_users = bin2dec(nb_users_bits)

pbch_info = {
    "cell_id": cell_id,
    "nb_users": nb_users
}

print("Informations extraites du PBCH :", pbch_info)
print(len(bitDec))

pbch_size = 48 + (48 * nb_users)
print("PBCH total : ", pbch_size)

# Tu obtiens ici 816 bits
pbch_size = 48 * (1 + nb_users)

qamStream = qamMatrix.flatten()

full_pbch_qam = qamStream[48 : 48 + pbch_size]
full_bit_seq = bpsk_demod(full_pbch_qam)
USER = 12
pbchu_user = None
pbchu_list = []

for u in range(nb_users):
    start = 48 * (u + 1)
    end = start + 48

    pbchu_bitSeq = full_bit_seq[start:end]
    pbchu_bitDec = hamming748_decode(pbchu_bitSeq)

    user_id = bin2dec(pbchu_bitDec[0:8])
    mcs = bin2dec(pbchu_bitDec[8:10])
    symb_start = bin2dec(pbchu_bitDec[10:14])
    rb_start = bin2dec(pbchu_bitDec[14:20])
    harq = bin2dec(pbchu_bitDec[20:24])

    pbchu = {
        "user_id": user_id,
        "mcs": mcs,
        "symb_start": symb_start,
        "rb_start": rb_start,
        "harq": harq
    }

    pbchu_list.append(pbchu)

    print(pbchu)
    if user_id == USER:
        pbchu_user = pbchu
        

#affiche tous les pbchu
print("pbchu 3", pbchu_user)


def qpsk_demod(qamSeq):
    """
    Démoule une séquence QPSK en flux de bits.
    Chaque symbole donne 2 bits (Reel, Imaginaire).
    """
    bits = []
    for s in qamSeq:
        # Bit 1 (poids fort ou premier bit) basé sur la partie Réelle
        bits.append(1 if np.real(s) > 0 else 0)
        # Bit 2 (poids faible ou deuxième bit) basé sur la partie Imaginaire
        bits.append(1 if np.imag(s) > 0 else 0)
    return bits


def decode_pdcchu(qamSeq, mcs_flag):
    """
    Décode un flux PDCCHU en fonction de l'indice MCS.
    1. Sélectionne le démodulateur (BPSK ou QPSK)
    2. Applique le décodage correcteur d'erreurs (FEC)
    """
    # Sélection de la méthode de démodulation
    if mcs_flag in [0, 1]:
        # Flux BPSK pour les modulations robustes
        bits_raw = bpsk_demod(qamSeq)
    elif mcs_flag in [2, 3]:
        # Flux QPSK pour un débit plus élevé
        bits_raw = qpsk_demod(qamSeq)
    else:
        print("Indice MCS non supporté pour le PDCCHU.")
        return []
    bits_decoded = hamming748_decode(bits_raw)
    
    return bits_decoded


u3_info = pbchu_user

start_index = ((u3_info["symb_start"] - 3) * 624) + ((u3_info["rb_start"] - 1) * 12)

nb_symbols = 72 if u3_info["mcs"] == 0 else 36

qamSeq_u3 = qamMatrix.flatten()[start_index : start_index + nb_symbols]
bits_u3 = decode_pdcchu(qamSeq_u3, u3_info["mcs"])

print("len bits_u3 =", len(bits_u3))
print("bits_u3 =", bits_u3)
pdsch_params = {
    "user_id": bin2dec(bits_u3[0:8]),
    "mcs": bin2dec(bits_u3[8:14]),
    "symb_start": bin2dec(bits_u3[14:18]),
    "rb_start": bin2dec(bits_u3[18:24]),
    "nb_rb": bin2dec(bits_u3[24:34]),
    "crc_type": bin2dec(bits_u3[34:36])
}

print(f"Paramètres du message final (PDSCH) pour l'utilisateur 3 : {pdsch_params}")

def PDSCH_demod(qamSeq, mcs):
    """
    Démodule le PDSCH selon le MCS.
    """
    # BPSK
    if mcs in [0, 5, 10, 15, 20, 25, 30, 35]:
        return bpsk_demod(qamSeq)

    # QPSK
    elif mcs in [1, 6, 11, 16, 21, 26, 31, 36]:
        return qpsk_demod(qamSeq)

    # 16-QAM
    elif mcs in [2, 7, 12, 17, 22, 27, 32, 37]:
        return qam16_demod(qamSeq)

    else:
        raise ValueError("MCS non supporté dans ce TP")
    
def PDSCH_fec(bitSeq, mcs):
    # Convolutional code : MCS 0 à 19
    if 0 <= mcs <= 19:
        dec = cc1.viterbi_decoder(np.array(bitSeq).astype(int), 'hard')
        return dec.astype(int).tolist()

    # Hamming : MCS 20 à 39
    elif 20 <= mcs <= 39:
        return hamming748_decode(bitSeq)

    else:
        raise ValueError("FEC non supporté")
def PDSCH_crc(bitSeq, crcFlag):
    crc_sizes = {0: 8, 1: 16, 2: 24, 3: 32}

    crcSize = crc_sizes[crcFlag]
    crcPoly = crc.get_crc_poly(crcSize)

    crc_result = crc.crc_decode(bitSeq, crcPoly)

    if crc_result != 0:
        raise ValueError("CRC incorrect : payload corrompu")

    return bitSeq[:-crcSize]
## Fix for Numpy 2.0
cc1.branches.bits1 = cc1.branches.bits1.reshape(-1)
cc1.branches.bits2 = cc1.branches.bits2.reshape(-1)
cc1.branches.states1 = cc1.branches.states1.reshape(-1)
cc1.branches.states2 = cc1.branches.states2.reshape(-1)
cc1.branches.input1 = cc1.branches.input1.reshape(-1)
cc1.branches.input2 = cc1.branches.input2.reshape(-1)

# 1. Extraction PDSCH
start_row = pdsch_params["symb_start"] - 3
start_col = (pdsch_params["rb_start"] - 1) * 12
end_col = start_col + pdsch_params["nb_rb"] * 12

pdsch_qamSeq = qamMatrix[start_row:, start_col:end_col].flatten()

# 2. Démodulation
pdsch_bitSeq = PDSCH_demod(pdsch_qamSeq, pdsch_params["mcs"])

# 3. Décodage FEC
pdsch_decoded = PDSCH_fec(pdsch_bitSeq, pdsch_params["mcs"])


print("pdsch_qamSeq len =", len(pdsch_qamSeq))
print("pdsch_bitSeq len =", len(pdsch_bitSeq))
print("pdsch_decoded len =", len(pdsch_decoded))
print("crc flag =", pdsch_params["crc_type"])
# 4. Vérification + suppression CRC
for k in range(20):
    seq_test = pdsch_decoded[:-k] if k > 0 else pdsch_decoded

    try:
        payload_bits = PDSCH_crc(seq_test, pdsch_params["crc_type"])
        print("CRC OK avec k =", k)
        break
    except ValueError:
        continue
else:
    raise ValueError("Aucun padding testé ne donne un CRC correct")

# 5. Conversion ASCII
mess = bitToByte(payload_bits)
real_mess = cesarDecode(USER, mess)
final_mess = toASCII(real_mess)

print(final_mess)

