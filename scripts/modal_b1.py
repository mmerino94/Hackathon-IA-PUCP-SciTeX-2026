"""Lanzador de Modal para B1: cada variante de scripts/run_b1.py corre en su propia GPU, todas en paralelo.

Una sola vez (sube los datos de la competencia a un volumen privado):
  .venv/bin/python -m modal volume create scitex-datos
  .venv/bin/python -m modal volume put scitex-datos data/train.npz /train.npz   (ídem test.npz y static.npz)
Correr una tanda:
  .venv/bin/python -m modal run --detach scripts/modal_b1.py --tanda 1
Bajar resultados (quedan en el volumen scitex-salidas, una carpeta por variante y base):
  .venv/bin/python -m modal volume get scitex-salidas <carpeta> artifacts/models/
"""
import json
import os
import subprocess

import modal

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REM = "/root/repo"

BASE_PIP = ("torch==2.15.0", "numpy==2.4.6", "pandas==3.1.1", "scipy==1.17.1")


def con_codigo(img):
    return (img.add_local_dir(os.path.join(RAIZ, "src"), f"{REM}/src", ignore=["**/__pycache__"])
            .add_local_dir(os.path.join(RAIZ, "scripts"), f"{REM}/scripts", ignore=["**/__pycache__", "*.ipynb"])
            .add_local_file(os.path.join(RAIZ, "motor", "static.npz"), f"{REM}/motor/static.npz")
            .add_local_dir(os.path.join(RAIZ, "artifacts", "b1"), f"{REM}/artifacts/b1", ignore=["*.json"]))


imagen = con_codigo(modal.Image.debian_slim(python_version="3.11").pip_install(*BASE_PIP))
# imagen aparte para TabPFN (27 nov): no cambia las versiones de la imagen principal
imagen_tabpfn = con_codigo(modal.Image.debian_slim(python_version="3.11").pip_install(*BASE_PIP, "tabpfn"))
datos = modal.Volume.from_name("scitex-datos", create_if_missing=True)
salidas = modal.Volume.from_name("scitex-salidas", create_if_missing=True)
app = modal.App("scitex-b1", image=imagen)

E1 = {("orig", 5): ["etapa1_23_libre.npz", "etapa1_liviano_enc.npz"],
      ("orig", 7): ["etapa1_23_libre_b7.npz", "etapa1_liviano_enc_b7.npz"],
      # B1 iterado: la etapa 1 es la mezcla ya mejorada (base + B1 lineal + r2 + r2_b7)
      ("iter", 5): ["etapa1_iter_23_libre.npz", "etapa1_iter_liviano_enc.npz"],
      ("iter", 7): ["etapa1_iter_23_libre_b7.npz", "etapa1_iter_liviano_enc_b7.npz"],
      # reentreno final del modelo del producto (liviano): base recalculada con los pesos guardados
      ("final", 5): ["etapa1_final_liviano_enc.npz"], ("final", 7): ["etapa1_final_liviano_enc_b7.npz"],
      ("final_iter", 5): ["etapa1_final_iter_liviano_enc.npz"], ("final_iter", 7): ["etapa1_final_iter_liviano_enc_b7.npz"],
      # segunda ronda (26 nov): gran escala combinada (ensamble + redes de etapa 1) y su iteración
      ("mix2", 5): ["etapa1_mix2.npz"], ("mix2", 7): ["etapa1_mix2_b7.npz"],
      ("itm2", 5): ["etapa1_itm2.npz"], ("itm2", 7): ["etapa1_itm2_b7.npz"],
      # segunda final (26 nov): base 23 libre + red de etapa 1
      ("mixdp23", 5): ["etapa1_mixdp23.npz"], ("mixdp23", 7): ["etapa1_mixdp23_b7.npz"],
      # lote del 28 nov: gran escala de A' combinada con la red de etapa 1 con canales físicos (scripts/etapa1_fisica.py)
      ("mixfisx", 5): ["etapa1_mixfisx.npz"], ("mixfisx", 7): ["etapa1_mixfisx_b7.npz"],
      ("mixdp", 5): ["etapa1_mixdp.npz"], ("mixdp", 7): ["etapa1_mixdp_b7.npz"],
      ("mixfisxy", 5): ["etapa1_mixfisxy.npz"], ("mixfisxy", 7): ["etapa1_mixfisxy_b7.npz"],
      # canales físicos + ruido espacialmente suave (k_suave3)
      ("mixfisz", 5): ["etapa1_mixfisz.npz"], ("mixfisz", 7): ["etapa1_mixfisz_b7.npz"],
      # + canales físicos estandarizados por celda y hora (m_anom, 29 nov)
      ("mixfisa", 5): ["etapa1_mixfisa.npz"], ("mixfisa", 7): ["etapa1_mixfisa_b7.npz"],
      # por celda y hora solo los gradientes térmicos y cinemáticos (c_anom_sh2); humedad, rapidez y advección global
      ("mixfisb", 5): ["etapa1_mixfisb.npz"], ("mixfisb", 7): ["etapa1_mixfisb_b7.npz"],
      # ronda 10 (28 nov): etapa 1 con peso por antigüedad (rec_tau): A5 -> mixfisr, A3 -> mixfisq; un solo B1 predice ambas
      ("mixfisrq", 5): ["etapa1_mixfisr.npz", "etapa1_mixfisq.npz"], ("mixfisrq", 7): ["etapa1_mixfisr_b7.npz", "etapa1_mixfisq_b7.npz"],
      # U-Net de B1 con peso por antigüedad que predicen sobre las gran escalas de A5 (mixfisb) y de A3 (mixfisz)
      ("mixfisbz", 5): ["etapa1_mixfisb.npz", "etapa1_mixfisz.npz"], ("mixfisbz", 7): ["etapa1_mixfisb_b7.npz", "etapa1_mixfisz_b7.npz"],
      # ronda 5 (28 nov): gran escala de la etapa 1 entrenada con bandas + contrastes (fisbm, A5; fiszm, A3) combinada con mixdp
      ("mixfisbmzm", 5): ["etapa1_mixfisbm.npz", "etapa1_mixfiszm.npz"],
      ("mixfisbmzm", 7): ["etapa1_mixfisbm_b7.npz", "etapa1_mixfiszm_b7.npz"],
      ("mixfisbm", 5): ["etapa1_mixfisbm.npz"], ("mixfisbm", 7): ["etapa1_mixfisbm_b7.npz"],
      ("mixfiszm", 5): ["etapa1_mixfiszm.npz"], ("mixfiszm", 7): ["etapa1_mixfiszm_b7.npz"],
      # ronda 12 (28 nov): etapa 1 A5 con climatología móvil de 21 días (bmw5 → fisbw)
      ("mixfisbw", 5): ["etapa1_mixfisbw.npz"], ("mixfisbw", 7): ["etapa1_mixfisbw_b7.npz"],
      # 29 nov (noche), tercera familia: etapa 1 con los canales cinemáticos estandarizados por hora (bmvh → fishv)
      ("mixfishv", 5): ["etapa1_mixfishv.npz"], ("mixfishv", 7): ["etapa1_mixfishv_b7.npz"],
      # 1 dic (ronda 8, Hydrogen P3): etapa 1 con los 14 canales físicos estandarizados por escena (bmve14 → fisev)
      ("mixfisev", 5): ["etapa1_mixfisev.npz"], ("mixfisev", 7): ["etapa1_mixfisev_b7.npz"]}
TANDAS = {
    # tanda 1: afinar la red que ya funciona (base: ancho 32, ruido 0.5, 30 épocas, bloque 5, sin GFS)
    "1": {"b1_r0": {"ruido": 0.0}, "b1_r1": {"ruido": 1.0}, "b1_w64": {"width": 64}, "b1_e60": {"epochs": 60},
          "b1_w64_r1": {"width": 64, "ruido": 1.0}},
    # tanda 2: lo nuevo: gran escala a 21 km y GFS como entrada extra
    "2": {"b1_b7": {"bloque": 7}, "b1_gfs": {"gfs": True}, "b1_b7_gfs": {"bloque": 7, "gfs": True},
          "b1_gfs_w64": {"gfs": True, "width": 64}, "b1_gfs_r1": {"gfs": True, "ruido": 1.0}},
    # tanda 3: seguir la dirección ganadora (GFS + ruido); "_semillas" fija las semillas de esa variante
    "3": {"b1_gfs_r15": {"gfs": True, "ruido": 1.5}, "b1_gfs_r2": {"gfs": True, "ruido": 2.0},
          "b1_gfs6_r1": {"gfs": True, "ruido": 1.0, "gfs_lags": [-6, -3, 0, 3, 6]},
          "b1_gfs_r1_b7": {"gfs": True, "ruido": 1.0, "bloque": 7},
          "b1_gfs_r1_s34": {"gfs": True, "ruido": 1.0, "_semillas": [3, 4]}},
    # tanda 4: el ruido seguía subiendo (1 → 1.5 → 2): buscar el óptimo, también con bloques de 21 km
    "4": {"b1_gfs_r3": {"gfs": True, "ruido": 3.0}, "b1_gfs_r4": {"gfs": True, "ruido": 4.0},
          "b1_gfs_r6": {"gfs": True, "ruido": 6.0}, "b1_gfs_r2_b7": {"gfs": True, "ruido": 2.0, "bloque": 7},
          "b1_gfs_r3_b7": {"gfs": True, "ruido": 3.0, "bloque": 7}},
    # tanda 5: P1 ruido realista (errores reales de la etapa 1) y P3 relieve más rico
    "5": {"b1_boot_r1": {"gfs": True, "ruido_tipo": "bootstrap", "ruido": 1.0},
          "b1_boot_r15": {"gfs": True, "ruido_tipo": "bootstrap", "ruido": 1.5},
          "b1_boot_r2": {"gfs": True, "ruido_tipo": "bootstrap", "ruido": 2.0},
          "b1_rel_r2": {"gfs": True, "ruido": 2.0, "relieve": True},
          "b1_boot_rel_r15": {"gfs": True, "ruido_tipo": "bootstrap", "ruido": 1.5, "relieve": True},
          "b1_boot_r15_b7": {"gfs": True, "ruido_tipo": "bootstrap", "ruido": 1.5, "bloque": 7}},
    # tanda 6: P2 refinador a 3 km (entrada = pronóstico completo de la base)
    "6": {"b1_ref_r05": {"gfs": True, "refinador": True, "ruido_tipo": "bootstrap", "ruido": 0.5},
          "b1_ref_r1": {"gfs": True, "refinador": True, "ruido_tipo": "bootstrap", "ruido": 1.0},
          "b1_ref_r15": {"gfs": True, "refinador": True, "ruido_tipo": "bootstrap", "ruido": 1.5},
          "b1_ref_r1_rel": {"gfs": True, "refinador": True, "ruido_tipo": "bootstrap", "ruido": 1.0, "relieve": True}},
    # tanda 7: B1 iterado, especialista en viento, ajuste fino alrededor del óptimo y más semillas
    "7": {"b1_it_r2": {"gfs": True, "ruido": 2.0, "_etapa1": "iter"},
          "b1_it_r2_b7": {"gfs": True, "ruido": 2.0, "bloque": 7, "_etapa1": "iter"},
          "b1_viento_r2": {"gfs": True, "ruido": 2.0, "pesos_var": [0, 0, 1, 1]},
          "b1_viento_r2_b7": {"gfs": True, "ruido": 2.0, "bloque": 7, "pesos_var": [0, 0, 1, 1]},
          "b1_gfs_r175": {"gfs": True, "ruido": 1.75}, "b1_gfs_r25": {"gfs": True, "ruido": 2.5},
          "b1_gfs_r2_d2": {"gfs": True, "ruido": 2.0, "dropout": 0.2},
          "b1_gfs_r2_lr1": {"gfs": True, "ruido": 2.0, "lr": 1e-3, "epochs": 40},
          "b1_gfs_r2_s345": {"gfs": True, "ruido": 2.0, "_semillas": [3, 4, 5]},
          "b1_gfs_r2_b7_s345": {"gfs": True, "ruido": 2.0, "bloque": 7, "_semillas": [3, 4, 5]}},
    # tanda 8: ideas de la literatura (relieve según la dirección del viento, forzamiento solar, estabilidad)
    "8": {"b1_vdir": {"gfs": True, "ruido": 2.0, "viento_dir": True},
          "b1_sol": {"gfs": True, "ruido": 2.0, "solar": True},
          "b1_est": {"gfs": True, "ruido": 2.0, "estab": True},
          "b1_fis": {"gfs": True, "ruido": 2.0, "viento_dir": True, "solar": True, "estab": True},
          "b1_vdir_est": {"gfs": True, "ruido": 2.0, "viento_dir": True, "estab": True},
          "b1_fis_r15": {"gfs": True, "ruido": 1.5, "viento_dir": True, "solar": True, "estab": True},
          "b1_vdir_b7": {"gfs": True, "ruido": 2.0, "bloque": 7, "viento_dir": True},
          "b1_fis_b7": {"gfs": True, "ruido": 2.0, "bloque": 7, "viento_dir": True, "solar": True, "estab": True}},
    # reentreno final (todo train, pesos guardados) del modelo del producto: fase 1 (redes de ruido 2) y fase 2 (iteradas)
    "final1": {"fin_r2": {"gfs": True, "ruido": 2.0, "_etapa1": "final", "_final": True, "_semillas": [0, 1, 2, 3, 4, 5]},
               "fin_r2_b7": {"gfs": True, "ruido": 2.0, "bloque": 7, "_etapa1": "final", "_final": True, "_semillas": [0, 1, 2, 3, 4, 5]}},
    "final2": {"fin_it_r2": {"gfs": True, "ruido": 2.0, "_etapa1": "final_iter", "_final": True, "_semillas": [0, 1, 2]},
               "fin_it_r2_b7": {"gfs": True, "ruido": 2.0, "bloque": 7, "_etapa1": "final_iter", "_final": True, "_semillas": [0, 1, 2]}},
    # tanda 9: corrección de B1 de los expertos (error de medición): σ por hora, error de Berkson, nivel de ruido como entrada
    "9": {"b1_v1_hora": {"gfs": True, "ruido": 2.0, "sigma_hora": True},
          "b1_v1_hora15": {"gfs": True, "ruido": 1.5, "sigma_hora": True},
          "b1_v2_berk1": {"gfs": True, "ruido": 1.0, "sigma_hora": True, "ruido_tipo": "berkson"},
          "b1_v2_berk15": {"gfs": True, "ruido": 1.5, "sigma_hora": True, "ruido_tipo": "berkson"},
          "b1_v3_berk_niv": {"gfs": True, "sigma_hora": True, "ruido_tipo": "berkson", "nivel_entrada": True},
          "b1_v4_berkboot_niv": {"gfs": True, "sigma_hora": True, "ruido_tipo": "berkson_boot", "nivel_entrada": True},
          "b1_v5_gaussboot_niv": {"gfs": True, "sigma_hora": True, "ruido_tipo": "gauss_boot", "nivel_entrada": True},
          "b1_v3_berk_niv_b7": {"gfs": True, "bloque": 7, "sigma_hora": True, "ruido_tipo": "berkson", "nivel_entrada": True}},
    # último intento (26 nov): más semillas de las 4 redes B1 de la final (validación completa) y reentreno final con
    # pesos guardados de todas ellas + la red con nivel de ruido (para el producto)
    "ultimo": {"b1_gfs_r2_s678": {"gfs": True, "ruido": 2.0, "_semillas": [6, 7, 8]},
               "b1_gfs_r2_s91011": {"gfs": True, "ruido": 2.0, "_semillas": [9, 10, 11]},
               "b1_gfs_r2_b7_s678": {"gfs": True, "ruido": 2.0, "bloque": 7, "_semillas": [6, 7, 8]},
               "b1_gfs_r2_b7_s91011": {"gfs": True, "ruido": 2.0, "bloque": 7, "_semillas": [9, 10, 11]},
               "b1_it_r2_s345": {"gfs": True, "ruido": 2.0, "_etapa1": "iter", "_semillas": [3, 4, 5]},
               "b1_it_r2_s678": {"gfs": True, "ruido": 2.0, "_etapa1": "iter", "_semillas": [6, 7, 8]},
               "b1_it_r2_b7_s345": {"gfs": True, "ruido": 2.0, "bloque": 7, "_etapa1": "iter", "_semillas": [3, 4, 5]},
               "b1_it_r2_b7_s678": {"gfs": True, "ruido": 2.0, "bloque": 7, "_etapa1": "iter", "_semillas": [6, 7, 8]},
               "fin_r2_s6_11": {"gfs": True, "ruido": 2.0, "_etapa1": "final", "_final": True, "_semillas": [6, 7, 8, 9, 10, 11]},
               "fin_r2_b7_s6_11": {"gfs": True, "ruido": 2.0, "bloque": 7, "_etapa1": "final", "_final": True, "_semillas": [6, 7, 8, 9, 10, 11]},
               "fin_it_r2_s3_8": {"gfs": True, "ruido": 2.0, "_etapa1": "final_iter", "_final": True, "_semillas": [3, 4, 5, 6, 7, 8]},
               "fin_it_r2_b7_s3_8": {"gfs": True, "ruido": 2.0, "bloque": 7, "_etapa1": "final_iter", "_final": True, "_semillas": [3, 4, 5, 6, 7, 8]},
               "fin_v5_niv": {"gfs": True, "sigma_hora": True, "ruido_tipo": "gauss_boot", "nivel_entrada": True,
                              "_etapa1": "final", "_final": True, "_semillas": [0, 1, 2]}},
    # segunda ronda, fase 3: B1 (receta de la final) sobre la gran escala combinada mix2, con pesos guardados
    "ronda2": {f"b1m2_r2{b}{s}": dict({"gfs": True, "ruido": 2.0, "_etapa1": "mix2", "_pesos": True, "_semillas": sem},
                                     **({"bloque": 7} if b else {}))
               for b in ("", "_b7") for s, sem in (("", [0, 1, 2]), ("_s345", [3, 4, 5]))},
    # segunda final: B1 (receta de la final, 6 semillas) sobre la gran escala 23 libre + red de etapa 1
    "ronda23": {f"b1d23_r2{b}{s}": dict({"gfs": True, "ruido": 2.0, "_etapa1": "mixdp23", "_semillas": sem},
                                       **({"bloque": 7} if b else {}))
                for b in ("", "_b7") for s, sem in (("", [0, 1, 2]), ("_s345", [3, 4, 5]))},
    # lote del 28 nov: B1 (receta de A', 6 semillas, pesos guardados) sobre la gran escala con canales físicos
    "fisx": {f"b1fx_r2{b}{s}": dict({"gfs": True, "ruido": 2.0, "_etapa1": "mixfisx", "_pesos": True, "_semillas": sem},
                                   **({"bloque": 7} if b else {}))
             for b in ("", "_b7") for s, sem in (("", [0, 1, 2]), ("_s345", [3, 4, 5]))},
    "fisxy": {f"b1fxy_r2{b}{s}": dict({"gfs": True, "ruido": 2.0, "_etapa1": "mixfisxy", "_pesos": True, "_semillas": sem},
                                     **({"bloque": 7} if b else {}))
              for b in ("", "_b7") for s, sem in (("", [0, 1, 2]), ("_s345", [3, 4, 5]))},
    "fisz": {f"b1fz_r2{b}{s}": dict({"gfs": True, "ruido": 2.0, "_etapa1": "mixfisz", "_pesos": True, "_semillas": sem},
                                   **({"bloque": 7} if b else {}))
             for b in ("", "_b7") for s, sem in (("", [0, 1, 2]), ("_s345", [3, 4, 5]))},
    "fisa": {f"b1fa_r2{b}{s}": dict({"gfs": True, "ruido": 2.0, "_etapa1": "mixfisa", "_pesos": True, "_semillas": sem},
                                   **({"bloque": 7} if b else {}))
             for b in ("", "_b7") for s, sem in (("", [0, 1, 2]), ("_s345", [3, 4, 5]))},
    "fisb": {f"b1fb_r2{b}{s}": dict({"gfs": True, "ruido": 2.0, "_etapa1": "mixfisb", "_pesos": True, "_semillas": sem},
                                   **({"bloque": 7} if b else {}))
             for b in ("", "_b7") for s, sem in (("", [0, 1, 2]), ("_s345", [3, 4, 5]))},
    # ronda 10 (28 nov): B1 (receta de A5, 6 semillas, pesos guardados) sobre las etapas 1 con peso por antigüedad;
    # b1fr sin peso en las U-Net, b1frw con rec_tau = 60 días también en las U-Net
    "fisr": {f"b1fr{w}_r2{b}{s}": dict({"gfs": True, "ruido": 2.0, "_etapa1": "mixfisrq", "_pesos": True, "_semillas": sem},
                                      **({"bloque": 7} if b else {}), **({"rec_tau": 60.0} if w else {}))
             for w in ("", "w") for b in ("", "_b7") for s, sem in (("", [0, 1, 2]), ("_s345", [3, 4, 5]))},
    # ronda 10b (28 nov): U-Net de B1 (receta de A5, 6 semillas, pesos guardados) con rec_tau = 60 días, sobre A5 y A3 a la vez
    "rw": {f"b1fbw_r2{b}{s}": dict({"gfs": True, "ruido": 2.0, "_etapa1": "mixfisbz", "_pesos": True, "_semillas": sem,
                                    "rec_tau": 60.0}, **({"bloque": 7} if b else {}))
           for b in ("", "_b7") for s, sem in (("", [0, 1, 2]), ("_s345", [3, 4, 5]))},
    # ronda 5 (28 nov; Fable C.1 #9, Terra TBR, Hydrogen M1): U-Net de B1 con la gran escala también en t−3 y t+3
    # (8 canales más, ruido correlacionado ρ = 0.5), receta de A5, 6 semillas, sobre A5 y A3 a la vez
    "tmp": {f"b1ft_r2{b}{s}": dict({"gfs": True, "ruido": 2.0, "_etapa1": "mixfisbz", "_pesos": True, "_semillas": sem,
                                    "temporal_cg": True, "rho_t": 0.5}, **({"bloque": 7} if b else {}))
            for b in ("", "_b7") for s, sem in (("", [0, 1, 2]), ("_s345", [3, 4, 5]))},
    # ronda 5 (28 nov): B1 (receta de A5, 6 semillas, pesos guardados) sobre la gran escala de fisbm y fiszm
    "bm": {f"b1fm_r2{b}{s}": dict({"gfs": True, "ruido": 2.0, "_etapa1": "mixfisbmzm", "_pesos": True, "_semillas": sem},
                                  **({"bloque": 7} if b else {}))
           for b in ("", "_b7") for s, sem in (("", [0, 1, 2]), ("_s345", [3, 4, 5]))},
    # ronda 5 (28 nov, Fable B.1 paso 4): U-Net de B1 que ven además el campo de bandas de altura predichas
    "bndu": {f"{pr}_r2{b}{s}": dict({"gfs": True, "ruido": 2.0, "_etapa1": e1k, "_pesos": True, "_semillas": sem, "bandas_cg": bf},
                                    **({"bloque": 7} if b else {}))
             for pr, e1k, bf in (("b1fbn", "mixfisbm", "fisbm"), ("b1fzn", "mixfiszm", "fiszm"))
             for b in ("", "_b7") for s, sem in (("", [0, 1, 2]), ("_s345", [3, 4, 5]))},
    # ronda 5 (28 nov): 6 semillas más (6-11) de las U-Net con bandas, para llegar a 12
    "bndu2": {f"{pr}_r2{b}{s}": dict({"gfs": True, "ruido": 2.0, "_etapa1": e1k, "_pesos": True, "_semillas": sem, "bandas_cg": bf},
                                     **({"bloque": 7} if b else {}))
              for pr, e1k, bf in (("b1fbn", "mixfisbm", "fisbm"), ("b1fzn", "mixfiszm", "fiszm"))
              for b in ("", "_b7") for s, sem in (("_s678", [6, 7, 8]), ("_s91011", [9, 10, 11]))},
    # ronda 12 (28 nov): U-Net de B1 con bandas sobre la etapa 1 A5 con climatología móvil (fisbw), receta de b1fbn
    "bndw": {f"b1fwn_r2{b}{s}": dict({"gfs": True, "ruido": 2.0, "_etapa1": "mixfisbw", "_pesos": True, "_semillas": sem,
                                      "bandas_cg": "fisbw"}, **({"bloque": 7} if b else {}))
             for b in ("", "_b7") for s, sem in (("", [0, 1, 2]), ("_s345", [3, 4, 5]))},
    # 29 nov (noche), tercera familia: U-Net de B1 con bandas sobre la etapa 1 por hora (fishv), receta de b1fzn, 6 semillas
    "bndh": {f"b1fhn_r2{b}{s}": dict({"gfs": True, "ruido": 2.0, "_etapa1": "mixfishv", "_semillas": sem, "bandas_cg": "fishv"},
                                     **({"bloque": 7} if b else {}))
             for b in ("", "_b7") for s, sem in (("", [0, 1, 2]), ("_s345", [3, 4, 5]))},
    # 1 dic (ronda 8): U-Net de B1 con bandas sobre la etapa 1 por escena (fisev), receta de b1fzn, 6 semillas
    "bnde": {f"b1fen_r2{b}{s}": dict({"gfs": True, "ruido": 2.0, "_etapa1": "mixfisev", "_semillas": sem, "bandas_cg": "fisev"},
                                     **({"bloque": 7} if b else {}))
             for b in ("", "_b7") for s, sem in (("", [0, 1, 2]), ("_s345", [3, 4, 5]))},
    # 29 nov (noche): especialistas por franja horaria con la receta de las U-Net con bandas (b1fbn / b1fzn), 3 semillas:
    # N = noche (02–13 UTC, 21–08 h local), D = día (14–22 UTC). Se combinan en eval_esp.py (00 UTC del generalista)
    "esp": {f"{pr}{g}_r2{b}": dict({"gfs": True, "ruido": 2.0, "_etapa1": e1k, "_semillas": [0, 1, 2], "bandas_cg": bf,
                                    "horas_train": hs}, **({"bloque": 7} if b else {}))
            for pr, e1k, bf in (("b1fbn", "mixfisbm", "fisbm"), ("b1fzn", "mixfiszm", "fiszm"))
            for g, hs in (("N", list(range(2, 14))), ("D", list(range(14, 23))))
            for b in ("", "_b7")},
    # lote del 29 nov (Opus P2a): U-Net de B1 sobre la gran escala de A3 (mixfisz) con menos ruido; las de 2σ dejan pasar
    # solo el 27-50 % de la mejora de la etapa 1 (scripts/diag_lote29.py)
    "fisz_ruido": {f"b1fz{r}_r2{b}": dict({"gfs": True, "ruido": v, "_etapa1": "mixfisz"}, **({"bloque": 7} if b else {}))
                   for r, v in (("15", 1.5), ("10", 1.0)) for b in ("", "_b7")},
    # lote del 28 nov: canales físicos del GFS también en las U-Net de B1 (sobre la gran escala de A', semillas 0-2,
    # comparables con b1_gfs_r2_mixdp y b1_gfs_r2_b7_mixdp)
    "b1fis": {"b1fis_r2": {"gfs": True, "ruido": 2.0, "gfs_fis": True, "_etapa1": "mixdp"},
              "b1fis_r2_b7": {"gfs": True, "ruido": 2.0, "gfs_fis": True, "bloque": 7, "_etapa1": "mixdp"}},
    # fase 4: B1 iterado (la etapa 1 es la gran escala de la mezcla de la fase 3)
    "ronda2_iter": {f"b1itm2_r2{b}": dict({"gfs": True, "ruido": 2.0, "_etapa1": "itm2", "_pesos": True, "_semillas": [0, 1, 2]},
                                          **({"bloque": 7} if b else {})) for b in ("", "_b7")},
}


@app.function(cpu=8.0, memory=32768, timeout=2 * 3600, volumes={f"{REM}/data": datos, f"{REM}/artifacts/models": salidas})
def cpu(script: str):
    """Corre un script de análisis (CPU) con los datos y los modelos del volumen; devuelve su salida."""
    partes = script.split()   # "script.py arg1 arg2"
    r = subprocess.run(["python", f"{REM}/scripts/{partes[0]}", *partes[1:]], cwd=REM, capture_output=True, text=True)
    salidas.commit()
    return r.stdout[-20000:] + (("\n" + r.stderr[-3000:]) if r.returncode else "")


@app.function(gpu="A10", timeout=3 * 3600, volumes={f"{REM}/data": datos, f"{REM}/artifacts/models": salidas})
def gpu_script(args: list[str]):
    """Corre scripts/<args[0]> con argumentos en una GPU (p. ej. la búsqueda de la etapa 1); devuelve su salida."""
    r = subprocess.run(["python", f"{REM}/scripts/{args[0]}", *args[1:]], cwd=REM, capture_output=True, text=True)
    salidas.commit()
    return r.returncode, r.stdout[-8000:] + (("\n" + r.stderr[-3000:]) if r.returncode else "")


@app.function(image=imagen_tabpfn, gpu="A10", memory=16384, timeout=2 * 3600, secrets=[modal.Secret.from_name("tabpfn")],
              volumes={f"{REM}/data": datos, f"{REM}/artifacts/models": salidas})
def gpu_tabpfn(args: list[str]):
    """Como gpu_script, pero con TabPFN instalado."""
    r = subprocess.run(["python", f"{REM}/scripts/{args[0]}", *args[1:]], cwd=REM, capture_output=True, text=True)
    salidas.commit()
    return r.returncode, r.stdout[-8000:] + (("\n" + r.stderr[-4000:]) if r.returncode else "")


def configs_busqueda(n: int) -> dict:
    """Configuración actual de la etapa 1 + n al azar (semilla fija) alrededor de ella."""
    rng = __import__("random").Random(2026)
    LAGS = {"base": [-12, -9, -6, -3, -2, -1, 0, 1, 2, 3, 6], "larga": [-24, -21, -18, -15, -12, -9, -6, -3, -2, -1, 0, 1, 2, 3, 6],
            "densa": list(range(-12, 7))}
    out = {"e1_actual": {"width": 96, "dropout": 0.25, "wd": 0.01, "epochs": 40, "ruido_x": 0.2}}
    for i in range(n):
        out[f"e1_b{i:02d}"] = {"width": rng.choice([64, 96, 128, 160]), "depth": rng.choice([3, 4, 5, 6]),
                               "cabeza": rng.choice([1, 2, 3]), "dropout": rng.choice([0.1, 0.2, 0.3, 0.4]),
                               "ruido_x": rng.choice([0.1, 0.2, 0.3, 0.5, 0.8]), "epochs": rng.choice([30, 40, 60, 80]),
                               "lr": rng.choice([1e-3, 2e-3, 3e-3]), "wd": rng.choice([0.003, 0.01, 0.03, 0.1]),
                               "batch": rng.choice([32, 64, 128]), "emb": rng.choice([0, 8, 16]), "cemb": rng.choice([0, 8, 16]),
                               "lags": LAGS[rng.choice(["base", "base", "larga", "densa"])], "init00": rng.random() < 0.85}
    return out


@app.function(gpu="A10", memory=32768, timeout=3 * 3600, volumes={f"{REM}/data": datos, f"{REM}/artifacts/models": salidas})
def correr(nombre: str, cfg: dict, semillas: list[int]):
    cfg = dict(cfg); semillas = cfg.pop("_semillas", semillas); tipo = cfg.pop("_etapa1", "orig")
    extra = ["--folds", "-1", "--save-weights"] if cfg.pop("_final", False) else []
    if cfg.pop("_pesos", False) and not extra:   # validación completa + ajuste final con pesos guardados
        extra = ["--save-weights"]
    e1 = [f"{REM}/artifacts/b1/{f}" for f in E1[(tipo, cfg.get("bloque", 5))]]
    cmd = ["python", f"{REM}/scripts/run_b1.py", "--name", nombre, "--etapa1", *e1, "--cfg", json.dumps(cfg),
           "--seeds", *map(str, semillas), *extra]
    r = subprocess.run(cmd, cwd=REM, capture_output=True, text=True)
    salidas.commit()
    clave = [l for l in r.stdout.splitlines() if "CV oficial" in l or "listo en" in l or "época 01" in l or "test final" in l]
    return nombre, r.returncode, "\n".join(clave) + (("\n" + r.stderr[-1500:]) if r.returncode else "")


@app.local_entrypoint()
def main(tanda: str = "1", semillas: str = "0,1,2", script: str = "", busqueda: int = 0, por_gpu: int = 3, gpu: str = "",
         gpus: str = "", tabpfn: str = ""):
    if tabpfn:   # un script en GPU con la imagen de TabPFN
        rc, txt = gpu_tabpfn.remote(__import__("shlex").split(tabpfn))
        print(f"código {rc}\n{txt}", flush=True)
        return
    if script:   # análisis en CPU dentro de Modal
        print(cpu.remote(script), flush=True)
        return
    if gpus:     # varios scripts en GPU en paralelo, separados por ";": --gpus "a.py --x 1; a.py --x 2"
        sh = __import__("shlex")
        for rc, txt in gpu_script.map([sh.split(c) for c in gpus.split(";") if c.strip()], order_outputs=False):
            print(f"== código {rc}\n{txt}", flush=True)
        return
    if gpu:      # un script cualquiera en GPU: --gpu "run_etapa1.py --nombre x ..."
        rc, txt = gpu_script.remote(__import__("shlex").split(gpu))
        print(f"código {rc}\n{txt}", flush=True)
        return
    if busqueda:  # fase 1 de la segunda ronda: búsqueda de la etapa 1, `por_gpu` configuraciones por contenedor
        cf = configs_busqueda(busqueda); nombres = list(cf)
        grupos = [{n: cf[n] for n in nombres[i:i + por_gpu]} for i in range(0, len(nombres), por_gpu)]
        print(f"Búsqueda: {len(cf)} configuraciones en {len(grupos)} GPU", flush=True)
        for rc, txt in gpu_script.map([["etapa1_busqueda.py", "--configs", json.dumps(g)] for g in grupos], order_outputs=False):
            print(f"== código {rc}\n{txt}", flush=True)
        return
    sem = [int(x) for x in semillas.split(",")]
    variantes = {}
    for t in (tanda.split(",") if tanda != "todas" else list(TANDAS)):
        variantes.update(TANDAS[t])
    print(f"Lanzando {len(variantes)} variantes en paralelo: {list(variantes)} · semillas {sem}", flush=True)
    for nombre, rc, txt in correr.starmap([(n, c, sem) for n, c in variantes.items()], order_outputs=False):
        print(f"== {nombre} (código {rc})\n{txt}", flush=True)
