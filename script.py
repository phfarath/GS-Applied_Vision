# RODE NO SEU PC (onde esta o dataset extraido do SpotGEO)
import os, shutil, glob

TRAIN_DIR = r"/Volumes/SSD/phfarath/Downloads/spotGEO/train"   # <-- ajuste para a sua pasta train/
OUT = "spotgeo_real"                            # pasta de saida (sera criada)

SEL = {
 "obj":   [(418,4),(1238,2),(179,4),(509,4),(837,4),(90,4),(164,4),(1271,3),(237,2),(773,5),(795,2),(74,5)],
 "clean": [(787,5),(337,5),(91,2),(159,2),(702,4),(674,2),(144,4),(372,3),(170,1),(871,4),(683,5),(123,2)],
}

def find_png(seq, fr):
    for c in [f"{seq}/{fr}.png", f"{seq:04d}/{fr}.png", f"{seq:04d}/{fr:04d}.png", f"{seq}/{fr:04d}.png"]:
        p = os.path.join(TRAIN_DIR, *c.split("/"))
        if os.path.exists(p): return p
    g = sorted(glob.glob(os.path.join(TRAIN_DIR, str(seq), "*.png")))
    return g[fr-1] if len(g) >= fr else None

os.makedirs(OUT, exist_ok=True); n = 0
for tag, pairs in SEL.items():
    for seq, fr in pairs:
        p = find_png(seq, fr)
        if p: shutil.copy(p, os.path.join(OUT, f"{tag}_seq{seq}_fr{fr}.png")); n += 1
        else: print("NAO ACHEI:", tag, seq, fr)
print(f"copiados {n}/24 para ./{OUT}/")