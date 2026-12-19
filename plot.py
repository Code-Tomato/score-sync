"""Piano roll: the sung pitch (moved into the score's key) with each set of marks drawn as note bars.

    python plot.py SCORE.musicxml T0 T1 OUT.png ref starts     (after evaluate.py; keys from out/result.npz)
"""
import sys, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import score

def roll(ax, notes, starts, end, color, label, dy=0.0):
    b = np.r_[starts, end]
    for i, n in enumerate(notes):
        ax.plot([b[i], b[i + 1]], [n.midi + dy] * 2, color=color, lw=3, solid_capstyle="butt",
                label=label if i == 0 else None)
        ax.plot([b[i]] * 2, [n.midi + dy - .35, n.midi + dy + .35], color=color, lw=1)

if __name__ == "__main__":
    xml, t0, t1, outp = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    sets = sys.argv[5:]   # npz key names in out/result.npz to draw
    feat = pickle.load(open("out/features.pkl", "rb"))
    r = np.load("out/result.npz")
    shift = float(r["shift"])
    notes = [n for n in score.parse(xml).notes if n.midi]
    fig, ax = plt.subplots(figsize=(22, 6))
    m = (feat.t >= t0) & (feat.t <= t1)
    v = m & (feat.vprob > 0.3)
    ax.scatter(feat.t[v], feat.midi[v] - shift, s=2, c=feat.vprob[v], cmap="Greys", vmin=0, vmax=1)
    lo = np.nanmin(feat.midi[v] - shift) - 2
    ax.plot(feat.t[m], lo + (feat.loud[m] + 60) / 15, color="tab:green", lw=.7)
    on = feat.onset[m]
    ax.vlines(feat.t[m][on > 0.3], lo - 1, lo, color="tab:purple", lw=1)
    cols = {"ref": "tab:red", "starts": "tab:blue", "coarse": "tab:orange", "aligned": "tab:green"}
    for k, dy in zip(sets, [0.2, -0.2, 0]):
        st = r[k]
        end = float(r["end"])
        sel = [i for i in range(len(notes)) if t0 - 5 < st[i] < t1 + 5]
        if sel:
            roll(ax, [notes[i] for i in sel], st[sel], st[sel[-1] + 1] if sel[-1] + 1 < len(st) else end,
                 cols.get(k, "k"), k, dy)
            for i in sel[::1]:
                if t0 <= st[i] <= t1 and k == sets[0]:
                    ax.text(st[i], notes[i].midi + 0.6, f"{notes[i].lyric2}\n{i}", fontsize=6, color=cols.get(k))
    ax.set_xlim(t0, t1)
    ax.set_xlabel("seconds"); ax.set_ylabel("score pitch (MIDI)")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(outp, dpi=80)
