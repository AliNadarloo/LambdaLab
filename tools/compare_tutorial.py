"""Side-by-side: Λ-Lab tutorial steps (print style) next to the paper's Figs. S2–S5.

Usage:  python tools/compare_tutorial.py <folder with figS2_step1.pdf … figS5_step4.pdf> [outdir]
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lambdalab import analysis as A  # noqa: E402
from lambdalab.gui import export as X  # noqa: E402
from lambdalab.gui.guide import tutorial_steps  # noqa: E402


def render_pdf_page(path, png, dpi=110):
    import pymupdf
    pymupdf.open(path)[0].get_pixmap(dpi=dpi).save(png)


def main(fig_dir, out):
    os.makedirs(out, exist_ok=True)
    names = ["figS2_step1", "figS3_step2", "figS4_step3", "figS5_step4"]
    for i, step in enumerate(tutorial_steps()):
        st = A.apply_example(A.default_state("cell"), "E2")
        st["values"]["line2"] = A.tutorial_line2()
        st["step"] = step["step"]
        an = A.analyze(st)
        ours = os.path.join(out, f"ours_step{i+1}.png")
        X.export_chart(ours, an.build_scene, an.plotted, divider=step["divider"], keys=step["keys"], dpi=110,
                       divider_angle=step["angle"], divider_circle=step["circle"])
        paper = os.path.join(out, f"paper_step{i+1}.png")
        render_pdf_page(os.path.join(fig_dir, names[i] + ".pdf"), paper)
        fig, ax = plt.subplots(1, 2, figsize=(16, 8.6))
        for a, img, title in ((ax[0], paper, f"Paper Fig. S{i+2}"), (ax[1], ours, f"Λ-Lab tutorial step {i+1}")):
            a.imshow(plt.imread(img))
            a.set_title(title)
            a.axis("off")
        fig.tight_layout()
        p = os.path.join(out, f"compare_step{i+1}.png")
        fig.savefig(p, dpi=90)
        plt.close(fig)
        print("saved", p)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "..", "docs", "tutorial_comparison"))
