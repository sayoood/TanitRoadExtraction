"""Compile the LaTeX journal paper `paper/main.tex` into publication PDF on Google Colab."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

WORK = Path("/content/tanit_roadext")
PAPER = WORK / "repo" / "paper"
EV_FIGS = WORK / "evidence" / "paper_figures"


def main() -> None:
    # Copy generated figures and exact LaTeX results macros into paper/
    (PAPER / "figures").mkdir(parents=True, exist_ok=True)
    for fn in ["fig_benchmarks.pdf", "fig_ablations.pdf", "fig_trajectories.pdf", "fig_qualitative_grid.pdf"]:
        src = EV_FIGS / fn
        if src.exists():
            shutil.copy2(src, PAPER / "figures" / fn)
    res_src = EV_FIGS / "generated_results.tex"
    if res_src.exists():
        shutil.copy2(res_src, PAPER / "generated_results.tex")

    # Install lightweight tectonic (fast self-contained TeX engine) or pdflatex
    if shutil.which("pdflatex") is None and shutil.which("tectonic") is None:
        print("Installing texlive-latex-base + texlive-latex-extra + texlive-science + texlive-pictures on Colab...", flush=True)
        subprocess.run(["apt-get", "update", "-qq"], check=False)
        subprocess.run(
            ["apt-get", "install", "-y", "-qq", "texlive-latex-base", "texlive-latex-recommended",
             "texlive-latex-extra", "texlive-science", "texlive-pictures", "texlive-bibtex-extra", "poppler-utils"],
            check=False,
        )

    if shutil.which("pdflatex"):
        for cmd in [
            ["pdflatex", "-interaction=nonstopmode", "main.tex"],
            ["bibtex", "main"],
            ["pdflatex", "-interaction=nonstopmode", "main.tex"],
            ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        ]:
            r = subprocess.run(cmd, cwd=str(PAPER), capture_output=True, text=True)
            print(f"{' '.join(cmd)} -> rc={r.returncode}", flush=True)
            if r.returncode != 0 and cmd[0] == "pdflatex":
                print(r.stdout[-1200:], flush=True)
    else:
        raise RuntimeError("No LaTeX compiler available on Colab!")

    pdf_p = PAPER / "main.pdf"
    assert pdf_p.exists() and pdf_p.stat().st_size > 30000, "main.pdf failed to compile!"
    out_pdf = WORK / "evidence" / "TanitString_Journal_Paper.pdf"
    shutil.copy2(pdf_p, out_pdf)

    # Also render PNG previews of every PDF page for visual inspection!
    prev_dir = WORK / "evidence" / "paper_preview"
    prev_dir.mkdir(parents=True, exist_ok=True)
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-png", "-r", "120", str(pdf_p), str(prev_dir / "page")], check=False)
        pages = sorted(prev_dir.glob("page-*.png"))
        print(f"Rendered {len(pages)} PDF page previews -> {prev_dir}", flush=True)

    print(f"PAPER_COMPILE_COMPLETE_OK -> {out_pdf} ({out_pdf.stat().st_size/1e3:.0f} KB)")


if __name__ == "__main__":
    main()
