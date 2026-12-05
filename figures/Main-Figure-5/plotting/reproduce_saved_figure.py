"""Render saved results for the analytes requested by the figure script."""

import csv
from pathlib import Path
import shutil
import subprocess

ANALYTES = ("PFPeA", "PFBA", "PFOA", "PFOS")
DEFAULTS = {
    "Main-Figure-2": ["PFOA", "PFOS"], "Main-Figure-3": ["PFOA", "PFOS"],
    "Main-Figure-4": ["PFOA", "PFOS"], "Main-Figure-5": ["PFOA", "PFOS"],
    "Supplement-Figure-S1": ["PFBA"], "Supplement-Figure-S2": ["PFPeA"],
    "Supplement-Figure-S3": ["PFBA", "PFPeA"], "Supplement-Figure-S4": ["PFBA", "PFPeA"],
}


def add_analyte_argument(parser):
    parser.add_argument("--analytes", nargs="+", choices=ANALYTES,
                        help="One or more analytes, in plotting order; omit for the manuscript figure")


def compile_panels(folder, output, name, source):
    compiler = shutil.which("pdflatex")
    if compiler is None:
        raise RuntimeError("Add pdfLaTeX to PATH before reproducing the figure.")
    with (output / "latex.log").open("w") as log:
        subprocess.run([compiler, "-interaction=nonstopmode", "-halt-on-error",
                        f"-output-directory={output}", f"-jobname={name}", str(source)],
                       cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    import pypdfium2
    with pypdfium2.PdfDocument(output / f"{name}.pdf") as document:
        document[0].render(scale=300 / 72).to_pil().save(output / f"{name}.png")


def selected_panels(folder, output, name, analytes):
    shap = name in ("Main-Figure-4", "Supplement-Figure-S4")
    parts = [r"\documentclass[border=2pt]{standalone}",
             r"\pdfminorversion=7", r"\usepackage{graphicx}", r"\usepackage{mathpazo}",
             r"\begin{document}", r"\begin{minipage}{6.8in}", r"\centering"]
    if shap:
        source = folder / "input/SHAP-summary.pdf"
        trims = {"PFBA": "0 329 331 0", "PFOA": "331 329 0 0",
                 "PFOS": "0 62 331 265", "PFPeA": "331 62 0 265"}
        width = ".65" if len(analytes) == 1 else ".495"
        for i, analyte in enumerate(analytes):
            parts.append(r"\includegraphics[trim=" + trims[analyte]
                         + r",clip,width=" + width + r"\linewidth]{\detokenize{" + str(source) + "}}")
            parts.append(r"\par\vspace{4pt}" if (i + 1) % 2 == 0 or i == len(analytes) - 1 else r"\hfill")
        parts.append(r"\includegraphics[trim=295 7 200 540,clip,width=.27\linewidth]{\detokenize{"
                     + str(source) + "}}")
    else:
        directories = {"PFBA": "Supplement-Figure-S1", "PFPeA": "Supplement-Figure-S2"}
        for analyte in analytes:
            source = folder.parent / directories[analyte] / "input/surface-panels.pdf"
            parts.extend([
                r"\textbf{" + analyte + r"}\par",
                r"\makebox[.33\linewidth]{Medium}\makebox[.34\linewidth]{High}\makebox[.33\linewidth]{Medium + High}\par",
                r"\includegraphics[page=1,trim=0 60 0 38,clip,width=\linewidth]{\detokenize{" + str(source) + r"}}\par",
            ])
        parts.append(r"\includegraphics[page=1,trim=385 0 385 278,clip,width=.60\linewidth]{\detokenize{"
                     + str(source) + "}}")
    parts.extend([r"\end{minipage}", r"\end{document}"])
    source = output / "panels.tex"
    source.write_text("\n".join(parts) + "\n")
    compile_panels(folder, output, name, source)


def reproduce_saved_figure(folder, output, predictions=None, analytes=None):
    folder, output = Path(folder), Path(output)
    name = folder.name
    requested = analytes is not None
    analytes = analytes or DEFAULTS[name]
    if name == "Main-Figure-3" and (predictions is None or not Path(predictions).is_file()):
        raise ValueError("Supply --predictions with matched_test_losses.csv for the screening-loss maps.")
    if name == "Main-Figure-5" and not set(analytes) <= {"PFOA", "PFOS"}:
        raise ValueError("Saved Medium + High images here cover PFOA and PFOS. Supply --models and --grid for other analytes.")
    if name in ("Supplement-Figure-S1", "Supplement-Figure-S2") and not set(analytes) <= {"PFBA", "PFPeA"}:
        raise ValueError("Saved three-category panels cover PFBA and PFPeA. Supply --models and --grid for other analytes.")

    rows = None
    if name in ("Main-Figure-2", "Supplement-Figure-S3"):
        rows = []
        path = folder / "input" / f"{name}.csv"
        with path.open(newline="") as source:
            rows = [row for row in csv.DictReader(source) if row["analyte"] in analytes]
        missing = set(analytes) - {row["analyte"] for row in rows}
        if missing:
            raise ValueError(f"No saved confusion counts for {sorted(missing)}. Supply their model objects.")

    output.mkdir(parents=True, exist_ok=False)
    if rows is not None:
        counts = output / "confusion_counts.csv"
        with counts.open("w", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        subprocess.run(["Rscript", str(folder / "plotting/plot_confusion_matrices.R"),
                        str(counts), str(output / name), *analytes], cwd=folder.parents[1], check=True)
    elif name == "Main-Figure-3":
        subprocess.run(["Rscript", str(folder / "plotting/plot_screening_losses.R"),
                        str(Path(predictions).resolve()), str(output / name), *analytes],
                       cwd=folder.parents[1], check=True)
    elif name == "Main-Figure-5":
        subprocess.run(["Rscript", str(folder / "plotting/plot_saved_surfaces.R"),
                        str(output / name), *analytes], cwd=folder.parents[1], check=True)
    elif requested:
        selected_panels(folder, output, name, analytes)
    else:
        source = "assemble_shap_panels.tex" if name in ("Main-Figure-4", "Supplement-Figure-S4") else "assemble_probability_panels.tex"
        compile_panels(folder, output, name, folder / "plotting" / source)
    print(f"Figure saved in {output}")
