"""Format predictor membership and compile Table S1."""

import csv
from pathlib import Path
import shutil
import subprocess

TEMPLATES = Path(__file__).resolve().parent
ANALYTES = ("PFOA", "PFOS", "PFBA", "PFPeA")
ANCHORS = ("Lower", "Upper")


def escape_tex(text):
    replacements = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$"}
    return "".join(replacements.get(character, character) for character in text)


def format_predictor_table(table_file, predictor_directory, output, analytes=ANALYTES):
    output = Path(output)
    with Path(table_file).open(newline="") as source:
        rows = list(csv.DictReader(source))
    columns = [f"{analyte} {anchor}" for analyte in analytes for anchor in ANCHORS]
    rows = [row for row in rows if any(row[column] == "TRUE" for column in columns)]
    counts = []
    for analyte in analytes:
        for anchor in ANCHORS:
            selected = {row["variable"] for row in rows if row[f"{analyte} {anchor}"] == "TRUE"}
            expected = set((Path(predictor_directory) / f"{anchor}/{analyte}.txt").read_text().splitlines())
            if selected != expected:
                raise ValueError(f"Table membership differs from the final {analyte} {anchor} predictor list.")
            counts.append(str(len(selected)))

    body_file = output / "table_body.tex"
    original = (TEMPLATES / "table_body.tex").read_text()
    header = original.split(r"\endlastfoot", 1)[0] + "\\endlastfoot\n"
    if tuple(analytes) != ANALYTES:
        membership_count = 2 * len(analytes)
        total_columns = membership_count + 2
        caption = (
            f"Predictors retained in the selected PFAS models. The table lists {len(rows)} "
            "predictors retained in at least one selected cost-sensitive OGBoost model "
            r"under the $3\times$MRL definition. Lower and Upper denote the cost anchors. "
            "A bullet indicates inclusion; a dash indicates exclusion. Counts refer to "
            "predictors before one-hot encoding and exclude the five noise benchmarks."
        )
        heading = (
            r"\toprule" + "\n & & "
            + " & ".join(r"\multicolumn{2}{c}{" + analyte + "}" for analyte in analytes)
            + r" \\" + "\n"
            + "".join(r"\cmidrule(lr){" + f"{3 + 2*i}-{4 + 2*i}" + "}" for i in range(len(analytes)))
            + "\nVariable & Description & " + " & ".join(["Lower", "Upper"] * len(analytes))
            + r" \\" + "\n" + r"\midrule" + "\n"
        )
        header = (
            r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{1.65in}"
            r">{\raggedright\arraybackslash}p{2.05in}*{" + str(membership_count) + r"}{c}@{}}" + "\n"
            + r"\caption[Predictors retained in the PFAS models]{" + caption + r"}\label{tab:predictors}\\" + "\n"
            + heading + r"\endfirsthead" + "\n"
            + r"\multicolumn{" + str(total_columns) + r"}{l}{\textbf{Table S1 (continued)}}\\" + "\n"
            + heading + r"\endhead" + "\n"
            + r"\midrule\multicolumn{" + str(total_columns) + r"}{r}{Continued on next page}\\" + "\n"
            + r"\endfoot" + "\n" + r"\bottomrule" + "\n" + r"\endlastfoot" + "\n"
        )
    fields = ["variable", "description", "type", *columns]
    with (output / "Supplement-Table-S1.csv").open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    body = [r"\textbf{Number of predictors} & & " + " & ".join(counts) + r" \\\midrule"]
    for row in rows:
        description = row["description"]
        if row["type"] == "Categorical":
            description += " (categorical)"
        membership = [r"$\bullet$" if row[column] == "TRUE" else "--" for column in columns]
        body.append(
            r"\texttt{\detokenize{" + row["variable"] + "}} & "
            + escape_tex(description) + " & " + " & ".join(membership) + r" \\"
        )
    body_file.write_text(header + "\n".join(body) + "\n\\end{longtable}\n")
    shutil.copy2(TEMPLATES / "Supplement-Table-S1.tex", output / "Supplement-Table-S1.tex")
    compiler = shutil.which("pdflatex")
    if not compiler:
        raise RuntimeError("Add pdfLaTeX to PATH to compile Table S1.")
    for _ in range(2):
        subprocess.run(
            [compiler, "-interaction=nonstopmode", "-halt-on-error", "Supplement-Table-S1.tex"],
            cwd=output, check=True, stdout=subprocess.DEVNULL,
        )
    import pypdfium2
    with pypdfium2.PdfDocument(output / "Supplement-Table-S1.pdf") as document:
        document[0].render(scale=300 / 72).to_pil().save(output / "Supplement-Table-S1.png")
    print(f"Table S1: {len(rows)} predictor rows; model counts {', '.join(counts)}.")
