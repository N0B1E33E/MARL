CS5180 FINAL PROJECT REPORT
Eric Chen | Fall 2026 | Instructor: Robert Platt

OVERLEAF
1. Create a new project and upload CS5180_report_Overleaf.zip.
2. Set the main document to main.tex.
3. Select XeLaTeX as the compiler and recompile.

main.tex produces the main report: 6 pages including references in the
locally verified PDF. It follows the ACM sigconf/nonacm structure supplied
by the author. The main text uses the standard ACM two-column type size.

To include the 2-page reproducibility appendix, change the main document
to report_with_appendix.tex. The verified extended PDF has 8 pages.
The optional appendix is kept separate from the 5-6 page report allowance.

FILES
main.tex                     Full main-report source
appendix.tex                 Reproducibility, commands, masks, provenance
report_with_appendix.tex     Entry point for the extended report
references.bib               Nine reference entries
figures/*.pdf                Vector figures used by LaTeX
data/*.csv and *.json        Verified summary data and method evidence
reference_verification.json Reference metadata and source verification
source_manifest.json         Source-package checksums

The source package has no external image paths, shell-escape dependency,
or model-checkpoint requirement for compilation. acmart and the other
standard LaTeX packages are available on Overleaf. The PDFs and source
package are local deliverables; no report was uploaded to an online service.

EVIDENCE
Each local frozen endpoint was evaluated over 500 greedy episodes with
evaluation seed 10001. MAPPO v1 and v2 are endpoint checkpoints after
training regression. Q+FIX-sum and MAPPO v3 use their existing frozen results.
The paper curve is a different five-training-seed reference, which is
explicitly separated from the local evaluation intervals.

The local code and model checkpoints are not included in this LaTeX
package. Their paths and configurations are recorded in the appendix
and the data provenance files. The old 200-episode A/B results have
console-output provenance; they are not mixed with the new raw results.

The revision table compares the three recurrent MAPPO implementations.
Conditional-return data and the ECDF figure split the 500 Q+FIX-sum and
500 MAPPO v3 evaluation episodes by win/loss outcome. Training-window
comparisons distinguish overlapping v1/v2 windows from disjoint v3
windows. The appendix explains the GAE death-value error calculation
and the normalization and floating-point limits of the diagnosis.

LOCAL BUILD VERIFICATION
Both entry points were compiled with Tectonic 0.17.0 (XeTeX-based), which
runs BibTeX automatically. Every page of the resulting PDFs was rendered
and visually checked. Overleaf package versions can cause small layout
differences; use XeLaTeX for the closest match to the supplied previews.
